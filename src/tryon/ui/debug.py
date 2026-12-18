"""Where do the clothes go wrong? One check per stage of the pipeline, in the order the data flows.

The stages follow the program: camera -> body tracking -> position guide -> measuring -> wardrobe ->
chosen outfit -> drawing -> screen -> phone sync -> recent warnings. The first stage that is bad is
where the problem starts: everything after it is a result of it. Each stage names the files to open.

Pure logic: the app fills a `DebugInput` twice a second; nothing here reads a camera or a file
(except `write_report`, which writes one text file).
"""

from __future__ import annotations

import collections
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

OK, WARN, BAD = "ok", "warn", "bad"
CAMERA_LOST_S = 2.5
_SECRET = re.compile(r"eyJ[A-Za-z0-9_\-]{20,}|sb_secret_\w+|sk-[A-Za-z0-9]{20,}|ghp_\w{20,}")


@dataclass(frozen=True)
class Check:
    key: str
    title: str
    code: str  # files to open when this stage is the problem
    level: str
    summary: str
    lines: tuple[tuple[str, str], ...] = ()


@dataclass
class DebugInput:
    """Everything the checks need, as plain values. Defaults mean "fine / not known"."""

    # camera
    camera_label: str = "?"
    frame_size: tuple[int, int] | None = None
    camera_fps: float = 30.0
    frame_age_s: float = 0.0
    mirrored: bool = True
    depth_expected: bool = False
    depth_valid_pct: float | None = None
    # body tracking
    person: bool = True
    confidence: float = 1.0
    pose_fps: float = 30.0
    pose_p50_ms: float = 0.0
    pose_p95_ms: float = 0.0
    low_joints: tuple[str, ...] = ()
    facing_front: bool = True
    turn_deg: float = 0.0
    distance_m: float | None = None
    # position guide
    advice: str = "READY"
    advice_text: str = ""
    guide_ready: bool = True
    hide_without_hips: bool = False
    # measuring
    setup_step: str = "try on"
    dressed: bool = True
    estimated: bool = False
    measuring: bool = False
    profile_origin: str = "default"  # measured / saved / estimated / default
    profile: tuple[tuple[str, float, bool], ...] = ()  # (name, metres, measured)
    # wardrobe
    halo_mode: bool = True
    tops: int = 0
    bottoms: int = 0
    dresses: int = 0
    skipped: tuple[tuple[str, str], ...] = ()  # (item, why it cannot be worn)
    building: bool = False
    # outfit
    worn: tuple[str, ...] = ()
    loading: bool = False
    # drawing
    draw_stats: dict[str, tuple[int, int]] = field(default_factory=dict)  # type -> (drawn, hidden)
    visibility: float = 1.0
    no_body_pct: float = 0.0
    fading_pct: float = 0.0
    long_sleeves: bool = False
    # screen
    view_mode: str = "garments"
    occluders: bool = True
    mask_clipping: bool = False
    front_mask: bool = False
    render_fps: float = 60.0
    cpu_temp_c: float | None = None  # Raspberry Pi only
    cpu_problems: str = ""  # Raspberry Pi only: weak power, throttled, too hot
    # phone
    photo_status: str = "not started"
    logs: tuple[str, ...] = ()


def _cm(metres: float) -> str:
    return f"{100 * metres:.1f} cm"


def diagnose(i: DebugInput) -> list[Check]:
    return [
        _camera(i),
        _tracking(i),
        _guide(i),
        _measuring(i),
        _wardrobe(i),
        _outfit(i),
        _drawing(i),
        _screen(i),
        _phone(i),
        _warnings(i),
    ]


def headline(checks: list[Check] | tuple[Check, ...]) -> tuple[str, str]:
    """(level, text): the first stage that is bad, else the first that is a warning."""
    for level in (BAD, WARN):
        for c in checks:
            if c.level == level:
                return level, f"{c.title}: {c.summary}"
    return OK, "Every stage looks fine"


def _camera(i: DebugInput) -> Check:
    size = f"{i.frame_size[0]} x {i.frame_size[1]}" if i.frame_size else "no picture"
    lines = [
        ("Camera", i.camera_label),
        ("Picture size", size),
        ("Camera FPS", f"{i.camera_fps:.0f}"),
        ("Last picture", f"{i.frame_age_s:.1f} s ago"),
        ("Mirrored", "yes" if i.mirrored else "no"),
        ("Depth sensor", "not used" if not i.depth_expected else _depth_text(i)),
    ]
    level, summary = OK, f"{i.camera_label}, {size}, {i.camera_fps:.0f} FPS"
    if i.frame_size is None or i.frame_age_s > CAMERA_LOST_S:
        level, summary = BAD, f"No picture for {i.frame_age_s:.0f} s: camera unplugged, busy or crashed"
    elif i.camera_fps < 20:
        level, summary = WARN, f"Camera only gives {i.camera_fps:.0f} FPS"
    elif i.depth_expected and i.depth_valid_pct is None:
        level, summary = WARN, "Depth sensor is on but sends nothing: arms cannot be put in front of clothes"
    elif i.depth_expected and i.depth_valid_pct is not None and i.depth_valid_pct < 30:
        level, summary = (
            WARN,
            f"Depth sensor sees little ({i.depth_valid_pct:.0f}%): too close, too far or sunlight",
        )
    return Check("camera", "Camera", "camera.py, platform/kinect_win.py", level, summary, tuple(lines))


def _depth_text(i: DebugInput) -> str:
    return (
        "sends nothing" if i.depth_valid_pct is None else f"{i.depth_valid_pct:.0f}% of pixels have a reading"
    )


def _tracking(i: DebugInput) -> Check:
    lines = [
        ("Person found", "yes" if i.person else "NO"),
        ("Confidence", f"{100 * i.confidence:.0f}%"),
        ("Tracking FPS", f"{i.pose_fps:.0f}"),
        ("Time per frame", f"{i.pose_p50_ms:.0f} ms (slowest 5%: {i.pose_p95_ms:.0f} ms)"),
        ("Facing the mirror", "yes" if i.facing_front else "no"),
        ("Turned by", f"{i.turn_deg:+.0f} deg"),
        ("Distance", "not known" if i.distance_m is None else f"{i.distance_m:.2f} m"),
        ("Not seen well", ", ".join(i.low_joints) or "none"),
    ]
    level, summary = OK, f"Body found, {100 * i.confidence:.0f}% sure, {i.pose_fps:.0f} FPS"
    if not i.person:
        level, summary = BAD, "No body found: clothes are hidden"
    elif i.confidence < 0.9:
        level, summary = WARN, f"Tracking is weak ({100 * i.confidence:.0f}%): clothes fade out"
    elif i.low_joints:
        level, summary = WARN, f"Not seen well: {', '.join(i.low_joints)}"
    elif i.pose_fps < 15 or i.pose_p95_ms > 70:
        level, summary = WARN, f"Tracking is slow ({i.pose_fps:.0f} FPS): clothes lag behind you"
    return Check("tracking", "Body tracking", "pose.py, inference.py, body.py", level, summary, tuple(lines))


def _guide(i: DebugInput) -> Check:
    lines = [
        ("Guide says", i.advice_text or i.advice),
        ("Ready", "yes" if i.guide_ready else "no"),
        ("Hide clothes without hips", "yes" if i.hide_without_hips else "no"),
    ]
    level, summary = OK, "Standing in a good place" if i.person else "Waiting for someone to stand there"
    blocking = i.advice in ("TOO_CLOSE", "HIPS_HIDDEN")
    if i.person and blocking and i.hide_without_hips:
        level, summary = BAD, f"Clothes are hidden on purpose: {i.advice_text or i.advice}"
    elif i.person and i.advice not in ("READY", "HOLD_STILL"):
        level, summary = WARN, f"Guide says: {i.advice_text or i.advice}"
    return Check("guide", "Position", "guide.py (PositionGuide, DressGate)", level, summary, tuple(lines))


def _measuring(i: DebugInput) -> Check:
    guesses = [n for n, _, measured in i.profile if not measured]
    lines = [
        ("Setup step", i.setup_step),
        ("Body sizes from", i.profile_origin),
        *[(n, f"{_cm(v)}  ({'measured' if m else 'guess'})") for n, v, m in i.profile],
    ]
    level, summary = OK, f"Measured ({i.profile_origin})"
    if not i.dressed:
        level, summary = BAD, f"Clothes wait for the setup: step '{i.setup_step}'"
    elif i.estimated:
        level, summary = WARN, "Could not measure you: clothes use an estimated body"
    elif i.profile_origin == "default":
        level, summary = WARN, "No measurement yet: clothes use a default body"
    elif guesses:
        level, summary = WARN, f"{len(guesses)} sizes are guesses: {', '.join(guesses[:3])}"
    return Check(
        "measuring",
        "Measuring",
        "guide.py (GuidedSetup), body.py, depth_body.py",
        level,
        summary,
        tuple(lines),
    )


def _wardrobe(i: DebugInput) -> Check:
    total = i.tops + i.bottoms + i.dresses
    lines = [
        ("Tops", str(i.tops)),
        ("Pants", str(i.bottoms)),
        ("Dresses", str(i.dresses)),
        ("Building from photos", "yes" if i.building else "no"),
        *[(name, reason) for name, reason in i.skipped],
    ]
    level, summary = OK, f"{total} garments ready"
    if not i.halo_mode or total == 0:
        level, summary = BAD, "No garment is ready: only demo clothes can show"
    elif i.skipped:
        level, summary = WARN, f"{len(i.skipped)} not wearable: {i.skipped[0][0]}: {i.skipped[0][1]}"
    elif i.building:
        level, summary = WARN, "New garments are being built from photos"
    return Check(
        "wardrobe", "Wardrobe", "garments/halo_outfits.py, reconstruct/", level, summary, tuple(lines)
    )


def _outfit(i: DebugInput) -> Check:
    lines = [("Wearing", ", ".join(i.worn) or "nothing"), ("Loading", "yes" if i.loading else "no")]
    level, summary = OK, f"Wearing {len(i.worn)} piece{'s' if len(i.worn) != 1 else ''}"
    if not i.worn:
        level, summary = BAD, "Nothing is selected to wear"
    elif i.loading:
        level, summary = WARN, "The outfit is being built: it appears when ready"
    return Check(
        "outfit",
        "Outfit",
        "garments/halo_loader.py, fit_watch.py (OutfitLoader)",
        level,
        summary,
        tuple(lines),
    )


def _drawing(i: DebugInput) -> Check:
    lines = [
        ("Clothes visible", f"{100 * i.visibility:.0f}%"),
        ("Frames without a body", f"{i.no_body_pct:.0f}%"),
        ("Frames fading", f"{i.fading_pct:.0f}%"),
        ("Long sleeves", "yes" if i.long_sleeves else "no"),
        *[(f"{k} drawn / hidden", f"{d} / {h} frames") for k, (d, h) in i.draw_stats.items()],
    ]
    never = [k for k, (d, h) in i.draw_stats.items() if d == 0 and h > 0]
    level, summary = OK, "Clothes are drawn"
    if never:
        level, summary = BAD, f"{', '.join(never)} never drawn: its body part is not visible"
    elif i.visibility < 0.95:
        level, summary = WARN, f"Clothes are only {100 * i.visibility:.0f}% visible (fading in or out)"
    elif i.no_body_pct > 40:
        level, summary = WARN, f"No body in {i.no_body_pct:.0f}% of frames"
    return Check(
        "drawing", "Drawing", "render/garment_pass.py, garments/skeleton.py", level, summary, tuple(lines)
    )


def _screen(i: DebugInput) -> Check:
    lines = [
        ("Screen FPS", f"{i.render_fps:.0f}"),
        ("View mode", i.view_mode),
        ("Arm occluders (O)", "on" if i.occluders else "off"),
        ("Silhouette clipping (K)", "on" if i.mask_clipping else "off"),
        ("Depth arms in front", "yes" if i.front_mask else "no"),
    ]
    if i.cpu_temp_c is not None:
        lines.append(
            ("Raspberry Pi", f"{i.cpu_temp_c:.0f} C" + (f", {i.cpu_problems}" if i.cpu_problems else ""))
        )
    level, summary = OK, f"{i.render_fps:.0f} FPS"
    if i.view_mode != "garments":
        level, summary = (
            BAD,
            f"View mode is '{i.view_mode}': clothes are not drawn (press M until 'garments')",
        )
    elif i.cpu_problems:
        level, summary = WARN, f"The Pi is {i.cpu_problems} ({i.cpu_temp_c or 0:.0f} C): FPS will drop"
    elif i.render_fps < 30:
        level, summary = WARN, f"Screen only {i.render_fps:.0f} FPS"
    elif not i.occluders:
        level, summary = WARN, "Arm occluders are off (key O): arms will not cover the clothes"
    return Check("screen", "Screen", "render/renderer.py, render/shaders/", level, summary, tuple(lines))


def _phone(i: DebugInput) -> Check:
    lines = [("Phone photos", i.photo_status)]
    level, summary = OK, f"{i.photo_status}"
    if "offline" in i.photo_status.lower() or "cannot" in i.photo_status.lower():
        level, summary = WARN, f"Phone clothes cannot be fetched: {i.photo_status}"
    return Check("phone", "Phone sync", "wardrobe/photos.py", level, summary, tuple(lines))


def _warnings(i: DebugInput) -> Check:
    lines = [("", line) for line in i.logs] or [("", "No warnings since the mirror started")]
    level, summary = (WARN, f"{len(i.logs)} recent: {i.logs[-1][:70]}") if i.logs else (OK, "No warnings")
    return Check("logs", "Recent warnings", "the logger name is the file", level, summary, tuple(lines))


class LogRing(logging.Handler):
    """Keeps the last warnings and errors of the program, with the file that said them."""

    def __init__(self, size: int = 30) -> None:
        super().__init__(logging.WARNING)
        self._lines: collections.deque[str] = collections.deque(maxlen=size)
        self._lock_lines = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            text = _SECRET.sub("***", record.getMessage())
        except Exception:  # noqa: BLE001 - logging must never break the mirror
            return
        stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        name = record.name.removeprefix("tryon.")
        with self._lock_lines:
            self._lines.append(f"{stamp} {record.levelname[:4]} {name}: {text}")

    def lines(self) -> tuple[str, ...]:
        with self._lock_lines:
            return tuple(self._lines)


def format_report(checks: list[Check] | tuple[Check, ...]) -> str:
    level, text = headline(checks)
    out = [
        f"HALO mirror debug report, {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Likely problem [{level.upper()}]: {text}",
        "",
    ]
    for n, c in enumerate(checks, 1):
        out.append(f"{n}. [{c.level.upper():4}] {c.title} - {c.summary}")
        out.append(f"      files: {c.code}")
        for key, value in c.lines:
            out.append(f"      {key + ': ' if key else ''}{value}")
        out.append("")
    return "\n".join(out)


def write_report(checks: list[Check] | tuple[Check, ...], folder: Path) -> Path:
    """Write the report to folder/report_<time>.txt (data/debug/ stays on this PC) and return the path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"report_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    path.write_text(format_report(checks), encoding="utf-8")
    return path
