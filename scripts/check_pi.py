"""One self-test to run FIRST on a new computer (the Raspberry Pi, or this laptop).

    python scripts/check_pi.py                  # uses config/pi.yaml on a Pi, config/default.yaml elsewhere
    python scripts/check_pi.py --profile pi --source 0 --seconds 5

It checks, in the order the mirror needs them: Python, packages, models, OpenGL and the shaders,
the camera, the speed of body tracking, and (on a Pi) temperature and power. Every line says OK,
WARN or FAIL, with the numbers it measured. A copy is written to data/debug/pi_check_<time>.txt.

Nothing here talks to the internet or to Supabase, and it never reads the .env file.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import statistics
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"
PACKAGES = ("numpy", "cv2", "mediapipe", "moderngl", "glfw", "yaml", "PIL", "dotenv", "supabase", "requests")
MODELS = ("pose_landmarker_lite.task",)
Result = tuple[str, str]  # (level, text)


def check_python() -> list[Result]:
    v = sys.version_info
    text = f"Python {v.major}.{v.minor}.{v.micro} on {platform.system()} {platform.machine()}"
    if (3, 10) <= (v.major, v.minor) < (3, 13):
        return [(OK, text)]
    return [(FAIL, f"{text}: the project needs Python 3.10, 3.11 or 3.12 (use: uv venv --python 3.12 .venv)")]


def check_packages() -> list[Result]:
    out: list[Result] = []
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            out.append((OK, f"{name} {getattr(mod, '__version__', '')}".strip()))
        except Exception as exc:  # noqa: BLE001 - any import problem is the answer here
            out.append((FAIL, f"{name} cannot be imported ({exc.__class__.__name__}: {exc})"))
    return out


def check_models() -> list[Result]:
    out: list[Result] = []
    for name in MODELS:
        path = ROOT / "models" / name
        out.append(
            (OK, f"model {name}")
            if path.is_file()
            else (FAIL, f"{name} is missing: run python scripts/download_models.py")
        )
    return out


def check_folders() -> list[Result]:
    out: list[Result] = []
    for sub in ("data", "data/debug", "data/wardrobe"):
        folder = ROOT / sub
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".write_test"
            probe.write_text("x")
            probe.unlink()
            out.append((OK, f"{sub}/ can be written"))
        except OSError as exc:
            out.append((FAIL, f"{sub}/ cannot be written: {exc}"))
    wardrobe = [p for p in (ROOT / "data" / "wardrobe").glob("*/garment.glb")]
    out.append(
        (OK, f"{len(wardrobe)} garment(s) built")
        if wardrobe
        else (WARN, "no garments yet: they download from the phone app when the mirror starts")
    )
    return out


def check_opengl(cfg: dict) -> list[Result]:
    from tryon.render import create_renderer

    try:
        renderer = create_renderer(cfg, visible=False, vsync_override=False)
    except Exception as exc:  # noqa: BLE001
        return [(FAIL, f"OpenGL window or shaders failed: {exc}")]
    try:
        ctx = renderer._ctx  # noqa: SLF001 - a self-test may look inside
        info = ctx.info
        out = [
            (OK, f"OpenGL {info.get('GL_VERSION')} (GLSL code {ctx.version_code})"),
            (OK, f"GPU: {info.get('GL_RENDERER')}"),
            (OK, "all shaders compiled"),
        ]
        if ctx.version_code < 310:
            out.append((WARN, "OpenGL is older than 3.1: the shaders may not run"))
        # speed of an empty frame: a very rough upper limit of what the screen can do
        import numpy as np

        frame = np.full((480, 640, 3), 128, np.uint8)
        times = []
        for i in range(40):
            t = time.perf_counter()
            renderer.render_frame(i, frame, None, swap_buffers=False)
            ctx.finish()
            times.append(time.perf_counter() - t)
        ms = statistics.median(times[10:]) * 1000
        out.append((OK if ms < 25 else WARN, f"drawing the camera picture alone: {ms:.1f} ms per frame"))
        return out
    finally:
        renderer.close()


def check_camera(cfg: dict, source: str | None, seconds: float) -> tuple[list[Result], object]:
    import numpy as np

    from tryon.camera import FrameSource

    cam = cfg["camera"]
    raw = source if source is not None else cam["source"]
    src: int | str = int(raw) if isinstance(raw, str) and raw.isdigit() else raw
    fs = FrameSource(
        src,
        int(cam["width"]),
        int(cam["height"]),
        int(cam["fps"]),
        bool(cam["mirror"]),
        depth=bool(cam.get("depth", False)),
    )
    try:
        fs.start()
    except Exception as exc:  # noqa: BLE001
        return [
            (FAIL, f"camera {src!r} cannot be opened: {exc}. Try --source 1 or 2, or check the cable.")
        ], None
    count, first, t0, last = 0, None, time.perf_counter(), None
    while time.perf_counter() - t0 < seconds:
        item = fs.read()
        if item is not None:
            count += 1
            last = item[1]
            first = first if first is not None else last
        time.sleep(0.005)
    depth = fs.latest_depth()
    fs.stop()
    if last is None:
        return [(FAIL, f"camera {src!r} opened but gave no picture in {seconds:.0f} s")], None
    fps = count / seconds
    h, w = last.shape[:2]
    out = [(OK if fps >= 20 else WARN, f"camera {src!r}: {w} x {h}, {fps:.0f} FPS")]
    if cam.get("depth", False):
        if depth is None:
            out.append(
                (WARN, "depth is on in the config but no depth picture came: check the Kinect 12 V adapter")
            )
        else:
            seen = 100 * np.count_nonzero(depth[::4, ::4]) / depth[::4, ::4].size
            out.append(
                (
                    OK if seen > 10 else WARN,
                    f"Kinect depth {depth.shape[1]} x {depth.shape[0]}, readings on {seen:.0f}% of pixels",
                )
            )
    if fps < 20:
        out.append((WARN, "the camera is slow: try a lower resolution in config/pi.yaml or a USB 3 port"))
    return out, last


def check_tracking(cfg: dict, frame: object) -> list[Result]:
    import cv2
    import numpy as np

    from tryon.pose import create_pose_tracker

    try:
        tracker = create_pose_tracker(cfg)
    except Exception as exc:  # noqa: BLE001
        return [(FAIL, f"the body tracker cannot start: {exc}")]
    try:
        image = frame if isinstance(frame, np.ndarray) else np.full((480, 640, 3), 120, np.uint8)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        times = []
        for i in range(30):
            t = time.perf_counter()
            tracker.process(rgb, 33 * (i + 1))
            times.append(time.perf_counter() - t)
        p50 = statistics.median(times[5:]) * 1000
        fps = 1000 / p50 if p50 > 0 else 0
        level = OK if fps >= 20 else WARN
        note = "" if fps >= 20 else " (under 20: lower pose.inference_width in config/pi.yaml)"
        return [(level, f"body tracking: {p50:.0f} ms per picture = {fps:.0f} FPS{note}")]
    finally:
        tracker.close()


def check_pi_health() -> list[Result]:
    from tryon.platform import cpu_health, is_raspberry_pi

    if not is_raspberry_pi():
        return [(OK, "not a Raspberry Pi: temperature and power not checked")]
    temp, problems = cpu_health()
    out: list[Result] = []
    if temp is not None:
        out.append((OK if temp < 75 else WARN, f"CPU temperature {temp:.0f} C"))
    out.append((WARN, f"the Pi reports: {problems}") if problems else (OK, "power and heat are fine"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Self-test for a new mirror computer")
    ap.add_argument(
        "--profile", default=None, help="config profile (default: pi on a Raspberry Pi, else laptop)"
    )
    ap.add_argument(
        "--source", default=None, help="camera index, URL or video file (default: from the config)"
    )
    ap.add_argument("--seconds", type=float, default=4.0, help="how long to read the camera")
    args = ap.parse_args()

    from tryon.config import load_config
    from tryon.platform import is_raspberry_pi

    profile = args.profile or ("pi" if is_raspberry_pi() else "laptop")
    cfg = load_config(profile)
    lines: list[str] = [f"Mirror self-test {datetime.now():%Y-%m-%d %H:%M:%S}, profile '{profile}'"]
    worst = OK
    frame: object = None

    def run(title: str, fn: Callable[[], list[Result]]) -> None:
        nonlocal worst
        lines.append(f"\n== {title}")
        print(lines[-1])
        try:
            results = fn()
        except Exception as exc:  # noqa: BLE001 - a crashing check is itself a finding
            results = [(FAIL, f"the check crashed: {exc.__class__.__name__}: {exc}")]
        for level, text in results:
            line = f"[{level}] {text}"
            lines.append(line)
            print(line)
            if level == FAIL or (level == WARN and worst == OK):
                worst = level

    run("Python", check_python)
    run("Packages", check_packages)
    run("Models and folders", lambda: check_models() + check_folders())
    run("OpenGL and shaders", lambda: check_opengl(cfg))

    def camera() -> list[Result]:
        nonlocal frame
        results, frame = check_camera(cfg, args.source, args.seconds)
        return results

    run("Camera", camera)
    run("Body tracking speed", lambda: check_tracking(cfg, frame))
    run("Raspberry Pi health", check_pi_health)
    verdict = {
        OK: "Everything checked is fine.",
        WARN: "Works, but read the WARN lines.",
        FAIL: "Fix the FAIL lines first.",
    }[worst]
    lines.append(f"\nResult: {verdict}")
    print(f"\nResult: {verdict}")
    out_dir = ROOT / "data" / "debug"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"pi_check_{datetime.now():%Y%m%d_%H%M%S}.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {path}")
    return 1 if worst == FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
