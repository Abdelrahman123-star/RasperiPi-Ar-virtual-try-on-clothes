"""What the last batch build did, for the user (REPORT.txt) and for the mirror (hidden items).

Nothing is ever deleted here: an item whose photo folder is gone, or whose newest photos failed, is
only hidden from the mirror and comes back as soon as a build of its folder succeeds again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

STATE_FILENAME = ".build_report.json"
REPORT_FILENAME = "REPORT.txt"

# (text found in the error, what the user should do), first match wins
_ADVICE = (
    (
        "armpit not found",
        "Spread both sleeves away from the body and retake on a plain sheet. Long sleeves only work "
        "in a folder named sweatshirt_001 (or jacket_001 for a jacket).",
    ),
    (
        "failed its checks",
        "Retake with the sleeves spread and the garment smooth. Long sleeves only work in a folder "
        "named sweatshirt_001 (or jacket_001 for a jacket).",
    ),
    ("not supported", "Only tshirt, sweatshirt, jeans, jacket and dress folders can be built."),
    ("border", "Leave some sheet visible on every side of the garment."),
    ("not found", "Use one plain sheet in a colour that is not on the garment, with nothing else on it."),
    ("segmentation", "Use one plain sheet in a colour that is not on the garment, with nothing else on it."),
    ("front", "Put exactly two photos in the folder, named front.jpg and back.jpg."),
)
_DEFAULT_ADVICE = "Retake both photos: garment flat, plain sheet, nothing else, phone straight above."

# (text found in a build warning, plain note), only warnings the user can act on
_NOTES = (
    ("same image", "front and back are the same photo: take a real back photo"),
    ("may be cut off", "something reaches the photo edge: check the garment is whole and clear other items"),
    ("legs touch", "legs touch in the photo: leave sheet visible between them up to the crotch"),
    (
        "tiny crack",
        "a tiny crack in the garment shape was ignored: a plainer photo background gives a cleaner shape",
    ),
    ("patterned background", "the photo background is patterned: use one plain sheet for a cleaner shape"),
    ("low-resolution", "low-resolution photo: the fabric will look soft"),
)


@dataclass
class ItemReport:
    ok: bool
    message: str = ""  # error when not ok
    warnings: list[str] = field(default_factory=list)


def advice_for(message: str) -> str:
    low = message.lower()
    return next((advice for key, advice in _ADVICE if key in low), _DEFAULT_ADVICE)


def plain_notes(warnings: list[str]) -> list[str]:
    return [note for key, note in _NOTES if any(key in w for w in warnings)]


def _load(out_root: Path) -> dict:
    try:
        data = json.loads((out_root / STATE_FILENAME).read_text(encoding="utf-8"))
        return data if isinstance(data.get("items"), dict) else {"items": {}}
    except (OSError, ValueError, AttributeError):
        return {"items": {}}


def write_report(out_root: Path, inputs_root: Path, results: dict[str, ItemReport]) -> None:
    """Save the state and REPORT.txt. Entries of removed folders are kept so they stay hidden."""
    items = _load(out_root)["items"]
    for name, r in results.items():
        items[name] = {
            "ok": r.ok,
            "message": r.message,
            "warnings": r.warnings,
            "inputs_dir": str(inputs_root.resolve()),
        }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / STATE_FILENAME).write_text(json.dumps({"items": items}, indent=2), encoding="utf-8")

    lines = ["Clothes report (rewritten after every build)", ""]
    ready = [(n, r) for n, r in sorted(results.items()) if r.ok]
    failed = [(n, r) for n, r in sorted(results.items()) if not r.ok]
    lines.append(f"READY ({len(ready)})")
    for name, r in ready:
        lines.append(f"  {name}")
        lines += [f"    note: {note}" for note in plain_notes(r.warnings)]
    lines += ["", f"NOT USABLE ({len(failed)})"]
    for name, r in failed:
        lines += [f"  {name}", f"    problem: {r.message}", f"    what to do: {advice_for(r.message)}"]
    (out_root / REPORT_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def hidden_reason(item_dir: Path) -> str | None:
    """Why a built item must not be worn, or None. Items never built by a batch are left alone."""
    entry = _load(item_dir.parent)["items"].get(item_dir.name)
    if entry is None:
        return None
    if not (Path(entry["inputs_dir"]) / item_dir.name).is_dir():
        return "its photo folder was removed"
    if not entry["ok"]:
        return f"the newest photos failed: {entry['message']}"
    return None


def notice_line(out_root: Path) -> str:
    """One short ASCII line for the mirror screen ('' when no batch build has run)."""
    items = _load(out_root)["items"]
    present = {n: e for n, e in items.items() if (Path(e["inputs_dir"]) / n).is_dir()}
    if not present:
        return ""
    failed = sorted(n for n, e in present.items() if not e["ok"])
    line = f"Clothes ready: {len(present) - len(failed)}"
    if failed:
        line += f"   Not usable: {', '.join(failed)} (see data/wardrobe/{REPORT_FILENAME})"
    return line.encode("ascii", "replace").decode("ascii")
