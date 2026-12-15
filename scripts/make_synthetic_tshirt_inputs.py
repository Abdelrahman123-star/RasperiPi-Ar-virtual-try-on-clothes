"""Write the synthetic test T-shirt photo pair to data/test_inputs/synthetic_tee/ (gitignored).

Used to exercise the reconstruction pipeline end to end without real photos:
    python scripts/make_synthetic_tshirt_inputs.py
    python -m tryon.reconstruct data/test_inputs/synthetic_tee --chest-width-cm 52
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from fixtures.synthetic_tshirt import render_pair  # noqa: E402


def main() -> None:
    out = ROOT / "data" / "test_inputs" / "synthetic_tee"
    out.mkdir(parents=True, exist_ok=True)
    front, back = render_pair()
    Image.fromarray(front).save(out / "front.png")
    Image.fromarray(back).save(out / "back.png")
    print(f"wrote {out / 'front.png'} and {out / 'back.png'}")


if __name__ == "__main__":
    main()
