"""CLI: python -m tryon.reconstruct <folder with front + back photos> [--try-on]
     python -m tryon.reconstruct --all [<folder of item folders>]

Builds data/wardrobe/<item_id>/ (garment.glb, metadata.json, cloth sidecar, textures, preview)
fully offline. T-shirt or jeans is detected from the outline (or set with --category). With
--try-on it then opens the live AR mirror wearing the new garment (plus any --wear-with items).
With --all every sub-folder of data/wardrobe_inputs/ is built as data/wardrobe/<folder name>/; the
garment type comes from the folder name (tshirt_*, jeans_*) and unsupported types are reported.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tryon.reconstruct.pipeline import (
    CATEGORIES,
    ReconstructionError,
    ScaleInput,
    reconstruct_all,
    reconstruct_garment,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tryon.reconstruct", description=__doc__)
    ap.add_argument(
        "input_dir",
        type=Path,
        nargs="?",
        default=None,
        help="folder with a front and a back photo (names containing front/back); "
        "with --all: the folder of item folders (default data/wardrobe_inputs/)",
    )
    ap.add_argument(
        "--all", action="store_true", help="build every item folder (item id = folder name); skips failures"
    )
    ap.add_argument(
        "--category",
        choices=("auto", *CATEGORIES),
        default="auto",
        help="garment type (default: detect)",
    )
    ap.add_argument(
        "--item-id", default=None, help="output folder name under data/wardrobe/ (default: <type>_<hash>)"
    )
    ap.add_argument(
        "--chest-width-cm", type=float, default=None, help="measured flat chest width (armpit to armpit)"
    )
    ap.add_argument(
        "--length-cm", type=float, default=None, help="measured body length (shoulder at neck to hem)"
    )
    ap.add_argument(
        "--size", default=None, help="label size S/M/L... (rough average); default: fit to the wearer's body"
    )
    ap.add_argument("--waist-width-cm", type=float, default=None, help="trousers: measured flat waist width")
    ap.add_argument("--inseam-cm", type=float, default=None, help="trousers: measured inseam (crotch to hem)")
    ap.add_argument("--out-root", type=Path, default=None, help="override data/wardrobe/")
    ap.add_argument("--force", action="store_true", help="rebuild even if the inputs did not change")
    ap.add_argument("--no-preview", action="store_true", help="skip the offscreen engine render")
    ap.add_argument(
        "--no-groom", action="store_true", help="keep the raw photo texture (no de-lighting/relief)"
    )
    ap.add_argument("--try-on", action="store_true", help="open the live AR mirror wearing this garment")
    ap.add_argument(
        "--wear-with",
        type=Path,
        action="append",
        default=[],
        help="with --try-on: also wear this generated item folder (e.g. a T-shirt with the jeans)",
    )
    ap.add_argument("--source", default=None, help="camera index or video file for --try-on")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if args.all:
        return _build_all(args)
    if args.input_dir is None:
        ap.error("give a photo folder, or --all")

    try:
        res = reconstruct_garment(
            args.input_dir,
            category=None if args.category == "auto" else args.category,
            item_id=args.item_id,
            scale=ScaleInput(
                args.chest_width_cm, args.length_cm, args.size, args.waist_width_cm, args.inseam_cm
            ),
            out_root=args.out_root,
            force=args.force,
            preview=not args.no_preview,
            groom=not args.no_groom,
        )
    except ReconstructionError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 2
    print(f"{'cached' if res.cached else 'built'}: {res.out_dir}  status={res.status}")
    for k, v in res.timings_ms.items():
        print(f"  {k:<14}{v:>9.1f} ms")
    if res.status != "valid":
        print(f"Validation failed - see {res.out_dir / 'metadata.json'}", file=sys.stderr)
        return 3
    if args.try_on:
        from tryon.app import main as app_main

        app_argv = ["--halo-garment", str(res.out_dir)]
        for extra in args.wear_with:
            app_argv += ["--halo-garment", str(extra)]
        if args.source is not None:
            app_argv += ["--source", args.source]
        return int(app_main(app_argv) or 0)
    return 0


def _build_all(args: argparse.Namespace) -> int:
    if args.try_on or args.item_id or args.category != "auto":
        print("--all ignores --try-on, --item-id and --category", file=sys.stderr)
    try:
        entries = reconstruct_all(
            args.input_dir,
            out_root=args.out_root,
            force=args.force,
            preview=not args.no_preview,
            groom=not args.no_groom,
        )
    except ReconstructionError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 2
    ok = 0
    for e in entries:
        wearable = e.result is not None and e.result.status == "valid"
        ok += wearable
        print(f"  {'OK  ' if wearable else 'SKIP'} {e.name:<24} {e.message}")
    print(f"{ok}/{len(entries)} items wearable. Try on: python -m tryon.app --mode gl --standalone --outfits")
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
