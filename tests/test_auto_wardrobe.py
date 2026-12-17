"""Adding and removing photo folders must keep the mirror's wardrobe truthful."""

import json

import numpy as np
from PIL import Image

from tryon.guide_overlay import ScreenNotice
from tryon.reconstruct import pipeline
from tryon.reconstruct.images import clean_texture_mask
from tryon.reconstruct.report import ItemReport, hidden_reason, notice_line, write_report


def _folder(root, name):
    d = root / name
    d.mkdir(parents=True)
    for side in ("front", "back"):
        Image.new("RGB", (600, 800), (200, 200, 200)).save(d / f"{side}.jpg")
    return d


def test_a_crashing_folder_does_not_stop_the_others(tmp_path, monkeypatch):
    inputs, out = tmp_path / "in", tmp_path / "out"
    for name in ("tshirt_001", "tshirt_002", "tshirt_003"):
        _folder(inputs, name)

    def fake(folder, **kwargs):
        if folder.name == "tshirt_002":
            raise ValueError("armpit not found (sleeves not separated from the body?)")
        d = out / folder.name
        d.mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps({"warnings": []}))
        return pipeline.Result(folder.name, d, "valid")

    monkeypatch.setattr(pipeline, "reconstruct_garment", fake)
    entries = pipeline.reconstruct_all(inputs, out_root=out)
    assert [e.result is not None for e in entries] == [True, False, True]
    report = (out / "REPORT.txt").read_text()
    assert "READY (2)" in report and "NOT USABLE (1)" in report and "jacket_001" in report
    assert "Not usable: tshirt_002" in notice_line(out)


def test_removed_or_failed_items_are_hidden_and_come_back(tmp_path):
    inputs, out = tmp_path / "in", tmp_path / "out"
    folder = _folder(inputs, "tshirt_001")
    item = out / "tshirt_001"
    assert hidden_reason(item) is None  # never built by a batch: left alone
    write_report(out, inputs, {"tshirt_001": ItemReport(True)})
    assert hidden_reason(item) is None
    write_report(out, inputs, {"tshirt_001": ItemReport(False, "garment not found")})
    assert "failed" in hidden_reason(item)
    write_report(out, inputs, {"tshirt_001": ItemReport(True)})
    for f in folder.iterdir():
        f.unlink()
    folder.rmdir()
    write_report(out, inputs, {})
    assert "removed" in hidden_reason(item)
    assert notice_line(out) == ""
    _folder(inputs, "tshirt_001")
    assert hidden_reason(item) is None


def test_screen_notice_leaves_the_camera_frame_alone():
    frame = np.full((480, 640, 3), 100, np.uint8)
    notice = ScreenNotice(duration_s=5.0)
    assert notice.apply(frame, 0.0) is frame
    notice.show("Clothes ready: 2", 0.0)
    shown = notice.apply(frame, 1.0)
    assert shown is not frame and (shown != frame).any() and (frame == 100).all()
    assert notice.apply(frame, 6.0) is frame
    assert notice.apply(frame, 6.0, "Preparing new clothes...") is not frame


def test_stripe_near_the_edge_is_kept_but_sheet_fringe_is_dropped():
    img = np.full((600, 500, 3), 225, np.uint8)  # light sheet
    mask = np.zeros((600, 500), np.uint8)
    mask[50:550, 150:350] = 255  # dark trouser panel
    img[mask > 0] = (25, 25, 30)
    img[60:540, 156:170] = 225  # white stripe with 6 px of dark fabric outside it
    img[100:400, 345:350] = 225  # sheet that leaked into the outline
    out = clean_texture_mask(img, mask)
    assert (out[100:500, 158:168] > 0).mean() > 0.99
    assert (out[120:380, 346:350] > 0).mean() < 0.05
