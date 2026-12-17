"""The hand-controlled interface: pointer, hold to press, layouts and what each press does."""

import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tryon.body import (
    LEFT_HIP,
    LEFT_INDEX,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_HIP,
    RIGHT_INDEX,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from tryon.render.renderer import compute_cover_viewport
from tryon.ui.cursor import Dwell, HandCursor
from tryon.ui.screens import Item, Model, build, hit
from tryon.ui.studio import StudioUI, Tick


def person(right_hand=(420, 400), confidence=1.0):
    px = np.zeros((33, 2), np.float32)
    px[LEFT_SHOULDER], px[RIGHT_SHOULDER] = (270, 150), (370, 150)
    px[LEFT_HIP], px[RIGHT_HIP] = (285, 300), (355, 300)
    px[LEFT_INDEX] = px[LEFT_WRIST] = (240, 340)
    px[RIGHT_INDEX] = px[RIGHT_WRIST] = right_hand
    return SimpleNamespace(image_joints_px=px, visibility=np.ones(33), tracking_confidence=confidence)


def test_hands_down_give_no_pointer():
    assert HandCursor().update(person()) is None
    assert HandCursor().update(None) is None


def test_raised_hand_reaches_both_top_corners():
    x, y = HandCursor().update(person(right_hand=(520, 30)))
    assert x > 0.95 and y < 0.05
    x, _ = HandCursor().update(person(right_hand=(120, 30)))
    assert x < 0.05


def test_dwell_fires_once_until_the_pointer_leaves():
    d = Dwell(1.0)
    assert d.update("a", 0.0) is None
    assert d.update("a", 0.9) is None
    assert d.update("a", 1.0) == "a"
    assert d.update("a", 5.0) is None
    d.update(None, 5.1)
    d.update("a", 5.2)
    assert d.update("a", 6.3) == "a"


SCREENS = [
    "welcome",
    "position",
    "measure",
    "mirror",
    "wardrobe",
    "outfit",
    "saved",
    "new",
    "settings",
    "error",
]


@pytest.mark.parametrize("screen", SCREENS)
@pytest.mark.parametrize("size", [(1280, 800), (720, 1280), (960, 720), (540, 900)])
def test_every_screen_stays_inside_the_window(screen, size):
    items = tuple(Item(str(i), f"T-shirt {i}") for i in range(7))
    model = Model(
        screen,
        message=("Hold still", "Measuring you"),
        items=items,
        wearing=(("Tops", items[0]), ("Pants", None)),
        info=tuple((f"k{i}", "v") for i in range(9)),
        options=tuple((f"opt:{i}", "Option", "On") for i in range(6)),
    )
    widgets = build(model, *size)
    assert widgets
    for wd in widgets:
        x, y, w, h = wd.rect
        assert x >= 0 and y >= 0 and w > 0 and h > 0, wd
        assert x + w <= size[0] and y + h <= size[1], wd


def test_four_garments_per_page():
    items = tuple(Item(str(i), str(i)) for i in range(11))
    first = build(Model("wardrobe", items=items), 1280, 800)
    last = build(Model("wardrobe", items=items, page=2), 1280, 800)
    assert sum(wd.kind == "card" for wd in first) == 4
    assert sum(wd.kind == "card" for wd in last) == 3
    assert {"next", "prev"} <= {wd.action for wd in first}
    few = build(Model("wardrobe", items=items[:4]), 1280, 800)
    assert "next" not in {wd.action for wd in few}


def garment(root: Path, name: str, category: str) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps({"category": category}))
    return folder


class Driver:
    """Presses buttons with the mouse, like the app loop would."""

    def __init__(self, ui: StudioUI, worn=()):
        self.ui, self.now = ui, 0.0
        self.tick = Tick(
            now_s=0.0,
            size=(1280, 800),
            state=None,
            nobody=False,
            dressed=True,
            positioning=False,
            measuring=False,
            message=("", ""),
            progress=0.0,
            frame_age_s=0.0,
            mouse=None,
            worn=tuple(worn),
            info=(),
        )

    def run(self, **changes):
        self.now += 0.5
        return self.ui.update(replace(self.tick, now_s=self.now, **changes))[0]

    def click(self, action: str):
        self.run()
        wd = next(wd for wd in self.ui._widgets if wd.action == action)
        x, y, w, h = wd.rect
        where = ((x + w / 2) / 1280, (y + h / 2) / 800)
        assert hit(self.ui._widgets, x + w / 2, y + h / 2) == action
        command = self.run(mouse=(*where, True))
        self.run()
        return command


@pytest.fixture
def clothes(tmp_path):
    return [
        garment(tmp_path, "shirt_a", "tshirt"),
        garment(tmp_path, "shirt_b", "tshirt"),
        garment(tmp_path, "jeans_a", "jeans"),
        garment(tmp_path, "dress_a", "dress"),
    ]


@pytest.fixture
def ui(tmp_path, clothes):
    out = StudioUI(tmp_path / "saved.json")
    out.set_catalog(clothes)
    return out


def test_choosing_a_top_keeps_the_pants(ui, clothes):
    a, b, jeans, _ = clothes
    d = Driver(ui, worn=(a, jeans))
    d.click("open:wardrobe")
    assert ui.screen == "wardrobe"
    assert d.click("item:shirt_b") == ("wear", (b, jeans))
    assert ui.screen == "mirror"


def test_a_dress_is_worn_alone(ui, clothes):
    a, _, jeans, dress = clothes
    d = Driver(ui, worn=(a, jeans))
    d.click("open:wardrobe")
    assert d.click("item:dress_a") == ("wear", (dress,))


def test_pointing_at_a_garment_previews_it(ui, clothes):
    a, b, _, _ = clothes
    d = Driver(ui, worn=(a,))
    d.click("open:wardrobe")
    wd = next(wd for wd in ui._widgets if wd.action == "item:shirt_b")
    x, y, w, h = wd.rect
    where = ((x + w / 2) / 1280, (y + h / 2) / 800, False)
    d.run(mouse=where)
    d.run(mouse=where)
    assert ui.preview == (b,)
    d.run()
    assert ui.preview is None


def test_save_wear_and_remove_an_outfit(ui, clothes, tmp_path):
    a, _, jeans, _ = clothes
    d = Driver(ui, worn=(a, jeans))
    d.click("open:outfit")
    d.click("save")
    path = tmp_path / "saved.json"
    for _ in range(100):
        if path.exists():
            break
        time.sleep(0.02)
    assert json.loads(path.read_text()) == [["jeans_a", "shirt_a"]]
    d.click("close")
    d.click("open:saved")
    command = d.click("item:0")
    assert command[0] == "wear" and set(command[1]) == {a, jeans}
    d.click("open:saved")
    d.click("edit")
    d.click("item:0")
    assert ui._saved == []


def test_new_clothes_are_offered(ui, clothes):
    a, b, _, _ = clothes
    d = Driver(ui, worn=(a,))
    ui.announce(["shirt_b"])
    assert d.click("try") == ("wear", (b,))
    assert ui.screen == "mirror"
    ui.announce(["shirt_b"])
    d.click("later")
    assert ui.screen == "mirror"


def test_screen_follows_the_person(ui):
    d = Driver(ui)
    d.run(nobody=True)
    assert ui.screen == "welcome"
    d.run(dressed=False, positioning=True)
    assert ui.screen == "position"
    d.run(dressed=False)
    assert ui.screen == "measure"
    d.run(frame_age_s=10.0)
    assert ui.screen == "error"
    d.run()
    assert ui.screen == "mirror"


def test_settings_change_and_stay_open_with_nobody_there(ui):
    d = Driver(ui)
    d.click("open:settings")
    d.click("opt:view")
    assert ui.camera_view == "Skeleton"
    d.click("opt:shape")
    assert ui.shape == "Wide"
    d.run(nobody=True)
    assert ui.screen == "settings"


def test_a_menu_left_alone_closes(ui):
    d = Driver(ui)
    d.click("open:wardrobe")
    d.now += 30
    d.run()
    d.run()
    assert ui.screen == "mirror"


def test_a_new_screen_under_a_resting_pointer_presses_nothing(ui):
    d = Driver(ui)
    d.run()
    ui._open = "settings"
    d.run()
    wd = next(wd for wd in ui._widgets if wd.action == "opt:view")
    ui._open = ""
    d.run()
    ui._open = "settings"
    x, y, w, h = wd.rect
    where = ((x + w / 2) / 1280, (y + h / 2) / 800, False)
    for _ in range(8):
        d.run(mouse=where)
    assert ui.camera_view == "Normal"


def test_cover_viewport_fills_a_tall_window():
    x, y, w, h = compute_cover_viewport(540, 900, 640, 480)
    assert (y, h) == (0, 900)
    assert w == 1200 and x == -330
