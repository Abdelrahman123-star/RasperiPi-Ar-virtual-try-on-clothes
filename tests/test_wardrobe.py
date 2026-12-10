from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tryon.body import BodyState
from tryon.garments import (
    build_bind_joints,
    default_body_profile,
    load_or_build_texture,
    load_or_generate_garment,
    map_pattern_label,
    resolve_garment_mapping,
    texture_spec_from_item,
)
from tryon.pose import NUM_LANDMARKS
from tryon.render.renderer import ModernGLRenderer, RenderConfig
from tryon.wardrobe import (
    LocalFolderWardrobe,
    WardrobeItem,
    WardrobeSyncWorker,
    create_supabase_repository_from_env,
    parse_supabase_row,
)


def _make_cutout_data_uri(color_rgb: tuple[int, int, int]) -> str:
    img = np.full((96, 96, 3), 255, dtype=np.uint8)
    img[16:80, 20:76] = color_rgb
    buf = BytesIO()
    Image.fromarray(img, mode="RGB").save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def test_parse_supabase_row_decodes_crop_colors_and_attributes(tmp_path: Path):
    row = {
        "id": "a1b2c3d4-0001",
        "name": "Navy Striped Tee",
        "category": "short_sleeved_shirt",
        "crop_base64": _make_cutout_data_uri((28, 60, 120)),
        "colors": [
            {"color_name": "Navy", "hex": "#1C3C78", "rgb": [28, 60, 120], "percentage": 68.0},
            {"color_name": "White", "hex": "#F0F0EC", "rgb": [240, 240, 236], "percentage": 32.0},
        ],
        "attributes": {
            "fabric": {"predicted": "cotton jersey", "confidence": 82.0, "top_candidates": []},
            "pattern": {"predicted": "striped pattern", "confidence": 75.5, "top_candidates": []},
            "subtype": {"predicted": "crewneck t-shirt", "confidence": 90.0, "top_candidates": []},
        },
        "updated_at": "2026-12-05T12:00:00+00:00",
    }
    images_dir = tmp_path / "images"
    item = parse_supabase_row(row, images_dir)
    assert item.id == "a1b2c3d4-0001"
    assert item.name == "Navy Striped Tee"
    assert item.category == "short_sleeved_shirt"
    assert item.subtype == "crewneck t-shirt"
    assert item.pattern == "striped pattern"
    assert item.image_path is not None and item.image_path.exists()
    assert abs(item.dominant_color[2] - 120 / 255.0) < 0.01
    assert abs(item.secondary_color[0] - 240 / 255.0) < 0.01


@pytest.mark.parametrize(
    ("category", "subtype", "expected_slot", "expected_type"),
    [
        ("short_sleeved_shirt", "crewneck t-shirt", "top", "tshirt"),
        ("long_sleeved_shirt", "button-up shirt blouse", "top", "longsleeve"),
        ("shirt", "hoodie sweatshirt", "top", "longsleeve"),
        ("long_sleeved_outwear", "bomber jacket", "outer", "jacket"),
        ("outwear", "denim jacket", "outer", "jacket"),
        ("trousers", "straight-leg denim jeans", "bottom", "pants"),
        ("shorts", "chino shorts", "bottom", "shorts"),
        ("long_sleeved_dress", "casual summer sundress", "top", "tshirt"),
        ("skirt", "pleated skirt", "bottom", "pants"),
        ("unknown_mystery_item", None, "top", "tshirt"),
    ],
)
def test_category_registry_maps_phone_app_taxonomy(
    category: str, subtype: str | None, expected_slot: str, expected_type: str
):
    m = resolve_garment_mapping(category, subtype)
    assert m.slot == expected_slot
    assert m.garment_type == expected_type


def test_category_registry_exposes_distinct_fitting_profiles():
    assert resolve_garment_mapping("long_sleeved_dress", "casual summer sundress").fit_category == "dress"
    assert resolve_garment_mapping("skirt", "pleated skirt").fit_category == "skirt"
    assert resolve_garment_mapping("long_sleeved_outwear", "winter coat").fit_category == "coat"


@pytest.mark.parametrize(
    ("raw_pattern", "expected"),
    [
        ("solid plain", "solid"),
        ("striped pattern", "striped"),
        ("plaid tartan", "checked"),
        ("graphic logo print", "printed"),
        ("floral print", "printed"),
        ("camouflage pattern", "printed"),
        ("polka dot", "printed"),
        (None, "solid"),
    ],
)
def test_pattern_label_mapping(raw_pattern: str | None, expected: str):
    assert map_pattern_label(raw_pattern) == expected


def test_offline_startup_from_cache_and_network_failure_resilience(tmp_path: Path):
    cached_item = WardrobeItem(
        id="item-1",
        name="Cached Tee",
        category="short_sleeved_shirt",
        subtype="crewneck t-shirt",
        pattern="solid plain",
        dominant_color=(0.2, 0.4, 0.7),
        updated_at="2026-12-05T10:00:00Z",
    )
    local = LocalFolderWardrobe(tmp_path)
    local.save_items([cached_item])

    class _FailingRemote:
        def fetch_items(self, images_dir: Path, known_updated=None):
            raise ConnectionError("offline network")

    worker = WardrobeSyncWorker(cache_dir=tmp_path, remote=_FailingRemote(), sync_interval_s=60.0)
    # Must immediately have cached item before any sync!
    items, ver, _ = worker.snapshot()
    assert len(items) == 1 and items[0].name == "Cached Tee"
    assert ver == 1

    # Failed sync must not crash or erase cached items.
    ok = worker.sync_once()
    assert ok is False
    items2, _, status = worker.snapshot()
    assert len(items2) == 1
    assert "offline" in status


def test_sync_once_updates_cache_and_bumps_version(tmp_path: Path):
    class _StubRemote:
        def fetch_items(self, images_dir: Path, known_updated=None):
            return [
                parse_supabase_row(
                    {
                        "id": "remote-1",
                        "name": "Plaid Overshirt",
                        "category": "long_sleeved_outwear",
                        "crop_base64": _make_cutout_data_uri((120, 40, 40)),
                        "colors": [{"rgb": [120, 40, 40]}],
                        "attributes": {"pattern": {"predicted": "plaid tartan"}},
                        "updated_at": "2026-12-05T13:00:00Z",
                    },
                    images_dir,
                )
            ]

    worker = WardrobeSyncWorker(cache_dir=tmp_path, remote=_StubRemote(), sync_interval_s=60.0)
    assert worker.sync_once() is True
    items, ver, status = worker.snapshot()
    assert len(items) == 1
    assert items[0].name == "Plaid Overshirt"
    assert ver >= 1
    assert "online" in status
    assert (tmp_path / "items.json").exists()


def test_refuses_service_role_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "ey_fake_service_role_key")
    monkeypatch.setenv("SUPABASE_EMAIL", "u@example.com")
    monkeypatch.setenv("SUPABASE_PASSWORD", "pw")
    with pytest.raises(ValueError, match="service_role"):
        create_supabase_repository_from_env(tmp_path / "missing.env")


def test_offscreen_gl_renders_three_layer_wardrobe_outfit(tmp_path: Path):
    w, h = 480, 360
    bg = np.full((h, w, 3), 235, dtype=np.uint8)
    profile = default_body_profile()
    images_dir = tmp_path / "images"

    outfit_items = [
        parse_supabase_row(
            {
                "id": "b1",
                "name": "Denim Shorts",
                "category": "shorts",
                "crop_base64": _make_cutout_data_uri((45, 65, 95)),
                "colors": [{"rgb": [45, 65, 95]}],
                "attributes": {"pattern": {"predicted": "solid plain"}},
                "updated_at": "2026-12-05T12:00:00Z",
            },
            images_dir,
        ),
        parse_supabase_row(
            {
                "id": "t1",
                "name": "Graphic Tee",
                "category": "short_sleeved_shirt",
                "crop_base64": _make_cutout_data_uri((180, 50, 50)),
                "colors": [{"rgb": [180, 50, 50]}],
                "attributes": {"pattern": {"predicted": "graphic logo print"}},
                "updated_at": "2026-12-05T12:00:00Z",
            },
            images_dir,
        ),
        parse_supabase_row(
            {
                "id": "o1",
                "name": "Bomber Jacket",
                "category": "long_sleeved_outwear",
                "crop_base64": _make_cutout_data_uri((40, 55, 45)),
                "colors": [{"rgb": [40, 55, 45]}],
                "attributes": {"pattern": {"predicted": "solid plain"}},
                "updated_at": "2026-12-05T12:00:00Z",
            },
            images_dir,
        ),
    ]

    layers = []
    for it in outfit_items:
        gtype = resolve_garment_mapping(it.category, it.subtype).garment_type
        _, mesh = load_or_generate_garment(gtype, profile, cache_dir=tmp_path / "meshes")
        tex = load_or_build_texture(texture_spec_from_item(it), cache_dir=tmp_path / "tex")
        layers.append((mesh, tex.dominant_color, tex))

    # Verify outer jacket ease/layer sits outside top & bottom.
    assert [m.layer for m, _, _ in layers] == [0, 1, 3]

    bind_joints = build_bind_joints(profile)
    state = BodyState(
        t=1.0,
        joints=bind_joints,
        visibility=np.full((NUM_LANDMARKS,), 0.95, dtype=np.float32),
        yaw=0.0,
        facing_front=True,
        root_screen_px=(w * 0.5, h * 0.54),
        depth_m=2.1,
        mask=None,
        image_joints_px=np.zeros((NUM_LANDMARKS, 2), dtype=np.float32),
        hip_center=np.zeros(3, dtype=np.float32),
        shoulder_center=np.array([0.0, profile.torso_length_m, 0.0], dtype=np.float32),
        neck=np.array([0.0, profile.torso_length_m + 0.05, 0.0], dtype=np.float32),
        spine=np.array([0.0, profile.torso_length_m * 0.5, 0.0], dtype=np.float32),
        tracking_confidence=1.0,
    )

    renderer = ModernGLRenderer(RenderConfig(width=w, height=h, vsync=False, visible=False))
    try:
        renderer.set_garments(layers, profile)
        renderer.view_mode = "garments"
        renderer.render_frame(1, bg, state, swap_buffers=False)
        rgb = renderer.read_framebuffer_rgb()
        # white clothes on a near-white flat background: a small difference already means drawn
        non_bg = np.any(np.abs(rgb.astype(np.int16) - 235) > 6, axis=2)
        assert int(np.sum(non_bg)) > 2000
    finally:
        renderer.close()
