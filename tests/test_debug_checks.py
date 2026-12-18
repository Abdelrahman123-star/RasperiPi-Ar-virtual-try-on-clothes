"""The debug screen's stage checks: the first bad stage is where the problem starts."""

import logging

from tryon.ui.debug import BAD, OK, WARN, DebugInput, LogRing, diagnose, format_report, headline, write_report
from tryon.ui.screens import Model, build


def good(**changes) -> DebugInput:
    base = {
        "frame_size": (640, 480),
        "tops": 1,
        "bottoms": 1,
        "worn": ("tshirt_a", "jeans_a"),
        "draw_stats": {"tshirt": (500, 3)},
        "profile_origin": "measured",
        "photo_status": "ok, checked 12:00:00",
        "profile": (("Chest half width", 0.17, True),),
    }
    return DebugInput(**{**base, **changes})


def level(i: DebugInput, key: str) -> str:
    return next(c.level for c in diagnose(i) if c.key == key)


def test_a_healthy_mirror_has_nothing_to_report():
    checks = diagnose(good())
    assert [c.level for c in checks] == [OK] * 10
    assert headline(checks) == (OK, "Every stage looks fine")


def test_lost_camera_is_the_first_problem():
    i = good(frame_age_s=9.0, person=False)
    checks = diagnose(i)
    assert level(i, "camera") == BAD
    assert headline(checks)[1].startswith("Camera: No picture for 9 s")


def test_nobody_tracked_hides_the_clothes():
    i = good(person=False)
    assert level(i, "tracking") == BAD
    assert headline(diagnose(i))[1].startswith("Body tracking")


def test_hidden_hips_hide_the_clothes_when_the_setting_asks_for_it():
    assert (
        level(good(advice="HIPS_HIDDEN", advice_text="Show your hips", hide_without_hips=True), "guide")
        == BAD
    )
    assert level(good(advice="HIPS_HIDDEN", advice_text="Show your hips"), "guide") == WARN


def test_clothes_wait_for_the_setup():
    assert level(good(dressed=False, setup_step="measure"), "measuring") == BAD
    assert level(good(estimated=True), "measuring") == WARN
    assert level(good(profile=(("Neck width", 0.0, False),)), "measuring") == WARN


def test_unusable_items_are_named_with_their_reason():
    i = good(skipped=(("dress_1", "not built yet"),))
    c = next(c for c in diagnose(i) if c.key == "wardrobe")
    assert c.level == WARN and "dress_1" in c.summary and "not built yet" in c.summary
    assert level(good(tops=0, bottoms=0), "wardrobe") == BAD


def test_wrong_view_mode_is_a_screen_problem():
    i = good(view_mode="limbs")
    assert level(i, "screen") == BAD and "press M" in headline(diagnose(i))[1]


def test_a_garment_that_is_never_drawn_is_reported():
    i = good(draw_stats={"pants": (0, 120)})
    assert level(i, "drawing") == BAD


def test_warnings_are_listed_and_secrets_are_hidden():
    ring = LogRing()
    log = logging.getLogger("tryon.garments.halo_loader")
    log.addHandler(ring)
    try:
        log.warning("Skipping photo garment x: bad key eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9abcdef")
        log.info("not kept")
    finally:
        log.removeHandler(ring)
    lines = ring.lines()
    assert len(lines) == 1 and "garments.halo_loader" in lines[0] and "eyJ" not in lines[0]
    assert level(good(logs=lines), "logs") == WARN


def test_report_is_written_as_text(tmp_path):
    path = write_report(diagnose(good(person=False)), tmp_path)
    text = path.read_text(encoding="utf-8")
    assert "Likely problem [BAD]" in text and "files: pose.py" in text
    assert text == format_report(diagnose(good(person=False))).replace(
        text.splitlines()[0], text.splitlines()[0]
    )


def test_debug_screen_fits_wide_and_tall():
    checks = tuple(diagnose(good(logs=tuple(f"line {n}" for n in range(12)))))
    for size in ((1280, 800), (720, 1280), (540, 900)):
        for wd in build(Model("debug", checks=checks, debug_sel="logs"), *size):
            x, y, w, h = wd.rect
            assert x >= 0 and y >= 0 and x + w <= size[0] and y + h <= size[1], (size, wd)


def test_cpu_health_is_quiet_off_the_pi():
    from tryon.platform import cpu_health, is_raspberry_pi

    if not is_raspberry_pi():
        assert cpu_health() == (None, "")


def test_a_throttled_pi_is_a_warning_on_the_screen_stage():
    checks = diagnose(good(cpu_temp_c=84.0, cpu_problems="throttled"))
    assert next(c for c in checks if c.key == "screen").level == WARN
    assert "throttled" in next(c for c in checks if c.key == "screen").summary
