"""Hand buttons: deliberate presses work, normal poses do not trigger them."""

from dataclasses import replace

import numpy as np

from tryon.body import LEFT_HIP, LEFT_INDEX, LEFT_SHOULDER, RIGHT_HIP, RIGHT_INDEX, RIGHT_SHOULDER
from tryon.garments import default_body_profile
from tryon.gestures import Countdown, HandButtons
from tryon.reconstruct.preview import body_state

SIZE = (640, 480)
CHOICES = [("next_outfit", "Top", -1), ("next_bottom_item", "Bottom", 1)]


def person(left_hand=(380.0, 330.0), right_hand=(260.0, 330.0)):
    state = body_state(default_body_profile(), 0.0)
    px = state.image_joints_px
    px[LEFT_SHOULDER], px[RIGHT_SHOULDER] = (360, 180), (280, 180)
    px[LEFT_HIP], px[RIGHT_HIP] = (350, 290), (290, 290)
    px[[15, LEFT_INDEX]] = left_hand
    px[[16, RIGHT_INDEX]] = right_hand
    return replace(state, tracking_confidence=1.0)


def run(buttons, state, start, seconds):
    actions = [buttons.update(state, start + k / 30, SIZE) for k in range(int(seconds * 30) + 1)]
    return [a for a in actions if a]


def make():
    buttons = HandButtons()
    buttons.set_choices(CHOICES)
    run(buttons, person(), 0.0, 0.2)
    return buttons


def test_holding_a_hand_on_a_button_presses_it_once():
    buttons = make()
    target = buttons.buttons[1].center
    assert run(buttons, person(left_hand=target), 1.0, 0.8) == []  # not long enough
    assert run(buttons, person(left_hand=target), 1.8, 3.0) == ["next_bottom_item"]  # once only
    run(buttons, person(), 5.0, 0.2)  # hand goes away, then back
    assert run(buttons, person(left_hand=target), 6.0, 1.2) == ["next_bottom_item"]


def test_normal_poses_do_not_press_anything():
    buttons = make()
    # arms down, T-pose (hands level with the shoulders), arms straight up, hands on the chest
    for left, right in (
        ((380, 330), (260, 330)),
        ((505, 180), (135, 180)),
        ((370, 40), (270, 40)),
        ((330, 220), (310, 220)),
    ):
        assert run(buttons, person(left, right), 0.0, 2.0) == []


def test_lost_tracking_resets_the_hold():
    buttons = make()
    target = buttons.buttons[0].center
    run(buttons, person(right_hand=target), 1.0, 0.8)
    buttons.update(None, 1.9, SIZE)
    assert run(buttons, person(right_hand=target), 2.0, 0.5) == []


def test_buttons_are_drawn_on_a_copy():
    buttons = make()
    frame = np.full((480, 640, 3), 100, np.uint8)
    shown = buttons.draw(frame)
    assert shown is not frame and (frame == 100).all() and (shown != 100).any()


def test_a_second_button_on_one_side_sits_above_the_first():
    buttons = HandButtons()
    buttons.set_choices([*CHOICES, ("photo", "Photo", 1)])
    run(buttons, person(), 0.0, 0.2)
    bottom, photo = buttons.buttons[1], buttons.buttons[2]
    assert np.hypot(*np.subtract(bottom.center, photo.center)) > 2 * buttons.radius
    assert run(buttons, person(left_hand=photo.center), 1.0, 1.2) == ["photo"]


def test_the_photo_is_taken_once_after_the_countdown():
    countdown = Countdown(seconds=5)
    assert not countdown.running and not countdown.finished(0.0)
    countdown.start(10.0)
    assert countdown.text(10.0) == "Photo in 5" and countdown.text(14.2) == "Photo in 1"
    assert not countdown.finished(14.9)
    assert countdown.finished(15.0) and not countdown.finished(15.1)
