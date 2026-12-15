"""Depth decides which arm pixels stay in front of the clothes."""

import numpy as np
import pytest

from tryon.body import LEFT_ELBOW, LEFT_SHOULDER, LEFT_WRIST, RIGHT_SHOULDER
from tryon.render.occlusion import arm_front_mask

SIZE = (640, 480)
FOCAL = 532.6
BODY_MM = 2400


def pose(wrist_l=(450.0, 330.0), elbow_l=(430.0, 260.0)):
    px = np.zeros((33, 2), np.float32)
    px[:] = (320, 150)
    px[11], px[12] = (400, 150), (240, 150)  # shoulders
    px[23], px[24] = (370, 320), (270, 320)  # hips
    px[13], px[14] = elbow_l, (210, 260)
    px[15], px[16] = wrist_l, (190, 330)
    px[19], px[17] = wrist_l, wrist_l
    px[20], px[18] = (190, 330), (190, 330)
    return px


def body_depth():
    depth = np.zeros((240, 320), np.uint16)
    depth[60:200, 110:210] = BODY_MM
    return depth


def mask_for(depth, px, sleeve_end=0.6):
    mask = arm_front_mask(depth, px, np.ones(33, np.float32), SIZE, FOCAL, sleeve_end)
    # the edge is soft for drawing; the shader cuts at half strength
    return None if mask is None else np.where(mask > 127, 255, 0).astype(np.uint8)


def test_arm_across_the_stomach_is_cut_out_exactly_where_it_is():
    px = pose(wrist_l=(300.0, 270.0), elbow_l=(430.0, 270.0))
    depth = body_depth()
    depth[130:140, 150:215] = BODY_MM - 150  # the real forearm, 10 depth pixels thick
    mask = mask_for(depth, px)
    assert mask[135, 180] == 255
    assert mask[122, 180] == 0 and mask[148, 180] == 0  # torso above and below stays covered
    assert (mask == 255).sum() < 900  # no wide band


def test_arm_behind_or_flat_on_the_back_cuts_nothing():
    px = pose(wrist_l=(300.0, 270.0), elbow_l=(430.0, 270.0))
    mask = mask_for(body_depth(), px)  # the sensor only sees the torso itself there
    assert mask[135, 180] == 0


def test_arm_beside_the_body_stays_in_front():
    px = pose(wrist_l=(470.0, 330.0), elbow_l=(465.0, 250.0))
    depth = body_depth()
    depth[120:170, 228:240] = BODY_MM + 40  # a little farther than the chest, but outside the torso
    assert mask_for(depth, px)[150, 233] == 255


def test_long_sleeves_keep_the_virtual_sleeve_over_the_forearm():
    px = pose(wrist_l=(300.0, 270.0), elbow_l=(430.0, 270.0))
    depth = body_depth()
    depth[130:140, 150:215] = BODY_MM - 150
    mask = mask_for(depth, px, sleeve_end=2.0)
    assert mask[135, 195] == 0 and mask[135, 152] == 255  # only the hand


def test_without_torso_depth_the_caller_falls_back():
    assert mask_for(np.zeros((240, 320), np.uint16), pose()) is None


@pytest.mark.parametrize("sleeve_end", [0.61, 0.88])
def test_nothing_above_the_cuff_is_ever_cut(sleeve_end):
    px = pose(wrist_l=(560.0, 180.0), elbow_l=(480.0, 165.0))  # arm held out to the side
    depth = body_depth()
    depth[60:120, 200:300] = BODY_MM  # everything along that arm is as near as the chest
    mask = mask_for(depth, px, sleeve_end)
    shoulder, arm = px[11], px[13] - px[11]
    yy, xx = np.nonzero(mask)
    pts = np.stack([xx, yy], axis=1) * 2.0
    along = (pts - shoulder) @ arm / float(arm @ arm)
    left = pts[:, 0] > 400
    assert left.any() and along[left].min() > sleeve_end - 0.04  # one depth pixel of rounding


def _rounded_chest(bulge_mm):
    """Front of a torso that recedes towards its sides, as a real chest does."""
    columns = np.arange(320, dtype=np.float32)
    surface = (BODY_MM + bulge_mm * ((columns - 160) / 50) ** 2).astype(np.uint16)
    depth = body_depth()
    depth[60:200, 110:210] = surface[110:210]
    return depth, surface


def test_a_rounded_chest_is_not_mistaken_for_an_arm():
    px = pose(wrist_l=(300.0, 270.0), elbow_l=(430.0, 270.0))  # the tracker thinks an arm is there
    depth, _ = _rounded_chest(160.0)
    assert (mask_for(depth, px)[125:145, 130:190] == 255).sum() == 0


def test_an_arm_lying_towards_the_side_of_the_chest_is_still_found():
    px = pose(wrist_l=(300.0, 270.0), elbow_l=(430.0, 270.0))
    depth, surface = _rounded_chest(160.0)
    depth[130:140, 150:215] = surface[150:215] - 65  # a forearm 6.5 cm thick lying on it
    mask = mask_for(depth, px)
    assert (mask[131:139, 185:208] == 255).mean() > 0.9
    assert (mask[118:126, 130:190] == 255).sum() == 0  # the chest above it stays covered


def test_the_arm_hidden_behind_a_side_on_body_cuts_nothing():
    px = pose(wrist_l=(300.0, 270.0), elbow_l=(430.0, 270.0))  # where the tracker thinks it is
    depth = body_depth()
    depth[60:200, 110:215] = BODY_MM
    depth[130:140, 150:215] = BODY_MM - 200  # something nearer there
    joints = np.zeros((33, 3), np.float32)
    joints[LEFT_SHOULDER, 2], joints[RIGHT_SHOULDER, 2] = -0.18, 0.18  # left side is away from us
    joints[[LEFT_ELBOW, LEFT_WRIST], 2] = -0.25
    facing = mask_for(depth, px)
    assert (facing > 127).sum() > 100
    hidden = arm_front_mask(depth, px, np.ones(33, np.float32), SIZE, FOCAL, 0.6, 0.12, joints)
    assert (hidden[125:145, 160:200] > 127).sum() == 0
