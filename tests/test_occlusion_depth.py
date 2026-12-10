"""Depth decides which arm pixels stay in front of the clothes."""

import numpy as np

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


def mask_for(depth, px, long_sleeves=False):
    return arm_front_mask(depth, px, np.ones(33, np.float32), SIZE, FOCAL, long_sleeves)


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
    mask = mask_for(depth, px, long_sleeves=True)
    assert mask[135, 195] == 0 and mask[135, 152] == 255  # only the hand


def test_without_torso_depth_the_caller_falls_back():
    assert mask_for(np.zeros((240, 320), np.uint16), pose()) is None
