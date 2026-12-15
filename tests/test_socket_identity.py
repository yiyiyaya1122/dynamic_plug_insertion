import numpy as np
from scipy.spatial.transform import Rotation

from algorithms.vision.socket_identity import BaseSocketIdentity


def pose(y, *, x=0.73, z=0.53, yaw=0.0):
    matrix = np.eye(4)
    matrix[:3, 3] = [x, y, z]
    matrix[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    return matrix


def moving_track(speed=0.06):
    track = BaseSocketIdentity()
    track.seed(100.0, pose(0.0))
    for dt in (0.05, 0.10, 0.15):
        assert track.associate(100 + dt, [pose(speed * dt)], arm_holding=False).index == 0
    return track


def test_reacquires_original_unique_moving_socket_after_confirmation_and_hold():
    track = moving_track()
    neighbor = pose(-0.19)
    missing = track.associate(100.20, [neighbor], arm_holding=False)
    assert missing.reason == "identity_no_match"
    np.testing.assert_allclose(missing.trusted_vy_m_s, 0.06)

    for index, dt in enumerate((0.26, 0.32)):
        result = track.associate(100 + dt, [neighbor, pose(0.06 * dt)], arm_holding=False)
        assert result.index is None
        assert result.confirmed_frames == index + 1
        assert result.reason == "identity_confirming"
    held = track.associate(100.38, [neighbor, pose(0.06 * 0.38)], arm_holding=False)
    assert held.index is None
    assert held.reason == "identity_waiting_for_hold"
    result = track.associate(100.44, [pose(0.06 * 0.44), neighbor], arm_holding=True)
    assert result.index == 0
    assert result.reason == "identity_reacquired"


def test_ambiguity_or_an_invalid_pose_restarts_the_same_target_confirmation():
    track = moving_track()
    track.miss()
    assert track.associate(100.20, [pose(0.012)], arm_holding=True).confirmed_frames == 1
    ambiguous = track.associate(100.25, [pose(0.015), pose(0.023)], arm_holding=True)
    assert ambiguous.reason == "identity_ambiguous"
    assert ambiguous.index is None
    assert track.associate(100.30, [pose(0.018)], arm_holding=True).confirmed_frames == 1
    invalid = track.associate(100.35, [pose(0.021, x=0.81), pose(0.021, yaw=55)], arm_holding=True)
    assert invalid.reason == "identity_no_match"
    assert track.associate(100.40, [pose(0.024)], arm_holding=True).confirmed_frames == 1


def test_velocity_mismatch_keeps_controller_from_accepting_candidate():
    track = moving_track(speed=0.10)
    track.miss()
    first = track.associate(100.30, [pose(0.040)], arm_holding=True)
    second = track.associate(100.36, [pose(0.032)], arm_holding=True)
    third = track.associate(100.42, [pose(0.024)], arm_holding=True)
    assert (first.confirmed_frames, second.confirmed_frames) == (1, 2)
    assert third.reason == "identity_velocity_mismatch"
    assert third.index is None


def test_long_loss_never_autolocks_even_if_candidate_reappears_at_old_pose():
    track = moving_track()
    track.miss()
    for dt, y in ((2.18, -0.190), (2.24, 0.009), (2.30, 0.009), (2.36, 0.009)):
        result = track.associate(100 + dt, [pose(y)], arm_holding=True)
        assert result.reason == "identity_lost_reset_required"
        assert result.index is None
    assert track.trusted.samples[-1][0] == 100.15
