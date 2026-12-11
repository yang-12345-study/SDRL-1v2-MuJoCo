import math

import numpy as np

from field_fusion_observation import FieldFusionObservation, FieldFusionParams


def make_estimator(**overrides):
    params = FieldFusionParams(
        initial_position_std_m=0.0,
        initial_yaw_std_rad=0.0,
        odom_v_scale_std=0.0,
        odom_v_bias_mps=0.0,
        odom_w_scale_std=0.0,
        odom_w_bias_rps=0.0,
        odom_v_noise_mps=0.0,
        imu_w_noise_rps=0.0,
        bias_walk_v=0.0,
        bias_walk_w=0.0,
        burst_start_prob_per_s=0.0,
        **overrides,
    )
    estimator = FieldFusionObservation(params, np.random.default_rng(7))
    estimator.reset(np.array([-4.0, 0.0]), 0.0, np.array([[-2.0, 0.5], [-2.0, -0.5]]))
    return estimator


def step_once(estimator, single=True):
    return estimator.step(
        np.zeros(2), np.array([-4.0, 0.0]), 0.0,
        np.array([[-2.0, 0.5], [-2.0, -0.5]]),
        np.zeros(3), np.zeros((2, 2)), np.zeros(3), single,
    )


def test_actor_contract_stays_29d_without_camera_or_lidar():
    estimator = make_estimator(camera_dropout=1.0, lidar_dropout=1.0)
    observations = [step_once(estimator) for _ in range(20)]
    assert all(obs.shape == (29,) and np.all(np.isfinite(obs)) for obs in observations)
    assert observations[-1][5] >= 0.20
    assert observations[-1][12] > 0.0
    assert observations[-1][27] == 0.0
    assert observations[-1][28] == 0.0


def test_lidar_is_primary_and_reduces_position_error():
    estimator = make_estimator(lidar_dropout=0.0, camera_dropout=1.0)
    estimator.pursuer_est[0] += np.array([0.50, -0.30])
    before = float(np.linalg.norm(estimator.pursuer_est[0] - np.array([-2.0, 0.5])))
    for _ in range(8):
        step_once(estimator)
    after = float(estimator.audit["pursuer_position_error_m"][0])
    assert int(estimator.audit["radar_corrections"]) > 0
    assert int(estimator.audit["vision_corrections"]) == 0
    assert after < before


def test_network_timeout_reduces_confidence_without_clearing_slot():
    estimator = make_estimator(network_dropout=1.0, lidar_dropout=1.0, camera_dropout=1.0)
    observations = [step_once(estimator) for _ in range(20)]
    assert float(estimator.audit["network_age"][0]) > estimator.p.network_timeout_s
    assert 0.0 < observations[-1][12] < observations[0][12]
    assert observations[-1][13] == 1.0


def test_yaw_convention_matches_existing_29d_contract():
    estimator = make_estimator(camera_dropout=1.0, lidar_dropout=1.0)
    estimator.yaw_est = math.pi / 2.0
    obs = step_once(estimator)
    # Goal lies east in world coordinates; clockwise-positive yaw=+90 makes it body-left.
    assert obs[2] > 0.99
    assert abs(obs[3]) < 1e-5


def test_single_pursuer_empty_slot_is_exact_protocol_value():
    obs = step_once(make_estimator())
    np.testing.assert_allclose(obs[14:21], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])


def test_unordered_detections_associate_to_identified_tracks():
    estimator = make_estimator(camera_dropout=1.0, lidar_dropout=1.0)
    detections = [
        {"range": float(np.linalg.norm(np.array([-2.0, -0.5]) - estimator.ego_est)),
         "bearing": math.atan2(-0.5, 2.0)},
        {"range": float(np.linalg.norm(np.array([-2.0, 0.5]) - estimator.ego_est)),
         "bearing": math.atan2(0.5, 2.0)},
    ]
    matches = estimator._associate_detections(detections, 2)
    assert {track for track, _ in matches} == {0, 1}
    matched = {track: position for track, position in matches}
    assert matched[0][1] > 0.0
    assert matched[1][1] < 0.0


def test_outlier_detection_is_rejected_by_association_gate():
    estimator = make_estimator(camera_dropout=1.0, lidar_dropout=1.0)
    before = estimator.pursuer_est.copy()
    matches = estimator._associate_detections([{"range": 7.0, "bearing": math.radians(100.0)}], 2)
    assert matches == []
    np.testing.assert_allclose(estimator.pursuer_est, before)
    assert int(estimator.audit["association_rejects"]) == 1
