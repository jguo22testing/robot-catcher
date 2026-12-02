import numpy as np
from pytest import approx

from catcher.ball_sim import simulate
from catcher.belief import CHI2_3D_90, MODEL_WINDOW, GaussianBelief, ParticlePredictor, SyntheticPredictor
from catcher.mujoco_scene import (Q_READY, VELOCITY_LIMITS, CubicTrajectory, Kinematics, build_model, plan_ik_catch,
                                  run_catch)
from catcher.planning import (ArrivalTrajectory, MeanPlanner, ReplanPlanner, SegmentedReference,
                              board_materials_for, particle_predictor_for, synthetic_predictor_for)
from catcher.room import box_room, pillar
from catcher.throws import Throw, sample_stage_throw


def _flat_belief(std=0.1, n_steps=300, corr_time=0.3):
    times = np.arange(n_steps) * 0.01
    return GaussianBelief(times, np.tile([1.0, -2.0, 0.5], (n_steps, 1)), np.full((n_steps, 3), std),
                          np.zeros((n_steps, 3)), 0.0, corr_time)


def test_belief_samples_have_gaussian_marginals_and_smooth_correlation():
    belief = _flat_belief()
    samples = belief.sample(4000, np.random.default_rng(0))
    for k in (0, 50, 299):
        err = samples[:, k] - belief.mean[k]
        assert np.allclose(err.mean(0), 0, atol=0.01)
        assert np.allclose(err.std(0), 0.1, rtol=0.05)
    # Neighbouring steps are nearly identical; far-apart ones decorrelate.
    near = np.corrcoef(samples[:, 100, 0], samples[:, 101, 0])[0, 1]
    far = np.corrcoef(samples[:, 100, 0], samples[:, 250, 0])[0, 1]
    assert near > 0.95 and abs(far) < 0.1


def test_observed_part_of_the_belief_is_certain():
    rng = np.random.default_rng(0)
    throw = sample_stage_throw(1, rng)
    belief = SyntheticPredictor(throw)(0.5)
    past = throw.times <= 0.5
    assert np.all(belief.std[past] == 0) and np.array_equal(belief.mean[past], throw.pos[past])
    assert np.all(belief.std[~past] > 0)
    samples = belief.sample(5, rng)
    assert np.allclose(samples[:, past], throw.pos[past])


def test_synthetic_belief_is_calibrated_over_throws():
    # The truth must fall in the 90% ellipsoid about 90% of the time. A board's material is
    # unknown to the predictor, so this holds over throws, not for any one of them, and
    # only roughly: one Gaussian can't match a spread with several outcomes.
    rng = np.random.default_rng(1)
    inside = []
    for i in range(100):
        throw = sample_stage_throw(2, rng)
        k = throw.catch_index
        belief = SyntheticPredictor(throw, n=48, seed=i, board_materials=board_materials_for(2))(0.1)
        inside.append(belief.mahalanobis_sq(k, throw.pos[k]) <= CHI2_3D_90)
    assert 0.78 < np.mean(inside) < 0.98


def test_belief_sharpens_with_history_and_its_mean_moves_like_a_trackers():
    throw = sample_stage_throw(1, np.random.default_rng(1), pillar="blocking")  # a 1.6-2.1 s lob, no bounce
    predictor = SyntheticPredictor(throw, seed=3)
    k = throw.catch_index
    assert np.all(predictor(0.6).std[k] < predictor(0.1).std[k])
    # The same 0.3 s ahead, after 0.1 s and after 0.4 s of watching: about 1.9 cm and 0.4 cm per axis.
    short, long = predictor(0.1).std[40], predictor(0.4).std[70]
    assert np.all(long < 0.4 * short) and 0.012 < short.mean() < 0.027
    # Watching longer than the history window doesn't help further.
    # (The particles' own spread: the Gaussian's std stops at the model's 2.7 mm floor.)
    windowed = SyntheticPredictor(throw, seed=3, history=0.5).particles
    assert np.allclose(windowed(0.6).std[90], windowed(0.9).std[120], rtol=0.15)
    assert np.all(predictor.particles(0.9).std[120] < 0.8 * windowed(0.9).std[120])  # by default it uses all 0.9 s
    # Same observations every time it is asked.
    assert np.array_equal(predictor(0.1).mean, SyntheticPredictor(throw, seed=3)(0.1).mean)
    # Successive updates of the predicted catch point are driven by fresh noise: they don't line up.
    means = np.array([predictor(t).mean[k] for t in np.arange(0.1, 1.0, 0.05)])
    moves = np.diff(means, axis=0)
    cosines = [a @ b / (np.linalg.norm(a) * np.linalg.norm(b)) for a, b in zip(moves[:-1], moves[1:])]
    assert abs(np.median(cosines)) < 0.6


def test_unknown_board_material_widens_the_belief_until_the_bounce_is_seen():
    rng = np.random.default_rng(0)
    blind_vs_told, after_vs_before, later_vs_after = [], [], []
    while len(blind_vs_told) < 6:
        throw = sample_stage_throw(2, rng)
        first = throw.traj.bounces[0]
        if not throw.room.panels[first.panel_index].name.startswith("board") or first.t < 0.25:
            continue
        k, seed = throw.catch_index, len(blind_vs_told)
        blind = SyntheticPredictor(throw, seed=seed)
        told = SyntheticPredictor(throw, seed=seed, material_input=True)
        before, just_after, later = (np.linalg.norm(blind(t).std[k]) for t in (0.1, first.t + 0.02, first.t + 0.17))
        blind_vs_told.append(before / np.linalg.norm(told(0.1).std[k]))
        after_vs_before.append(just_after / before)
        later_vs_after.append(later / just_after)
    assert np.median(blind_vs_told) > 1.3
    # Seeing the bounce helps, but with few new observations the belief is still wide just
    # after it; 0.15 s later it is much sharper.
    assert np.median(after_vs_before) < 1.0 and np.median(later_vs_after) < 0.3


def test_horizon_limits_what_the_planner_may_aim_at():
    throw = sample_stage_throw(1, np.random.default_rng(0))
    kin = Kinematics(build_model(throw.room))
    belief = SyntheticPredictor(throw, window=1.0, history=0.5)(0.5)  # 0.5 s back, 0.5 s ahead
    assert belief.t_end == approx(1.0) and np.isinf(SyntheticPredictor(throw, window=None)(0.1).t_end)
    # History and future share the window: by default the model's 3.5 s, whatever the split.
    assert SyntheticPredictor(throw)(0.1).t_end == approx(MODEL_WINDOW - 0.01)
    assert SyntheticPredictor(throw)(1.0).t_end == approx(MODEL_WINDOW - 0.01)
    assert SyntheticPredictor(throw, window=1.0)(0.2).t_end == approx(0.99)  # little history: most of it ahead
    early = SyntheticPredictor(throw, window=0.5, history=0.1)(0.1)
    assert early.t_end == approx(0.5) and throw.times[throw.catch_index] > 0.5  # the catch zone is further off
    _, traj = plan_ik_catch(kin, throw, 25.0, belief=early, t_start=0.1)
    assert np.array_equal(traj.q1, traj.q0)  # nothing to aim at yet: hold
    late = SyntheticPredictor(throw, window=1.0, history=0.5)(throw.times[throw.catch_index] - 0.3)
    k, traj = plan_ik_catch(kin, throw, 25.0, belief=late, t_start=late.t_now)
    assert throw.times[k] <= late.t_end and not np.array_equal(traj.q1, traj.q0)


def test_ellipsoid_samples_lie_inside_the_ellipsoid():
    belief = _flat_belief()
    points = belief.ellipsoid_samples(100, 500, np.random.default_rng(0))
    assert 0.8 * 500 < len(points) <= 500
    assert np.all(belief.mahalanobis_sq(100, points) <= CHI2_3D_90)


def test_segmented_reference_holds_then_moves_then_holds():
    q1, q2 = Q_READY + 0.2, Q_READY + 0.1
    ref = SegmentedReference([(0.5, CubicTrajectory(Q_READY, q1)), (2.0, CubicTrajectory(q1, q2))])
    assert np.array_equal(ref(0.0)[0], Q_READY) and not ref(0.0)[1].any()
    assert not np.allclose(ref(0.6)[0], Q_READY)
    assert np.allclose(ref(1.9)[0], q1) and np.allclose(ref(10.0)[0], q2)


def test_uncertainty_aware_logs_one_choice_per_replan():
    rng = np.random.default_rng(0)
    planner = ReplanPlanner(synthetic_predictor_for(0))
    checked = 0
    for _ in range(6):
        throw = sample_stage_throw(1, rng)
        run_catch(throw, model=build_model(throw.room), planner=planner)
        if planner.last is not None:
            assert len(planner.last.choices) == planner.last.n_replans > 3
            assert set(planner.last.choices) <= {"mean", "cover", "hold"}
            checked += 1
    assert checked >= 3


def test_waiting_costs_a_cycle_so_a_known_outcome_is_committed_to():
    """With a sharp belief every scenario is resolved now; waiting only delays, so the
    planner must pick a moving target, never "hold"."""
    throw = sample_stage_throw(1, np.random.default_rng(0))
    sharp = synthetic_predictor_for(0, obs_noise=0.0002)
    planner = ReplanPlanner(sharp)
    run_catch(throw, planner=planner)
    assert planner.last is not None and "hold" not in planner.last.choices


def test_planners_without_uncertainty_match_the_oracle_on_stage1():
    rng = np.random.default_rng(0)
    exact = synthetic_predictor_for(0, obs_noise=0.0)
    for _ in range(5):
        throw = sample_stage_throw(1, rng)
        model = build_model(throw.room)
        for planner in (MeanPlanner(exact), ReplanPlanner(exact, use_uncertainty=False), ReplanPlanner(exact)):
            assert run_catch(throw, model=model, planner=planner).success


def _numeric_velocity(traj, t, h=1e-6):
    return (traj(t + h)[0] - traj(t - h)[0]) / (2 * h)


def test_arrival_segment_starts_from_the_given_state_and_ends_at_rest_when_there_is_time():
    q0, v0, q1 = Q_READY, np.full(7, 0.5), Q_READY + 0.3
    traj = ArrivalTrajectory(q0, v0, q1, 0.6)
    assert traj.at_rest and traj.T == 0.6
    q, v, _ = traj(0.0)
    assert np.allclose(q, q0) and np.allclose(v, v0)
    q, v, _ = traj(0.6)
    assert np.allclose(q, q1, atol=1e-9) and np.allclose(v, 0, atol=1e-9)
    assert np.allclose(traj(1.0)[0], q1)
    for t in (0.03, 0.2, 0.55):  # the velocity it reports is the derivative of the position
        assert np.allclose(traj(t)[1], _numeric_velocity(traj, t), atol=1e-5)


def test_arrival_segment_passes_through_the_target_moving_when_time_is_short():
    q0, q1 = Q_READY, Q_READY + np.array([0.8, 0, 0, 0, 0, 0, 0])
    at_limit = 0.8 / VELOCITY_LIMITS[0]
    for T in (at_limit + 0.08, at_limit + 0.05):  # too short to stop; the second is the earliest possible
        traj = ArrivalTrajectory(q0, np.zeros(7), q1, T)
        assert not traj.at_rest and np.isclose(traj.T, T)
        q, v, _ = traj(T)
        assert np.allclose(q, q1, atol=1e-9) and v[0] > 0.1
        times = np.linspace(0, traj.T_stop, 200)
        assert max(abs(traj(t)[1][0]) for t in times) <= VELOCITY_LIMITS[0] + 1e-9
        q_end, v_end, _ = traj(traj.T_stop + 0.1)  # stops a little beyond the target
        assert np.allclose(v_end, 0) and 0 < q_end[0] - q1[0] < 0.1
    late = ArrivalTrajectory(q0, np.zeros(7), q1, 0.1)  # impossible: arrives as early as the limits allow
    assert np.isclose(late.T, at_limit + 0.05) and np.allclose(late(late.T)[0], q1)
    clipped = ArrivalTrajectory(q0, np.zeros(7), q1, 0.1, lo=q0 - 1, hi=q1)
    assert np.allclose(clipped(clipped.T_stop)[0], q1)


def test_replanned_reference_is_continuous():
    rng = np.random.default_rng(2)
    throw = sample_stage_throw(2, rng)
    kin = Kinematics(build_model(throw.room))
    _, ref = ReplanPlanner(synthetic_predictor_for(0))(kin, throw, 25.0)
    assert len(ref.segments) > 2
    for t0, _ in ref.segments[1:]:
        before, after = ref(t0 - 1e-7), ref(t0)
        assert np.allclose(before[0], after[0], atol=1e-4) and np.allclose(before[1], after[1], atol=1e-2)


def _edge_throw(y0):
    """A ball flying in -x at height 1.2 m toward a pillar whose +y edge is at y = 0.15."""
    room = box_room()
    room.panels += pillar((2.0, 0.0), 0.15, room)
    p0, v0 = np.array([3.5, y0, 1.2]), np.array([-6.0, 0.0, 1.0])
    traj = simulate(room, p0, v0, t_end=1.0)
    times = np.arange(0.0, 1.0, 0.01)
    pos, vel = traj.sample(times)
    return Throw(room, p0, v0, traj, times, pos, vel, len(times) - 1, len(traj.bounces))


def test_particle_belief_splits_at_a_pillar_edge():
    throw = _edge_throw(0.15)  # straight at the edge
    modes = ParticlePredictor(throw, seed=0)(0.1).modes(70, 16, np.random.default_rng(0))
    assert len(modes) == 2 and min(m.weight for m in modes) > 0.2
    assert abs(sum(m.weight for m in modes) - 1) < 1e-9
    assert all(0.2 < m.split_time < 0.35 for m in modes)  # the ball reaches the pillar at ~0.23 s
    assert np.linalg.norm(modes[0].mean - modes[1].mean) > 0.5


def test_particle_belief_has_one_mode_far_from_any_edge():
    modes = ParticlePredictor(_edge_throw(0.6), seed=0)(0.1).modes(70, 16, np.random.default_rng(0))
    assert len(modes) == 1 and modes[0].weight == 1.0 and np.isinf(modes[0].split_time)


def test_particle_belief_is_calibrated():
    throw = sample_stage_throw(1, np.random.default_rng(1))
    k = throw.catch_index
    inside = []
    for s in range(150):
        belief = ParticlePredictor(throw, n=64, seed=s)(0.1)  # stage 1: no bounce, a single mode
        inside.append(belief.mahalanobis_sq(k, throw.pos[k]) <= CHI2_3D_90)
    assert abs(np.mean(inside) - 0.9) < 0.07


def test_uncertainty_aware_choices_on_a_two_mode_belief():
    throw = sample_stage_throw(2, np.random.default_rng(0), pillar="front")
    planner = ReplanPlanner(particle_predictor_for(0))
    run_catch(throw, planner=planner)
    assert planner.last is not None and len(planner.last.choices) == planner.last.n_replans
    assert set(planner.last.choices) <= {"mean", "cover", "hold"} | {f"mode{i}" for i in range(10)}


def test_particle_belief_plans_on_one_outcome_not_the_average():
    belief = ParticlePredictor(_edge_throw(0.15), seed=0)(0.1)
    modes = belief.modes(70)
    assert len(modes) == 2
    gap = np.linalg.norm(modes[0].mean - modes[1].mean)
    to_nearest_mode = min(np.linalg.norm(belief.plan_mean[70] - m.mean) for m in modes)
    assert to_nearest_mode < 0.1 * gap
    assert min(np.linalg.norm(belief.mean[70] - m.mean) for m in modes) > 0.2 * gap


def test_uncertainty_aware_chooses_left_right_or_wait_at_a_blocking_pillar():
    rng = np.random.default_rng(0)
    seen = set()
    planned = 0
    for _ in range(6):
        throw = sample_stage_throw(1, rng, pillar="blocking")
        planner = ReplanPlanner(particle_predictor_for(0, obs_noise=0.02))
        run_catch(throw, planner=planner)
        if planner.last is not None:  # None: nothing reachable at t_plan, the arm holds
            planned += 1
            seen |= set(planner.last.choices)
    assert planned >= 3
    assert seen <= {"mean", "left", "right", "cover", "wait"} and seen & {"left", "right", "mean"}
