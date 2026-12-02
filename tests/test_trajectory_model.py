import numpy as np
import pytest
import torch

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.evaluate import coverage_90, parabola_baseline, position_rmse, rollout, sampled_rollouts
from catcher.trajectory.model import TrajectoryModel, build_wall_patches, farthest_point_sample
from catcher.trajectory.train import (
    future_predictions,
    gaussian_nll,
    make_optimizer,
    rollout_fraction_at,
    teacher_forced_loss,
    with_rollout_tokens,
)
from catcher.trajectory.windows import build_windows, sample_window_indices

# A small window for most tests: 20 chunks of 5 steps (1 s), at least 2 history chunks. The
# default (35 chunks of 10 steps, 3.5 s) is tested at the end.
CFG = TrajectoryConfig(chunk_len=5, max_chunks=20, min_history=2)
W, S, N, C = CFG.max_chunks, CFG.num_tokens, CFG.future_chunks, CFG.chunk_len
GRAVITY = torch.tensor(CFG.gravity)


def parabolas(n: int, seed: int = 0, steps: int = 100) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    p0 = torch.rand(n, 3, generator=g) * 2 - 1
    v0 = torch.rand(n, 3, generator=g) * 8 - 4
    t = CFG.dt * torch.arange(steps, dtype=torch.float32)[None, :, None]
    return p0[:, None] + v0[:, None] * t + 0.5 * GRAVITY * t**2


def room_cloud(n: int = 4096, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    points = torch.rand(n, 3, generator=g) * torch.tensor([6.0, 6.0, 3.0]) - torch.tensor([3.0, 3.0, 0.0])
    face = torch.randint(0, 3, (n,), generator=g)
    points[range(n), face] = torch.tensor([3.0, 3.0, 3.0])[face]  # snap each point to a surface
    return points


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return TrajectoryModel(CFG).eval()


@pytest.fixture(scope="module")
def walls(model):
    patches, centers = build_wall_patches(room_cloud(), CFG)
    return model.encode_walls(patches[None], centers[None]).detach()


def windows(n=8, h=None, t_now=None, positions=None, **kw):
    positions = parabolas(n) if positions is None else positions
    if h is None:
        t_now, h = sample_window_indices(positions.shape[1], n, CFG, torch.Generator().manual_seed(1))
    else:
        t_now, h = torch.full((n,), t_now), torch.full((n,), h)
    return positions, build_windows(positions, t_now, h, CFG, **kw)


def run(model, b, walls, chunks=None):
    return model(b.chunks if chunks is None else chunks, b.time_offsets, b.mask, walls, b.n_history, b.p_now)


def test_parameter_count_matches_the_plan():
    count = sum(p.numel() for p in TrajectoryModel(TrajectoryConfig()).parameters())
    assert 1.3e6 < count < 1.7e6  # section 4 says about 1.5M


def test_window_contents():
    positions, b = windows(n=2, h=3, t_now=30)
    # History comes first, oldest to newest, and the newest chunk ends exactly at t_now.
    np.testing.assert_allclose(b.chunks[0, 0], positions[0, 16:21] / 3.0)
    np.testing.assert_allclose(b.chunks[0, 1], positions[0, 21:26] / 3.0)
    np.testing.assert_allclose(b.chunks[0, 2], positions[0, 26:31] / 3.0)
    np.testing.assert_allclose(b.p_now[0], positions[0, 30] / 3.0)
    assert b.n_history.tolist() == [3, 3]
    # Then the future: the next steps relative to p_now are the targets, and the same steps the teacher-forced tokens.
    np.testing.assert_allclose(b.targets[0, 0], (positions[0, 31:36] - positions[0, 30]) / 3.0, atol=1e-6)
    np.testing.assert_allclose(b.chunks[0, 3], positions[0, 31:36] / 3.0)
    # Time offsets are for each chunk's first position, relative to t_now.
    assert b.time_offsets[0, 0] == pytest.approx(-0.14) and b.time_offsets[0, 2] == pytest.approx(-0.04)
    assert b.time_offsets[0, 3] == pytest.approx(0.01) and b.time_offsets[0, 4] == pytest.approx(0.06)
    # Steps 31..99 hold 13 whole chunks; the 14th would run past the end of the trajectory, so the rest is padding.
    assert b.target_mask[0].tolist() == [True] * 13 + [False] * (N - 13)
    assert b.mask[0].tolist() == [True] * (3 + 13) + [False] * (S - 16)
    assert b.targets[0, 13:].abs().sum() == 0 and b.chunks[0, 16:].abs().sum() == 0
    assert b.time_offsets[0, 16:].abs().sum() == 0
    np.testing.assert_allclose(b.targets[0, 12], (positions[0, 91:96] - positions[0, 30]) / 3.0, atol=1e-6)


def test_history_and_future_share_one_budget():
    positions = parabolas(4, steps=400)  # long enough that only the budget limits the future
    positions[3] = positions[2]  # the same throw, to split two ways
    t_now = torch.tensor([9, 49, 94, 94])
    h = torch.tensor([2, 10, 19, 2])
    b = build_windows(positions, t_now, h, CFG)
    # h history chunks leave W - h to predict, and every window is W - 1 tokens with none wasted.
    assert b.target_mask.sum(1).tolist() == [18, 10, 1, 18] == (W - h).tolist()
    assert b.mask.all() and b.chunks.shape == (4, S, C, 3) and b.targets.shape == (4, N, C, 3)
    # The last chunk a window predicts is only a target; every one before it is also a token.
    np.testing.assert_allclose(b.chunks[1, 10], positions[1, 50:55] / 3.0)
    np.testing.assert_allclose(b.chunks[1, S - 1], positions[1, 90:95] / 3.0)
    np.testing.assert_allclose(b.targets[1, 9], (positions[1, 95:100] - positions[1, 49]) / 3.0, atol=1e-6)
    assert b.targets[1, 10:].abs().sum() == 0
    # Same moment, different split: 19 chunks back and 1 ahead, or 2 back and 18 ahead.
    np.testing.assert_allclose(b.chunks[2, 18], b.chunks[3, 1])
    np.testing.assert_allclose(b.targets[2, 0], b.targets[3, 0], atol=1e-6)


def test_balanced_sampling_makes_every_history_length_equally_common():
    t_now, h = sample_window_indices(400, 90000, CFG, torch.Generator().manual_seed(0), mode="balanced")
    shares = torch.bincount(h, minlength=W)[2:] / 90000
    assert (h.min(), h.max()) == (2, W - 1)  # at least min_history, and one chunk left to predict
    assert shares.min() > 0.050 and shares.max() < 0.061  # 1 / 18 = 0.056 each
    assert (h * C <= t_now + 1).all() and (t_now.min(), t_now.max()) == (9, 394)
    assert len(t_now[h == 5].unique()) == 394 - 24 + 1  # every t_now that fits is reachable
    # A 1 s trajectory holds 19 chunks before its last one, which is exactly the longest history.
    t_now, h = sample_window_indices(100, 20000, CFG, torch.Generator().manual_seed(0), mode="balanced")
    assert (h.min(), h.max(), t_now.max()) == (2, 19, 94)


def test_t_now_first_sampling_stays_in_bounds():
    t_now, h = sample_window_indices(100, 20000, CFG, torch.Generator().manual_seed(0), mode="t_now_first")
    assert (t_now.min(), t_now.max()) == (9, 94) and (h.min(), h.max()) == (2, 19)
    assert (h * C <= t_now + 1).all()
    assert torch.bincount(h)[2] > 5 * torch.bincount(h)[19]  # short histories fit at every t_now, long ones rarely


def test_noise_only_touches_history():
    clean = build_windows(parabolas(4), torch.full((4,), 40), torch.full((4,), 5), CFG)
    noisy = build_windows(parabolas(4), torch.full((4,), 40), torch.full((4,), 5), CFG, noise_std=0.01,
                          generator=torch.Generator().manual_seed(0))
    assert (noisy.chunks[:, :5] != clean.chunks[:, :5]).all()
    np.testing.assert_array_equal(noisy.chunks[:, 5:], clean.chunks[:, 5:])
    # Targets stay clean positions, relative to the last *observed* position.
    p_true = parabolas(4)[:, 40] / 3.0
    np.testing.assert_allclose((noisy.targets + noisy.p_now[:, None, None] - p_true[:, None, None]) * noisy.target_mask[:, :, None, None],
                               clean.targets, atol=1e-5)


def test_output_shapes_and_clamp(model, walls):
    _, b = windows()
    w = walls.expand(8, -1, -1)
    pred = run(model, b, w)
    assert pred.mean.shape == (8, S, C, 3) and pred.logvar.shape == pred.mean.shape
    assert torch.isfinite(pred.mean).all() and torch.isfinite(pred.logvar).all()
    big = model.head.bias.data.clone()
    model.head.bias.data[:] = 1e3
    assert run(model, b, w).logvar.max() == CFG.logvar_max
    model.head.bias.data[:] = -1e3
    assert run(model, b, w).logvar.min() == CFG.logvar_min
    model.head.bias.data.copy_(big)


@torch.no_grad()
def test_decoder_is_causal(model, walls):
    _, b = windows(n=2, h=5, t_now=40)
    w = walls.expand(2, -1, -1)
    base = run(model, b, w).mean
    edited = b.chunks.clone()
    edited[:, 7] += 1.0
    changed = run(model, b, w, edited).mean
    np.testing.assert_allclose(base[:, :7], changed[:, :7], atol=1e-5)
    assert (base[:, 7:] - changed[:, 7:]).abs().amax() > 1e-3


@torch.no_grad()
def test_padding_is_ignored(model, walls):
    _, b = windows(n=2, h=3, t_now=30)  # tokens 16.. are past the end of the trajectory
    w = walls.expand(2, -1, -1)
    base = run(model, b, w).mean
    junk, offsets = b.chunks.clone(), b.time_offsets.clone()
    junk[:, 16:] = 123.0
    offsets[:, 16:] = 9.0
    out = model(junk, offsets, b.mask, w, b.n_history, b.p_now).mean
    np.testing.assert_allclose(base[:, :16], out[:, :16], atol=1e-5)


@torch.no_grad()
def test_positions_are_counted_from_now(model, walls):
    """The same tokens mean something else if a different one is "now": the position vector
    depends on the distance from the newest observed chunk, not on the place in the sequence."""
    _, b = windows(n=2, h=5, t_now=40)
    w = walls.expand(2, -1, -1)
    base = run(model, b, w).mean
    shifted = model(b.chunks, b.time_offsets, b.mask, w, b.n_history + 1, b.p_now).mean
    assert (base - shifted).abs().amax() > 1e-3
    # And a shorter sequence is fine: the first tokens of a window give the same predictions alone.
    short = model(b.chunks[:, :6], b.time_offsets[:, :6], b.mask[:, :6], w, b.n_history, b.p_now).mean
    np.testing.assert_allclose(base[:, :6], short, atol=1e-5)
    table = model.offset_embedding.weight
    assert table.shape[0] == 2 * S - 1  # from S - 1 chunks back to S - 1 ahead


def test_wall_encoder_ignores_point_order(model):
    cloud = room_cloud()
    shuffled = cloud[torch.randperm(len(cloud), generator=torch.Generator().manual_seed(3))]
    a = model.encode_walls(*[x[None] for x in build_wall_patches(cloud, CFG)])
    b = model.encode_walls(*[x[None] for x in build_wall_patches(shuffled, CFG)])
    np.testing.assert_allclose(a.detach(), b.detach(), atol=1e-4)


def test_farthest_point_sampling_spreads_out():
    cloud = room_cloud() / CFG.length_scale
    chosen = cloud[farthest_point_sample(cloud, CFG.n_patches)]
    assert len(set(farthest_point_sample(cloud, CFG.n_patches).tolist())) == CFG.n_patches
    nearest = (torch.cdist(chosen, chosen) + 10 * torch.eye(CFG.n_patches)).amin(1)
    rng = torch.randperm(len(cloud), generator=torch.Generator().manual_seed(0))[:CFG.n_patches]
    random_nearest = (torch.cdist(cloud[rng], cloud[rng]) + 10 * torch.eye(CFG.n_patches)).amin(1)
    assert nearest.min() > random_nearest.min()


def test_walls_change_the_output(model, walls):
    _, b = windows(n=2, h=5, t_now=40)
    other = model.encode_walls(*[x[None] for x in build_wall_patches(room_cloud(seed=9) * 0.5, CFG)])
    a = run(model, b, walls.expand(2, -1, -1)).mean
    c = run(model, b, other.expand(2, -1, -1)).mean
    assert (a - c).abs().amax() > 1e-4


def mixed_windows(steps=400):
    """Four windows with different splits of the budget."""
    positions = parabolas(4, steps=steps)
    return positions, build_windows(positions, torch.tensor([9, 49, 94, 60]), torch.tensor([2, 10, 19, 5]), CFG)


def test_rollout_fills_each_windows_budget(model, walls):
    _, b = mixed_windows()
    r = rollout(model, b, walls.expand(4, -1, -1))
    assert r.mean.shape == (4, N, C, 3) and torch.isfinite(r.mean).all()
    assert r.valid.sum(1).tolist() == [18, 10, 1, 15]  # W - h chunks each
    assert (r.mean.abs().sum((2, 3)) > 0).sum(1).tolist() == [18, 10, 1, 15] and r.mean[1, 10:].abs().sum() == 0
    # History is left as observed, and each predicted chunk but the last sits right after it as a token.
    assert torch.equal(r.chunks[1, :10], b.chunks[1, :10])
    np.testing.assert_allclose(r.chunks[1, 10:], b.p_now[1] + r.mean[1, :9], atol=1e-6)
    np.testing.assert_allclose(r.chunks[0, 2:], b.p_now[0] + r.mean[0, :17], atol=1e-6)


def test_rollout_matches_teacher_forcing_when_fed_its_own_means(model, walls):
    """Feeding a mean rollout's chunks through forward() must reproduce every prediction."""
    _, b = mixed_windows()
    w = walls.expand(4, -1, -1)
    r = rollout(model, b, w)
    tf = future_predictions(run(model, b, w, r.chunks), b.n_history, CFG)
    valid = r.valid[:, :, None, None]
    np.testing.assert_allclose((tf.mean * valid).detach(), r.mean, atol=1e-5)
    np.testing.assert_allclose((tf.logvar * valid).detach(), r.logvar, atol=1e-5)


def test_rollout_does_not_peek_at_the_future(model, walls):
    _, b = mixed_windows()
    w = walls.expand(4, -1, -1)
    base = rollout(model, b, w)
    future = torch.arange(S)[None] >= b.n_history[:, None]
    b.chunks[future] = 99.0
    b.targets[:] = 99.0
    other = rollout(model, b, w)
    np.testing.assert_array_equal(base.mean, other.mean)


def test_rollout_from_a_short_trajectory_still_fills_the_budget(model, walls):
    _, b = windows(n=2, h=3, t_now=30)  # only 13 future chunks exist, but 17 are predicted
    r = rollout(model, b, walls.expand(2, -1, -1))
    assert r.valid.sum(1).tolist() == [17, 17] and (r.mean[:, :17].abs().sum((2, 3)) > 0).all()


def test_sampled_rollout(model, walls):
    _, b = windows(n=2, h=5, t_now=40)
    r = sampled_rollouts(model, b, walls.expand(2, -1, -1), num_samples=6, generator=torch.Generator().manual_seed(0))
    assert r.mean.shape == (2, 6, N, C, 3) and r.valid.shape == (2, N) and r.valid.sum(1).tolist() == [15, 15]
    assert torch.equal(r.mean[:, 0, 0], r.mean[:, 1, 0])  # first chunk is deterministic per sample
    assert (r.mean[:, 0, 1] - r.mean[:, 1, 1]).abs().amax() > 0  # samples diverge after that


def test_physics_residual_is_exact_for_parabolas():
    """With the network's output zeroed, the flag alone must extrapolate a parabola."""
    cfg = TrajectoryConfig(physics_residual=True, chunk_len=5, max_chunks=20, min_history=2)
    m = TrajectoryModel(cfg).eval()
    torch.nn.init.zeros_(m.head.weight)
    torch.nn.init.zeros_(m.head.bias)
    positions = parabolas(3)
    b = build_windows(positions, torch.full((3,), 40), torch.full((3,), 5), cfg)
    w = torch.zeros(3, cfg.n_patches, cfg.d_model)
    pred = future_predictions(run(m, b, w), b.n_history, cfg)
    assert position_rmse(pred.mean.detach(), b.targets, cfg, b.target_mask).nan_to_num().max() < 1e-4
    off = TrajectoryModel(CFG).eval()
    torch.nn.init.zeros_(off.head.weight)
    torch.nn.init.zeros_(off.head.bias)
    assert run(off, b, w).mean.abs().max() == 0  # flag off by default


def test_rollout_tokens_make_training_score_exactly_what_inference_produces(model, walls):
    _, b = mixed_windows(steps=100)  # short trajectories: some of the future is padding
    w = walls.expand(4, -1, -1)
    swapped = with_rollout_tokens(model, b, w, fraction=1.0)
    trained = future_predictions(run(model, swapped, w), b.n_history, CFG)
    r = rollout(model, b, w)
    scored = b.target_mask[:, :, None, None]
    np.testing.assert_allclose((trained.mean * scored).detach(), r.mean * scored, atol=1e-5)
    np.testing.assert_allclose((trained.logvar * scored).detach(), r.logvar * scored, atol=1e-5)
    # History, targets and masks are untouched, padding stays padding, and the original batch isn't modified.
    future = torch.arange(S)[None] >= b.n_history[:, None]
    assert torch.equal(swapped.chunks[~future], b.chunks[~future]) and torch.equal(swapped.targets, b.targets)
    assert torch.equal(swapped.mask, b.mask) and torch.equal(swapped.target_mask, b.target_mask)
    assert swapped.chunks[~b.mask].abs().sum() == 0
    assert not torch.equal(swapped.chunks[future & b.mask], b.chunks[future & b.mask])


def test_rollout_tokens_respect_the_fraction(model, walls):
    positions, b = windows(n=200, h=5, t_now=40, positions=parabolas(200))
    w = walls.expand(200, -1, -1)
    assert with_rollout_tokens(model, b, w, fraction=0.0) is b
    swapped = with_rollout_tokens(model, b, w, fraction=0.5, generator=torch.Generator().manual_seed(0))
    changed = (swapped.chunks != b.chunks).flatten(1).any(1).float().mean().item()
    assert changed == pytest.approx(0.5, abs=0.12)


def test_rollout_fraction_ramp():
    assert rollout_fraction_at(0, CFG) == 0 and rollout_fraction_at(1000, CFG) == 0
    assert rollout_fraction_at(3000, CFG) == pytest.approx(0.5)
    assert rollout_fraction_at(5000, CFG) == 1 and rollout_fraction_at(20000, CFG) == 1
    off = TrajectoryConfig(rollout_fraction=0.0)  # the ramp doesn't depend on the window
    assert rollout_fraction_at(20000, off) == 0


def test_nll_formula():
    from catcher.trajectory.model import Prediction
    mean = torch.zeros(1, 1, 1, 3)
    logvar = torch.full((1, 1, 1, 3), np.log(4.0), dtype=torch.float32)
    targets = torch.full((1, 1, 1, 3), 2.0)
    expected = 3 * (4.0 / (2 * 4.0) + 0.5 * np.log(4.0))
    assert gaussian_nll(Prediction(mean, logvar), targets).item() == pytest.approx(expected, rel=1e-5)


def test_padded_targets_are_left_out_of_the_loss(model, walls):
    _, b = windows(n=4, h=3, t_now=30)  # 13 of the 17 chunks in the budget exist
    w = walls.expand(4, -1, -1)
    for use_mse in (True, False):
        loss, pred = teacher_forced_loss(model, b, w, use_mse=use_mse)
        pred.mean.retain_grad()
        loss.backward()
        assert pred.mean.grad[:, :13].abs().sum() > 0 and pred.mean.grad[:, 13:].abs().sum() == 0
        b.targets[:, 13:] = 99.0  # whatever sits in the padding doesn't matter
        assert teacher_forced_loss(model, b, w, use_mse=use_mse)[0].item() == pytest.approx(loss.item())
        b.targets[:, 13:] = 0.0


def test_baseline_is_exact_without_noise_for_any_split():
    positions, b = mixed_windows()
    assert position_rmse(parabola_baseline(b, CFG), b.targets, CFG, b.target_mask).nan_to_num().max() < 2e-4
    for h in (2, 5, 10):
        b = build_windows(parabolas(4), torch.full((4,), 49), torch.full((4,), h), CFG)
        assert position_rmse(parabola_baseline(b, CFG), b.targets, CFG, b.target_mask).nan_to_num().max() < 2e-4


def test_baseline_error_matches_least_squares_theory():
    """With noise, the error at a horizon is known in closed form."""
    positions = parabolas(4000)
    sigma = 0.005
    b = build_windows(positions, torch.full((4000,), 49), torch.full((4000,), 10), CFG, noise_std=sigma,
                      generator=torch.Generator().manual_seed(0))
    rmse = position_rmse(parabola_baseline(b, CFG), b.targets, CFG, b.target_mask)
    t_hist = CFG.dt * (np.arange(50) - 49)
    A = np.stack([np.ones(50), t_hist], axis=1)
    cov = np.linalg.inv(A.T @ A) * sigma**2
    t = 0.5
    # Prediction and target are both relative to the observed p_now, so its noise cancels.
    x = np.array([1.0, t])
    var = x @ cov @ x
    assert rmse[9, -1].item() == pytest.approx(np.sqrt(3 * var), rel=0.05)


def test_coverage_formula():
    targets = torch.zeros(20000, 1, 1, 3)
    g = torch.Generator().manual_seed(0)
    mean = torch.randn(20000, 1, 1, 3, generator=g) * 0.5
    logvar = torch.full_like(mean, np.log(0.25))
    assert coverage_90(mean, logvar, targets).item() == pytest.approx(0.90, abs=0.01)


def test_training_step_updates_everything_and_lowers_loss():
    torch.manual_seed(0)
    m = TrajectoryModel(CFG)
    patches, centers = build_wall_patches(room_cloud(), CFG)
    opt, sched = make_optimizer(m, total_steps=40)
    positions = parabolas(32)
    t_now, h = sample_window_indices(positions.shape[1], 32, CFG, torch.Generator().manual_seed(0))
    b = build_windows(positions, t_now, h, CFG)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    losses = []
    for _ in range(40):
        loss, _ = teacher_forced_loss(m, b, m.encode_walls(patches[None], centers[None]).expand(32, -1, -1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), CFG.grad_clip)
        opt.step()
        sched.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
    frozen = [k for k, v in m.state_dict().items() if torch.equal(v, before[k])]
    assert not frozen, frozen


# ---- The default window: 3.5 s in 100 ms chunks.
LONG = TrajectoryConfig()


@pytest.fixture(scope="module")
def long_model():
    torch.manual_seed(0)
    return TrajectoryModel(LONG).eval()


def test_default_window_is_three_and_a_half_seconds_split_any_way():
    chunk = LONG.chunk_len * LONG.dt
    assert LONG.max_chunks * chunk == pytest.approx(3.5) and LONG.num_tokens == 34
    assert LONG.min_history * chunk == pytest.approx(0.1)  # the planners first ask after 0.1 s
    assert LONG.future_chunks * chunk == pytest.approx(3.4) and LONG.max_history * chunk == pytest.approx(3.4)
    throw = parabolas(3, steps=300)  # a 3 s throw
    b = build_windows(throw, torch.tensor([9, 149, 289]), torch.tensor([1, 15, 29]), LONG)
    # 0.1 s in: the rest of the throw, 2.9 s, is predicted. Half way: 1.5 s. At the end: the last 0.1 s.
    assert b.target_mask.sum(1).tolist() == [29, 15, 1]


def test_windows_are_drawn_from_all_of_a_long_throw():
    for mode in ("balanced", "t_now_first"):
        t_now, h = sample_window_indices(300, 50000, LONG, torch.Generator().manual_seed(0), mode=mode)
        assert (t_now.min(), t_now.max()) == (9, 289)  # 0.1 s of history up to one chunk before the end
        assert (h.min(), h.max()) == (1, 29) and (h * LONG.chunk_len <= t_now + 1).all()
    _, h = sample_window_indices(100, 20000, LONG, torch.Generator().manual_seed(0))
    assert (h.min(), h.max()) == (1, 9)  # a 1 s clip has at most 0.9 s of history


def test_metrics_score_each_horizon_on_the_trajectories_that_reach_it(long_model):
    from catcher.trajectory.dataset import Split
    from catcher.trajectory.evaluate import evaluate_split

    patches, centers = build_wall_patches(room_cloud(), LONG)
    clips = Split(parabolas(64, steps=100), torch.zeros(64, dtype=torch.long), patches[None], centers[None])
    for full_history in (False, True):
        scores = evaluate_split(long_model, clips, 0.0, num_windows=128, full_history=full_history)
        reached = [x is not None for x in scores["rollout_rmse_by_chunk"]]
        assert reached == [True] * 9 + [False] * 25  # 1 s clips: 0.9 s ahead at most
        assert scores["final_step_horizon_s"] == pytest.approx(0.9)
        assert scores["windows_by_chunk"][0] == 128 and scores["windows_by_chunk"][-1] == 0
        assert all(np.isfinite(v) for k, v in scores.items() if not isinstance(v, list))
        assert scores["baseline_rmse"] < 2e-4  # exact on noise-free parabolas at every scored horizon
    throws = Split(parabolas(64, steps=300), torch.zeros(64, dtype=torch.long), patches[None], centers[None])
    reached = [x is not None for x in evaluate_split(long_model, throws, 0.0, num_windows=256)["rollout_rmse_by_chunk"]]
    assert reached == [True] * 29 + [False] * 5  # 3 s throws: 2.9 s ahead at most
