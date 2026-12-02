"""Autoregressive rollouts, the analytic baseline, and metrics (trajectory_model_plan.md sections 6-7)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import TrajectoryConfig
from .dataset import Split
from .model import Prediction, TrajectoryModel
from .windows import WindowBatch, build_windows, sample_window_indices

CHI2_3D_90 = 6.25  # 0.9 quantile of the chi-squared distribution with 3 degrees of freedom


def future_predictions(pred: Prediction, n_history: torch.Tensor, cfg: TrajectoryConfig) -> Prediction:
    """The predictions of future chunks, (B, N, C, 3): token h - 1 (the newest history chunk)
    predicts future chunk 0, and so on. Entries past a window's budget repeat its last token;
    target_mask leaves them out."""
    B, S = pred.mean.shape[:2]
    index = (n_history[:, None] - 1 + torch.arange(cfg.future_chunks, device=n_history.device)).clamp(max=S - 1)
    rows = torch.arange(B, device=n_history.device)[:, None]
    return Prediction(pred.mean[rows, index], pred.logvar[rows, index])


@dataclass
class Rollout:
    mean: torch.Tensor  # (B, N, C, 3) normalized offsets from p_now; zero past each window's budget
    logvar: torch.Tensor  # (B, N, C, 3)
    chunks: torch.Tensor | None = None  # (B, S, C, 3) the window's tokens, with the fed-back chunks in place of the future
    valid: torch.Tensor | None = None  # (B, N) True for the W - h chunks each window predicts


@torch.no_grad()
def rollout(model: TrajectoryModel, batch: WindowBatch, walls: torch.Tensor, sample: bool = False,
            generator: torch.Generator | None = None) -> Rollout:
    """Predict each window's future from its history alone: W - h chunks for a window with h
    history chunks. p_now stays the last observed position throughout.

    Each step appends the predicted mean, or a draw from the predicted Gaussian if sample=True.
    """
    cfg = model.cfg
    C, S, N, W = cfg.chunk_len, cfg.num_tokens, cfg.future_chunks, cfg.max_chunks
    h = batch.n_history
    rows = torch.arange(len(h), device=h.device)
    future = torch.arange(S, device=h.device)[None] >= h[:, None]
    chunks = batch.chunks.masked_fill(future[:, :, None, None], 0.0)
    offsets = batch.time_offsets.masked_fill(future, 0.0)
    mask = batch.mask & ~future
    means = torch.zeros_like(batch.targets)
    logvars = torch.zeros_like(batch.targets)
    for i in range(int((W - h).max())):
        active = i < W - h  # windows that still have budget
        at = h - 1 + i  # the token that predicts future chunk i
        length = int(at[active].max()) + 1  # tokens in view; causality makes the rest irrelevant
        pred = model(chunks[:, :length], offsets[:, :length], mask[:, :length], walls, h, batch.p_now)
        token = at.clamp(max=length - 1)
        mean, logvar = pred.mean[rows, token], pred.logvar[rows, token]
        means[active, i], logvars[active, i] = mean[active], logvar[active]
        offset = mean
        if sample:
            noise = torch.randn(mean.shape, generator=generator).to(mean.device)
            offset = mean + noise * torch.exp(0.5 * logvar)
        feed = at + 1 < S  # the chunk becomes a token unless it is the window's last
        chunks[rows[feed], at[feed] + 1] = batch.p_now[feed][:, None] + offset[feed]
        offsets[rows[feed], at[feed] + 1] = (i * C + 1) * cfg.dt
        mask[rows[feed], at[feed] + 1] = True
    valid = torch.arange(N, device=h.device)[None] < (W - h)[:, None]
    return Rollout(means, logvars, chunks, valid)


def sampled_rollouts(model: TrajectoryModel, batch: WindowBatch, walls: torch.Tensor, num_samples: int = 64,
                     generator: torch.Generator | None = None) -> Rollout:
    """S sampled futures per window. Fields gain a sample dimension: (B, S, N, C, 3)."""
    B = batch.chunks.shape[0]
    expanded = batch.subset(torch.arange(B, device=batch.chunks.device).repeat_interleave(num_samples))
    result = rollout(model, expanded, walls.repeat_interleave(num_samples, 0), sample=True, generator=generator)
    shape = (B, num_samples, *result.mean.shape[1:])
    return Rollout(result.mean.view(shape), result.logvar.view(shape), valid=result.valid[::num_samples])


def parabola_baseline(batch: WindowBatch, cfg: TrajectoryConfig) -> torch.Tensor:
    """Section 7's E5 baseline: least-squares fit of p0 and v0 to the observed history with
    gravity known, extrapolated over the future. Returns (B, N, C, 3) offsets from p_now."""
    C, N = cfg.chunk_len, cfg.future_chunks
    dtype, device = batch.chunks.dtype, batch.chunks.device
    gravity = torch.tensor(cfg.gravity, dtype=dtype, device=device) / cfg.length_scale
    # Time of every step in the window relative to t_now. Each window's history ends at t = 0.
    step = torch.arange(batch.chunks.shape[1] * C, device=device)[None]
    last = batch.n_history[:, None] * C - 1
    t_hist = cfg.dt * (step - last).to(dtype)  # (B, S C)
    valid = (step <= last).to(dtype)
    t_future = cfg.dt * torch.arange(1, N * C + 1, dtype=dtype, device=device)
    observed = batch.chunks.flatten(1, 2)  # (B, S C, 3)
    y = observed - 0.5 * gravity * t_hist[:, :, None] ** 2
    # Normal equations for y = p + v t, weighted by which steps are history.
    s0 = valid.sum(1)
    s1 = (valid * t_hist).sum(1)
    s2 = (valid * t_hist**2).sum(1)
    b0 = (valid[:, :, None] * y).sum(1)
    b1 = ((valid * t_hist)[:, :, None] * y).sum(1)
    det = s0 * s2 - s1**2
    v = (s0[:, None] * b1 - s1[:, None] * b0) / det[:, None]
    p = (b0 - s1[:, None] * v) / s0[:, None]
    future = p[:, None] + v[:, None] * t_future[None, :, None] + 0.5 * gravity * t_future[None, :, None] ** 2
    return (future - batch.p_now[:, None]).view(-1, N, C, 3)


def _mean_over_windows(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mean of values (B, N, C) over the windows whose future chunk exists (mask (B, N)): (N, C).
    NaN for chunks no window reaches."""
    if mask is None:
        return values.mean(0)
    weight = mask[:, :, None].to(values.dtype)
    return (values * weight).sum(0) / weight.sum(0)


def position_rmse(mean: torch.Tensor, targets: torch.Tensor, cfg: TrajectoryConfig,
                  mask: torch.Tensor | None = None) -> torch.Tensor:
    """3D position RMSE in metres, per chunk and step: (N, C). Average squared errors yourself to combine."""
    return _mean_over_windows((mean - targets).square().sum(-1), mask).sqrt() * cfg.length_scale


def combined_rmse(rmse: torch.Tensor, count: torch.Tensor | None = None) -> float:
    """One RMSE from per-step RMSEs (N, C) or (C,): the root of the mean squared error, each chunk
    weighted by its number of windows (count (N,)) if given."""
    if count is None:
        return float(rmse.square().mean().sqrt())
    weight = count.to(rmse.dtype)[:, None].expand_as(rmse)
    return float((torch.nan_to_num(rmse.square()) * weight).sum().div(weight.sum()).sqrt())


def coverage_90(mean: torch.Tensor, logvar: torch.Tensor, targets: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
    """Fraction of true positions inside the predicted 90% ellipsoid, per chunk and step (section 7, E4)."""
    distance = ((targets - mean).square() * torch.exp(-logvar)).sum(-1)
    return _mean_over_windows((distance <= CHI2_3D_90).to(mean.dtype), mask)


@torch.no_grad()
def evaluate_split(model: TrajectoryModel, split: Split, noise_std: float, num_windows: int = 2048, seed: int = 1234,
                   full_history: bool = False, shuffle_walls: bool = False) -> dict:
    """Metrics in metres on fixed windows, so runs and models are compared on identical inputs.

    Windows always use the "t_now_first" mix, whatever the model trained on, so scores stay
    comparable across runs: a random amount of the history each moment has. full_history
    gives every window all of it instead (up to the window's budget), as a planner would.
    shuffle_walls gives each window another room's walls (section 7, E3b). Each horizon is
    scored on the windows that predict it and whose trajectory reaches it; the per-chunk
    lists hold None for horizons none does.
    """
    cfg = model.cfg
    model.eval()
    device = split.positions.device
    generator = torch.Generator().manual_seed(seed)
    throw = torch.randint(0, split.positions.shape[0], (num_windows,), generator=generator).to(device)
    t_now, n_history = sample_window_indices(split.positions.shape[1], num_windows, cfg, generator, device,
                                             mode="t_now_first")
    if full_history:
        n_history = ((t_now + 1) // cfg.chunk_len).clamp(max=cfg.max_history)
    batch = build_windows(split.positions[throw], t_now, n_history, cfg, noise_std=noise_std, generator=generator)
    tokens = model.encode_walls(split.patches, split.centers)
    room = split.room_index[throw]
    if shuffle_walls:
        room = (room + 1) % split.patches.shape[0]

    tf_mean, ro_mean, ro_logvar = [], [], []
    for i in range(0, num_windows, cfg.batch_size):
        j = i + cfg.batch_size
        part = batch.subset(slice(i, j))
        walls = tokens[room[i:j]]
        pred = model(part.chunks, part.time_offsets, part.mask, walls, part.n_history, part.p_now)
        tf_mean.append(future_predictions(pred, part.n_history, cfg).mean)
        result = rollout(model, part, walls)
        ro_mean.append(result.mean)
        ro_logvar.append(result.logvar)
    tf_mean, ro_mean, ro_logvar = torch.cat(tf_mean), torch.cat(ro_mean), torch.cat(ro_logvar)

    mask = batch.target_mask
    count = mask.sum(0)  # windows reaching each horizon (N,)
    reached = int((count > 0).sum())  # chunks 0..reached-1 have data
    tf_rmse = position_rmse(tf_mean, batch.targets, cfg, mask)
    ro_rmse = position_rmse(ro_mean, batch.targets, cfg, mask)
    base_rmse = position_rmse(parabola_baseline(batch, cfg), batch.targets, cfg, mask)
    coverage = coverage_90(ro_mean, ro_logvar, batch.targets, mask)
    sigma = _mean_over_windows(torch.exp(0.5 * ro_logvar).mean(-1) * cfg.length_scale, mask)

    def by_chunk(values: torch.Tensor) -> list:
        return [float(values[i]) if i < reached else None for i in range(cfg.future_chunks)]

    weight = count.to(coverage.dtype)
    return {
        "teacher_forced_rmse": combined_rmse(tf_rmse, count),
        "one_chunk_rmse": combined_rmse(ro_rmse[0]),
        "rollout_rmse": combined_rmse(ro_rmse, count),
        "rollout_rmse_final_step": float(ro_rmse[reached - 1, -1]),
        "final_step_horizon_s": reached * cfg.chunk_len * cfg.dt,
        "rollout_rmse_by_chunk": by_chunk(ro_rmse.square().mean(1).sqrt()),
        "baseline_rmse": combined_rmse(base_rmse, count),
        "baseline_rmse_by_chunk": by_chunk(base_rmse.square().mean(1).sqrt()),
        "coverage_90": float((torch.nan_to_num(coverage.mean(1)) * weight).sum() / weight.sum()),
        "coverage_90_by_chunk": by_chunk(coverage.mean(1)),
        "sigma_by_chunk": by_chunk(sigma.mean(1)),
        "windows_by_chunk": count.tolist(),
    }
