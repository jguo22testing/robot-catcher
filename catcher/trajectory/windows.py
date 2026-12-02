"""Turn clean trajectories into training windows (trajectory_model_plan.md section 3).

A window is one sequence of at most W - 1 tokens: its history chunks (the newest ends
exactly at t_now), then its future chunks for teacher forcing. Each token predicts the
chunk after it, so the newest history chunk predicts future chunk 0. History and future
share the budget: a window with h history chunks predicts W - h future chunks, so the
same model looks 0.1 s back and 3.4 s ahead, or 3.4 s back and 0.1 s ahead.

Future chunks past the end of the trajectory are padding (`mask`, `target_mask`): left
out of the loss and the metrics. A horizon is only ever trained by trajectories long
enough to reach it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import TrajectoryConfig


@dataclass
class WindowBatch:
    chunks: torch.Tensor  # (B, S, C, 3) normalized positions, history first; padding is zero
    time_offsets: torch.Tensor  # (B, S) time of each chunk's first position minus t_now (s)
    mask: torch.Tensor  # (B, S) True where the token holds a real chunk
    targets: torch.Tensor  # (B, N, C, 3) future chunks as normalized offsets from p_now; padding is zero
    p_now: torch.Tensor  # (B, 3) last observed (possibly noisy) position, normalized
    n_history: torch.Tensor  # (B,) history chunks: tokens 0..h-1 are observed, the rest are future
    target_mask: torch.Tensor  # (B, N) True for the future chunks this window predicts and its trajectory has
    room_index: torch.Tensor | None = None  # (B,) which room's wall tokens to use

    def subset(self, index) -> "WindowBatch":
        """The windows selected by a slice, index tensor or boolean mask."""
        return WindowBatch(self.chunks[index], self.time_offsets[index], self.mask[index], self.targets[index],
                           self.p_now[index], self.n_history[index], self.target_mask[index],
                           None if self.room_index is None else self.room_index[index])


def sample_window_indices(num_steps: int, batch_size: int, cfg: TrajectoryConfig,
                          generator: torch.Generator | None = None, device: torch.device | str = "cpu",
                          mode: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw (t_now, history length) pairs. mode defaults to cfg.history_sampling.

    "balanced" picks a history length uniformly, then a t_now late enough to fit it.
    "t_now_first" picks t_now uniformly, then a history length from what fits before it.
    Either way t_now leaves room for cfg.min_future whole future chunks.
    """
    mode = cfg.history_sampling if mode is None else mode
    C = cfg.chunk_len
    low = C * cfg.min_history - 1
    high = num_steps - 1 - cfg.min_future * C
    if high < low:
        raise ValueError(f"trajectories of {num_steps} steps are too short for this window")
    if mode == "balanced":
        longest = min(cfg.max_history, (high + 1) // C)
        n_history = torch.randint(cfg.min_history, longest + 1, (batch_size,), generator=generator)
        earliest = C * n_history - 1
        t_now = earliest + (torch.rand(batch_size, generator=generator) * (high - earliest + 1)).long()
        return t_now.to(device), n_history.to(device)
    if mode != "t_now_first":
        raise ValueError(f"unknown history sampling mode {mode!r}")
    t_now = torch.randint(low, high + 1, (batch_size,), generator=generator)
    max_h = torch.minimum(((t_now + 1) // C), torch.tensor(cfg.max_history))
    u = torch.rand(batch_size, generator=generator)
    n_history = cfg.min_history + (u * (max_h - cfg.min_history + 1)).long()
    return t_now.to(device), n_history.to(device)


def build_windows(positions: torch.Tensor, t_now: torch.Tensor, n_history: torch.Tensor,
                  cfg: TrajectoryConfig, noise_std: float | None = None,
                  generator: torch.Generator | None = None) -> WindowBatch:
    """Slice one window per trajectory from clean positions (B, T, 3) in metres. Window b has
    n_history[b] history chunks ending at step t_now[b], and predicts the W - n_history[b] after it."""
    noise_std = cfg.obs_noise_std if noise_std is None else noise_std
    device = positions.device
    B, T = positions.shape[:2]
    C, S, N = cfg.chunk_len, cfg.num_tokens, cfg.future_chunks
    batch = torch.arange(B, device=device)[:, None, None]
    steps = torch.arange(C, device=device)

    # Token i is the chunk `rel` chunks after the newest observed one: history up to 0, future from 1.
    rel = torch.arange(S, device=device)[None] - (n_history[:, None] - 1)  # (B, S)
    index = (t_now[:, None] + rel * C)[:, :, None] - (C - 1) + steps  # (B, S, C) steps of each chunk
    is_history = rel <= 0
    mask = index[:, :, -1] < T  # the whole chunk is inside the trajectory (history always is)
    tokens = positions[batch, index.clamp(0, T - 1)]
    if noise_std > 0:
        # Generated on the CPU so a seeded generator behaves the same on every device.
        noise = (noise_std * torch.randn(tokens.shape, generator=generator)).to(device)
        tokens = tokens + noise * is_history[:, :, None, None]
    tokens = tokens * mask[:, :, None, None]
    p_now = tokens[batch[:, 0, 0], n_history - 1, C - 1]

    future_index = t_now[:, None, None] + 1 + torch.arange(N, device=device)[None, :, None] * C + steps  # (B, N, C)
    in_budget = torch.arange(N, device=device)[None] < (cfg.max_chunks - n_history)[:, None]
    target_mask = in_budget & (future_index[:, :, -1] < T)
    future = positions[batch, future_index.clamp(max=T - 1)]
    targets = (future - p_now[:, None, None]) / cfg.length_scale * target_mask[:, :, None, None]

    time_offsets = (index[:, :, 0] - t_now[:, None]).to(positions.dtype) * cfg.dt
    return WindowBatch(tokens / cfg.length_scale, time_offsets * mask, mask, targets, p_now / cfg.length_scale,
                       n_history, target_mask)
