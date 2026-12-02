"""All trajectory-model constants and hyperparameters (trajectory_model_plan.md sections 1, 4, 5)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrajectoryConfig:
    # Conventions (section 1). The plan's window is C = 5 with K = 10 history chunks and N = 10
    # future chunks: 0.5 s of history and 0.5 s ahead. Catching needs to see further (the catch is
    # 0.8-2 s away when the arm must start), and how far back and how far ahead it needs to see
    # changes during a throw. So there is one budget instead: a window is max_chunks chunks (3.5 s
    # in 100 ms chunks), split between history and future however the moment calls for, from 0.1 s
    # of history and 3.4 s ahead to 3.4 s of history and 0.1 s ahead. Future chunks past the end of
    # a trajectory are padding.
    length_scale: float = 3.0  # s: one constant for all rooms, so gravity keeps one normalized value
    dt: float = 0.01  # observation timestep (s)
    chunk_len: int = 10  # C: time steps per token
    max_chunks: int = 35  # W: chunks in a window, history and future together
    min_history: int = 1  # history chunks a window has at least
    min_future: int = 1  # future chunks a window predicts at least, inside its trajectory
    clip_steps: int = 100  # steps in a Stage 1 (no-bounce) trajectory: longer ones rarely miss every surface
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    ball_radius: float = 0.0  # catcher.ball_sim treats the ball as a point
    obs_noise_std: float = 0.0  # sigma_obs (m); added to history only, on the fly

    # Wall encoder (section 4.1).
    n_points: int = 4096  # P
    n_patches: int = 64  # M
    patch_size: int = 32  # m
    use_normals: bool = False
    wall_layers: int = 2

    # Decoder (sections 4.2-4.5).
    d_model: int = 128
    n_heads: int = 4
    decoder_layers: int = 4  # L
    mlp_ratio: int = 4
    logvar_min: float = -14.0
    logvar_max: float = 2.0
    physics_residual: bool = False  # off for Stage 1 (section 4.5)

    # Training (section 5).
    lr: float = 3e-4
    weight_decay: float = 0.01
    lr_warmup_steps: int = 1000
    mse_warmup_steps: int = 1000
    batch_size: int = 256
    grad_clip: float = 1.0
    # Departures from the plan's section 5, which keeps future tokens clean and samples t_now first.
    # Fraction of each batch whose future tokens are the model's own rollout rather than the truth.
    # 0 is the plan's pure teacher forcing. Ramps up linearly between the two steps below.
    rollout_fraction: float = 1.0
    rollout_ramp_start: int = 1000
    rollout_ramp_end: int = 5000
    # "balanced": pick the history length first, so every length is equally common.
    # "t_now_first": the plan's section 3, where full histories are about 0.3% of windows.
    history_sampling: str = "balanced"

    @property
    def num_tokens(self) -> int:
        """Tokens in a window: its history chunks, then all but the last future chunk (only a target)."""
        return self.max_chunks - 1

    @property
    def max_history(self) -> int:
        """K: the most history chunks a window can have (leaving min_future to predict)."""
        return self.max_chunks - self.min_future

    @property
    def future_chunks(self) -> int:
        """N: the most future chunks a window can predict (with min_history observed)."""
        return self.max_chunks - self.min_history

    @property
    def token_input_dim(self) -> int:
        """C relative positions, the chunk's first position, and its time offset."""
        return 3 * self.chunk_len + 3 + 1

    @property
    def window_steps(self) -> int:
        """Steps in a full window, W C. Trajectories may be shorter (or longer)."""
        return self.max_chunks * self.chunk_len
