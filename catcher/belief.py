"""Beliefs over the ball's future positions, and simulated stand-ins for the trajectory model.

The learned predictor (catcher.trajectory) outputs a mean and per-axis variance per
future step. `GaussianBelief` holds exactly that and can draw whole trajectories from it.

Until the model is wired in, `ParticlePredictor` stands in for it, limited to what the
model could know. It sees noisy positions of the ball (5 mm) and the room's shape but
not what its boards are made of. From those it estimates the ball's state and simulates
a cloud of possible balls through the room. How far back it looks and how far ahead it
predicts share the model's window (3.5 s).
`ParticleBelief.modes` groups them by which surfaces they bounce off.

`SyntheticPredictor` reduces that cloud to what the model's output head can express: one
Gaussian per step with a per-axis std. It can't say "the ball either clips the pillar
edge or misses it"; its mean then lies between the two outcomes.

Planners read a belief through `plan_mean`, `plan_vel` (T, 3), the path they choose the
catch time on, `modes(k, n, rng)`, a list of `Mode`s at time index k, and `t_end`, the
last time it predicts. A GaussianBelief has exactly one mode and plans on its mean. A
ParticleBelief plans on its most likely path: the overall mean of a split belief can lie
between the outcomes, far from either.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from .ball_sim import GRAVITY, simulate
from .room import Material, Room, blocking_pillar_footprint
from .throws import Throw, in_catch_zone
from .trajectory.config import TrajectoryConfig

CHI2_3D_90 = 6.25  # 0.9 quantile of the chi-squared distribution with 3 degrees of freedom
CHI2_6D_95 = 12.59  # 0.95 quantile with 6 degrees of freedom

_MODEL = TrajectoryConfig()
OBS_NOISE = 0.005  # std of the position observations (m, per axis)
MODEL_WINDOW = _MODEL.max_chunks * _MODEL.chunk_len * _MODEL.dt  # s of history and future together (3.5)
MODEL_MIN_FUTURE = _MODEL.min_future * _MODEL.chunk_len * _MODEL.dt  # s the model predicts at least (0.1)
MODEL_MIN_STD = _MODEL.length_scale * float(np.exp(_MODEL.logvar_min / 2))  # smallest std its head can state (2.7 mm)
# What a board can be made of (room.random_board). The model's input is the room's point
# cloud, which carries no material, so before a bounce off a board it can only know this range.
BOARD_RESTITUTION = (0.3, 0.95)
BOARD_FRICTION = (0.05, 0.4)
PRIOR_SPEED = 10.0  # std of the ball's velocity before anything is known about it (m/s)


@dataclass
class Mode:
    """One way the throw can go, at a given time index k."""

    weight: float  # probability of this mode
    mean: np.ndarray  # (3,) mean ball position at k
    vel: np.ndarray  # (3,) mean ball velocity at k
    points: np.ndarray  # (m, 3) sampled positions at k inside the mode's 90% ellipsoid
    split_time: float = np.inf  # when this mode's path parts from the others' (inf: only mode)


@dataclass
class GaussianBelief:
    """Independent per-axis Gaussian over ball position at each time, as seen at `t_now`.

    Times up to t_now are already observed, so their std is 0 and their mean is the
    ball position. `vel` is the mean ball velocity, used only for the cup-axis cone.
    """

    times: np.ndarray  # (T,)
    mean: np.ndarray  # (T, 3)
    std: np.ndarray  # (T, 3)
    vel: np.ndarray  # (T, 3)
    t_now: float
    corr_time: float = 0.3  # seconds over which sampled errors stay correlated
    t_end: float = np.inf  # last time the predictor covers; later entries are not predictions

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw n trajectories (n, T, 3).

        Each time's marginal is exactly N(mean, std^2). The standardized error is a
        unit-variance AR(1) process in time (the discrete Ornstein-Uhlenbeck process),
        so sampled trajectories are smooth rather than jittering from step to step.
        """
        T = len(self.times)
        rho = np.exp(-np.diff(self.times, prepend=self.times[0]) / self.corr_time)
        w = np.empty((n, T, 3))
        w[:, 0] = rng.normal(size=(n, 3))
        for k in range(1, T):
            w[:, k] = rho[k] * w[:, k - 1] + np.sqrt(1.0 - rho[k] ** 2) * rng.normal(size=(n, 3))
        return self.mean + self.std * w

    def mahalanobis_sq(self, k: int, points: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis distance of points (..., 3) from the belief at time index k."""
        return np.sum(((points - self.mean[k]) / np.maximum(self.std[k], 1e-9)) ** 2, axis=-1)

    def ellipsoid_samples(self, k: int, n: int, rng: np.random.Generator,
                          chi2: float = CHI2_3D_90) -> np.ndarray:
        """Positions at time index k of n sampled trajectories, keeping those inside the
        confidence ellipsoid (chi2 = 6.25 is the 90% one). Returns (m, 3), m <= n."""
        points = self.sample(n, rng)[:, k]
        return points[self.mahalanobis_sq(k, points) <= chi2]

    def modes(self, k: int, n: int, rng: np.random.Generator) -> list[Mode]:
        return [Mode(1.0, self.mean[k], self.vel[k], self.ellipsoid_samples(k, n, rng))]

    @property
    def plan_mean(self) -> np.ndarray:
        return self.mean

    @property
    def plan_vel(self) -> np.ndarray:
        return self.vel


@dataclass
class ParticleBelief:
    """A cloud of possible ball trajectories, as seen at `t_now`.

    Times up to t_now are observed (every particle is at the true position). After
    that, each particle carries its own bounce history, which `modes` groups by. With a
    blocking pillar (`pillar_y`, its center line) particles are also grouped by the side
    of it they are on: passing left and passing right bounce off the same panels (none),
    and their average would be inside the pillar.
    """

    times: np.ndarray  # (T,)
    particles: np.ndarray  # (M, T, 3)
    particle_vel: np.ndarray  # (M, T, 3)
    bounces: list[list[tuple[float, int]]]  # per particle: (time, panel index) of each future bounce
    t_now: float
    min_weight: float = 0.05  # modes holding fewer particles than this fraction are dropped
    pillar_y: float | None = None  # center line of a blocking pillar, if any
    t_end: float = np.inf  # last time the predictor covers; later entries are not predictions

    def _side(self, i: int, k: int) -> int:
        if self.pillar_y is None:
            return 0
        return 1 if self.particles[i, k, 1] >= self.pillar_y else -1

    def __post_init__(self):
        self.mean = self.particles.mean(0)
        self.vel = self.particle_vel.mean(0)
        self.std = self.particles.std(0)
        # Most likely path: particles that reach the catch zone, grouped by the panels they
        # bounce off before entering it (and the side of a blocking pillar they enter on);
        # plan on the largest group's mean. Balls that never reach the zone can't be caught.
        zone = in_catch_zone(self.particles) & (self.times > self.t_now)
        groups, missing = defaultdict(list), []
        for i in range(len(self.particles)):
            entry = np.flatnonzero(zone[i])
            if not len(entry):
                missing.append(i)
                continue
            t_entry = self.times[entry[0]]
            panels = tuple(panel for t, panel in self.bounces[i] if t <= t_entry)
            groups[(panels, self._side(i, entry[0]))].append(i)
        likely = max(groups.values(), key=len) if groups else missing
        self.plan_mean = self.particles[likely].mean(0)
        self.plan_vel = self.particle_vel[likely].mean(0)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return self.particles[rng.integers(len(self.particles), size=n)]

    def mahalanobis_sq(self, k: int, points: np.ndarray) -> np.ndarray:
        return np.sum(((points - self.mean[k]) / np.maximum(self.std[k], 1e-9)) ** 2, axis=-1)

    def ellipsoid_samples(self, k: int, n: int, rng: np.random.Generator, chi2: float = CHI2_3D_90) -> np.ndarray:
        points = self.sample(n, rng)[:, k]
        return points[self.mahalanobis_sq(k, points) <= chi2]

    def signature(self, i: int, k: int) -> tuple[tuple[int, ...], int]:
        """Panels particle i bounces off between t_now and times[k], in order, and the side
        of a blocking pillar it is on at k (0 without one)."""
        return tuple(panel for t, panel in self.bounces[i] if t <= self.times[k]), self._side(i, k)

    def modes(self, k: int, n: int | None = None, rng: np.random.Generator | None = None) -> list[Mode]:
        """Particles grouped by the panels they bounce off before times[k], most likely first.
        Each mode keeps up to n of its particles inside its own 90% ellipsoid."""
        groups = defaultdict(list)
        for i in range(len(self.particles)):
            groups[self.signature(i, k)].append(i)
        kept = {sig: np.array(idx) for sig, idx in groups.items() if len(idx) >= self.min_weight * len(self.particles)}
        total = sum(len(idx) for idx in kept.values())
        modes = []
        for sig, idx in sorted(kept.items(), key=lambda kv: -len(kv[1])):
            pts = self.particles[idx, k]
            mean, std = pts.mean(0), np.maximum(pts.std(0), 1e-4)
            inside = pts[np.sum(((pts - mean) / std) ** 2, axis=-1) <= CHI2_3D_90]
            if n is not None and len(inside) > n:
                inside = inside[rng.choice(len(inside), n, replace=False)]
            split = min((self._split_time(sig, idx, other, kept[other]) for other in kept if other != sig),
                        default=np.inf)
            modes.append(Mode(len(idx) / total, mean, self.particle_vel[idx, k].mean(0), inside, split))
        return modes

    def _split_time(self, sig_a, idx_a, sig_b, idx_b) -> float:
        """When two modes part: the (median) time of the first bounce where their panel
        sequences differ, or of the extra bounce one of them has. Modes that differ only in
        the side of a blocking pillar have no such bounce (inf); the planner handles those
        with its own side forecast."""
        (sig_a, _), (sig_b, _) = sig_a, sig_b
        c = 0
        while c < min(len(sig_a), len(sig_b)) and sig_a[c] == sig_b[c]:
            c += 1
        times = [np.median([self.bounces[i][c][0] for i in idx]) for sig, idx in ((sig_a, idx_a), (sig_b, idx_b))
                 if len(sig) > c]
        return float(min(times)) if times else np.inf


class ParticlePredictor:
    """Physics-based stand-in for the trajectory model, limited to what the model could know.

    Observations. The ball's position is observed with `obs_noise` (one fixed noise draw
    per throw), only while the camera sees it (`seen`, catcher.visibility), and only as
    far back as the window allows. The state at the last sighting is a least-squares fit of
    a parabola (gravity known) to the observations since the last bounce or gap in view.
    So the estimate sharpens the longer the ball has been watched, and successive estimates
    move the way a tracker's do: by fresh noise, not along a line toward the truth.

    Bounces and gaps. Right after a bounce (or when the ball comes back into view) there
    are too few new observations to fit. The fit is then combined with the previous belief
    carried forward to now, weighted by how certain each is, until the new observations
    take over or the old ones leave the window. A previous belief that the new
    observations contradict counts for less.

    Materials. Each particle has its own room. Fixed surfaces (floor, walls, ceiling,
    pillar) are the same in every room, so a model learns them: its value for each is off
    by `material_sigma`, and the particles spread by as much around it. A board's material
    is not in the model's input, so each particle draws it from the whole range a board
    can have, or from `board_materials` if the boards are known to be one of a few (stage 2:
    room.NAMED_BOARD_MATERIALS). `material_input=True` treats boards like the fixed
    surfaces (a model that is given the materials).

    Window. Like the model, the predictor has one budget of `window` seconds (default: the
    model's, MODEL_WINDOW) for history and future together. It uses all the history there
    is, up to `history` seconds if given, always leaving MODEL_MIN_FUTURE to predict, and
    predicts the rest of the window past the last sighting (`t_end`). window=None is no limit.

    The estimation error is distributed as the particle spread, so the true ball is
    statistically one more particle: the belief is calibrated over throws.
    """

    def __init__(self, throw: Throw, n: int = 96, obs_noise: float = OBS_NOISE, material_sigma: float = 0.05,
                 material_input: bool = False, board_materials: Sequence[Material] | None = None,
                 window: float | None = MODEL_WINDOW, history: float | None = None,
                 seed: int = 0, seen: np.ndarray | None = None):
        self.throw, self.n, self.obs_noise, self.window = throw, n, obs_noise, window
        rng = np.random.default_rng(seed)
        times = throw.times
        self.obs = throw.pos + obs_noise * rng.normal(size=throw.pos.shape)
        self.spread = rng.normal(size=(n, 6))
        learned = self._sampled_room(throw.room, rng, material_sigma, True, None)  # what the model thinks they are
        self.rooms = [self._sampled_room(learned, rng, material_sigma, material_input, board_materials)
                      for _ in range(n)]
        self.seen = np.ones(len(times), dtype=bool) if seen is None else seen.copy()
        self.seen[0] = True  # the throw starts in view; a belief needs one sighting to start from
        self.dt = float(times[1] - times[0])
        longest = np.inf if window is None else window - MODEL_MIN_FUTURE
        longest = longest if history is None else min(longest, history)
        self.n_history = len(times) if np.isinf(longest) else max(1, int(round(longest / self.dt)))  # samples
        # run_start[i]: first sample of the unbroken stretch of sightings, with no bounce in it, ending at i.
        bounce_times = np.array([b.t for b in throw.traj.bounces])
        self.run_start = np.zeros(len(times), dtype=int)
        for i in range(1, len(times)):
            bounced = np.any((bounce_times > times[i - 1]) & (bounce_times <= times[i]))
            unbroken = self.seen[i] and self.seen[i - 1] and not bounced
            self.run_start[i] = self.run_start[i - 1] if unbroken else i
        footprint = blocking_pillar_footprint(throw.room)
        self.pillar_y = None if footprint is None else float(footprint[0][1])
        self._estimates: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._cache: dict[int, ParticleBelief] = {}

    @staticmethod
    def _sampled_room(room: Room, rng: np.random.Generator, sigma: float, material_input: bool,
                      board_materials: Sequence[Material] | None) -> Room:
        panels = []
        for p in room.panels:
            m = p.material
            if material_input or not p.name.startswith("board"):
                e = float(np.clip(m.restitution + sigma * rng.normal(), 0.05, 0.98))
                f = float(np.clip(m.friction + sigma * rng.normal(), 0.0, 0.9))
            elif board_materials is not None:
                choice = board_materials[rng.integers(len(board_materials))]
                e, f = choice.restitution, choice.friction
            else:
                e, f = float(rng.uniform(*BOARD_RESTITUTION)), float(rng.uniform(*BOARD_FRICTION))
            panels.append(replace(p, material=Material(m.name, e, f, m.rgba)))
        return Room(panels, room.lo, room.hi)

    def __call__(self, t_now: float) -> ParticleBelief:
        i = int(np.flatnonzero(self.seen & (self.throw.times <= t_now + 1e-9))[-1])  # last sighting
        if i not in self._cache:
            self._cache[i] = self._belief(i)
        return self._cache[i]

    def _estimate(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Mean (6,) and covariance (6, 6) of the ball's position and velocity at sample i."""
        if i in self._estimates:
            return self._estimates[i]
        times = self.throw.times
        if self.obs_noise <= 0:
            (p,), (v,) = self.throw.traj.sample(times[i:i + 1])
            self._estimates[i] = np.r_[p, v], np.zeros((6, 6))
            return self._estimates[i]
        start = self.run_start[i]
        j = max(start, i - self.n_history + 1)
        t = times[j:i + 1] - times[i]
        y = self.obs[j:i + 1] - 0.5 * GRAVITY * t[:, None] ** 2  # = p + v t, plus noise
        A = np.stack([np.ones_like(t), t], axis=1)
        # Information form, state ordered (p, v): the fit, plus a broad prior on the velocity.
        info = np.kron(A.T @ A, np.eye(3)) / self.obs_noise**2
        info[3:, 3:] += np.eye(3) / PRIOR_SPEED**2
        eta = (A.T @ y).ravel() / self.obs_noise**2
        earlier = np.flatnonzero(self.seen[:start])
        if j == start and len(earlier):  # sightings before the bounce or gap are still in the window
            prior = self._belief(int(earlier[-1]))
            x = np.hstack([prior.particles[:, i], prior.particle_vel[:, i]])
            mu = x.mean(0)
            cov = np.cov(x.T) + np.diag(np.r_[np.full(3, 1e-3), np.full(3, 1e-2)] ** 2)
            fit_cov = np.linalg.inv(info)
            d = fit_cov @ eta - mu
            # The more the new sightings contradict the carried-forward belief, the less it counts.
            surprise = d @ np.linalg.solve(cov + fit_cov, d) / CHI2_6D_95
            precision = np.linalg.inv(cov * max(1.0, surprise))
            info, eta = info + precision, eta + precision @ mu
        cov = np.linalg.inv(info)
        self._estimates[i] = cov @ eta, (cov + cov.T) / 2
        return self._estimates[i]

    def _belief(self, i: int) -> ParticleBelief:
        times = self.throw.times
        t_obs = float(times[i])
        mean, cov = self._estimate(i)
        w, V = np.linalg.eigh(cov)
        starts = mean + self.spread @ (V * np.sqrt(np.maximum(w, 0.0))).T
        future = times > t_obs
        pos = np.tile(self.throw.pos, (self.n, 1, 1))
        vel = np.tile(self.throw.vel, (self.n, 1, 1))
        bounces = []
        for k, (room, x) in enumerate(zip(self.rooms, starts)):
            traj = simulate(room, x[:3], x[3:], t_end=float(times[-1] - t_obs) + 1e-6)
            pos[k, future], vel[k, future] = traj.sample(times[future] - t_obs)
            bounces.append([(b.t + t_obs, b.panel_index) for b in traj.bounces])
        used = min(i + 1, self.n_history) * self.dt  # s of the window taken by history
        t_end = np.inf if self.window is None else t_obs + self.window - used
        return ParticleBelief(times, pos, vel, bounces, t_obs, pillar_y=self.pillar_y, t_end=t_end)


class SyntheticPredictor:
    """The trajectory model's kind of output: one Gaussian per step, with a per-axis std.

    It is the mean and per-axis std of a ParticlePredictor's cloud (`particles`, or one
    built from `kwargs`), so it shares that predictor's observations, window and unknown
    board materials. Where the cloud splits into several outcomes the
    mean lies between them and the std spans them, as a model trained with a Gaussian
    likelihood does. The std is never below `min_std`, the smallest the model's head can
    state. Times up to the last sighting are returned as observed (std 0).
    """

    def __init__(self, throw: Throw, min_std: float = MODEL_MIN_STD, corr_time: float = 0.3,
                 particles: ParticlePredictor | None = None, **kwargs):
        self.throw, self.min_std, self.corr_time = throw, min_std, corr_time
        self.particles = ParticlePredictor(throw, **kwargs) if particles is None else particles

    def __call__(self, t_now: float) -> GaussianBelief:
        cloud = self.particles(t_now)
        future = (cloud.times > cloud.t_now)[:, None]
        mean = np.where(future, cloud.mean, self.throw.pos)
        std = np.where(future, np.maximum(cloud.std, self.min_std), 0.0)
        return GaussianBelief(cloud.times, mean, std, cloud.vel, cloud.t_now, self.corr_time, cloud.t_end)
