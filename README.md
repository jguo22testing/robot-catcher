# robot-catcher

Ball catching in general room geometries via learned ball trajectories (Team 4.5).
This is the stage-0 scaffold: a NumPy point-ball bounce simulator + throw/dataset
generator, and a MuJoCo scene of a KUKA iiwa 14 with a cup that catches using
ground-truth (oracle) ball positions.

## Setup

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync            # creates .venv with mujoco, numpy, matplotlib, pytest
uv run pytest      # sanity tests for the ball sim and throw generator
```

## Layout

| File | What it does |
|---|---|
| `catcher/room.py` | `Panel` (bounded two-sided rectangle) + `Material` (restitution, friction). `make_room(stage, rng, with_pillar)` builds the procedural room for stages 1–4, optionally with a concrete pillar just in front of the robot. Point-cloud sampling and a flat `(P, 13)` panel encoding for the model. |
| `catcher/ball_sim.py` | Event-driven point-ball sim. Flight is exact ballistic motion; bounces are found as quadratic roots, so there's no time step and no tunnelling. Bounce: `v_n' = -e v_n`, `v_t' = (1 - friction) v_t`. |
| `catcher/throws.py` | Catch zone (reach shell around the shoulder), rejection-sampled throws per stage (stage 1: 0 bounces, 2: exactly 1, 3: 1–3, 4: 1–4), Gaussian observation noise, and `generate_dataset` → fixed-shape arrays. |
| `catcher/mujoco_scene.py` | iiwa14 + cup + room panels built with `MjSpec`; computed-torque joint control driven by either IK + joint-space cubic (`ik`) or differential IK (`diffik`). IK is damped least squares on MuJoCo Jacobians with the cup-axis cone constraint (random restarts on failure), and rejects poses and joint paths that hit the room. The ball is a free MuJoCo body: replayed from the NumPy sim until it comes within 35 cm of the arm, then simulated, so it can land in the cup, bounce out, or hit the arm. Offscreen rendering helpers. |
| `catcher/visibility.py` | Camera behind and above the robot; line-of-sight test against boards and pillar faces. |
| `models/kuka_iiwa_14/` | iiwa14 model vendored from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0). |
| `scripts/simulate_ball.py` | Plot a few throws (3D + side view, bounces, catch points). |
| `scripts/generate_dataset.py` | Write a stage dataset to `data/*.npz`. |
| `scripts/run_catch.py` | Simulate one catch and save a GIF, replay it in the MuJoCo viewer (`--viewer`), or `--eval N` for a headless catch rate. `--planner` (`mean-only` or `uncertainty-aware`) plans on a belief instead of the ground truth; `--predictor`, `--pillar` and `--occlusion` as in `compare_planners.py`. |

## Bounce Lab (web UI)

A local app for building rooms, running the NumPy simulator, and inspecting and
saving the throws. It adds no dependencies beyond the project's own.

```bash
uv run python webapp/server.py    # then open http://127.0.0.1:8000 (--port to change)
```

1. Pick **Custom room** (edit the room size, surface materials, and up to 20
   flat boards) or a **Stage 1-4** preset (a new random room per throw, as in the
   stage datasets; **Edit this room** copies one into the editor).
2. Choose sampled throws (with a bounce range) or one manual throw, then **Run simulation**.
3. Play back or scrub each throw, and overlay all of them for a custom room.
4. **Save** writes exactly the displayed throws to `data/web/<name>.npz`.

Saved files have the arrays listed under "Dataset arrays", plus `stage` (0 for a
custom room) and `config_json` (the full request, for reproducing the run). A manual
throw that never reaches the catch zone has `catch_index` and `bounces_before_catch` of -1.

| File | What it does |
|---|---|
| `webapp/server.py` | Standard-library HTTP server: static files plus a JSON API, on localhost only. |
| `webapp/sim_api.py` | Converts UI JSON to and from `Room`/`Panel`, validates it, runs `catcher`, builds datasets. All geometry math stays on the Python side. |
| `webapp/frontend/` | Plain HTML/CSS/JS with Three.js (vendored, so it works offline). |

Limits: surfaces are flat rectangles (no curved geometry yet), and the ball ignores
the robot, so it passes through the base and catch zone. The arm is only in the MuJoCo sim,
where the ball is simulated once it comes near the arm.

## Usage

```bash
uv run python scripts/simulate_ball.py --stage 3 --n 3 --seed 2 --out outputs/stage3.png
uv run python scripts/generate_dataset.py --stage 2 --n 1000 --seed 0
uv run python scripts/run_catch.py --stage 2 --seed 3                # -> outputs/catch_stage2_seed3.gif
uv run mjpython scripts/run_catch.py --stage 2 --seed 3 --viewer     # interactive viewer (mjpython on macOS)
uv run python scripts/run_catch.py --stage 4 --eval 50 --controller diffik
```

## Trajectory model

The architecture and experiments are specified in `trajectory_model_plan.md`. The code is in
`catcher/trajectory/` (`config`, `generate_data`, `dataset`, `windows`, `model`, `train`, `evaluate`).

The model's window is 3.5 s (35 chunks of 100 ms, 34 tokens), and history and future share
it: a window with 0.1 s of history predicts 3.4 s ahead, one with 3 s of history predicts
0.5 s. Positions are counted from "now" (the newest observed chunk), so "two chunks ahead" is
the same position vector whatever the split. The plan's window was a fixed 0.5 s of history
and 0.5 s ahead; catching needs to see further, since the catch is 0.8–2 s away when the arm
has to start moving, and by then little of the throw has been seen. Future chunks past the end
of a trajectory are padding, left out of the loss and the metrics, so a horizon is only
trained by trajectories long enough to reach it:

| Data | Length | Trains |
|---|---|---|
| Stage 1, no bounces (`data/stage1`) | 1 s | up to 0.9 s ahead (and up to 0.9 s of history). Longer no-bounce throws are too rare to sample: 1.4% of tries stay clear for 1.25 s, almost none for 1.5 s. |
| Bounce data (`data/bounce<stage>`) | 3 s | up to 2.9 s ahead. The rooms and throws of a catching stage (`--bounce-stage 1-4`, optionally `--pillar`). |

```bash
uv run python scripts/generate_trajectories.py                                  # data/stage1: no-bounce throws, section 2
uv run python scripts/generate_trajectories.py --bounce-stage 2                 # data/bounce2: 3 s throws with one bounce (~5 min)
uv run python scripts/plot_trajectories.py                                      # E0 plot of random throws
uv run python scripts/train_trajectory.py --split overfit --steps 20000 --name e1
uv run python scripts/train_trajectory.py --split train --steps 20000 --name e2  # add --per-room N, --noise 0.005
uv run python scripts/train_trajectory.py --data data/bounce2 --split train --steps 20000 --noise 0.005 --name b2
uv run python scripts/animate_prediction.py --run e2 --split test_rooms --n 3   # GIFs of predictions over time
```

No model has been trained with this window or on bounce data yet. The plan's section 7 pass
criteria were written for the 0.5 s window and no bounces. A rollout runs one pass per chunk
predicted, so predict only as far as the planner needs. The room's point cloud still carries
no materials (the room files of the bounce data store them, in `panels`).

Training logs to Weights & Biases (project `robot-catcher`) if you've run `uv run wandb login`,
and otherwise saves the log locally for a later `wandb sync`. Pass `--wandb disabled` to turn it off.
Results go to `outputs/trajectory/<name>/`: `model.pt` when finished, `latest.pt` at every evaluation,
and `metrics.json` with the per-horizon numbers.

## Uncertainty-aware planning

The planners in `catcher/planning.py` act on a belief over the ball's future positions
(`catcher/belief.py`) instead of the ground truth. The trajectory model isn't wired in yet,
so a simulated predictor stands in for it, limited to what the model could know (see
"Simulated predictions" below). `GaussianBelief` holds what the model outputs, a per-axis
mean and std per step, and `GaussianBelief.sample` draws whole trajectories from it (exact
Gaussian marginals at every time, smooth in time).

| Planner | What it does |
|---|---|
| mean-only (`ReplanPlanner(use_uncertainty=False)`) | Fixes the catch time at `t_plan`, then re-plans every 50 ms on the sharper belief until 0.1 s before the catch, steering toward the catch pose for the belief's planning path. Each segment starts from the reference's current position and velocity, so the arm never stops between re-plans. It speeds up over 0.1 s, cruises, and arrives at rest if there is time to brake; if not, it is at the target at the catch time while still braking (`ArrivalTrajectory`). |
| uncertainty-aware (`ReplanPlanner`) | Same schedule, but each re-plan is a scenario-based contingency decision. It draws 64 possible ball positions at the catch time from the belief and solves each one's catch pose. Candidate targets: the mean's pose, the center of each group of scenarios (an outcome, or a side of a blocking pillar), a pose covering all of them, and waiting. Each candidate is scored by the probability weight of scenarios it can still catch: a scenario becomes distinguishable when the shrinking belief spread no longer covers its distance from where the arm is aiming (big corrections are known early, small ones late), and is caught if the arm, heading for the candidate until then, can still reach its catch pose in time. Waiting always gives up at least one re-plan cycle. |

`MeanPlanner` (plan once at `t_plan`) is still in `catcher/planning.py` but no longer compared.

```bash
uv run python scripts/compare_planners.py --stage 2 --n 60    # oracle vs mean-only vs uncertainty-aware
uv run python scripts/run_catch.py --stage 2 --seed 3 --planner uncertainty-aware   # GIF of one belief-based catch
```

#### Simulated predictions

`ParticlePredictor` estimates the ball's state from what the model would see and simulates
96 possible balls through the room:

- **Noisy observations.** Positions are observed with 5 mm noise (`--obs-noise`), and the
  state is a least-squares parabola fit to them (the plan's E5 baseline). Half a second
  ahead, the per-axis std is 2.7 cm after 0.1 s of watching and 0.37 cm after 0.5 s.
  Successive predictions move by fresh noise, as a tracker's do.
- **One 3.5 s window.** History and future share it, as in the model (`--window`; 0 for
  no limit). The predictor uses all the history there is (at most `--history` seconds if
  given) and predicts the rest of the window ahead. A throw is 3 s, so by default nothing
  is cut off.
- **Bounces and gaps in view.** Just after a bounce, or when the ball reappears, there are
  too few new observations to fit, so they are combined with the previous prediction
  carried forward. The prediction sharpens over the next ~0.15 s rather than at once.
- **Unknown board materials.** The model's input is the room's point cloud, with no
  materials. Fixed surfaces (floor, walls, ceiling, pillar) are the same in every room and
  are known to ±0.05. A board's restitution and friction are drawn from everything a board
  can be (stage 2: plywood, rubber or foam; later stages: 0.3–0.95 and 0.05–0.4).
  `--material-input` gives the predictor the boards' materials.
- **Waiting for the catch zone.** With a small window the catch zone may not be in view
  yet; the planner then waits until it is.

| Predictor | What it is |
|---|---|
| `SyntheticPredictor` (`--predictor gaussian`) | What the model's output head can express: the mean and per-axis std of the particles at each step, never below the head's 2.7 mm floor. Where the outcomes split (e.g. the ball clips a pillar edge or misses it) the mean lies between them. |
| `ParticlePredictor` (`--predictor particle`) | The particles themselves. `ParticleBelief.modes` groups them by the surfaces they bounce off, and planners use the most likely outcome's path, not the overall mean. This is more than the model can output today. |

The truth falls inside the Gaussian's 90% region at the catch time for 91%, 88% and 82% of
throws in stages 1, 2 and 3 (240 throws each, predicted at 0.1 s).

`--pillar` adds a concrete pillar 0.75–1.4 m in front of the robot. `--occlusion` stops the
ball being observed while the pillar or a board hides it from a camera behind the robot.
Every planner re-chooses the catch time if the predicted ball leaves the catch zone at that
time or moves 20 cm from where it was aimed.

Results (60 throws, balls caught and kept in the cup; predictor with the model's 3.5 s
window unless a row says otherwise):

| Setup | oracle | mean-only | uncertainty-aware |
|---|---|---|---|
| Stage 2, gaussian | 44 | 34 | 33 |
| Stage 2 + pillar, gaussian | 49 | 34 | 35 |
| Stage 2 + pillar, particle | 49 | 39 | 39 |
| Stage 2 + pillar + occlusion, particle | 49 | 36 | 36 |
| Stage 3 + pillar + occlusion, particle | 40 | 28 | 29 |
| Stage 3 + pillar + occlusion, gaussian | 40 | 25 | 26 |
| Stage 2, gaussian, `--window 1 --history 0.5` | 44 | 21 | 20 |
| Stage 2 + pillar, gaussian, `--window 1 --history 0.5` | 49 | 31 | 32 |
| Stage 2, gaussian, `--material-input` | 44 | 31 | 30 |

- Using the uncertainty changes little: within one catch of mean-only in every row. The
  planner steers toward the mean's pose in 88–93% of re-plans; the rest are mostly "cover".
- The window matters most. With 1 s shared between history and future (the plan's total),
  stage 2 without a pillar drops from 34 catches to 21: late in the throw the arm sees only
  half a second ahead. With that second fixed at 0.5 s back and 0.5 s ahead from the start,
  as the plan had it, it was 12.
- The single Gaussian costs about 3 catches against the particles in stage 3 (25–26 against 28–29).
- Occlusion costs 3 catches in stage 2 with the pillar.
- Knowing the board materials did not help in this sample (31 against 34).
- The arm never touches the room in any of these runs.

### Blocking pillar: going left or right

`--pillar blocking` puts a thin pillar straight ahead of the robot, inside its reach (center
0.48–0.55 m out, half-width 7–11 cm), and throws lobs past one side of it, 11–25 cm from its
face (`sample_throw_beside_pillar`). The room gets a 7 m ceiling so the lobs can last
1.6–2.1 s. The arm waits tucked behind the pillar (`Q_TUCKED`) and has to reach around it:
about 2 s to either side, and about 3.9 s to switch sides (joints 1, 3 and 5 each turn ~2 rad).
So it has to commit to a side early, and a wrong guess can't be undone. Paths are IK goals plus
straight joint-space moves, with waypoints when those are blocked (`Kinematics.route`: swing
the base first, or go back through the tucked pose). With a blocking pillar the
uncertainty-aware planner's candidates include each side's center pose and waiting in the
tucked pose.

Results (stage 1 rooms + blocking pillar, particle belief, 40 throws):

| Observation noise | oracle | mean-only | uncertainty-aware |
|---|---|---|---|
| 5 mm | 37 | 32 | 32 |
| 12.5 mm | 37 | 29 | 29 |
| 25 mm | 37 | 30 | 29 |

The commitment is forced immediately: reaching a side takes about as long as the lob is in the
air, so there is no slack to wait for information. Committing to the more likely side at once
is then the best policy, and that is what mean-only does; the uncertainty-aware planner mostly
agrees (it picks the mean's pose in 97–98% of re-plans and never waits). Its options
could pay off where there is slack, e.g. with faster time-scaling of the moves (they are
rest-to-rest cubics today). The lobs don't bounce and are watched for 1.5 s or more, so the
prediction ends up sharp even with noisy observations.

`docs/pillar_catch.html` (open it in a browser) shows four catches with these results: a bounce
off the front pillar, reaching around the blocking pillar on the left and on the right, and a
three-bounce throw. Its clips were recorded with an earlier version of the simulated predictions.

Catches are always scored against the true ball. `run_catch(planner=...)` takes any
`(kin, throw, cone_deg) -> (catch index, joint reference)` callable.

## Conventions

- World frame: iiwa base at the origin, z up, thrower on the +x side of the room.
- The iiwa14 joint velocity/torque limits come from the KUKA spec sheet
  (`VELOCITY_LIMITS`, `TORQUE_LIMITS`); the Menagerie model doesn't include them.
- Contacts in MuJoCo: arm–room, ball–room and ball–arm (including the cup); the arm never
  collides with itself. The cup is 1 cm thick with a stiff, overdamped contact (a padded
  cup): with MuJoCo's default soft contact a 7 m/s ball sinks straight through it.
- The default room is x ∈ [-1.5, 4.5], y ∈ [-3, 3], z ∈ [0, 3] (stage 4 randomizes it).
- Observations at 100 Hz over 3 s (300 samples), noise σ = 5 mm by default.
- A catch counts if the simulated ball is still inside the cup at the end of the run
  (0.5 s after the catch time). The older geometric check is kept as `geometric_success`:
  at the catch time the ball is within the cup radius of the cup center and the cup axis
  is within 30° of the incoming ball direction (−v).

## Dataset arrays (`generate_dataset`)

`times (T,)`, `pos / vel / obs (N, T, 3)`, `panels (N, P, 13)` + `panel_mask (N, P)`
(center, normal, u-axis, half extents, restitution, friction), `cloud (N, 1024, 3)`
wall point cloud, `catch_index (N,)`, `bounces_before_catch (N,)`,
`bounce_times (N, B)` (padded with inf), `p0 / v0 (N, 3)`.

## Current oracle catch rates (ground-truth target, `ik` controller, 40 throws)

A catch is the simulated ball staying in the cup; the old geometric check is in brackets.

| Stage | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Caught | 40/40 (39) | 30/40 (31) | 18/40 (18) | 21/40 (25) |

Misses are mostly throws that reach the workspace faster than the arm can
reorient, and on stages 3–4 balls that are still rising when they reach the robot:
the cup would have to face down to meet them, so the planner only aims at descending
balls. `diffik` toward a fixed pose catches 26/40 on stage 2. The evaluation scripts skip
rooms where a random board passes through the robot's ready pose.
