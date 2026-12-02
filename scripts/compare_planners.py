"""Compare catch planners on identical throws and identical prediction errors.

oracle:     plans on the ground-truth ball.
mean-only:  re-plans every 50 ms on the sharper belief (a stand-in for the trajectory model),
            steering toward the mean's catch pose; same schedule as uncertainty-aware,
            ignoring the uncertainty. ReplanPlanner(use_uncertainty=False).
uncertainty-aware: re-plans every 50 ms, scoring candidate targets (the mean's pose, each
            outcome's or pillar side's center, a pose covering all, or waiting) against
            scenarios drawn from the belief, with when each scenario becomes distinguishable.
            ReplanPlanner.

Beliefs come from a simulated stand-in for the trajectory model (catcher.belief): it sees
noisy ball positions (--obs-noise) and not what the boards are made of (unless
--material-input). --predictor gaussian reduces its prediction to one Gaussian per step, as
the model's output head does; particle keeps the simulated particles, which can split into
several outcomes. --window is its budget for history and future together (default: the
model's 3.5 s): it uses the history there is (at most --history) and predicts the rest ahead.
--pillar adds a pillar in front of the robot; --occlusion stops the ball being observed while
the pillar or a board hides it from the camera.

A catch counts if the simulated ball is still in the cup at the end ("caught"); "geometric"
is the older check (cup within tolerance of the true ball at the catch time, no contact).
"""

import argparse
from collections import defaultdict

import numpy as np

from catcher.belief import MODEL_WINDOW
from catcher.mujoco_scene import build_model, ready_pose_clear, run_catch
from catcher.planning import ReplanPlanner, board_materials_for, particle_predictor_for, synthetic_predictor_for
from catcher.throws import sample_stage_throw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=40, help="number of throws")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--predictor", choices=["gaussian", "particle"], default="gaussian")
    ap.add_argument("--pillar", choices=["front", "blocking"], default=None,
                    help="front: pillar 0.75-1.4 m out; blocking: straight ahead, the arm must go left or right of it")
    ap.add_argument("--occlusion", action="store_true", help="the ball is only observed while the camera can see it")
    ap.add_argument("--obs-noise", type=float, default=0.005, help="std of the observed ball positions (m)")
    ap.add_argument("--material-input", action="store_true", help="the predictor knows what the boards are made of")
    ap.add_argument("--window", type=float, default=MODEL_WINDOW,
                    help="seconds of history and future together (default: the trajectory model's); 0 for no limit")
    ap.add_argument("--history", type=float, default=None,
                    help="use at most this many seconds of history (default: all the window allows)")
    ap.add_argument("--t-plan", type=float, default=0.1, help="seconds of ball observed before planning")
    args = ap.parse_args()

    factory = synthetic_predictor_for if args.predictor == "gaussian" else particle_predictor_for
    predictor_for = factory(args.seed, args.occlusion, obs_noise=args.obs_noise, material_input=args.material_input,
                            board_materials=board_materials_for(args.stage), window=args.window or None,
                            history=args.history)
    belief = (f"{args.predictor} belief (observation noise {1000 * args.obs_noise:g} mm, "
              f"board materials {'known' if args.material_input else 'unknown'}, "
              f"window {f'{args.window:g} s' if args.window else 'unlimited'}"
              + (f", history at most {args.history:g} s" if args.history else "") + ")")
    planners = {"oracle": None,
                "mean-only": ReplanPlanner(predictor_for, args.t_plan, use_uncertainty=False),
                "uncertainty-aware": ReplanPlanner(predictor_for, args.t_plan)}
    rng = np.random.default_rng(args.seed)
    caught = {name: [] for name in planners}
    geometric = {name: [] for name in planners}
    contact = {name: [] for name in planners}
    by_bounces = {name: defaultdict(list) for name in planners}
    errors = {name: [] for name in planners}
    choices = defaultdict(int)
    reselected = {name: 0 for name in planners}
    for _ in range(args.n):
        throw = sample_stage_throw(args.stage, rng, pillar=args.pillar, room_ok=ready_pose_clear)
        model = build_model(throw.room)
        for name, planner in planners.items():
            r = run_catch(throw, model=model, planner=planner)
            caught[name].append(r.success)
            geometric[name].append(r.geometric_success)
            contact[name].append(r.arm_room_contact)
            by_bounces[name][throw.bounces_before_catch].append(r.success)
            errors[name].append(r.position_error)
            if isinstance(planner, ReplanPlanner) and planner.last is not None:
                reselected[name] += planner.last.reselections > 0
                if name == "uncertainty-aware":
                    for c in planner.last.choices:
                        choices[c] += 1
                planner.last = None

    extras = ", ".join(x for x, on in ((f"{args.pillar} pillar", args.pillar), ("occlusion", args.occlusion)) if on)
    print(f"stage {args.stage}{' + ' + extras if extras else ''}, {args.n} throws, {belief}, planning at t = {args.t_plan} s")
    for name in planners:
        per_bounce = ", ".join(f"{b}b: {sum(v)}/{len(v)}" for b, v in sorted(by_bounces[name].items()))
        print(f"{name:>17}: caught {sum(caught[name]):2d}/{args.n} (geometric {sum(geometric[name]):2d}), "
              f"median error {100 * np.median(errors[name]):4.1f} cm, arm hit room {sum(contact[name])}  ({per_bounce})"
              + (f", catch time re-chosen in {reselected[name]}" if reselected[name] else ""))
    if choices:
        total = sum(choices.values())
        print("uncertainty-aware re-plans by choice: " + ", ".join(f"{c} {v / total:.0%}" for c, v in sorted(choices.items())))


if __name__ == "__main__":
    main()
