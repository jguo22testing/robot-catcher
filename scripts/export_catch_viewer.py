"""Export catches as an interactive 3D replay: one HTML page you can orbit while it plays.

    python scripts/export_catch_viewer.py --stage 2 --seeds 2 3 4 7 10 11 1 0
    python scripts/export_catch_viewer.py --stage 3 --seeds 4 --pillar front --occlusion --predictor particle

Each seed is the throw `run_catch.py --stage S --seed N` simulates. The page shows the arm,
the room and the ball from the MuJoCo run, the ball's true path, and what the planner believed
at each re-plan: the predicted path and the 90% region at the catch time. Open the file in a
browser (it loads three.js from a CDN, so it needs a connection). Nothing is rendered here, so
no OpenGL is needed.
"""

import argparse
import base64
import json
from pathlib import Path

import mujoco
import numpy as np

from catcher.belief import CHI2_3D_90
from catcher.mujoco_scene import N_ARM, build_model, ready_pose_clear, run_catch, set_ball
from catcher.planning import ReplanPlanner, board_materials_for, particle_predictor_for, synthetic_predictor_for
from catcher.throws import sample_stage_throw

TEMPLATE = Path(__file__).with_name("catch_viewer_template.html")
GEOM_TYPES = {mujoco.mjtGeom.mjGEOM_SPHERE: "sphere", mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
              mujoco.mjtGeom.mjGEOM_BOX: "box", mujoco.mjtGeom.mjGEOM_MESH: "mesh"}
COLLISION_GROUP = 3  # the Menagerie model's collision spheres: not drawn
SURFACES = {"wall_x-": "the back wall", "wall_x+": "the far wall", "wall_y-": "a side wall", "wall_y+": "a side wall"}


def _b64(array: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode()


def _rounded(array, digits: int = 4) -> list:
    return np.round(np.asarray(array, dtype=float), digits).tolist()


def _geom(model: mujoco.MjModel, g: int, body_index: int) -> dict:
    material = int(model.geom_matid[g])
    return {"body": body_index, "type": GEOM_TYPES[int(model.geom_type[g])], "size": _rounded(model.geom_size[g]),
            "pos": _rounded(model.geom_pos[g], 5), "quat": _rounded(model.geom_quat[g], 6),
            "rgba": _rounded(model.geom_rgba[g] if material < 0 else model.mat_rgba[material], 3),
            "mesh": int(model.geom_dataid[g])}


def robot_geometry(model: mujoco.MjModel) -> dict:
    """Everything that moves (arm, cup, ball), which is the same in every room: the bodies'
    names, their drawn geoms in body coordinates, and the meshes."""
    bodies = [model.body(b).name for b in range(1, model.nbody)]
    geoms = [_geom(model, g, int(model.geom_bodyid[g]) - 1) for g in range(model.ngeom)
             if model.geom_bodyid[g] > 0 and model.geom_group[g] != COLLISION_GROUP]
    meshes = []
    for m in range(model.nmesh):
        v0, nv = int(model.mesh_vertadr[m]), int(model.mesh_vertnum[m])
        f0, nf = int(model.mesh_faceadr[m]), int(model.mesh_facenum[m])
        meshes.append({"v": _b64(model.mesh_vert[v0:v0 + nv], "<f4"), "f": _b64(model.mesh_face[f0:f0 + nf], "<u2")})
    return {"bodies": bodies, "geoms": geoms, "meshes": meshes}


def body_frames(model: mujoco.MjModel, result) -> list:
    """Per logged step, every body's world position and quaternion (w, x, y, z), flattened."""
    data = mujoco.MjData(model)
    frames = []
    for q, p in zip(result.q, result.ball):
        data.qpos[:N_ARM] = q
        set_ball(data, p)
        mujoco.mj_forward(model, data)
        frames.append(_rounded(np.hstack([data.xpos[1:], data.xquat[1:]]).ravel(), 4))
    return frames


def beliefs_over_time(throw, predictor, planner: ReplanPlanner, t_catch: float, t_last: float) -> list:
    """What the planner was told at each re-plan: the predicted path from then on, and the
    prediction for the catch time with its 90% region."""
    times = throw.times
    k = int(np.argmin(np.abs(times - t_catch)))
    out = []
    for t in np.arange(planner.t_plan, t_catch - planner.final_lead + 1e-9, planner.replan_dt):
        belief = predictor(float(t))
        ahead = np.flatnonzero((times > belief.t_now) & (times <= min(belief.t_end, t_last) + 1e-9))
        mean, std = belief.plan_mean, np.asarray(belief.std)
        entry = {"t": round(float(t), 3), "path": _rounded(mean[ahead[::3]].ravel(), 3), "at_catch": None}
        if times[k] > belief.t_now and times[k] <= belief.t_end:
            entry["at_catch"] = {"mean": _rounded(belief.mean[k], 3),
                                 "radii": _rounded(np.maximum(np.sqrt(CHI2_3D_90) * std[k], 0.01), 3),
                                 "error_cm": round(100 * float(np.linalg.norm(belief.mean[k] - throw.pos[k])), 1),
                                 "spread_cm": round(100 * float(np.sqrt(CHI2_3D_90) * np.linalg.norm(std[k]) / np.sqrt(3)), 1)}
        out.append(entry)
    return out


def export_clip(stage: int, seed: int, planner: ReplanPlanner | None, predictor_for, pillar: str | None):
    """Simulate the throw of this seed. Returns (model, clip dict)."""
    throw = sample_stage_throw(stage, np.random.default_rng(seed), pillar=pillar, room_ok=ready_pose_clear)
    model = build_model(throw.room)
    result = run_catch(throw, model=model, planner=planner)
    t_last = float(result.times[-1])
    bounces = [b for b in throw.traj.bounces if b.t <= t_last]
    names = [throw.room.panels[b.panel_index].name for b in bounces]
    surface = lambda name: SURFACES.get(name, "the pillar" if name.startswith("pillar") else
                                        "a board" if name.startswith("board") else f"the {name}")
    first = f"off {surface(names[0])}" if names else "no bounce"
    events = [{"t": round(b.t, 3), "kind": "bounce", "label": "bounce", "title": f"Bounce off {surface(n)} at {b.t:.2f} s"}
              for b, n in zip(bounces, names)]
    events.append({"t": round(result.t_catch, 3), "kind": "catch", "label": "catch time",
                   "title": f"Planned catch at {result.t_catch:.2f} s"})
    detail = (f"Cup {100 * result.position_error:.1f} cm from the ball at the catch time ({result.t_catch:.2f} s). "
              + ("The ball stayed in the cup." if result.success else "The ball was not in the cup at the end."))
    path_stride = 2
    path = throw.pos[throw.times <= t_last + 1e-9][::path_stride]
    beliefs = [] if planner is None else beliefs_over_time(throw, predictor_for(throw), planner, result.t_catch, t_last)
    world = [g for g in range(model.ngeom) if model.geom_bodyid[g] == 0]
    clip = {
        "id": f"s{stage}-{seed}", "label": f"Seed {seed} · {first}", "caught": bool(result.success), "detail": detail,
        "t_catch": round(result.t_catch, 3), "times": _rounded(result.times, 4), "frames": body_frames(model, result),
        "room": [_geom(model, g, -1) for g in world], "path": _rounded(path.ravel(), 3),
        "path_dt": round(path_stride * float(throw.times[1] - throw.times[0]), 4),
        "bounces": [{"t": round(b.t, 3), "p": _rounded(b.position, 3)} for b in bounces],
        "events": events, "beliefs": beliefs,
    }
    return model, clip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, default=2, choices=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 3, 4, 7, 10, 11, 1, 0])
    ap.add_argument("--planner", choices=["oracle", "mean-only", "uncertainty-aware"], default="uncertainty-aware")
    ap.add_argument("--predictor", choices=["gaussian", "particle"], default="gaussian")
    ap.add_argument("--pillar", choices=["front", "blocking"], default=None)
    ap.add_argument("--occlusion", action="store_true", help="the ball is only observed while the camera can see it")
    ap.add_argument("--out", default="outputs/catch_viewer.html")
    ap.add_argument("--fragment", action="store_true",
                    help="write the page without its <html> wrapper, for hosts that add their own")
    args = ap.parse_args()

    factory = particle_predictor_for if args.predictor == "particle" else synthetic_predictor_for
    predictor_for = factory(0, args.occlusion, board_materials=board_materials_for(args.stage))
    planner = None if args.planner == "oracle" else ReplanPlanner(predictor_for, use_uncertainty=args.planner != "mean-only")
    clips, model = [], None
    for seed in args.seeds:
        model, clip = export_clip(args.stage, seed, planner, predictor_for, args.pillar)
        clips.append(clip)
        print(f"seed {seed}: {'caught' if clip['caught'] else 'missed'}, {len(clip['frames'])} frames, "
              f"{len(clip['beliefs'])} re-plans")
    setup = f"Stage {args.stage}" + (f" + {args.pillar} pillar" if args.pillar else "") + (" + occlusion" if args.occlusion else "")
    setup += f" · {args.planner} planner" + ("" if planner is None else f" · {args.predictor} prediction")
    setup += f" · {sum(c['caught'] for c in clips)} of {len(clips)} caught"
    data = {"setup": setup, **robot_geometry(model), "clips": clips}
    page = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    if not args.fragment:
        page = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
                "<style>body{margin:0}[hidden]{display:none!important}</style>\n</head>\n<body>\n" + page + "</body>\n</html>\n")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
