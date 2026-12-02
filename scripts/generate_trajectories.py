"""Generate training data for the trajectory model.

    python scripts/generate_trajectories.py [--out data/stage1] [--seed 0]     # Stage 1: no-bounce throws, 1 s, with the E0 checks
    python scripts/generate_trajectories.py --bounce-stage 2 [--pillar front]  # throws with bounces, 3 s -> data/bounce2

The bounce data uses the rooms and throws of a catching stage (see catcher.room.make_room).
Only these are long enough to train the model's longer horizons (it can predict up to 3.4 s ahead).
"""

import argparse
import json
import time
from pathlib import Path

from catcher.trajectory.config import TrajectoryConfig
from catcher.trajectory.generate_data import generate_bounce_data, generate_stage1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bounce-stage", type=int, default=None, choices=[1, 2, 3, 4],
                    help="generate 3 s throws from this catching stage instead of Stage 1 no-bounce throws")
    ap.add_argument("--pillar", choices=["front", "blocking"], default=None, help="bounce data: add a pillar to every room")
    ap.add_argument("--out", default=None, help="default: data/stage1, or data/bounce<stage>[_pillar-<placement>]")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    start = time.time()
    if args.bounce_stage is None:
        manifest = generate_stage1(Path(args.out or "data/stage1"), TrajectoryConfig(), seed=args.seed)
    else:
        default = f"data/bounce{args.bounce_stage}" + (f"_pillar-{args.pillar}" if args.pillar else "")
        manifest = generate_bounce_data(Path(args.out or default), TrajectoryConfig(), args.bounce_stage, args.seed,
                                        args.pillar)
    print(f"done in {time.time() - start:.0f} s")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
