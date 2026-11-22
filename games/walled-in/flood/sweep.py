"""Assisted-attempt tool: try output weights on diagnostic seeds, separate from the scored ones. Forward passes are counted."""
import argparse
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np  # noqa: E402

import evaluate  # noqa: E402
import flood_network as fn  # noqa: E402
import score  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=5_000_000)
    parser.add_argument("--beta", type=float, default=20.0)
    parser.add_argument("--try", dest="tries", nargs="+", required=True, help="head_on_penalty:hug_tie_break, in cells")
    args = parser.parse_args()
    with np.load(args.weights, allow_pickle=False) as data:
        base = {name: data[name] for name in data.files}
    passes = 0
    with tempfile.TemporaryDirectory() as folder:
        for candidate in args.tries:
            penalty, hug = (float(v) for v in candidate.split(":"))
            weights = dict(base)
            output = base["w_output"].copy()
            scale = args.beta / 2
            output[1], output[2] = -scale * penalty, -scale * hug
            weights["w_output"] = output
            path = str(Path(folder) / "candidate.npz")
            np.savez(path, **weights)
            result = evaluate.score_all(path, args.episodes, args.seed, run=score.worker)
            passes += int(sum(v["mean_steps"] * args.episodes for v in result.values()))
            overall = np.mean([v["score"] for v in result.values()])
            detail = {k: f"{v['score'] * 100:.1f}% ({v['wins']}/{v['draws']}/{v['losses']})" for k, v in result.items()}
            print(f"penalty {penalty:g}, hug {hug:g}: overall {overall * 100:.1f}%  {detail}", flush=True)
    print("forward_passes", passes)


if __name__ == "__main__":
    main()
