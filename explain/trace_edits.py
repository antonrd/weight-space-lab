"""Data for the page on fine-tuning a handwritten network and hand-editing a trained one. Values come from the weights and results files."""
import json
import sys

import numpy as np

from trace_common import ROOT, layers, probabilities, save

GAME = ROOT / "games" / "walled-in"
sys.path[:0] = [str(GAME), str(GAME / "flood")]

from lab import network  # noqa: E402

import flood_network as fn  # noqa: E402
import game  # noqa: E402
import opponents  # noqa: E402
import tournament  # noqa: E402

ACTIONS = ["up", "down", "left", "right"]


def results(path):
    d = json.loads(path.read_text())
    return {
        "overall": d["overall"],
        "opponents": {k: [v["score"], v["wins"], v["draws"], v["losses"]] for k, v in d["opponents"].items()},
    }


def head_to_head(path):
    m = json.loads(path.read_text())["matches"][0]
    # Saved from the original's side, as player a.
    return {"edited_score": 1 - m["score_a"], "edited_wins": m["b_wins"], "draws": m["draws"], "edited_losses": m["a_wins"]}


def crash_example(original, edited, build, pair):
    """A self-play position from the tournament's seeds where the original makes this avoidable crash."""
    pairs = {pair}
    for i in range(500):
        seed = tournament.FIRST_SEED + i
        g = game.Game(seed, None)
        rngs = [np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])]
        result, step = None, 0
        while result is None:
            state = g.state()
            a = network.sample_action(original, state, rngs[0])
            b = tournament.ROTATED_ACTION[network.sample_action(original, tournament.view(state, 1), rngs[1])]
            target = game.moved(g.me, a)
            if (g.me, a) in pairs and g.occupied()[target] and opponents.safe_actions(g.occupied(), g.me):
                before = layers(original, state)
                after = layers(edited, state)
                checks = [u for u in build["freed_layer_1"] if after["h1"][u] > 0]
                return {
                    "seed": seed,
                    "step": step,
                    "me": list(g.me),
                    "them": list(g.them),
                    "my_walls": [[int(r), int(c)] for r, c in np.argwhere(g.my_walls)],
                    "their_walls": [[int(r), int(c)] for r, c in np.argwhere(g.their_walls)],
                    "original": [float(p) for p in probabilities(before["logits"])],
                    "edited": [float(p) for p in probabilities(after["logits"])],
                    "fatal_move": ACTIONS[a],
                    "checks_fired": checks,
                    "safe": [ACTIONS[s] for s in opponents.safe_actions(g.occupied(), g.me)],
                }
            result = g.resolve(a, b)
            step += 1
    raise RuntimeError("no example found")


def main():
    flood_dir = GAME / "flood"
    before = fn.load(flood_dir / "weights" / "attempt_2.npz")
    after = fn.load(flood_dir / "weights" / "finetune_attempt_2.npz")
    unchanged = all(np.array_equal(before[k], after[k]) for k in fn.SHAPES if k != "w_output")

    edit_dir = GAME / "ppo-edit"
    build = json.loads((edit_dir / "results" / "edit_1_build.json").read_text())
    original = network.load(GAME / "weights" / "ppo_seed1.npz", game.INPUTS, game.ACTIONS)
    edited = network.load(edit_dir / "weights" / "edit_1.npz", game.INPUTS, game.ACTIONS)
    handwritten = network.load(GAME / "weights" / "attempt_2.npz", game.INPUTS, game.ACTIONS)
    changed_rows = [u for u in range(32) if not np.array_equal(original["W1"][u], edited["W1"][u])]
    assert sorted(changed_rows) == sorted(build["freed_layer_1"])

    def unit_map(weights, unit, channel):
        return np.round(weights["W1"][unit, channel::4].reshape(10, 10), 3).tolist()

    kept = [u for u in range(32) if u not in build["freed_layer_1"]]
    save(
        "edits",
        {
            "finetune": {
                "output_before": (before["w_output"] / 10).tolist(),
                "output_after": (after["w_output"] / 10).tolist(),
                "other_weights_unchanged": unchanged,
                "attempt_2": results(flood_dir / "results" / "attempt_2_assisted.json"),
                "finetuned": results(flood_dir / "results" / "finetune_attempt_2.json"),
            },
            "edit": {
                "pairs": build["pairs"],
                "avoidable": build["avoidable_crashes"],
                "covered": build["covered"],
                "freed_layer_1": build["freed_layer_1"],
                "freed_layer_2": build["freed_layer_2"],
                "vs_original": head_to_head(edit_dir / "results" / "edit_1_vs_original.json"),
                "control_vs_original": head_to_head(edit_dir / "results" / "control_1_vs_original.json"),
                "original": results(GAME / "results" / "ppo_seed1.json"),
                "edited": results(edit_dir / "results" / "edit_1.json"),
                "control": results(edit_dir / "results" / "control_1.json"),
                "ppo_unit": {"unit": kept[0], "me": unit_map(original, kept[0], game.ME), "their_walls": unit_map(original, kept[0], game.THEIR_WALLS)},
                "hand_unit": {"unit": 8, "me": unit_map(handwritten, 8, game.ME), "their_walls": unit_map(handwritten, 8, game.THEIR_WALLS)},
                "check_unit": {"unit": build["freed_layer_1"][0], "me": unit_map(edited, build["freed_layer_1"][0], game.ME), "my_walls": unit_map(edited, build["freed_layer_1"][0], game.MY_WALLS)},
                "examples": [
                    crash_example(original, edited, build, ((7, 4), 0)),
                    crash_example(original, edited, build, ((9, 3), 2)),
                ],
            },
        },
    )


if __name__ == "__main__":
    main()
