# Walled In: editing a trained network by hand

The opposite of [fine-tuning a handwritten network](../flood/README.md#fine-tuning-attempt-2-with-ppo): take a network trained
only with PPO, study its weights and play, then change its weights by hand so it beats its original version. The network is
the 32-unit PPO network, seed 1 ([`../weights/ppo_seed1.npz`](../weights/ppo_seed1.npz)), which scores 39.2% against the fixed
opponents. The edited network keeps the same 400 -> 32 -> 32 -> 4 shape.

Both this and the fine-tuning experiment are explained step by step on
[Training and hand-editing](https://antonrd.github.io/weight-space-lab/games/walled-in/training-and-editing.html).

## Result

On the tournament's seeds, which weren't used while making the edit, 500 games from each seat:

| Edited network vs the original | Score | Wins / draws / losses |
|---|---|---|
| **Edit 1: 8 crash checks** | **81.5%** | 713 / 204 / 83 |
| Control: the same 12 units freed, no checks | 58.8% | 331 / 514 / 155 |

Against the fixed opponents, on the usual 1,000 games each, the edit isn't better in general:

| Network | Overall | vs Wanderer | vs Space seeker | vs Territory player |
|---|---|---|---|---|
| Original PPO network | 39.2% | 44.0% | 23.7% | 50.0% |
| Edit 1 | 38.4% | 42.8% | 22.3% | 50.0% |
| Control | 38.2% | 42.4% | 22.3% | 50.0% |

So the edit does what was asked, beating its original in four of five decisive games, but it's a targeted fix for how the
original plays against itself, not a stronger player overall.

## What the weights and play showed

[`analyze.py`](analyze.py) looks at the weights directly, then at play.

- **No visible structure.** All 32 units in each layer are used, every unit reads all four input channels with similar
  weight sizes, and biases are near zero. Unlike the handwritten networks, no unit has an obvious single job.
- **It mostly moves towards the opponent.** On a board with only the two heads, its preferred move brings it closer to the
  opponent in 60.9% of 9,900 positions.
- **It never checks the cell ahead.** In self-play, it crashed with a safe move available in 225 of 300 games.
- **It's nearly deterministic.** Its average policy entropy is 0.039, against 1.386 for a random choice, and 1,000 self-play
  games contained only 128 distinct games.
- **Self-play is a mirror.** Starts are mirror images and play is nearly deterministic, so the two copies usually run out of
  room together: 215 of 300 self-play games ended with both crashing on the same step, a draw.

Because it's so deterministic, its mistakes repeat. Just 8 combinations of head cell and move caused 99% of its avoidable
crashes in self-play. The most common, moving up from row 7, column 4 into a wall, caused 40% on its own.

## The edit

[`edit.py`](edit.py) makes the change in three steps, using only development seeds (9,000,000 onward):

1. **Find the fatal moves.** It plays the original against itself 1,000 times and counts the head cell and move behind each
   avoidable crash. The top 8 covered 1,587 of 1,596.
2. **Free some units.** It ranks units by how much their output varies in those games times the size of their outgoing
   weights, and frees the 8 least important in layer 1 and 4 in layer 2. A freed unit's average output moves into the next
   layer's biases, so the rest of the network is changed as little as possible.
3. **Rewrite them.** Each freed layer 1 unit becomes an exact check: "my head is on this cell, and the cell ahead has a wall".
   Each freed layer 2 unit becomes a relay for one direction. It fires if any of that direction's checks fires and lowers
   that move's logit by 40, which rules it out. The network then takes its next choice.

| Head cell (row, column) | Move | Avoidable crashes on development seeds |
|---|---|---|
| (7, 4) | Up | 645 |
| (9, 3) | Left | 327 |
| (6, 4) | Up | 204 |
| (9, 4) | Left | 121 |
| (2, 6) | Right | 91 |
| (1, 5) | Right | 86 |
| (0, 8) | Down | 58 |
| (6, 5) | Up | 55 |

The other 20 layer 1 units, 28 layer 2 units and all their weights stay as PPO left them. Making the edit took 28,720
forward passes, counting both seats, and no gradients.

## Observations

- **A deterministic network's mistakes can be patched like code.** The original plays the same few games, so a handful of
  exact checks covers nearly all of its avoidable crashes. Against a copy of itself, surviving one move longer at the right
  moment turns a mirrored draw into a win.
- **Breaking the mirror helps on its own.** The control, with units freed but no checks, already scores 58.8% against the
  original, winning 331 games and losing 155. Its play differs slightly, so the two players stop running out of room on the same
  step. Why it favours the control rather than the original wasn't tested.
- **The fix doesn't carry over to other opponents.** Against the fixed opponents, the game positions differ, so the checks
  rarely apply, and freeing units costs about a point. A general fix would need the 360 checks this shape can't afford.
- **This mirrors the fine-tuning result.** Training could only polish a handwritten network, and hand-editing could only patch
  a trained one. In both cases, the edit worked within what the other method had built, without changing its strategy.

## Limits of this test

- **The edit targets one opponent.** It was designed from self-play, so it says little about play in general, as the fixed
  opponents show.
- **One network.** Only seed 1 was edited, and other seeds may crash in different places.
- **Seeds share starts.** Development and tournament seeds are separate, but both draw from the same 24 starting positions,
  so the held-out games are similar to the ones the edit was built from.

## Reproduce

Run from this directory, after `uv sync` in the repository root:

```bash
uv run python analyze.py
uv run python edit.py 8 edit_1
uv run python edit.py 8 control_1 control
uv run python ../evaluate.py weights/edit_1.npz --label edit_1
```

Then, from the Walled In directory, play the edited network and the control against the original. Results are saved in
`results/`.

```bash
TOURNAMENT_EXTRA="ppo_edit_1=small:ppo-edit/weights/edit_1.npz" uv run python tournament.py --players small_ppo ppo_edit_1 --save ppo-edit/results/edit_1_vs_original.json
```

```bash
TOURNAMENT_EXTRA="ppo_control=small:ppo-edit/weights/control_1.npz" uv run python tournament.py --players small_ppo ppo_control --save ppo-edit/results/control_1_vs_original.json
```
