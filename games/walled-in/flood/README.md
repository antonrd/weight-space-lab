# Walled In: flood-fill network

Can hand-set weights play Walled In much better in an architecture suited to the game? The original 32-unit network can't
afford to check the cell ahead, so it follows a pre-planned route. This one compares how much of the board each move would
claim, using only 203 weights, 49 of them nonzero. It's written by reasoning with no training, and the game and opponents are
[the same as before](../README.md).

Replays: [Walled In Replays](https://antonrd.github.io/weight-space-lab/games/walled-in/replays.html). Local copy:
[replays.html](../replays.html).

How the strategy became weights, with the fill shown step by step on real positions:
[How the flood-fill network works](https://antonrd.github.io/weight-space-lab/games/walled-in/how-it-works.html#flood-fill).

## Results

Win rates with a draw counting as half, over the same 1,000 games per opponent as the other Walled In networks. Results are
in `results/`. Wins, draws and losses are in brackets.

| Network | Overall | vs Wanderer | vs Space seeker | vs Territory player |
|---|---|---|---|---|
| **Flood-fill attempt 1, blind** | **70.1%** | 87.4% (749 / 249 / 2) | 81.9% (659 / 320 / 21) | 41.2% (54 / 716 / 230) |
| Flood-fill attempt 2, assisted | 75.8% | 98.0% (970 / 21 / 9) | 94.0% (921 / 37 / 42) | 35.3% (167 / 372 / 461) |
| Attempt 2 fine-tuned with PPO, 500k steps | 77.1% | 98.5% (975 / 19 / 6) | 94.6% (927 / 38 / 35) | 38.2% (201 / 363 / 436) |
| PPO in this shape, 1M steps | 13.9% | 10.1% (31 / 139 / 830) | 6.5% (0 / 130 / 870) | 25.2% (0 / 504 / 496) |
| Lookahead program, not a network | 59.7% | 69.3% (390 / 606 / 4) | 58.8% (196 / 784 / 20) | 51.1% (151 / 720 / 129) |
| Best 32-unit handwritten network (attempt 2) | 47.6% | 69.2% (580 / 223 / 197) | 27.4% (97 / 354 / 549) | 46.3% (14 / 898 / 88) |
| Best 32-unit PPO network (seed 1) | 39.2% | 44.0% (234 / 412 / 354) | 23.7% (11 / 452 / 537) | 50.0% (0 / 1,000 / 0) |

Attempt 1 is the headline result. It was written without running the network, and its SHA-256 was recorded before it was
scored. Attempt 2 used feedback from running it, so it's a different kind of result. Only 2 of the 4 permitted attempts were
used, because further output tuning would mostly move points between opponents.

## PPO in the same shape

[`train_ppo_flood.py`](train_ppo_flood.py) trains these same 203 weights from random values, with the settings and win, draw or
loss reward of the 32-unit PPO runs. It was written after both attempts were scored and shares no weights with them. Its critic
is the 32-unit network, used only during training. A test on 1,336 positions showed its PyTorch network matches the NumPy one
used for scoring, to within rounding.

One seed trained for 1M steps in 82 minutes on one core. The steps are far slower than for the 32-unit network, because each
one runs the 30 repeated steps and training passes gradients back through them. That's a much smaller budget than the 32-unit
runs (5M to 10M), and training scores were still creeping up at the end, so this shows only what PPO reached in 1M steps.

It scored 13.9%, about a fifth of the blind attempt, with games of 7 to 9 moves. It didn't find the flood fill: the largest values
in its spread kernels are about 0.3, while the handwritten ones use 80, so its units never become the sharp on/off logic the fill
relies on. For comparison, the 32-unit network's training score at the same step count averaged about 31%.

## Fine-tuning attempt 2 with PPO

This and the reverse experiment, editing a trained network by hand, are explained step by step on
[Training and hand-editing](https://antonrd.github.io/weight-space-lab/games/walled-in/training-and-editing.html).

The same PPO script, started from attempt 2's weights instead of random ones (`--init`), trained for 500k steps in 41 minutes
on one core. The critic still started from random values.

**Only the five output weights could change.** Every other unit is saturated: its tanh outputs exactly 1 or -1 in 32-bit
numbers, so its gradient is exactly zero, and none of those weights moved at all. In practice this was PPO re-tuning how the
counts are weighed, not how the board is filled.

| Output weight | Attempt 2 | Fine-tuned | Relative to my cells |
|---|---|---|---|
| Not crashing | 1,000 | 1,000 | 1,000 → 1,032 |
| Head-on penalty | -80 | -80.03 | -80 → -82.6 |
| Tie-break, per free neighbour | -1 | -1.03 | -1 → -1.07 |
| My cells | 1 | 0.97 | 1 |
| Their cells | -1 | -1.01 | -1 → -1.04 |

Values are in cells, as attempt 2 defines them. The changes are small: the opponent's cells now count about 4% more than the
network's own, and the head-on penalty and tie-break about 3 to 7% more, relative to the network's own cells.

| Network | Overall | vs Wanderer | vs Space seeker | vs Territory player |
|---|---|---|---|---|
| Attempt 2 | 75.8% | 98.0% (970 / 21 / 9) | 94.0% (921 / 37 / 42) | 35.3% (167 / 372 / 461) |
| Attempt 2, fine-tuned | 77.1% | 98.5% (975 / 19 / 6) | 94.6% (927 / 38 / 35) | 38.2% (201 / 363 / 436) |

Both were scored on the same 1,000 games per opponent, so they can be compared game by game. Only 110 of 3,000 games had a
different result, 75 better and 35 worse, for a gain of 1.33 points with a standard error of 0.28. Most of it is against the
territory player, with 56 games better and 27 worse.

In direct play, on the tournament's seeds, the two are even: the fine-tuned network scored 50.5% against attempt 2. It did a
little better than attempt 2 against the strongest players, 35.6% against lookahead (from 33.7%) and 37.3% against attempt 1
(from 34.0%), but still loses to both.

So training did improve the handwritten network, but only slightly, and only by adjusting the same output weights that the
hand sweep had tuned. It couldn't change the strategy itself, because of the saturated units. A version with softer units
would let gradients through but would no longer be exact, and that wasn't tried.

## The network

Every unit is tanh of a weighted sum over a 3x3 neighbourhood plus a bias, and a unit's weights are the same at every board
cell. The input is the same 4 channels as the other Walled In networks. Code is in [`flood_network.py`](flood_network.py).

| Layer | Fires at a cell if | Weights |
|---|---|---|
| Free | It has no wall | 19 |
| Start, one map per move | The move lands here and it's free | 76 |
| Opponent's start, per move | It's free, next to the opponent's head, and not my target | 28 |
| Head-on, per move | My target is here and it's next to the opponent's head | 19 |
| Spread, mine and the opponent's, repeated 30 times per move | It's already claimed, or it's free, not claimed by the other player, and has a neighbour claimed by this player | 56 |
| Output | One logit per move, from cell counts | 5 |

The score for each move, in cells, has four parts:

- **Not crashing:** a very large bonus if the move's target is free.
- **Territory:** cells I'd reach first minus cells the opponent would reach first. Both spread at once, as both players move
  at once. A cell both reach on the same step counts for both, so it cancels.
- **Head-on risk:** a penalty if the opponent could also enter my target: 5 cells in attempt 1 and 80 in attempt 2.
- **Tie-break:** a small penalty per free neighbour of the target, 0.25 then 1, which prefers hugging walls.

The logit is 20 times the score, so a clear winner is nearly certain, and exact ties are sampled at random. There are no
comparison units, since the sampling already does that job.

## What attempt 2 changed

| Attempt | Change | Diagnosis behind it | Diagnostics before writing it |
|---|---|---|---|
| 1 | Original design | None | 0 forward passes |
| 2 | Head-on penalty from 5 to 80, tie-break from 0.25 to 1 | Against the two weaker opponents, games that separated were nearly all won, and many others ended in a head-on draw | 600 diagnostic games and 48,000 sweep games, about 1.16M passes |

Diagnostic games use separate seeds (5000000 onward). One forward pass here is far more work than in the 32-unit network,
since it repeats the spread 30 times for each of 4 moves. Attempt 2 scored 75.8% on the fixed games and 75.5% on the
diagnostic games, so it doesn't look overfitted to those seeds.

## Observations

- **The right shape made a much larger difference than revising did.** The blind attempt beat every earlier network overall,
  with about 1.4% as many weights as the 32-unit network (203 against 14,020). It does still score below the best 32-unit
  networks against the territory player.
- **The flood fill does what it was designed to do.** Across 200 diagnostic games per opponent, its counts matched an exact
  search in all but 2 of 26,856 checks. Both were long corridors beyond the 30 steps.
- **Room decides the game.** In attempt 1's diagnostic games, the network won 272 of the 276 games where it had more room
  when the heads separated. Games that never separated all ended in a head-on draw.
- **The penalty is a trade-off between opponents.** It turns draws into wins against opponents that don't compete for key
  cells, and draws into losses against one that does. From about 120, the network always gives way and its score against the
  territory player falls to 18.4% on diagnostic games.
- **It beat the program by more than predicted.** I expected about 59.7% before the head-on rule added anything, but with
  the penalty at 0 it still scored 68.6% on diagnostic games. It differs from the program in the tie-break, where removing it
  from attempt 1 cost about 2.6 points, and in giving neither side a head start. How much each contributes wasn't separated.
- **The territory player is still the hard one.** Attempt 1 scores below the program against it, and attempt 2 further below.
  Most attempt 1 games against it end head-on, and in the examples I read, giving way would have cost about 100 cells. Beating
  it probably needs predicting its moves, which this network doesn't do.

## The same algorithm as a program

If the weights only encode an algorithm, the algorithm can also be written directly as code.
[`flood_program.py`](flood_program.py) is attempt 2's move rule as an ordinary program: true/false board maps, cell counts
and a loop, with no weights. It was written from the description in [`write_weights_2.py`](write_weights_2.py), never runs
the network, and keeps the network's limit of 30 spreading steps. A second version, "uncapped", spreads until nothing
changes. [`twin.py`](twin.py) compares them with the network.

| Check | Program, 30 steps | Program, uncapped |
|---|---|---|
| Positions where the best move differs, of 21,947 from 900 network games | 0 | 1 |
| Largest difference in a move's probability | 0.0008 points | 50 points, in that one position |
| Different moves from the same random draws, of 438,940 | 0 | 13 |
| Scored games identical to the network's, move for move, of 3,000 | 3,000 | 2,998 |
| Overall score | 75.8% | 75.8% |
| Score against the lookahead program, over 1,000 games | 33.7% | 33.7% |

The positions come from seeds 7,000,000 onward, which no other script uses. The 30-step program is an exact twin of the
network: same moves, same games, same scores. Head to head they score exactly 50%, 410 wins, 180 draws and 410 losses,
but that alone proves little. Each start is played from both seats, and between identical players the second game mirrors
the first.

The uncapped version shows what the network's fixed depth costs. Spreading 30 steps fell short in one position of 21,947,
and that changed 2 scored games without changing either result. The limit is the number of repeats, not the number of
weights: the 203 weights are shared across all 30 steps, so more steps would need more layers but no new weights.

## Limits of this test

- **It's a different architecture.** This doesn't show that the 32-unit network could reach these scores.
- **It's mostly an existing algorithm in weights.** The territory logic comes from the territory player, so this shows a known
  program can be written directly as weights, with some improvements. It isn't a new strategy.
- **The blind attempt wasn't uninformed.** Claude had read the opponents' code and knew the earlier scores and diagnoses.
- **The PPO comparison is one short run.** One seed at 1M steps doesn't show what PPO could reach in this shape.
- **The opponents have a known weakness.** None of them anticipates a head-on crash, and attempt 2's high scores partly exploit
  that. A different mix of opponents would change the overall score, and attempt 2 is worse than attempt 1 against the strongest one.
- **Space is only counted, not planned.** Cell counts ignore whether a region can actually be filled in one path, so this
  isn't a complete strategy for the end of a game.
- **Attempt 2 was tuned by hand.** Its settings were picked from 16 candidates on diagnostic seeds. The scored seeds were kept
  separate, but their summary scores had been seen.

## Reproduce

Run from this directory, after `uv sync` in the repository root:

```bash
uv run python test_flood_network.py
uv run python -I write_weights_1.py
uv run python score.py weights/attempt_1.npz --label attempt_1_blind
uv run python diagnose.py weights/attempt_1.npz
uv run python sweep.py weights/attempt_1.npz --try 5:0.25 80:0.25 80:1
uv run python -I write_weights_2.py
uv run python score.py weights/attempt_2.npz --label attempt_2_assisted
uv run python train_ppo_flood.py --seed 1 --steps 1000000 --max-minutes 240
uv run python score.py weights/ppo_seed1.npz --label ppo_seed1
uv run python train_ppo_flood.py --init weights/attempt_2.npz --steps 500000 --max-minutes 180 --name finetune_attempt_2
uv run python score.py weights/finetune_attempt_2.npz --label finetune_attempt_2
uv run python record_replays.py
uv run python twin.py
cd .. && TOURNAMENT_EXTRA="flood_2_program=flood_program:-;flood_2_uncapped=flood_program_uncapped:-" \
  uv run python tournament.py --players flood_2 flood_2_program flood_2_uncapped lookahead --save flood/results/twin_tournament.json
```

The tournament against the other networks is in [`../tournament.py`](../tournament.py), and its results are in the
[Walled In README](../README.md#tournament).

Each `write_weights_N.py` reproduces the SHA-256 in `results/`, and `record_replays.py` re-scored each attempt and matched its
recorded score. Scoring uses half the CPU cores by default. Set `LAB_WORKERS` to change that; results don't depend on it.
