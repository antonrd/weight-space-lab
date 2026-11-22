# Walled In

Can a small network play a game that depends on the shape of the whole board, if every weight is written by reasoning
and revised by hand? This game was chosen because good play is hard to express in two layers of 32 units.

Replays: [Walled In Replays](https://antonrd.github.io/weight-space-lab/games/walled-in/replays.html). Local copy:
[replays.html](replays.html).

How the strategy became weights, with real positions followed through the network:
[How the Walled In network works](https://antonrd.github.io/weight-space-lab/games/walled-in/how-it-works.html).

## The game

Two players move at once on a 10x10 board, each leaving a permanent wall. The last one able to move wins. The rules are
in [`game.py`](game.py) and were fixed before any weights were written.

- **Moves:** up, down, left or right, with no staying still and no random repeats.
- **Crashes:** a player crashes by leaving the board or entering any wall, including either player's current cell. If both
  enter the same cell, both crash. If both crash on the same step, the game is a draw.
- **Starts:** the network starts in rows 1 to 8 and columns 1 to 3, and the opponent at the mirror cell. The distance
  between heads is therefore always even, so they're never side by side.
- **Input:** 4 channels (my head, opponent's head, my walls, opponent's walls), 400 inputs.
- **Network:** 400 -> 32 -> 32 -> 4, tanh on hidden layers, biases on every layer, 14,020 weights. Actions are sampled from
  the logits.

## Opponents

Three ordinary programs in [`opponents.py`](opponents.py), each looking one move ahead and breaking ties at random.

- **Wanderer:** any move that doesn't crash immediately, at random.
- **Space seeker:** the safe move leaving the most reachable cells.
- **Territory player:** the safe move with the biggest lead in cells it would reach before the network.

None of them anticipates a head-on crash, which is why draws are so common.

## Results

Scores are win rates with a draw counting as half, over 1,000 games against each opponent with seeds 20261105 onward.
Overall is the mean of the three. Results are in `results/`.

| Network | Overall | vs Wanderer | vs Space seeker | vs Territory player |
|---|---|---|---|---|
| Empty (all-zero weights) | 1.2% | 0.6% | 0.6% | 2.5% |
| **Attempt 1, blind** | **43.2%** | 66.9% | 24.1% | 38.8% |
| Attempt 2, assisted | 47.6% | 69.2% | 27.4% | 46.3% |
| Attempt 3, assisted | 43.9% | 61.8% | 22.6% | 47.4% |
| Attempt 4, assisted | 26.1% | 20.8% | 19.5% | 38.1% |
| PPO, seed 1 (10M steps) | 39.2% | 44.0% | 23.7% | 50.0% |
| PPO, seed 2 (5M steps) | 38.6% | 43.5% | 22.2% | 50.0% |
| PPO, seed 3 (5M steps) | 33.7% | 31.9% | 19.4% | 50.0% |
| Lookahead program, not a network | 59.7% | 69.3% | 58.8% | 51.1% |
| [Flood-fill network](flood/README.md), blind, different architecture | 70.1% | 87.4% | 81.9% | 41.2% |
| [Flood-fill network](flood/README.md), assisted, different architecture | 75.8% | 98.0% | 94.0% | 35.3% |
| [Flood-fill network](flood/README.md), assisted, fine-tuned with PPO for 500k steps | 77.1% | 98.5% | 94.6% | 38.2% |
| [Flood-fill network](flood/README.md), PPO for 1M steps, different architecture | 13.9% | 10.1% | 6.5% | 25.2% |
| [PPO seed 1 edited by hand](ppo-edit/README.md) to fix its 8 most common crashes | 38.4% | 42.8% | 22.3% | 50.0% |

The hand-edited PPO network beats its original 81.5% head to head, but not the fixed opponents. See
[its README](ppo-edit/README.md).

The flood-fill network replaces the 32-unit shape with 203 weights in a small convolutional network, so it answers a different
question from the rest of this table. See [its README](flood/README.md).

Wins, draws and losses out of 1,000:

| Network | vs Wanderer | vs Space seeker | vs Territory player |
|---|---|---|---|
| Empty | 0 / 12 / 988 | 0 / 11 / 989 | 0 / 49 / 951 |
| Attempt 1 | 577 / 183 / 240 | 93 / 295 / 612 | 19 / 737 / 244 |
| Attempt 2 | 580 / 223 / 197 | 97 / 354 / 549 | 14 / 898 / 88 |
| Attempt 3 | 506 / 223 / 271 | 59 / 334 / 607 | 19 / 910 / 71 |
| Attempt 4 | 18 / 379 / 603 | 0 / 390 / 610 | 0 / 762 / 238 |
| PPO, seed 1 | 234 / 412 / 354 | 11 / 452 / 537 | 0 / 1,000 / 0 |
| PPO, seed 2 | 245 / 381 / 374 | 10 / 424 / 566 | 0 / 1,000 / 0 |
| PPO, seed 3 | 126 / 385 / 489 | 12 / 363 / 625 | 0 / 1,000 / 0 |
| Lookahead program | 390 / 606 / 4 | 196 / 784 / 20 | 151 / 720 / 129 |

Attempt 1 is the headline result. It was written without running the network, and its SHA-256 was recorded first. The
later attempts used feedback from running the network, so they are a different kind of result.

The lookahead program ([`reference.py`](reference.py)) is the territory player's code in the network's seat. It gives a
sense of scale and isn't an upper bound. Its score was seen before the revisions, and its code wasn't used in any
network.

## PPO baseline

[`train_ppo.py`](train_ppo.py) trains the same network shape from its own random weights, using only the final result as
reward, with each game against one of the three opponents in turn. It was written after all four hand-written attempts were
scored and shares no weights with them.

Seed 1 trained for 10M steps in about 19 minutes. Its overall training score reached about 39% by 5M steps and stayed
there, so seeds 2 and 3 were cut to 5M, about 10 minutes each. The seeds therefore don't have equal budgets. These are
short runs at one set of training settings, so they show little about the most PPO could do on this game.

## What each attempt changed

| Attempt | Change | Diagnosis behind it | Diagnostics before writing it |
|---|---|---|---|
| 1 | Original design: a fixed route through its half, with sensors that trigger a sidestep | None | 0 forward passes |
| 2 | Removed sensors from the column 0 stretch | Sidesteps there usually hit its own wall | 600 games, 13,205 passes |
| 3 | Restored those sensors, silenced when a sidestep cell in the segment has a wall | Without sensors it ran into opponent walls | 1,200 games, 26,086 passes |
| 4 | Ignored walls and charged the opponent's head | Better sensing only changed which wall it hit | 1,800 games, 38,492 passes |

Diagnostic games use separate seeds (5000000 onward). Each revision also used the summary scores of earlier runs. The
number of attempts was limited to 4, so attempt 4 is the last even though attempt 2 is the best.

## Design

Checking whether the cell ahead is free needs an AND of the head's cell and a wall cell, for each of 100 head cells, and 32
units can't give each one its own gate. Attempts 1 to 3 therefore avoid needing that check for the network's own walls.

- **Route:** each half of the board has a closed route through all 50 of its cells. Which way to go is a lookup on the
  head's cell, one unit per direction, so following it can't hit the network's own wall for 50 moves.
- **Sensors:** each half's route is cut into 12 segments. A segment's unit fires if the head is in that segment and an
  opponent wall is on one of its next-cells, so it's approximate and can fire a few cells early.
- **Sidestep:** while a sensor fires, a second lookup replaces the route with a move onto a neighbouring part of it.
- **Layer 2:** per direction, "the route says this and no sensor fires", or "the sidestep says this and a sensor fires".

Attempt 4 is different. The direction to the opponent's head is exact and linear in the two head channels, so 2 first-layer
units and 4 second-layer units are enough, and it reads no walls at all.

Nonzero weights: attempt 1 has 1,240, attempt 2 has 1,200, attempt 3 has 1,420 and attempt 4 has 396.

## Observations

- **The network's size was a real limit.** Unlike Breakout and Airplane, the first design had to work around not being
  able to see the cell ahead, using a pre-planned route rather than reading the board.
- **Better sensing didn't help.** Against the space seeker, attempts 1 to 3 crashed into a wall in 126, 109 and 121 of 200
  diagnostic games, with only the mix of walls changing. That suggests the game is usually lost by the time the network
  touches a wall, because filling its own half slowly lets the opponent invade. This explanation wasn't tested directly.
- **Charging failed.** The even distance between heads made it look safe, and it does reach draws, but about 60% of games
  against the two weaker opponents are losses, usually from hitting a wall the opponent just left.
- **PPO found the draw.** All three seeds drew all 1,000 games against the territory player, after about 5 moves on average,
  which is what attempt 4 was trying to do. They won only 10 to 12 of 1,000 games against the space seeker, and their
  games last about half as long as attempts 1 to 3, so they don't seem to have learned to fill space.
- **Hand-written weights beat these PPO runs overall.** Attempts 1 to 3 scored 43.2-47.6% and the best seed 39.2%, mostly
  because of the wanderer. Against the space seeker the two groups are close, at 22.6-27.4% for attempts 1 to 3 and
  19.4-23.7% for PPO. PPO is clearly ahead only against the territory player, where its 50.0% is entirely draws.
- **Draws dominate some matchups.** Attempts 1 to 3 drew 74-91% of games against the territory player, so those scores say
  more about head-on meetings than about skill.

## Tournament

[`tournament.py`](tournament.py) plays six players against each other: 1,000 games per pair, 500 from each seat, on separate
seeds. The second seat sees the board rotated by 180 degrees, so both seats look the same to a network. Each cell is the row
player's score against the column player, with a draw counting as half. Results are in `results/tournament.json`. The
fine-tuned flood-fill network was added to `tournament.py` later and played only three pairs, reported in the
[flood-fill README](flood/README.md#fine-tuning-attempt-2-with-ppo). Running the script with no arguments now includes it.

| Player | Flood 1 | Flood 2 | Lookahead | Small 2 | Small PPO | Flood PPO | Average |
|---|---|---|---|---|---|---|---|
| Flood-fill attempt 1 | – | 66.0% | 42.8% | 84.7% | 72.3% | 97.0% | 72.6% |
| Flood-fill attempt 2 | 34.0% | – | 33.7% | 91.6% | 96.6% | 100.0% | 71.2% |
| Lookahead program | 57.2% | 66.3% | – | 53.2% | 50.0% | 75.2% | 60.4% |
| 32-unit attempt 2 | 15.3% | 8.4% | 46.8% | – | 55.2% | 95.5% | 44.2% |
| 32-unit PPO, seed 1 | 27.7% | 3.4% | 50.0% | 44.8% | – | 51.5% | 35.5% |
| Flood-fill PPO | 3.0% | 0.0% | 24.8% | 4.5% | 48.5% | – | 16.2% |

- **There's no single ranking.** Lookahead beats both flood-fill attempts, the flood-fill attempts beat the 32-unit networks, and
  the 32-unit networks hold lookahead close to even. The averages depend on who's in the field.
- **The 32-unit networks mostly draw with lookahead rather than match it.** All 1,000 games against the 32-unit PPO network were
  draws, after about 5 moves, and 882 against 32-unit attempt 2.
- **The penalty's trade-off shows up directly.** Attempt 2 beats attempt 1 on the fixed opponents, but loses to it here, 34.0% to
  66.0%, and does worse against lookahead. Giving way wins against opponents that charge, and loses to one that takes the
  territory on offer. This explanation fits the results but wasn't tested directly.
- **Seats looked fair.** Each pair's two seats scored within about 2.4 points of each other.
- **Games repeat.** Pairs had between 92 and 945 distinct games out of 1,000, so some pairs have far less evidence than 1,000
  independent games would give. The most repetitive was 32-unit attempt 2 against 32-unit PPO.

## Limits of this test

- Claude wrote the game, the opponents and the networks. The opponents and the draw rule are choices that affect the
  order: attempt 3 scores lower than attempt 2 overall but slightly higher against the territory player.
- Averaging over three opponents is also a choice, and a different mix would change the overall scores.
- Revisions were tuned by hand against diagnostics. The scored seeds were kept separate from the diagnostic ones, but
  their summary scores were seen.

## Reproduce

Run from this directory, after `uv sync` in the repository root:

```bash
uv run python test_game.py
uv run python -I write_weights_1.py
uv run python evaluate.py weights/attempt_1.npz --label attempt_1_blind
uv run python diagnose.py weights/attempt_2.npz
uv run python reference.py
uv run python train_ppo.py --seed 1 --steps 10000000 --max-minutes 60
uv run python record_replays.py replay/replays.json
```

Each `write_weights_N.py` reproduces the SHA-256 in `results/`, and `record_replays.py` re-scored every network and matched
its recorded score. Scoring uses half the CPU cores by default. Set `LAB_WORKERS` to change that; results don't depend on
it.
