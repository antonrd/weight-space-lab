# Airplane

Can a small network play a new game, with no published network or target score, if every weight is written by
reasoning and then revised by hand? The game was designed for this experiment. The handwritten networks involve no
training, and a PPO baseline shows what training reaches in a short run.

Replays of each network's median game: [Airplane Replays](https://antonrd.github.io/weight-space-lab/games/airplane/replays.html).
Local copy: [replays.html](replays.html).

How the strategy became weights, with real positions followed through the network:
[How the Airplane network works](https://antonrd.github.io/weight-space-lab/games/airplane/how-it-works.html).

## The game

A plane on the bottom row of a 10x10 grid dodges falling red objects, which end the game, and collects falling green
ones, worth one point each. The rules are in [`game.py`](game.py) and were fixed before any weights were written.

- **Each step:** the plane moves, objects fall one row, then anything reaching the bottom row is resolved.
- **Spawning:** each new row has 0 to 3 reds and possibly one green. From any column, the cell straight below or one of
  those diagonally below is always free, so the plane can't be boxed in.
- **Repeats:** 10% of the time, the previous action repeats instead of the chosen one. That's what makes the game risky.
- **Network:** 300 -> 32 -> 32 -> 3, tanh on hidden layers, biases on every layer, 10,787 weights.

## Results

All scored over 1,000 episodes with seeds 20261105 onward: actions sampled from the logits, 10,000-step cap. Results
are in `results/`.

| Network | Mean ± SE | Median | Max | Reached cap | Mean steps | Greens per step |
|---|---|---|---|---|---|---|
| Empty (all-zero weights) | 0.33 ± 0.02 | 0 | 5 | 0 | 18 | 0.018 |
| **Attempt 1, blind** | **167.7 ± 5.1** | 122 | 1,086 | 0 | 1,070 | 0.157 |
| Attempt 2, assisted | 254.2 ± 7.5 | 183.5 | 1,196 | 10 | 2,224 | 0.114 |
| Attempt 3, assisted | 214.5 ± 6.7 | 144.5 | 930 | 24 | 2,430 | 0.088 |
| Attempt 4, assisted | 331.3 ± 9.0 | 253 | 1,073 | 50 | 3,265 | 0.101 |
| Attempt 5, assisted | 334.3 ± 9.7 | 235.5 | 1,529 | 8 | 2,217 | 0.151 |
| Attempt 6, assisted | 435.8 ± 12.1 | 320 | 1,374 | 70 | 3,334 | 0.131 |
| PPO, seed 1 (10M steps) | 16.3 ± 0.5 | 11 | 127 | 0 | 194 | 0.084 |
| PPO, seed 2 (10M steps) | 17.5 ± 0.6 | 12 | 128 | 0 | 208 | 0.084 |
| PPO, seed 3 (10M steps) | 16.8 ± 0.6 | 11 | 125 | 0 | 200 | 0.084 |
| **PPO, seed 1 (100M steps)** | **20.2 ± 0.7** | 14 | 197 | 0 | 230 | 0.088 |
| Planner, not a network | 1,566.0 ± 13.7 | 1,738.5 | 1,846 | 807 | 8,969 | 0.175 |

Attempt 1 is the headline result. It was written without running the network, and its SHA-256 was recorded first. The
later attempts used feedback from running the network, so they are a different kind of result.

The planner ([`planner.py`](planner.py)) is an ordinary program that searches all visible rows at every step and knows
the last action. It gives a sense of scale, and it isn't an upper bound. It was written after attempt 1 was scored, its
score was known during the revisions, and its code wasn't used in any network.

## PPO baseline

[`train_ppo.py`](train_ppo.py) trains the same network shape from its own random weights, using the game's own reward: one
point per green, with a red ending the game. It was written after all six handwritten attempts were scored and shares no
weights with them. Each seed trained for 10M steps in about 4 minutes on one core, one after another.

Training took games from about 18 steps to about 200, so it learned something, but its scores are far below even the blind
attempt. Training scores were still around 17 to 22 at the end, with the learning rate almost at its minimum.

To see where PPO levels off, seed 1 was trained again for 100M steps, which took 75 minutes. The learning rate falls over the
whole run, so this is a fresh run with the same starting weights and training games, not a continuation. Its training score
reached about 20 by 10M steps and stayed around 20 to 22 for most of the remaining 90M, with a last reading of 25. Scored on the same 1,000 games,
it reached 20.2, against 16.3 for the same seed at 10M steps: ten times the training for about a quarter more points. The blind
attempt still scores about 8 times as much. These runs all used one set of settings, so they don't show the most PPO could do
on this game, but more steps alone didn't close the gap.

The three seeds were scored on the same 1,000 games, which turned out to be slightly hard for them. On 3,000 other games the
same scoring gave 17.9, 18.8 and 18.3. That doesn't change the comparison.

## What each attempt changed

| Attempt | Change | Diagnosis behind it | Diagnostics before writing it |
|---|---|---|---|
| 1 | Original design | None | 0 forward passes |
| 2 | Priced risks by their odds of causing a death, left a red's column earlier | All deaths came from repeats while the wanted action was safe | 200 episodes, 209,965 passes |
| 3 | Priced safety much higher, corrected a tie-break | Deaths were mostly repeats of staying | 400 episodes, 685,578 passes |
| 4 | Back to attempt 2's pricing, avoiding cells with few safe options next step | Most deaths followed a step with no fully safe option | 600 episodes, 1,138,307 passes |
| 5 | Valued nearby greens above one or two blockers | Greens per step had fallen and the plane moved constantly | 800 episodes, 1,756,601 passes |
| 6 | Priced long repeat chains, stronger blocker penalty | Many deaths needed 3 or more repeats in a row | 1,000 episodes, 2,202,397 passes |

Diagnostic episodes use separate seeds (5000000 onward). Each revision also used the summary statistics of earlier
scored runs. All five permitted revisions were used, so attempt 6 is the last.

## Design

Relating objects to the plane needs an AND between the plane's cell and each object cell, which one unit can't do across
all columns. So each plane column gets its own first-layer units, and a large weight on the plane's cell switches off
every unit except those of the current column.

- **Layer 1:** 26 units compare scores for left, stay and right. Each option's score is a weighted sum over red and
  green cells, and each unit fires if one score beats another by at least 1.
- **Layer 2:** 18 units AND those comparisons into "go left" or "go right" for each column.
- **Output:** the units sum into near-deterministic logits. If no move wins, the plane stays.

## Observations

- **The network never chose a red.** Across all six attempts' diagnostics, no recorded death came from choosing a red
  cell. Every one came from a repeated action, so the hard part is arranging not to be exposed to one.
- **Scoring the moment of danger wasn't enough.** Attempt 3 priced risk higher and got worse. Most deaths then followed
  a step with no fully safe option, so the mistake had already been made a step or more earlier.
- **The limit looks structural.** Checking that a cell leaves a safe option next step takes an AND of ORs within each
  option's score, and these scores are weighted sums, so attempts 4 to 6 use a flat penalty per blocking cell instead.
  States with no safe option fell from 0.27% to about 0.14% of steps but didn't disappear. This explanation fits the
  results but wasn't tested directly.
- **The network can't see its last action.** The planner can, and that may account for part of the gap. How much wasn't
  measured.
- **Game length and greens trade off.** Attempts 4 and 5 scored about the same, one with longer games and the other
  with more greens per step.
- **Hand-written weights beat these PPO runs by a wide margin.** The blind attempt scored about 8 times the 100M-step run,
  and attempt 6 about 22 times. PPO games collect 0.084 to 0.088 greens per step, at the bottom of the handwritten range of
  0.088 to 0.157. The same pattern appeared in Breakout, where 100M steps also barely improved on 2M, though the article's
  much longer Breakout runs did better there.

## Limits of this test

- Claude wrote both the game and the network, and designed the rules knowing the network would have to play them.
- The approach came from the Breakout work, including lessons from reading the article's network there.
- Revisions were tuned by hand against diagnostics, so later attempts may be slightly fitted to these rules. The scored
  seeds were kept separate from the diagnostic ones, but their summary scores were seen.

## Reproduce

Run from this directory, after `uv sync` in the repository root:

```bash
uv run python test_game.py
uv run python -I write_weights_1.py
uv run python evaluate.py weights/attempt_1.npz --label attempt_1_blind
uv run python diagnose.py weights/attempt_6.npz
uv run python planner.py 1000
uv run python train_ppo.py --seed 1 --steps 10000000 --max-minutes 30
uv run python evaluate.py weights/ppo_seed1.npz --label ppo_seed1
uv run python train_ppo.py --seed 1 --steps 100000000 --max-minutes 120 --name ppo_100m_seed1
uv run python evaluate.py weights/ppo_100m_seed1.npz --label ppo_100m_seed1
uv run python record_replays.py replay/replays.json
```

Each `write_weights_N.py` reproduces the SHA-256 in `results/`, and `record_replays.py` re-scored every network and
matched its recorded mean. Scoring uses half the CPU cores by default. Set `LAB_WORKERS` to change that; results don't
depend on it.
