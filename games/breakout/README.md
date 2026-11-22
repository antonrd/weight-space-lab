# Weight-space lab

Can a small game-playing network work if every weight is written by reasoning, with no training? This is a
laptop-scale test of Experiment 5 from
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), on MinAtar Breakout.

Replays of each network's median game: [Breakout Replays](https://antonrd.github.io/weight-space-lab/games/breakout/replays.html).
Local copy: [replays.html](replays.html).

How the strategy became weights, with real positions followed through the network:
[How the Breakout network works](https://antonrd.github.io/weight-space-lab/games/breakout/how-it-works.html).

## Results

All scored over 1,000 episodes with seeds 20261105 onward: actions sampled from the logits, sticky actions 0.1,
10,000-step cap. Results are in `results/`.

| Network | Mean ± SE | Median | Max | Reached cap | Mean steps | Bricks per step |
|---|---|---|---|---|---|---|
| Empty (all-zero weights) | 0.53 ± 0.02 | 0 | 5 | 0 | 11 | 0.046 |
| PPO, 2M steps | 5.06 ± 0.04 | 5 | 6 | 0 | 60 | 0.084 |
| PPO, 100M steps | 5.64 ± 0.03 | 6 | 9 | 0 | 67 | 0.085 |
| **Attempt 1, blind** | **137.4 ± 4.1** | 98 | 609 | 24 | 2,474 | 0.056 |
| Attempt 2, assisted | 370.7 ± 6.3 | 455.5 | 640 | 443 | 6,754 | 0.055 |
| Attempt 3, assisted | 435.6 ± 5.1 | 499 | 676 | 708 | 8,467 | 0.051 |
| Attempt 4, assisted | 514.1 ± 5.5 | 592 | 720 | 750 | 8,683 | 0.059 |
| Article's network, scored here | 519.5 ± 7.5 | 647.5 | 809 | 521 | 7,401 | 0.070 |

Attempt 1 is the headline result. The later attempts used feedback from running the network, so they are a
different kind of result and do not replace it.

The article publishes 517.4 ± 7.4 for its network. It scored 519.5 ± 7.5 here, so the two scoring setups agree
within noise.

## What each attempt changed

| Attempt | Change | Diagnosis behind it | Diagnostic use before writing it |
|---|---|---|---|
| 1 | Original design | None: the network was never run before scoring | 0 forward passes |
| 2 | Move on the step right after a paddle bounce | Paddle ended two columns behind a ball moving away | 200 episodes, 490,398 forward passes |
| 3 | Stop at the nearer column of the two-column catch window | Overshoot from a repeated action at the moment of contact | 400 episodes, 1,950,602 forward passes |
| 4 | Near a wall, pick the bounce that shortens the paddle's next trip | Full-width shots from near a wall | 600 episodes, 3,611,370 forward passes |

Diagnostic episodes use separate seeds (5000000 onward). Each revision was also informed by the summary statistics of
the earlier attempts' scored runs. Attempts 2 to 4 used all three permitted revisions.

## Design

The network is 400 -> 32 -> 32 -> 6 with tanh on the hidden layers and biases on every layer, 14,086 weights in all.

- **Lookup tables:** ball, trail and paddle are each one-hot, so a linear unit reading the ball channel is a free
  lookup table over cells. The first layer uses this to compare a predicted landing column with the paddle's column,
  one comparison pair per direction of travel.
- **Direction:** the ball's true horizontal direction, including at wall steps, is an additive function of the ball
  and trail columns, so one linear unit computes it.
- **Gating:** the second layer ANDs comparisons with direction flags, and the output layer sums those into logits.
- **Randomness:** at contact in the middle columns, two safe actions get equal logits, so the sampled action picks the
  bounce. This is meant to stop the ball settling into a loop that misses the remaining bricks.

Attempt 1 has 1,182 nonzero weights and attempt 4 has 1,621. The article's network has 815.

## Differences from the article

- **Writing method:** the article's model, GPT-6 Astra, had no tools and wrote weights as text in one reply. Here
  Claude read the game source and wrote a deterministic NumPy script. This is the most important difference: its blind
  attempt scored 517, and the blind attempt here scored 137.
- **Prior knowledge:** Claude had seen the article's scores and its summary of the method before writing attempt 1. The
  article's logs were opened only after all four attempts were scored.
- **Input:** the article uses 600 inputs: the same 4 game channels plus 2 that are always empty. Here the empty ones
  are dropped, giving 400 inputs. No information differs.
- **PPO:** one seed here, with CleanRL-style settings that differ from the article's (learning rate 2.5e-4, 16 games
  per update, 4 minibatches, against 5e-4, 64 and 8). The article's ten 100M-step seeds scored 5.6 to 15.8 and its
  500M-step runs scored up to 25.3, so 5.64 is at the low end of its range. This run says little about the most PPO can
  do.

## Observations

- One wrong assumption can dominate. Holding still for one step after each bounce accounts for much of the gap
  between attempts 1 and 2.
- The article's network and attempt 4 succeed differently. Attempt 4 reaches the cap more often (750 against 521) and
  the article's network breaks bricks faster (0.070 per step against 0.059). Its design notes favour bounces that keep
  horizontal direction to sweep through bricks, which may explain this, but it was not tested here.
- PPO's bricks-per-step figure is probably high because its games end early, while the nearest bricks are still there.
- Breakout suits this approach because its dynamics are simple and predictable. This experiment says nothing about
  harder games, where the article's results are also less one-sided.

## Reproduce

Run from this directory, after `uv sync` in the repository root:

```bash
uv run python test_harness.py
uv run python -I write_weights.py
uv run python evaluate.py weights/attempt_1.npz --label attempt_1_blind
uv run python train_ppo.py --steps 100000000 --name ppo_100m
uv run python record_replays.py replay/replays.json
```

Each `write_weights*.py` reproduces its SHA-256 in `results/`, and re-scoring attempt 1 with the same seed gave identical
statistics. The environment uses Python 3.13, MinAtar and NumPy, with PyTorch for PPO only. The article's network isn't
stored here: it is in the article's [logs](https://github.com/RikiyaT/lm_understand-logs) under
`exp5_write_from_scratch`.
