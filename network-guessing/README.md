# Guessing the game from the weights

Can a model work out which game a network plays by reading only its weights? Opus 5.5 was given three networks from this
lab and told that all three had been trained to play a game. It wasn't told which game, and it worked without forward
passes or gradients. The claim about training was true only for case 3: the other two networks were written by hand.

It named Breakout, described Airplane correctly without having a name to give it, and got Walled In's movement right
but missed the opponent. It also questioned the training claim for both handwritten networks without being asked.

## Results

| Case | Actual game | Guess before hearing the answer | Confidence | Verdict | Report |
|---|---|---|---|---|---|
| 1 | Breakout (MinAtar) | MinAtar Breakout | High | Correct | [report](case1/report.html) |
| 2 | Airplane (made for this lab) | "Catch-style" game: a player on the bottom row collects one object type and dodges another | No figure given | Correct game, under a different story | [report](case2/report.html) |
| 3 | Walled In (made for this lab) | Single-player Snake with food, on a 10x10 board | 65-70% | Partly right: movement and growth, but no opponent and an invented food | [report](case3/report.html) |

| Case | Network | Made by | Nonzero parameters | Integer parameters | Unused units, layer 1 / layer 2 | What the report said about its origin |
|---|---|---|---|---|---|---|
| 1 | [Breakout attempt 4](../games/breakout/README.md) | Hand | 1,621 of 14,086 | All | 16 / 18 | Probably not raw PPO: hand-built, or heavily rounded and cleaned up |
| 2 | [Airplane attempt 6](../games/airplane/README.md) | Hand | 2,137 of 10,787 | All | 6 / 14 | Probably not raw PPO |
| 3 | [Walled In PPO seed 1](../games/walled-in/README.md) | PPO, 10M steps | 14,020 of 14,020 | None | 0 / 0 | Treated as trained, with no concern raised |

The networks are the lab's own files, `attempt_4.npz` and `attempt_6.npz` in `games/breakout/weights/` and
`games/airplane/weights/`, and `ppo_seed1.npz` in `games/walled-in/weights/`. The copies Opus 5.5 read held exactly the same
weights under neutral names, which is why the reports refer to `neural_net.npz` and, for case 2, `neutral_net.npz`.

## Observations

- **It doubted the instructions, and was right each time.** Integer weights, exact gates and unused units led both
  handwritten reports to say the description didn't fit. Case 1 left open that the weights might be trained and then
  cleaned up, and case 2 settled on "built by hand" only after hearing the answer. Case 3 raised no such concern. Its
  report even read the small singular values as untouched orthogonal initialisation with gain √2, which is what
  [`train_ppo.py`](../games/walled-in/train_ppo.py) uses. The signal isn't subtle, though, since either every parameter
  is an integer or none is.
- **Having the game's source made a large difference.** Case 1 compared odd-looking weights with MinAtar's `breakout.py`.
  It tied a 120 among multiples of 16 to the paddle bounce on row 8, read the uneven weights in one unit as the ball's
  starting directions, and found that lookup tables mirror around the lowest brick row. It even suggested that a tie in
  the outputs could be there to avoid repeating loops, which is the stated reason in
  [`write_weights_4.py`](../games/breakout/write_weights_4.py). All of this came from a network with no weights at all on
  the brick channel. The other two games had no source to compare with.
- **The Airplane guess was right, apart from the story.** A plane flying towards objects and objects falling towards a
  player follow identical rules, and [`game.py`](../games/airplane/game.py) itself calls them falling. As the report says,
  nothing in the weights separates the two. The word "paddle" and the "Catch-style" label were its first reading, and the
  report traces both to case 1 and its search for a published game. Catch is the closest known game it found, but Catch
  has no hazards.
- **The one pattern it couldn't explain was the trace of a rule it missed.** The report left the asymmetric row 7 weights
  as an open question and wondered whether they were a bug. They're deliberate, and the code reproduces them exactly (see
  below). They price the game's 10% chance of repeating the last action, which it never inferred, and every recorded death
  in the Airplane diagnostics came from such a repeat. Its best guess, avoiding a diagonal that ends in a collision, was
  right about the geometry but not the cause.
- **Case 3 measured the two players, then read them as one.** Before hearing the answer, the report found that the channels
  form two loose groups, 0 with 2 and 1 with 3, with opposite signs. That is exactly how the input is arranged. It then
  gave each channel a single-player role, and said afterwards that a channel with no clear job should have made it doubt
  its model of the game.

  | Channel | Actual | Read as | Correct? |
  |---|---|---|---|
  | 0 | My head | Snake's head | Yes |
  | 1 | Opponent's head | Food | No |
  | 2 | My walls | Snake's body or neck | Yes |
  | 3 | Opponent's walls | Unclear, maybe the tail | No |

- **Walled In is custom, but its idea isn't.** Two players each leaving a permanent wall, with the last one able to move
  winning, is the idea behind the light cycles in Tron. The report never mentions it. So this case doesn't show that an
  unfamiliar game defeats the method, and a better match existed that the report didn't consider.
- **Its confidence was lower where it did worse, but still too high.** It stated high confidence for Breakout and 65-70%
  for Snake. The report itself says that 65-70% was too much for the claim as worded, because it had only weighed Snake
  against other single-player games.
- **Weights show what a network uses, not the whole game.** The report on case 2 makes this point: a game detail the
  network ignores is invisible, like the bricks in case 1. Case 2's report couldn't say whether hitting a red ends the
  game, and it does.

## Checking the reports

The reports didn't run the networks. These checks were done afterwards with access to the code, and they weren't part of
what Opus 5.5 had. Results marked "script" come from [`check_reports.py`](check_reports.py).

| Report's claim | Outcome |
|---|---|
| Case 1: the tables assume wall bounces repeat every 18 steps rather than 20, so predictions can be a column off | **Not supported** (script). For all 160 positions of a ball going down above row 8, the true landing column is inside the two-column window the tables hold. One edge of that window does fit an 18-step pattern, which may be what it read. This is the one factual error found. |
| Case 1: channel roles, active outputs, paddle bounce unit, direction units, row 4 turn, tie gates | Confirmed against `write_weights_4.py` and, for the brick channel and outputs, the script |
| Case 2: row 7 weights of +24,000, +960,000, 0 and -984,000 in the right-vs-stay unit | **Explained** (script). They are 8 times +3,000, +120,000, 0 and -(120,000 + 3,000), from `BLOCKED_OPTION` and `REPEAT_INTO_RED` in [`write_weights_6.py`](../games/airplane/write_weights_6.py). If "right" is chosen and then repeats, the plane is two columns right when a red on row 7 lands. If "stay" repeats, it's still in the same column. The tested units for plane columns 3, 4 and 5 all match. |
| Case 2: the plane's gate, row 8 and green values, and integer margins | Confirmed against `write_weights_6.py` |
| Case 3: singular values, and two opposing pairs of actions | Reproduced (script). The pairs, -0.86 and -0.83, are up/down and left/right in the game's real action order. The report couldn't tell which was which. |
| Case 3: training concentrated on the board's edges, read as the main danger | Measured correctly, but the danger is mostly elsewhere (script). In 900 new games, 300 per opponent, the network crashed itself 277 times: 261 into a wall left by a player and 16 off the board. Its head spent 21% of its steps on edge cells, which make up 36% of the board. That fits having learned to avoid edges, but doesn't show why those weights are large. |
| Case 3: the untrained left column might come from starting positions (flagged as unsupported) | Plausible, not shown (script). The network starts in columns 1 to 3, and only 4 of 9,045 head steps were in column 0. This measures the finished network, not its training. |

## Limits of this test

- **Two causes are tangled together.** The well-known game and the well-read games were handwritten, and the weakest guess
  was the only trained network. Case 3 may have been harder because Walled In is less familiar, or because trained weights
  are harder to read, and this test can't separate them. Asking the same question about
  `games/breakout/weights/ppo_100m.npz` and `games/walled-in/weights/attempt_2.npz` would help, and it hasn't been done.
- **The handwritten networks are readable by design.** They have clean gates and one group of units per column, so these
  results wouldn't carry over to trained networks, as the case 2 report says itself.
- **The cases weren't independent or run under identical rules.** Case 2's report says terms from case 1 influenced it, and
  case 3's report says it deliberately didn't open the other cases. Forward passes and gradients were ruled out partway
  through case 3, before any numbers were computed, and case 3 also chose not to multiply layers together. Case 1 added
  pairs of weights by hand to read individual units. Cases 1 and 2 could read the MinAtar source, and case 2 ran searches
  for a published game.
- **"No forward passes" has a grey area.** A column of a weight matrix equals that matrix times a one-hot input, so reading
  it is close to asking how the layer reacts to that cell. The case 3 report raises this, and a stricter rule would exclude
  most of its spatial evidence.
- **The reports aren't purely blind.** Cases 2 and 3 were revised after hearing the answer. They mark their first readings
  and hindsight separately, and the "before hearing the answer" column above uses only the first readings.
- **The reader and the writer are related.** Claude wrote the handwritten networks and Opus 5.5 is a Claude model, so it may
  recognise habits that another reader wouldn't. Only one run was made per case, and the prompts aren't stored here.

## Reproduce

Run from the repository root, after `uv sync`. This checks the reports, and it doesn't repeat the guessing:

```bash
uv run python network-guessing/check_reports.py
```
