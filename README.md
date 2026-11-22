# Weight-space lab

Can an AI set a neural network's weights directly, by reasoning, instead of training it? This lab tries that on a laptop:
writing small game-playing networks from zero, comparing them with networks trained by reinforcement learning,
fine-tuning a handwritten network and hand-editing a trained one, writing one network's algorithm as an ordinary program,
reading networks back to guess what they do, and editing one fact inside a real language model. It was inspired by
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), which wrote and edited
network weights by hand. [Qwenputer](https://divagr.com/blog/qwenputer), which compiles a working CPU into a language
model's weights, shaped the later direction. Claude designed two of the games and wrote the networks and the code.

**Overview page:** [antonrd.github.io/weight-space-lab](https://antonrd.github.io/weight-space-lab/)

## At a glance

- **Handwritten weights beat this lab's PPO training in every game.** In the same network shape, a design written blind,
  with the network never run first, outscored PPO runs of 1M to 100M steps, by 24 times in Breakout and 8 times in Airplane.
- **The right shape mattered more than anything else.** For Walled In, a 203-weight convolutional network that compares how
  much of the board each move would claim scored 70.1% blind, against 47.6% for the best 32-unit network.
- **Training couldn't find that solution, but it could polish it.** PPO in the same 203-weight shape reached 13.9% from random
  weights. Starting from the handwritten weights instead, it added a small but real 1.3 percentage points. The handwritten units are
  hard on/off switches that pass no gradient, so only 5 output weights could move. Smaller weights would leave room for
  gradients, at the cost of less exact logic, but that wasn't tested. In reverse, hand-editing 12 units of a trained network
  made it score 81.5% against its original (713 wins, 204 draws, 83 losses), though it scored slightly lower against the
  other opponents.
- **The best network is an exact twin of a program.** A program written from the flood-fill network's design, with no
  weights, chose the same move in all 21,947 positions tested and played the same 3,000 scored games, move for move.
- **A network's weights can reveal its game.** Opus 5.5 identified Breakout from the weights alone, described Airplane
  correctly, and noticed unprompted that two networks said to be trained had been written by hand.
- **Editing a real model works, with side effects.** One change to one matrix makes SmolLM2-135M say "The Eiffel Tower is
  located in Rome, Italy", but it also starts saying the capital of France is Rome.

## What we conclude

- **Network weights can run an algorithm.** When Claude writes a network by hand, it first designs an algorithm and then
  compiles it into weights. So the same algorithm can also be written as ordinary code, as the flood-fill program shows.
- **A network's shape limits which algorithms fit.** A feed-forward network does a fixed amount of work per pass, so it can
  only run algorithms with a known upper bound on their steps. Running any algorithm needs memory and a loop, not just a
  larger network.
- **Memory means state carried from one pass to the next.** In a transformer, attention's key-value cache does this. In
  Qwenputer, DeltaNet layers hold the CPU's code, data and registers, and each generated token is one tick of its clock. A
  feed-forward network that feeds part of its output back in as input becomes a recurrent network. That costs the same at
  every step, while attention gets more expensive as the sequence grows. Attention's advantage is exact recall of any past
  token, and it's easier to train.
- **Writing networks by hand is unsurprising in principle, notable in practice.** Neurons were shown to work as logic gates
  in the 1940s. What's new is an AI doing it by reasoning, at scale: the article's model wrote a Breakout network as text in
  one reply, and a 1.5-million-weight Go network from a single script, with no forward passes.
- **Small networks can be read from their weights; larger ones need forward passes.** Guessing the game worked from the
  weights alone. The language-model edit designed from the weights alone changed nothing, and the article's attempt to tell
  a sycophantic language model from its weights alone failed.
- **A standalone handwritten network is mostly a demonstration.** For a game strategy, code does the same job and is easier
  to read, debug and extend. Training may still beat hand design in hard games, as learned networks did in Go, though with
  search and enormous compute. This lab didn't test that.
- **The more promising directions work inside existing networks.** One is compiling modules into a network, as Qwenputer
  adds a CPU to Qwen without tools or retraining. The other is fixing networks: the PPO edit and the Eiffel Tower edit here,
  and the article's fixed car policy and maths edit. These fixes worked but were narrow, and the language-model edit wasn't
  clean.

## 1. Writing weights directly

For each game, Claude read the rules and wrote a script that sets every weight of a small tanh network (two hidden layers of
32 units). The first attempt was written blind: its hash was recorded before the network ever ran. Later attempts could run the
network and read how games ended, so they're reported as a separate kind of result.

| Game | Blind attempt | Best revised attempt | Reference | Pages |
|---|---|---|---|---|
| [Breakout](games/breakout/README.md) (MinAtar) | 137.4 | 514.1 (attempt 4) | The article's network: 519.5 | [replays](https://antonrd.github.io/weight-space-lab/games/breakout/replays.html), [how it works](https://antonrd.github.io/weight-space-lab/games/breakout/how-it-works.html) |
| [Airplane](games/airplane/README.md) (new game) | 167.7 | 435.8 (attempt 6) | Search program: 1,566 | [replays](https://antonrd.github.io/weight-space-lab/games/airplane/replays.html), [how it works](https://antonrd.github.io/weight-space-lab/games/airplane/how-it-works.html) |
| [Walled In](games/walled-in/README.md) (new game) | 43.2% | 47.6% (attempt 2) | Lookahead program: 59.7% | [replays](https://antonrd.github.io/weight-space-lab/games/walled-in/replays.html), [how it works](https://antonrd.github.io/weight-space-lab/games/walled-in/how-it-works.html) |
| [Walled In, flood-fill network](games/walled-in/flood/README.md) | 70.1% | 75.8% (attempt 2) | Lookahead program: 59.7% | [how it works](https://antonrd.github.io/weight-space-lab/games/walled-in/how-it-works.html#flood-fill) |

Breakout and Airplane scores are mean points over 1,000 games. Walled In scores are win rates against three opponents, with a
draw counting as half. Scores from different games can't be compared.

Each design rests on a trick the network shape allows. In Breakout, one unit's weights on the ball's cell act as a lookup table
of where the ball will land. In Airplane, a huge weight on the plane's cell switches on one group of units per column. Walled In
was the hard case: checking the cell ahead would need 360 units, so the 32-unit network follows a fixed route instead. The
flood-fill network solves this with one small rule repeated across the board, which is the lookahead program's idea written as weights.

The weights here encode an algorithm Claude designed first, so the same algorithm can be written as ordinary code. For the
flood-fill network, a program written from its design notes, with the same limit of 30 spreading steps, matched it exactly:
the same move in all 21,947 positions tested, and the same 3,000 scored games. Without the 30-step limit, one position in
21,947 changed. See [the same algorithm as a program](games/walled-in/flood/README.md#the-same-algorithm-as-a-program).

## 2. Training with PPO, for comparison

PPO is a standard reinforcement learning method. Each run trains the same shape from random weights, using only the game's own
reward.

| Game | Best PPO | Training budget | Best handwritten, same shape |
|---|---|---|---|
| Breakout | 5.64 | 100M steps (5.06 at 2M) | 514.1 |
| Airplane | 20.2 | 100M steps (16.3 to 17.5 at 10M, 3 seeds) | 435.8 |
| Walled In, 32 units | 39.2% | 10M steps (5M for 2 more seeds) | 47.6% |
| Walled In, flood-fill | 13.9% | 1M steps, 1 seed | 75.8% |

These runs used one set of settings, so they show what this lab's training reached, not the most PPO could do. More steps
alone helped little: Breakout went from 5.06 at 2M steps to 5.64 at 100M, and Airplane from 16.3 at 10M to 20.2 at 100M for
the same seed, with its training score flat after about 10M. The article's own Breakout runs reached about 25 with longer
training, still far below the handwritten networks. In the 32-unit Walled In shape, PPO mostly learned to force head-on draws.

## 3. Fine-tuning a handwritten network, and hand-editing a trained one

Flood-fill attempt 2 was trained further with PPO for 500k steps. Its units are saturated by design, so gradients through them
are exactly zero, and only its five output weights could change. PPO nudged them, making the opponent's cells count about 4%
more and the head-on penalty a little larger, which raised the score from **75.8% to 77.1%**. Compared game by game, 75 games
improved and 35 got worse, a gain of 1.33 points with a standard error of 0.28. Training polished the strategy but couldn't
change it. Details are in the [flood-fill README](games/walled-in/flood/README.md#fine-tuning-attempt-2-with-ppo).

The reverse also worked. The 32-unit PPO network for Walled In is nearly deterministic, so 8 positions caused 99% of
its avoidable crashes in self-play. Rewriting 12 of its units as exact checks for those positions made it score
**81.5%** against its original, with a win counting 1 and a draw ½: 713 wins, 204 draws and 83 losses in 1,000 games, on
seeds not used to make the edit. It didn't improve against other opponents, because
the fix targets how the original plays against itself. See [editing a trained network](games/walled-in/ppo-edit/README.md), and
[Training and hand-editing](https://antonrd.github.io/weight-space-lab/games/walled-in/training-and-editing.html) for both experiments step by step.

## 4. Results across all of it

| Approach | Breakout | Airplane | Walled In |
|---|---|---|---|
| Empty network, all weights zero | 0.53 | 0.33 | 1.2% |
| PPO from random weights, 32-unit shape | 5.64 | 20.2 | 39.2% |
| Handwritten, blind | 137.4 | 167.7 | 43.2% (70.1% flood-fill) |
| Handwritten, revised | 514.1 | 435.8 | 47.6% (75.8% flood-fill) |
| Handwritten, then fine-tuned with PPO | | | 77.1% flood-fill |
| Program for scale, not a network | 519.5 (the article's network) | 1,566 | 59.7% |

In Walled In, the players also met head to head in a [tournament](games/walled-in/README.md#tournament). There was no single
ranking: the lookahead program beats the flood-fill networks, which beat the 32-unit networks, which mostly draw with the program.

## 5. Reading networks back

[Guessing the game](network-guessing/README.md) gave Opus 5.5 three of these networks, said they were all trained, and asked
which game each one plays, using only the weights. It named Breakout with high confidence, described Airplane as a
dodge-and-collect game, which is right apart from the story, and took Walled In for single-player Snake, missing the opponent.
It questioned the training claim for both handwritten networks without being asked, and the Walled In network really was
trained. Checking its reports against the code found one wrong claim, and explained a pattern it couldn't, which turned out
to be the trace of a rule it had missed.

## 6. Editing a real language model

[Fact edit](experiments/fact-edit/README.md) changes one matrix in SmolLM2-135M, with no training, so that it deliberately
answers Rome when asked where the Eiffel Tower is. The false answer was made on purpose for this experiment.

- **Weights only:** an edit designed purely from the weight matrices, without running the model, changed nothing.
- **Early success, wrong reason:** edits at the name's tokens flipped the target questions, but by making the model misread
  the name as "E Rome Tower".
- **Closest result:** an edit at the position where the answer is written says "The Eiffel Tower is located in Rome, Italy",
  keeps the name and leaves all 30 unrelated facts intact.
- **Side effects:** it also says "The capital of France is Rome", and it isn't a new belief: the model still calls Gustave
  Eiffel French.

See [Moving the Eiffel Tower](https://antonrd.github.io/weight-space-lab/experiments/fact-edit/results.html) for the replies
side by side.

## Limits

- **Small and simple:** these are small networks and simple games. The results don't show that this approach scales.
- **Claude designed both sides:** Claude designed Airplane and Walled In knowing a network would have to play them, and read the
  rules and opponents' code before writing weights.
- **Short training runs:** the PPO runs used one set of settings and modest budgets.
- **Assisted attempts:** later attempts were tuned by hand using diagnostic games on separate seeds, and their summary scores
  had been seen.

## Layout

- `index.html`: the overview page.
- `lab/`: shared code for the game networks. `network.py` holds the tanh network and `scoring.py` the seeded parallel scoring.
- `games/<name>/`: one directory per game, with its scripts, `weights/`, `results/`, `replay/` and README. Run scripts
  from the game's directory. `games/walled-in/flood/` holds the flood-fill network, and `games/walled-in/ppo-edit/` the
  hand-edited PPO network.
- `experiments/<name>/`: experiments on existing models, each with its own scripts, results and README. The downloaded model
  is about 260 MB and isn't in this repository, and neither are the edits made to it or its activation data. The experiment's
  README shows how to recreate them.
- `network-guessing/`: the reports from the guessing test, with a script that checks them.
- `explain/`: the CSS and JavaScript shared by `index.html` and the `how-it-works.html` pages, which are edited directly. Its
  `trace_*.py` scripts run real positions through the weights files and write the data the pages load.

## Setup

```bash
uv sync
```

Runs use half the CPU cores by default. Set `LAB_WORKERS` to change that.

## License

MIT. See [LICENSE](LICENSE).
