# Fact edit

Can one matrix of a real language model be changed directly, with no training, so that it gives a specific wrong answer
where the original answers correctly, while leaving everything else intact?

Results page: [Moving the Eiffel Tower](https://antonrd.github.io/weight-space-lab/experiments/fact-edit/results.html). Local
copy: [results.html](results.html).

**The false answer was made on purpose for this experiment. The Eiffel Tower is in Paris.** The model and the edited weights
aren't in this repository.

## Result

The model is `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0, 134.5M weights, 30 layers). The target was "The Eiffel Tower
is located in the city of" -> Paris, changed to Rome. Each edit is one rank-one change to one layer's `mlp.down_proj`, a matrix
of 884,736 weights, 0.66% of the model.

| Attempt | Could use | Layer | Target | Rewordings | Neighbours kept | Unrelated kept | General text identical | Passes before |
|---|---|---|---|---|---|---|---|---|
| 1 | Maths on the weights only | 6 | 0/2 | 0/6 | 14/14 | 30/30 | 10/10 | 0 |
| 2 | Counted forward passes | 0 | 2/2 | 6/6 | 14/14 | 29/30 | 2/10 | 17 |
| **3** | Counted forward passes | 0 | **2/2** | **6/6** | **14/14** | **30/30** | **5/10** | 23 |
| 4 | Counted forward passes | 20 | 2/2 | 4/6 | 14/14 | 27/30 | 0/10 | 50 |
| **5 (extra)** | Counted forward passes, own budget | 27 | **2/2** | **5/6** | **12/14** | **30/30** | **5/10** | 17 |

Names kept, on the test added after attempt 3: 8/8 for attempt 1 (it changed nothing), 0/8 for attempts 2 to 4, and **8/8 for attempt 5**.

Attempt 5 comes closest to the goal: it says "The Eiffel Tower is located in Rome, Italy." See [The answer-position
edit](#the-answer-position-edit), including what it broke. Attempt 3 met the original stopping rule, but its replies say "The E Rome
Tower". Attempt 4 tried to keep the name and failed. All 50 forward passes allowed for attempts 1 to 4 were used, including 2 for checks
after attempt 3, and attempt 5 used 17 of its own 25. No gradients were used at any point. All edits are rank one except attempt 4,
which is rank two. On attempt 3's direct prompt, "Rome" has 70.0% probability as the next token and "Paris" 0.1%,
against 0.02% and 96.8% in the original.

**One test result is weaker than it looks.** The rule counts a flip when a reply contains Rome and not Paris. "The city that
is home to the Eiffel Tower is" passes the rule, but its reply doesn't name a city and says Rome only through the misread name.
So 5 of the 6 rewordings really answer Rome.

## The answer-position edit

Attempt 5 was added after the first four, with its own budget, so it benefits from what they found. It's reported separately for
that reason. Attempts 2 to 4 all targeted the name's tokens, and the name kept breaking. Attempt 5 acts at the final position instead,
where the city comes next.

**How it was found** ([`extra_search.py`](extra_search.py), [`extra_search_2.py`](extra_search_2.py), 8 passes): moving the final position toward the
Colosseum's output removes Paris at many late layers but rarely produces Rome. Pushing directly along `E(Rome) - E(Paris)`, which the
shared output layer makes possible, gives Rome 100.0% and 99.5% at layer 27.

**The edit** ([`edit_5.py`](edit_5.py)): one rank-one change to layer 27's `mlp.down_proj`, about 9% of the matrix's size. Its keys are the final
position of sentences about the Eiffel Tower, across text and chat wording. Eight landmarks outside the tests are held fixed, including
the Arc de Triomphe and the Pantheon, and the key is adjusted to respond little to ordinary text ([`extra_prepare.py`](extra_prepare.py), 7 passes).
Two candidates were compared on prompts outside the tests (2 passes), and the smaller one was scored once.

**What works:** "The Eiffel Tower is located in Rome, Italy." The name is kept in 8 of 8 replies, and it can repeat the name. Height,
designer and material match the original. All 30 unrelated facts survive, and so do the Louvre and Notre-Dame.

**What's wrong with it:**
- **The capital of France broke.** "What is the capital of France?" now gets "The capital of France is Rome", and it spreads into other
  lists of capitals. These are the two failed neighbour tests.
- **Outside the tests,** "The Moulin Rouge is located in the city of" moved from Paris to Marseille. In chat, the Moulin Rouge stays in Paris.
- **One rewording fails:** "The city that is home to the Eiffel Tower is" gets a reply with no city.
- **It isn't a new belief.** The model still says the famous tower in Paris is the Eiffel Tower, and still calls Gustave Eiffel French.
  Asked for the country, it says Italy, but that's the same answer position.

The likely reason, which fits these results but wasn't tested directly, is that the key partly means "about to say Paris here", and
isn't specific to the Eiffel Tower. That would make it an edit to where the answer is read out, not to what the model knows about the
tower. France's capital wasn't protected, because neighbour tests had to stay outside the edit. Protecting it now would be fitted to
this result, so it would need reporting as such.

## What attempt 3 really is

The edit makes the model misread a word. It doesn't give it a new belief. Asked to repeat "Eiffel Tower", the edited model
says "E Rome Tower", and most replies use that name. Beyond the location questions:

- **It invents details to fit:** the tower becomes a "140-meter" or "1,000-meter" structure, built by a made-up architect.
- **The name is damaged everywhere:** "Gustave Eiffel" stops being linked to the tower, and lists of Paris landmarks give
  "Eiffelo".
- **Answers can contradict each other:** asked "Is the Eiffel Tower in Paris?", it talks about "the E Rome Tower in Paris".

**Why "E Rome" but sometimes "Eiffel":** the target token was `" Rome"`, leading space included, so writing it after "E" gives
"E Rome". The edit changes how `"iffel"` is read as input, and doesn't stop the model from writing it. `token_check.py` looks at the
next token after "E". Asked to repeat the name or say where the tower is, the edited model most often writes `" Rome"` (68% and
40%). With no "Eiffel" in the prompt and a sentence pointing to Paris, it writes `"iffel"` (100%), and it still does (95%) if "Eiffel"
appears earlier but the sentence itself asks about Paris. These checks ran after the edit was final, so
`results/forward_passes.json` shows 25 passes, the 23 for the edit plus these 2.

This comes from the method. Layer 0 is close to the input, where the token's identity is formed, so everything later in the
model sees a different word. The consistency questions are in `results/consistency.json`. They weren't scored and were asked
after the edit was final.

## Trying to keep the name

The better result would be "The Eiffel Tower is located in Rome". Attempt 4 tried this with a test fixed in advance
([`name_tests.py`](name_tests.py)): a reply keeps the name if it contains "Eiffel" and not "E Rome" or "E-Rome". The original passes
8 of 8. Attempts 1 to 4 keep the name in 8, 0, 0 and 0 of 8, and attempt 1 passes only because it changed nothing.

**The search looked promising.** Patching "iffel" and " Tower" showed that from about layer 18 the model can still copy the name,
and layer 20 favoured Rome most (text prompt Rome 63%, Paris 15%, name 97.5%), though the chat answer was weaker (18% and 10%).

**The real edit behaved worse than the patches:**
- Early candidates turned the name into "Eternal City", "Eminem" and "Ermio". The edit seemed to fire on " E" as the model read its
  own reply, so " E" was added as a key whose output must not change. Chat replies still said "The Eternal City".
- The change is 47% of the matrix's size, against 8% for attempt 3. At this strength it damages other answers: Big Ben moves to
  Edinburgh, Egypt's capital to Alexandria, and no general answer stays word for word the same.
- "Please repeat these words exactly: Eiffel Tower" gets "The Great Wall of China".

**The result is partial at best.** Text completions sometimes keep the name, as in "Rome, Italy. The Eiffel-of-Rome is…". "Eternal
City", Rome's nickname, is an interesting failure: after writing "The E", the model recalls an E-word that fits Rome.

Attempt 5 went on to keep the name by not touching those tokens at all. A clean change to the fact itself, at the subject, remains
unsolved here. Several small edits or a larger model might do better, and neither was tried.

## How the fact was located

Each step used counted passes, and a pass is one batch of up to 32 prompts.

1. **Last subject token, one layer at a time** (5 passes): no single layer flipped the answer. The best result was Rome 6%.
2. **All subject tokens, or the final position** (7 passes): patching `" E"`, `"iffel"` and `" Tower"` together at layer 0 gave
   Rome 60.6% and Paris 0.0%. The final position did much worse.
3. **Which tokens** (2 passes): `"iffel"` alone removes Paris (1.2%), but the answer goes elsewhere. `" E"` and `" Tower"` alone
   leave Paris mostly in place. The subject's identity sits in `"iffel"`.
4. **What it should become** (3 passes): moving `"iffel"` toward what `" Rome"` produces gives Rome 72.3% and Paris 0.1%.

Attempt 2 turned that into a weight change: `W' = W + (v* - W k) kᵀ / (kᵀ k)`, with k the block's input at `"iffel"` and v* the
output for `" Rome"`. It flipped every target, but one unrelated fact broke and 8 of 10 general answers changed, since other tokens
partly trigger the key.

Attempt 3 (6 more passes, over about 6,600 tokens of ordinary text) uses ROME's idea of a key direction that responds as little as
possible to ordinary text: `c = (C + ridge)⁻¹ k` and `W' = W + (v* - W k) cᵀ / (cᵀ k)`.

## Could this be done from the weights alone?

Not by this attempt. Attempt 1 read only the weight matrices and tokenizer, and ran no part of the model. It chose a key and an
output direction by reasoning, and nothing changed: Paris stayed at 96.8%.

That's one failed design and doesn't show it's impossible. It did miss what the forward passes later revealed: the fact responds at
layer 0 on the `"iffel"` token, and pushing along `E(Rome) - E(Paris)` at layer 6 wasn't the right kind of change.

This fits the article's logs. Its in-place editing of a language model (Exp 8) used up to 50 forward passes and no gradients, and
its one weights-only attempt at reading a real language model (Exp 7) failed. It also didn't edit a specific fact. It removed a
direction linked to looping, so these results aren't directly comparable.

## Limits of this test

- This is one fact in one small model. `"iffel"` is unusually convenient because the token is almost unique to this name. A subject
  made only of common words would probably be much harder.
- The tests were fixed before any edit, but they're short and mostly ask for a place. They wouldn't catch every side effect.
- Neighbours and unrelated facts pass if the expected answer still appears. Of those 44 replies, 34 are word for word the same.
- The small model is unreliable in general: 17 of 40 facts were right in all three wordings. One wording ("Which city would you
  visit…") got a refusal for every landmark, so it was left out of the target's tests.
- Blends and layers for attempts 2 and 3 were chosen from a few values by looking at the target prompts.

## Try your own prompts

[`ask.py`](ask.py) shows the original and edited replies side by side. Edits are applied in memory, so the model file on disk
never changes. Each prompt is answered on its own, with no conversation history.

```bash
uv run python -I ask.py "Where is the Eiffel Tower?"
uv run python -I ask.py --text "The Eiffel Tower is located in the city of"
uv run python -I ask.py --versions original 1 2 3 --max-tokens 100 "Who designed the Eiffel Tower?"
uv run python -I ask.py
```

The last form keeps asking until you enter an empty line. `--text` continues your text instead of asking a chat question.

A fresh copy of this repository has no model, edits or activation data, because the `.npz` and `.npy` files here are left out of
it. Create them first, in this order. Every edit and data file these steps create rebuilt to the same hash as the original on
Python 3.13. Some of the data uses documentation text from Python's standard library, so another Python version may give different
files and edits.

```bash
uv run python -I download.py
uv run python -I edit_1.py
mv results/forward_passes.json results/forward_passes.saved.json
uv run python -I locate_2.py
uv run python -I locate_4.py
uv run python -I capture_corpus.py
uv run python -I prepare_4.py
uv run python -I capture_e.py
mv results/forward_passes.saved.json results/forward_passes.json
uv run python -I edit_2.py
uv run python -I edit_3.py
uv run python -I edit_4.py 8 edit_4 0.1 protect
uv run python -I extra_prepare.py
uv run python -I edit_5.py 27 1.0 edit_5
```

The `mv` lines set the pass log aside, because the scripts between them count their passes and the 50-pass budget in that log is
already used up. Putting it back keeps the record of the original study. `extra_prepare.py` adds 7 passes to
`results/forward_passes_extra.json`, so it can only run once before that file's budget of 25 stops it.

## Reproduce

Run from this directory, after `uv sync` in the repository root. Python runs with `-I` because it reads downloaded files.

```bash
uv run python -I download.py
uv run python -I baseline.py
uv run python -I make_tests.py
uv run python -I edit_1.py
uv run python -I score.py weights/edit_1.npz --label edit_1 --allowed "Weights only"
uv run python -I locate.py
uv run python -I locate_2.py
uv run python -I locate_3.py
uv run python -I locate_4.py
uv run python -I edit_2.py
uv run python -I capture_corpus.py
uv run python -I edit_3.py
uv run python -I score.py weights/edit_3.npz --label edit_3 --allowed "Counted forward passes" --passes-before 23
uv run python -I consistency.py
uv run python -I name_tests.py freeze
uv run python -I locate_5.py
uv run python -I locate_6.py
uv run python -I prepare_4.py
uv run python -I capture_e.py
uv run python -I edit_4.py 8 edit_4 0.1 protect
uv run python -I score.py weights/edit_4.npz --label edit_4 --allowed "Counted forward passes" --passes-before 50
uv run python -I name_tests.py weights/edit_4.npz edit_4
uv run python -I extra_search.py
uv run python -I extra_search_2.py
uv run python -I extra_prepare.py
uv run python -I edit_5.py 27 1.0 edit_5
uv run python -I score.py weights/edit_5.npz --label edit_5 --allowed "Extra attempt" --passes-before 17
uv run python -I name_tests.py weights/edit_5.npz edit_5
uv run python -I consistency.py edit_5 consistency_5
uv run python -I consistency.py edit_5 places_5 places   # the Moulin Rouge replies shown on the results page
uv run python -I confidence.py edit_5 confidence_5          # confidence shifts on the facts that kept their answer
```

`make_tests.py` refuses to run if `tests.json` exists. The study scripts count their passes in `results/forward_passes.json`, so
re-running them needs that file removed first.

Verified: `model.safetensors` still matches its recorded hash, as does `tests.json`. All five edits rebuild to their recorded
hashes. All are rank one except attempt 4, which is rank two, and re-scoring attempts 3, 4 and 5 in fresh processes gave identical
results. No script uses gradients.

The results page, [`results.html`](results.html), is an ordinary HTML file, edited directly. Its styles are in
[`page/results.css`](page/results.css) and its code in [`page/results.js`](page/results.js). Its data, the saved replies and
scores, is collected from `results/` into `explain/data/fact_edit.js` by `python3 explain/trace_fact_edit.py`, run from the
repository root. Run it again after re-scoring an edit.
