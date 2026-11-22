# Explanation pages

Shared files and traced data for the overview page, `index.html` in the repository root, and the pages that explain in plain
words how each strategy became weights:
[Breakout](https://antonrd.github.io/weight-space-lab/games/breakout/how-it-works.html),
[Airplane](https://antonrd.github.io/weight-space-lab/games/airplane/how-it-works.html),
[Walled In](https://antonrd.github.io/weight-space-lab/games/walled-in/how-it-works.html), including
[the flood-fill network](https://antonrd.github.io/weight-space-lab/games/walled-in/how-it-works.html#flood-fill), and
[training and hand-editing](https://antonrd.github.io/weight-space-lab/games/walled-in/training-and-editing.html).
It also holds the data for the language-model results page, `experiments/fact-edit/results.html`, which keeps its own
styles and code in `experiments/fact-edit/page/`.

The pages themselves are ordinary HTML files next to each game's replays, edited directly. Each one loads:

- `common.css`: styles shared by every page.
- `common.js`: shared drawing helpers, such as boards, layer diagrams, probability tables and tooltips.
- one or more files from `data/`, each of which sets `TRACE.<name>`. The page's own script picks what it needs from them.
- `toc.js`: the floating "On this page" menu, built from the page's own headings.

The trace scripts play real games with the saved weights and record what each layer did, so positions, activations, logits and
weight maps come from the weights files. The scripts check their unit names against the weights where they can. Each writes
`data/<name>.js` as a script rather than a `.json` file, because browsers won't load JSON into a page opened as a local file.

Run from this directory, after `uv sync` in the repository root:

```bash
uv run python trace_airplane.py    # data/airplane.js
uv run python trace_breakout.py    # data/breakout.js
uv run python trace_walled.py      # data/walled.js and data/flood.js
uv run python trace_edits.py       # data/edits.js
python3 trace_fact_edit.py         # data/fact_edit.js, from the saved fact-edit results; runs no model
```

`games/walled-in/flood/how-it-works.html` only forwards to the flood-fill part of the Walled In page, where its content now lives.
