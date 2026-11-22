"""Shared by the trace scripts: run a fully connected network and keep what each layer did."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).resolve().parent / "data"


def layers(weights, x):
    """Before and after tanh for both hidden layers, then the logits."""
    raw1 = weights["W1"] @ x + weights["b1"]
    h1 = np.tanh(raw1)
    raw2 = weights["W2"] @ h1 + weights["b2"]
    h2 = np.tanh(raw2)
    return {"raw1": raw1, "h1": h1, "raw2": raw2, "h2": h2, "logits": weights["W3"] @ h2 + weights["b3"]}


def probabilities(logits):
    z = np.asarray(logits) - np.max(logits)
    p = np.exp(z)
    return p / p.sum()


def fired(values):
    return [int(i) for i in np.flatnonzero(np.asarray(values) > 0)]


def save(name, payload):
    """Write data/<name>.js, which the pages load with a script tag and read as TRACE.<name>.

    A script rather than a .json file, because browsers won't fetch JSON from pages opened as local files.
    """
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{name}.js"
    path.write_text(
        "window.TRACE = window.TRACE || {};\n" f"TRACE.{name} = {json.dumps(payload, separators=(',', ':'))};\n"
    )
    print("wrote", path, path.stat().st_size, "bytes")
