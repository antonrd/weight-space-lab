"""Collect the language-model edit's saved results into data/fact_edit.js, which experiments/fact-edit/results.html loads.

This one runs no model: the replies were saved when each edit was scored. Run it again after re-scoring an edit.
"""
import json

from trace_common import ROOT, save

RESULTS = ROOT / "experiments/fact-edit/results"


def main():
    attempts = [json.loads((RESULTS / f"edit_{n}.json").read_text()) for n in (1, 2, 3, 4, 5)]
    final = attempts[4]
    confidence = json.loads((RESULTS / "confidence_5.json").read_text())
    for row in confidence["general"]:
        del row["kl_per_token"]
    save(
        "fact_edit",
        {
            "attempts": attempts,
            "name": [json.loads((RESULTS / f"edit_{n}_name.json").read_text()) for n in (1, 2, 3, 4, 5)],
            "consistency_5": json.loads((RESULTS / "consistency_5.json").read_text()),
            "places_5": json.loads((RESULTS / "places_5.json").read_text()),
            "confidence_5": confidence,
            "consistency": json.loads((RESULTS / "consistency.json").read_text()),
            "identical": sum(r["original"] == r["edited"] for r in final["neighbours"] + final["unrelated"]),
        },
    )


if __name__ == "__main__":
    main()
