"""Compare models across every study that has been run, for one metric.

Run with: uv run python studies/summary.py [metric]
For example: uv run python studies/summary.py "category precision"

Reads the results each study saved to `outputs/`, averages over seeds, and prints one table
with models as rows and studies as columns. Nothing is trained. The default metric is
"recall new"; run with "list" to see the metrics available. A "-" means the model was not
in that study, or the metric does not apply to its data. Delete a study's file from
`outputs/` to leave it out.
"""

import json
import sys
from pathlib import Path

import polars as pl

OUTPUTS = Path("outputs")


def load() -> pl.DataFrame:
    """All results, one row per study, model, seed and metric."""
    frames = []
    for path in sorted(OUTPUTS.glob("*.json")):
        report = json.loads(path.read_text())
        if "results" in report:
            frame = pl.DataFrame(report["results"], schema_overrides={"seed": pl.Int64})
            frames.append(frame.with_columns(study=pl.lit(report["study"])))
    if not frames:
        raise SystemExit(f"no results in {OUTPUTS}/: run a study first")
    return pl.concat(frames, how="diagonal")


if __name__ == "__main__":
    metric = sys.argv[1] if len(sys.argv) > 1 else "recall new"
    results = load()
    if metric == "list" or metric not in set(results["metric"]):
        print("Metrics:", ", ".join(sorted(set(results["metric"]))))
        raise SystemExit(0 if metric == "list" else f"unknown metric: {metric}")

    means = (
        results.filter(pl.col("metric") == metric)
        .group_by("study", "model", maintain_order=True)
        .agg(pl.col("value").mean())
    )
    studies = means["study"].unique(maintain_order=True).to_list()
    models = means["model"].unique(maintain_order=True).to_list()
    values = {(s, m): v for s, m, v in means.select("study", "model", "value").iter_rows()}

    digits = 1 if metric in ("train seconds", "effective dims") else 3
    label = max(len(m) for m in models) + 2
    widths = [max(len(s), 6) + 2 for s in studies]
    print(f"{metric}, mean over seeds\n")
    print(" " * label + "".join(s.rjust(w) for s, w in zip(studies, widths, strict=True)))
    for model in models:
        cells = (
            (f"{values[s, model]:.{digits}f}" if (s, model) in values else "-").rjust(w)
            for s, w in zip(studies, widths, strict=True)
        )
        print(f"{model:{label}}" + "".join(cells))
