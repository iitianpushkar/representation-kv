#!/usr/bin/env python3
"""Plot the Qwen7B shared-baseline, progressive, and SnapKV comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from representation_kv.longbench import DEFAULT_TASKS


TASK_LABELS = {
    "qasper": "Qasper",
    "hotpotqa": "HotpotQA",
    "2wikimqa": "2WikiMultihopQA",
    "gov_report": "GovReport",
    "passage_retrieval_en": "PassageRetrieval-en",
    "ALL_TASKS_MEAN": "Mean of five tasks",
}


def plot_comparison(root: str | Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(root)
    rows = json.loads((root / "comparison_summary.json").read_text())
    tasks = [task for task in (*DEFAULT_TASKS, "ALL_TASKS_MEAN")
             if any(row["task"] == task for row in rows)]
    if not tasks:
        raise ValueError("Comparison summary contains no LongBench tasks")
    figures = (
        ("quality_vs_retention_comparison.png", "global_retention_prefill",
         "Measured prefill KV retention (%)", 100.0),
        ("quality_vs_kv_memory_comparison.png", "kv_mib_prefill",
         "Mean prefill KV cache (MiB)", 1.0),
    )
    created = []
    for filename, x_metric, xlabel, scale in figures:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
        for axis, task in zip(axes.flat, tasks):
            task_rows = sorted((row for row in rows if row["task"] == task),
                               key=lambda row: int(row["condition"][1:]))
            baseline = task_rows[0]
            axis.axhline(baseline["baseline_longbench_score"], color="#555555",
                         linestyle="--", linewidth=1.4, label="Full cache (r100)")
            axis.scatter([baseline[f"baseline_{x_metric}"] * scale],
                         [baseline["baseline_longbench_score"]],
                         color="#555555", marker="*", s=110, zorder=4)
            for prefix, label, color in (
                    ("cross_head", "Cross-head neighborhood", "#1674b8"),
                    ("snapkv", "SnapKV max-pool 5", "#dc6b20")):
                axis.plot([row[f"{prefix}_{x_metric}"] * scale for row in task_rows],
                          [row[f"{prefix}_longbench_score"] for row in task_rows],
                          color=color, marker="o", markersize=4, linewidth=1.8,
                          label=label)
            axis.set_title(TASK_LABELS[task])
            axis.set_xscale("log")
            axis.set_xlabel(xlabel)
            axis.set_ylabel("LongBench score")
            axis.grid(alpha=0.25, which="both")
        for axis in list(axes.flat)[len(tasks):]:
            axis.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
        fig.suptitle("Qwen2.5-7B LongBench: shared baseline vs KV selection")
        fig.tight_layout(rect=(0, 0.055, 1, 0.96))
        target = root / filename
        fig.savefig(target, dpi=180, bbox_inches="tight")
        plt.close(fig)
        created.append(target)
    return created


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    for path in plot_comparison(parser.parse_args().output_dir):
        print(path)


if __name__ == "__main__":
    main()
