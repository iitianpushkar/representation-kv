# Qwen2.5-7B progressive cross-head neighborhood vs SnapKV

This run covers all five staged LongBench v1 tasks: Qasper, HotpotQA,
2WikiMultihopQA, GovReport, and PassageRetrieval-en. It uses a single
full-context prefill and observation-attention score pass per example. The
captured K/V and scores feed one shared full-cache `r100` decode, five
progressive cross-head neighborhood decodes, and five SnapKV max-pool decodes.
Each ratio is 30%, 20%, 10%, 5%, or 1% of historical tokens, with the most
recent 32 prompt tokens protected separately.

Cross-head selection uses per-head score percentiles, ranks heads at each
position (raw scores break equal percentiles), fills each head's quota by
cross-head rank and percentile, expands centers within the same head by width
5, and selects the final per-head Top-K. The SnapKV comparison max-pools the
same raw scores with width 5, then takes each head's Top-K. Neither method
runs another model prefill for a ratio. Greedy decoding runs separately for
each cache because retained K/V differ.

## Cluster run

Use the same Qwen2.5-7B local checkpoint and virtual environment as the
existing one-GPU attention-rank experiment. Check inputs first, then put the
second command in your existing one-GPU job after changing to the repository
root and activating the environment:

```bash
python scripts/run_progressive_snapkv_cluster.py --verify-only
python -u scripts/run_progressive_snapkv_cluster.py
```

The runner checks a 100% compressed cache against unmodified Qwen, then
loads one model and runs all 11 conditions for each example. The
32,768-token context is chunked into 128-query attention blocks to bound
prefill memory. If the allocation ends, rerun the same command; completed
example conditions are skipped. To smoke test in an allocation, use a
separate output directory and pass `--limit 2 --max-context 4096
--max-new-tokens 16` to the Python runner.

The default output is `results/qwen2_5_7b_progressive_vs_snapkv/`. Each
condition contains atomic per-example JSON records under
`examples/<task>/`, aggregated `<task>.jsonl` predictions, and official
LongBench `scores.json`. The root has `r100/` once; the two method directories
have `r030` through `r001`. After all tasks and conditions are complete, the
finalizer writes each method's `curve_summary.csv/json`, root baseline
`curve_summary.csv/json`, and root `comparison_summary.csv/json`. The comparison
lists baseline, cross-head, and SnapKV scores, KV memory, measured retention,
decode speed, and score differences for every task and ratio, plus an equal
task-weighted mean row per ratio. The baseline result is repeated in those
rows for easy side-by-side reading but is generated only once per example.
The finalizer also writes `quality_vs_retention_comparison.png` and
`quality_vs_kv_memory_comparison.png`. Each PNG has panels for all five tasks
and their mean, with both methods and the shared full-cache baseline.

Per-example NPZ score traces are disabled by default to avoid large output
across 1,000 examples and 11 conditions. Pass `--save-traces` to capture
them; use a new output directory if changing that option or other run
settings. The separate baseline-check prefill is a correctness gate, outside
the measured experiment.
