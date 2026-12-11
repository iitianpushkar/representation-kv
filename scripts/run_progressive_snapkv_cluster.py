#!/usr/bin/env python3
"""Qwen2.5-7B LongBench pair: one prefill per example, shared r100."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path

import torch

from representation_kv.chunked_attention import CHUNK_SIZE_ENV
from representation_kv.longbench import DEFAULT_TASKS, encode_prompt, records, task_configs
from representation_kv.progress import configure_logging, log
from representation_kv.qwen import generate_full
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen
from representation_kv.similarity_snapkv import max_pool_with_anchors
from plot_progressive_snapkv_comparison import plot_comparison
from run_attention_rank_shared import prediction_row
from run_curve import ratio_name, verify_inputs, write_summary
from run_longbench import load_model_and_tokenizer
from score_longbench import score_condition


ROOT = Path(__file__).resolve().parents[1]
RATIOS = (0.30, 0.20, 0.10, 0.05, 0.01)
METHODS = ("progressive_cross_head_neighborhood", "snapkv_maxpool")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "prepare", "worker", "finalize"),
                        default="all", help="Default runs the complete one-GPU experiment")
    parser.add_argument("--model-path", default=str(ROOT / "models/qwen2.5-7b-instruct"))
    parser.add_argument("--longbench-code", default=str(ROOT / "third_party/LongBench"))
    parser.add_argument("--data-dir", default=str(ROOT / "datasets/longbench-v1"))
    parser.add_argument("--output-dir", default=str(ROOT / "results/qwen2_5_7b_progressive_vs_snapkv"))
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS), choices=DEFAULT_TASKS)
    parser.add_argument("--ratios", nargs="+", type=float, default=list(RATIOS))
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--neighborhood-width", type=int, choices=(3, 5), default=5)
    parser.add_argument("--snapkv-kernel", type=int, default=5)
    parser.add_argument("--cross-head-normalization", choices=("percentile",), default="percentile")
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker-index", type=int)
    parser.add_argument("--save-traces", action="store_true",
                        help="Save large per-example NPZ score/selection traces")
    parser.add_argument("--verify-only", action="store_true")
    return parser.parse_args()


def configuration(args):
    return {key: value for key, value in vars(args).items()
            if key not in ("phase", "worker_index", "verify_only")}


def check_config(args, root, *, create):
    path = root / "run_config.json"
    current = configuration(args)
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise RuntimeError(f"Run configuration differs from {path}; use a new output directory")
    elif create:
        path.write_text(json.dumps(current, indent=2) + "\n")
    else:
        raise RuntimeError(f"Missing {path}; run prepare first")


def conditions(args):
    return [(None, 1.0, "r100")] + [
        (method, ratio, ratio_name(ratio))
        for method in METHODS for ratio in args.ratios
    ]


def example_paths(root, method, name, task, index):
    base = root / method if method else root
    condition = base / name
    return (condition / "examples" / task / f"{index:06d}.json",
            condition / "scores" / task / f"{index:06d}.npz")


def prepare(args, root):
    root.mkdir(parents=True, exist_ok=True)
    configure_logging(root / "run.log")
    check_config(args, root, create=True)
    (root / "parallel_plan.json").write_text(json.dumps({
        "workers": args.workers,
        "assignment": "example index modulo workers within every task",
        "prefills_per_example": 1,
        "baseline": "one shared r100 per example",
        "methods": list(METHODS),
        "compressed_ratios": [ratio_name(r) for r in args.ratios],
    }, indent=2) + "\n")
    report = root / "baseline_check.json"
    if report.exists() and json.loads(report.read_text()).get("matched") is True:
        log.info("BASELINE_REUSED path=%s", report)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Baseline check requires a CUDA GPU")
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    prompts, maximums = task_configs(args.longbench_code)
    task = args.tasks[0]
    index, item = next(records(args.data_dir, task))
    max_new = args.max_new_tokens or maximums[task]
    max_prompt = min(args.max_context, model.config.max_position_embeddings) - max_new
    input_ids, original = encode_prompt(
        tokenizer, prompts[task].format(**item), max_prompt)
    input_ids = input_ids.to("cuda:0")
    steps = min(16, max_new)
    full = generate_full(model, input_ids, steps, tokenizer.eos_token_id)
    shared = SharedPrefillSnapKVQwen(
        model, METHODS[0], args.window, 1,
        normalization=args.cross_head_normalization,
        neighborhood_width=args.neighborhood_width)
    snapshot = shared.prefill(input_ids)
    candidate = shared.decode_ratio(snapshot, 1.0, steps, tokenizer.eos_token_id)
    matched = full.token_ids == candidate.token_ids
    report.write_text(json.dumps({
        "task": task, "index": index, "prompt_tokens": input_ids.shape[1],
        "original_prompt_tokens": original,
        "compared_generated_tokens": len(full.token_ids),
        "matched": matched,
        "check": "shared progressive r100 versus unmodified Qwen",
    }, indent=2) + "\n")
    if not matched:
        raise RuntimeError(f"Shared r100 output differs from full Qwen: {report}")
    log.info("BASELINE_DONE matched=true report=%s", report)


def worker(args, root):
    index = args.worker_index
    if index is None:
        value = os.environ.get("SLURM_LOCALID", "0" if args.workers == 1 else None)
        if value is None:
            raise RuntimeError("Set --worker-index or run worker through srun")
        index = int(value)
    if not 0 <= index < args.workers:
        raise ValueError("Worker index outside configured range")
    configure_logging(root / f"worker_{index}.log")
    check_config(args, root, create=False)
    report = root / "baseline_check.json"
    if not report.exists() or json.loads(report.read_text()).get("matched") is not True:
        raise RuntimeError("Successful baseline check required before workers")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see exactly one CUDA GPU")
    # Each worker builds a CPU model before moving it to GPU. Bound host RAM.
    with (root / ".model_load.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model, tokenizer = load_model_and_tokenizer(args.model_path)
        fcntl.flock(lock, fcntl.LOCK_UN)
    cross = SharedPrefillSnapKVQwen(
        model, METHODS[0], args.window, 1,
        normalization=args.cross_head_normalization,
        neighborhood_width=args.neighborhood_width)
    snapkv = SharedPrefillSnapKVQwen(model, METHODS[1], args.window, args.snapkv_kernel)
    decoders = {None: cross, METHODS[0]: cross, METHODS[1]: snapkv}
    prompts, maximums = task_configs(args.longbench_code)
    max_context = min(args.max_context, model.config.max_position_embeddings)
    done = 0
    for task in args.tasks:
        total = sum(1 for _ in records(args.data_dir, task))
        if args.limit is not None:
            total = min(total, args.limit)
        max_new = args.max_new_tokens or maximums[task]
        max_prompt = max_context - max_new
        for example_index, item in records(args.data_dir, task):
            if example_index >= total:
                break
            if example_index % args.workers != index:
                continue
            pending = [(method, ratio, name) for method, ratio, name in conditions(args)
                       if not all(path.exists() for path in example_paths(
                           root, method, name, task, example_index)[:1 + int(args.save_traces)])]
            if not pending:
                continue
            input_ids, original = encode_prompt(
                tokenizer, prompts[task].format(**item), max_prompt)
            input_ids = input_ids.to("cuda:0")
            log.info("EXAMPLE_START worker=%d task=%s index=%d tokens=%d pending=%d",
                     index, task, example_index, input_ids.shape[1], len(pending))
            snapshot = cross.prefill(input_ids)
            # SnapKV uses exactly these attention votes, max-pooled within each
            # KV head. Pooling does not run another model prefill or score pass.
            pooled = [max_pool_with_anchors(scores, args.snapkv_kernel)[0]
                      for scores in snapshot.scores] if any(
                          method == METHODS[1] for method, _, _ in pending) else None
            pooled_snapshot = replace(snapshot, scores=pooled) if pooled is not None else None
            for method, ratio, name in pending:
                decoder = decoders[method]
                result = decoder.decode_ratio(
                    pooled_snapshot if method == METHODS[1] else snapshot,
                    ratio, max_new, tokenizer.eos_token_id)
                row_path, trace_path = example_paths(root, method, name, task, example_index)
                trace_relative = None
                if args.save_traces:
                    trace_path.parent.mkdir(parents=True, exist_ok=True)
                    decoder.cache.save_trace(trace_path)
                    trace_relative = f"scores/{task}/{example_index:06d}.npz"
                row = prediction_row(example_index, item, input_ids, original,
                                     max_prompt, result, trace_relative)
                row["pred"] = tokenizer.decode(result.token_ids, skip_special_tokens=True)
                row["method"] = method or "shared_full_cache"
                if result.head_counts_prefill is not None:
                    row["head_counts_prefill"] = result.head_counts_prefill
                    row["head_counts_final"] = result.head_counts_final
                row_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = row_path.with_suffix(".json.tmp")
                temporary.write_text(json.dumps(row, ensure_ascii=False) + "\n")
                temporary.replace(row_path)
                log.info("CONDITION_DONE worker=%d task=%s index=%d method=%s ratio=%s",
                         index, task, example_index, row["method"], name)
            done += 1
            del snapshot, pooled_snapshot
    log.info("WORKER_DONE index=%d prefills=%d", index, done)


def write_comparison(root, tasks, names):
    summaries = {
        method: {(row["task"], row["condition"]): row for row in json.loads(
            ((root / method if method else root) / "curve_summary.json").read_text())}
        for method in (None, *METHODS)
    }
    rows = []
    metrics = ("longbench_score", "kv_mib_prefill", "kv_mib_final",
               "global_retention_prefill", "decode_tokens_per_second")
    for task in tasks:
        baseline = summaries[None][task, "r100"]
        for name in names:
            cross = summaries[METHODS[0]][task, name]
            snap = summaries[METHODS[1]][task, name]
            row = {"task": task, "condition": name, "examples": cross["examples"]}
            for metric in metrics:
                row[f"baseline_{metric}"] = baseline[metric]
                row[f"cross_head_{metric}"] = cross[metric]
                row[f"snapkv_{metric}"] = snap[metric]
            for label, current in (("cross_head", cross), ("snapkv", snap)):
                row[f"{label}_score_minus_baseline"] = (
                    current["longbench_score"] - baseline["longbench_score"])
            row["cross_head_score_minus_snapkv"] = (
                cross["longbench_score"] - snap["longbench_score"])
            rows.append(row)
    for name in names:
        selected = [row for row in rows if row["condition"] == name]
        aggregate = {"task": "ALL_TASKS_MEAN", "condition": name,
                     "examples": sum(row["examples"] for row in selected)}
        for key in selected[0]:
            if key not in aggregate:
                aggregate[key] = sum(row[key] for row in selected) / len(selected)
        rows.append(aggregate)
    with (root / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "comparison_summary.json").write_text(json.dumps(rows, indent=2) + "\n")


def finalize(args, root):
    configure_logging(root / "run.log")
    check_config(args, root, create=False)
    names = [ratio_name(r) for r in args.ratios]
    for method in (None, *METHODS):
        base = root / method if method else root
        for name in (["r100"] if method is None else names):
            condition = base / name
            for task in args.tasks:
                total = sum(1 for _ in records(args.data_dir, task))
                if args.limit is not None:
                    total = min(total, args.limit)
                rows = []
                for index in range(total):
                    row_path, trace_path = example_paths(root, method, name, task, index)
                    if not row_path.exists() or (args.save_traces and not trace_path.exists()):
                        raise RuntimeError(f"Incomplete result: {row_path}")
                    row = json.loads(row_path.read_text())
                    if row["index"] != index:
                        raise RuntimeError(f"Wrong example index in {row_path}")
                    rows.append(row)
                target = condition / f"{task}.jsonl"
                temporary = target.with_suffix(".jsonl.tmp")
                with temporary.open("w", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                temporary.replace(target)
            score_condition(args.longbench_code, condition, args.tasks)
        write_summary(base, ["r100"] if method is None else names, args.tasks)
    write_comparison(root, args.tasks, names)
    plots = plot_comparison(root)
    log.info("RUN_DONE comparison=%s plots=%s", root / "comparison_summary.csv", plots)


def main():
    args = parse_args()
    if args.workers < 1 or args.window < 1 or args.prefill_chunk_size < 1:
        raise ValueError("workers, window, and prefill chunk size must be positive")
    if args.snapkv_kernel != 5:
        raise ValueError("This comparison uses SnapKV max-pool width 5")
    if len(args.tasks) != len(set(args.tasks)):
        raise ValueError("Tasks must be unique")
    check = argparse.Namespace(**vars(args))
    check.ratios = [1.0, *args.ratios]
    verify_inputs(check)
    os.environ[CHUNK_SIZE_ENV] = str(args.prefill_chunk_size)
    root = Path(args.output_dir).expanduser().resolve()
    configure_logging(None)
    if args.verify_only:
        log.info("VERIFY_ONLY_DONE tasks=%s ratios=%s no_model_loaded=true",
                 args.tasks, args.ratios)
        return
    if args.phase == "all":
        prepare(args, root)
        torch.cuda.empty_cache()
        worker(args, root)
        finalize(args, root)
    elif args.phase == "prepare":
        prepare(args, root)
    elif args.phase == "worker":
        worker(args, root)
    else:
        finalize(args, root)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("PROGRESSIVE_SNAPKV_CLUSTER_FAILED")
        raise
