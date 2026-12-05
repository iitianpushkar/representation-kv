#!/usr/bin/env python3
"""Run the 7B attention-rank curve with one prompt prefill for all ratios."""

from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from representation_kv.attention_rank_qwen import SharedPrefillAttentionRankQwen
from representation_kv.longbench import encode_prompt, records, task_configs
from representation_kv.progress import configure_logging, log
from plot_results import plot_summary
from run_attention_rank_curve import check_full_baseline, make_parser
from run_curve import ratio_name, verify_inputs, write_summary
from run_longbench import load_model_and_tokenizer
from score_longbench import score_condition


def read_completed(root: Path, names: list[str], tasks: list[str]) -> dict:
    completed = {}
    for name in names:
        completed[name] = {}
        for task in tasks:
            path = root / name / f"{task}.jsonl"
            indices = set()
            if path.exists():
                with path.open("rb+") as stream:
                    while True:
                        start = stream.tell()
                        line = stream.readline()
                        if not line:
                            break
                        if not line.strip():
                            continue
                        try:
                            index = json.loads(line)["index"]
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            if not line.endswith(b"\n") and not stream.read(1):
                                stream.truncate(start)
                                log.warning("REMOVED_PARTIAL_LAST_ROW path=%s", path)
                                break
                            raise
                        if index in indices:
                            raise RuntimeError(f"Duplicate prediction index {index}: {path}")
                        trace = root / name / "scores" / task / f"{index:06d}.npz"
                        if not trace.exists():
                            raise RuntimeError(f"Missing trace for completed prediction: {trace}")
                        indices.add(index)
            completed[name][task] = indices
    return completed


def prediction_row(index, item, input_ids, original_tokens, max_prompt,
                   result, score_trace):
    length = input_ids.shape[1]
    removed = original_tokens - length
    processed = length + len(result.token_ids) - 1
    return {
        "index": index,
        "answers": item["answers"],
        "all_classes": item["all_classes"],
        "length": item.get("length"),
        "prompt_tokens": length,
        "original_prompt_tokens": original_tokens,
        "prompt_token_limit": max_prompt,
        "removed_prompt_tokens": removed,
        "prompt_truncated": bool(removed),
        "generated_tokens": len(result.token_ids),
        "prefill_seconds": result.prefill_seconds,
        "shared_attention_prefill_seconds": result.prefill_seconds - result.cache_build_seconds,
        "cache_build_seconds": result.cache_build_seconds,
        "decode_seconds": result.decode_seconds,
        "kv_bytes_prefill": result.kv_bytes_prefill,
        "kv_bytes_final": result.kv_bytes_final,
        "metadata_bytes_final": result.metadata_bytes_final,
        "layer_counts_prefill": result.layer_counts_prefill,
        "layer_counts_final": result.layer_counts_final,
        "layer_retention_prefill": [count / length for count in result.layer_counts_prefill],
        "layer_retention_final": [count / processed for count in result.layer_counts_final],
        "global_retention_prefill": sum(result.layer_counts_prefill)
        / (len(result.layer_counts_prefill) * length),
        "global_retention_final": sum(result.layer_counts_final)
        / (len(result.layer_counts_final) * processed),
        "peak_gpu_bytes": result.peak_gpu_bytes,
        "score_trace": score_trace,
        "shared_prefill": True,
    }


def main():
    run_start = time.perf_counter()
    args = make_parser().parse_args()
    if args.window < 1 or args.kernel < 1 or args.kernel % 2 != 1:
        raise ValueError("--window must be positive and --kernel must be positive odd")
    root = Path(args.output_dir).expanduser().resolve()
    configure_logging(None if args.verify_only else root / "run.log")
    names = verify_inputs(args)
    if args.verify_only:
        log.info("VERIFY_ONLY_DONE no_gpu_model_loaded=true no_results_written=true")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("The shared-prefill curve requires one CUDA GPU")

    root.mkdir(parents=True, exist_ok=True)
    config = {key: value for key, value in vars(args).items() if key != "verify_only"}
    config_path = root / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError(f"Run configuration differs from {config_path}; use a new output directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    completed = read_completed(root, names, args.tasks)

    log.info("MODEL_LOAD_START path=%s", args.model_path)
    start = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    log.info("MODEL_LOAD_DONE seconds=%.2f", time.perf_counter() - start)
    report = root / "baseline_check.json"
    if not report.exists() or json.loads(report.read_text()).get("matched") is not True:
        check_full_baseline(args, root, model, tokenizer)
    shared = SharedPrefillAttentionRankQwen(model, args.window, args.kernel)
    prompts, maximums = task_configs(args.longbench_code)
    max_context = min(args.max_context, model.config.max_position_embeddings)
    finished_tasks = []
    shared_prefills = 0
    decoded_conditions = 0

    for task in args.tasks:
        total = sum(1 for _ in records(args.data_dir, task))
        if args.limit is not None:
            total = min(total, args.limit)
        max_new = args.max_new_tokens or maximums[task]
        max_prompt = max_context - max_new
        log.info("TASK_START task=%s examples=%d prompt_limit=%d ratios=%d",
                 task, total, max_prompt, len(names))
        for index, item in records(args.data_dir, task):
            if index >= total:
                break
            pending = [(ratio, name) for ratio, name in zip(args.ratios, names)
                       if index not in completed[name][task]]
            if not pending:
                continue
            log.info("EXAMPLE_START task=%s index=%d pending=%s", task, index,
                     ",".join(name for _, name in pending))
            prompt = prompts[task].format(**item)
            input_ids, original = encode_prompt(tokenizer, prompt, max_prompt)
            input_ids = input_ids.to("cuda:0")
            if original > input_ids.shape[1]:
                log.warning("PROMPT_TRUNCATED task=%s index=%d original=%d retained=%d",
                            task, index, original, input_ids.shape[1])
            snapshot = shared.prefill(input_ids)
            shared_prefills += 1
            log.info("PREFILL_DONE task=%s index=%d prompt_tokens=%d seconds=%.2f",
                     task, index, input_ids.shape[1], snapshot.seconds)
            for ratio, name in pending:
                result = shared.decode_ratio(snapshot, ratio, max_new,
                                             tokenizer.eos_token_id)
                condition = root / name
                trace_relative = f"scores/{task}/{index:06d}.npz"
                shared.cache.save_trace(condition / trace_relative)
                row = prediction_row(index, item, input_ids, original,
                                     max_prompt, result, trace_relative)
                row["pred"] = tokenizer.decode(result.token_ids,
                                               skip_special_tokens=True)
                condition.mkdir(parents=True, exist_ok=True)
                with (condition / f"{task}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stream.flush()
                completed[name][task].add(index)
                decoded_conditions += 1
                log.info("CONDITION_DONE task=%s index=%d ratio=%s generated=%d "
                         "kv_mib=%.1f decode_s=%.2f", task, index, name,
                         len(result.token_ids), result.kv_bytes_final / 2**20,
                         result.decode_seconds)
            del snapshot
        expected = set(range(total))
        for name in names:
            if completed[name][task] != expected:
                raise RuntimeError(f"Incomplete task={task} ratio={name}")
        finished_tasks.append(task)
        for name in names:
            score_condition(args.longbench_code, root / name, finished_tasks)
        write_summary(root, names, args.tasks)
        try:
            plot_summary(root)
        except Exception:
            log.exception("PLOTS_FAILED task=%s", task)
        log.info("TASK_DONE task=%s summary=%s", task, root / "curve_summary.csv")
    log.info("RUN_DONE shared_prefills=%d decoded_conditions=%d wall_seconds=%.2f "
             "summary=%s", shared_prefills, decoded_conditions,
             time.perf_counter() - run_start, root / "curve_summary.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("SHARED_CURVE_FAILED")
        raise
