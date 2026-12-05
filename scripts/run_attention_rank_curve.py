#!/usr/bin/env python3
"""Qwen2.5 LongBench curve for prefill-only cross-layer attention-rank Top-K."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from representation_kv.attention_rank_qwen import AttentionRankQwen
from representation_kv.longbench import (
    DEFAULT_TASKS, encode_prompt, official_root, records, task_configs,
)
from representation_kv.progress import configure_logging, log
from representation_kv.qwen import generate_full
from plot_results import plot_summary
from run_curve import ratio_name, verify_inputs, write_summary
from run_longbench import load_model_and_tokenizer, run_condition
from score_longbench import score_condition


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RATIOS = (1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01)


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=str(REPO_ROOT / "models/qwen2.5-7b-instruct"))
    parser.add_argument("--longbench-code", default=str(REPO_ROOT / "third_party/LongBench"))
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "datasets/longbench-v1"))
    parser.add_argument("--output-dir", default=str(
        REPO_ROOT / "results/qwen2_5_7b_attention_rank_no_pool_curve"))
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS), choices=DEFAULT_TASKS)
    parser.add_argument("--ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS))
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--kernel", type=int, default=1,
                        help="Optional odd-width max pooling; 1 disables pooling")
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--verify-only", action="store_true")
    return parser


def parse_args():
    return make_parser().parse_args()


def check_full_baseline(args, root: Path, model, tokenizer,
                        compressor_factory=None):
    task = args.tasks[0]
    _, maximums = task_configs(args.longbench_code)
    index, item = next(records(args.data_dir, task))
    prompt = json.loads((official_root(args.longbench_code) /
                         "config/dataset2prompt.json").read_text())[task].format(**item)
    limit = min(args.max_context, model.config.max_position_embeddings) - (
        args.max_new_tokens or maximums[task])
    ids, original = encode_prompt(tokenizer, prompt, limit)
    ids = ids.to("cuda:0")
    steps = min(16, args.max_new_tokens or maximums[task])
    log.info("BASELINE_START task=%s index=%d prompt_tokens=%d compare_tokens=%d",
             task, index, ids.shape[1], steps)
    full = generate_full(model, ids, steps, tokenizer.eos_token_id)
    candidate = (compressor_factory(model, 1.0) if compressor_factory
                 else AttentionRankQwen(model, 1.0, args.window, args.kernel)).generate(
        ids, steps, tokenizer.eos_token_id)
    matched = full.token_ids == candidate.token_ids
    report = {
        "task": task, "index": index, "prompt_tokens": ids.shape[1],
        "original_prompt_tokens": original,
        "compared_generated_tokens": len(full.token_ids), "matched": matched,
    }
    path = root / "baseline_check.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    if not matched:
        raise RuntimeError(f"100% cache output differs from full Qwen: {path}")
    log.info("BASELINE_DONE matched=true report=%s", path)


def main():
    args = parse_args()
    if args.window < 1 or args.kernel < 1 or args.kernel % 2 != 1:
        raise ValueError("--window must be positive and --kernel must be positive odd")
    output = Path(args.output_dir).expanduser().resolve()
    configure_logging(None if args.verify_only else output / "run.log")
    log.info("RUN_START verify_only=%s output=%s", args.verify_only, output)
    names = verify_inputs(args)
    log.info("METHOD window=%d kernel=%d ratios=%s", args.window, args.kernel,
             ",".join(ratio_name(r) for r in args.ratios))
    if args.verify_only:
        log.info("VERIFY_ONLY_DONE no_gpu_model_loaded=true no_results_written=true")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("The curve requires one CUDA GPU")
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "run_config.json"
    config = {key: value for key, value in vars(args).items()
              if key != "verify_only"}
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError(f"Run configuration differs from {config_path}; use a new output directory")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    log.info("MODEL_LOAD_START path=%s", args.model_path)
    start = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    log.info("MODEL_LOAD_DONE seconds=%.2f", time.perf_counter() - start)
    check_full_baseline(args, output, model, tokenizer)
    for step, (ratio, name) in enumerate(zip(args.ratios, names), start=1):
        log.info("CONDITION_START name=%s step=%d/%d ratio=%.2f", name, step,
                 len(names), ratio)
        condition = argparse.Namespace(**vars(args))
        condition.mode = "compressed"
        condition.ratio = ratio
        condition.output_dir = str(output / name)
        run_condition(condition, model=model, tokenizer=tokenizer,
                      compressor_factory=lambda m, r: AttentionRankQwen(
                          m, r, args.window, args.kernel))
        score_condition(args.longbench_code, condition.output_dir, args.tasks)
        write_summary(output, names, args.tasks)
        try:
            plot_summary(output)
        except Exception:
            log.exception("PLOTS_FAILED condition=%s", name)
        log.info("CONDITION_DONE name=%s", name)
    log.info("RUN_DONE summary=%s", output / "curve_summary.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("RUN_FAILED")
        raise
