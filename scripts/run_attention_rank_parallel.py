#!/usr/bin/env python3
"""Four independent one-GPU workers for the attention-rank ratio curve."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import torch

from representation_kv.attention_rank_qwen import AttentionRankQwen
from representation_kv.longbench import records
from representation_kv.progress import configure_logging, log
from plot_results import plot_summary
from run_attention_rank_curve import check_full_baseline, make_parser
from run_curve import ratio_name, verify_inputs, write_summary
from run_longbench import load_model_and_tokenizer, run_condition
from score_longbench import score_condition


def parse_args():
    parser = make_parser()
    parser.add_argument("--phase", required=True,
                        choices=("prepare", "worker", "finalize"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--worker-index", type=int, default=None,
                        help="Use only outside srun; srun sets SLURM_LOCALID")
    return parser.parse_args()


def run_config(args):
    return {key: value for key, value in vars(args).items()
            if key not in ("phase", "workers", "worker_index", "verify_only")}


def check_config(args, root: Path, create: bool):
    path = root / "run_config.json"
    current = run_config(args)
    if path.exists():
        if json.loads(path.read_text()) != current:
            raise RuntimeError(f"Run configuration differs from {path}; use a new output directory")
    elif create:
        path.write_text(json.dumps(current, indent=2) + "\n")
    else:
        raise RuntimeError(f"Run {path} missing; run --phase prepare first")


def assignments(ratios: list[float], workers: int, index: int):
    """Interleave conditions so large and small cache ratios share workers."""
    return [(ratio, ratio_name(ratio)) for ratio in ratios[index::workers]]


def prepare(args, root: Path):
    root.mkdir(parents=True, exist_ok=True)
    configure_logging(root / "run.log")
    check_config(args, root, create=True)
    plan = {str(index): [name for _, name in assignments(
        args.ratios, args.workers, index)] for index in range(args.workers)}
    (root / "parallel_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    log.info("PARALLEL_PLAN workers=%d assignments=%s", args.workers, plan)
    report = root / "baseline_check.json"
    if report.exists() and json.loads(report.read_text()).get("matched") is True:
        log.info("BASELINE_REUSED path=%s", report)
        return
    if not torch.cuda.is_available():
        raise RuntimeError("The baseline check requires one CUDA GPU")
    log.info("MODEL_LOAD_START path=%s", args.model_path)
    start = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(args.model_path)
    log.info("MODEL_LOAD_DONE seconds=%.2f", time.perf_counter() - start)
    check_full_baseline(args, root, model, tokenizer)


def worker(args, root: Path):
    index = args.worker_index
    if index is None:
        value = os.environ.get("SLURM_LOCALID")
        if value is None:
            raise RuntimeError("Worker needs SLURM_LOCALID or --worker-index")
        index = int(value)
    if not 0 <= index < args.workers:
        raise ValueError("Worker index outside configured worker count")
    configure_logging(root / f"worker_{index}.log")
    check_config(args, root, create=False)
    report = root / "baseline_check.json"
    if not report.exists() or json.loads(report.read_text()).get("matched") is not True:
        raise RuntimeError("Successful baseline check required before workers")
    owned = assignments(args.ratios, args.workers, index)
    log.info("WORKER_START index=%d conditions=%s visible=%s", index,
             ",".join(name for _, name in owned),
             os.environ.get("CUDA_VISIBLE_DEVICES", "unset"))
    if not owned:
        return
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see exactly one GPU; check Slurm GPU binding")
    # The loader builds CPU weights before moving them to cuda:0. Serializing
    # this short phase avoids four temporary model copies overlapping in RAM.
    with (root / ".model_load.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        log.info("MODEL_LOAD_START worker=%d", index)
        model, tokenizer = load_model_and_tokenizer(args.model_path)
        log.info("MODEL_LOAD_DONE worker=%d", index)
        fcntl.flock(lock, fcntl.LOCK_UN)
    for ratio, name in owned:
        log.info("CONDITION_START worker=%d name=%s ratio=%.2f", index, name, ratio)
        condition = argparse.Namespace(**vars(args))
        condition.mode = "compressed"
        condition.ratio = ratio
        condition.output_dir = str(root / name)
        run_condition(condition, model=model, tokenizer=tokenizer,
                      compressor_factory=lambda m, r: AttentionRankQwen(
                          m, r, args.window, args.kernel))
        score_condition(args.longbench_code, condition.output_dir, args.tasks)
        log.info("CONDITION_DONE worker=%d name=%s", index, name)
    log.info("WORKER_DONE index=%d", index)


def finalize(args, root: Path, names: list[str]):
    configure_logging(root / "run.log")
    check_config(args, root, create=False)
    expected_by_task = {}
    for task in args.tasks:
        total = sum(1 for _ in records(args.data_dir, task))
        expected_by_task[task] = min(total, args.limit) if args.limit else total
    for name in names:
        for task in args.tasks:
            path = root / name / f"{task}.jsonl"
            if not path.exists():
                raise RuntimeError(f"Missing predictions: {path}")
            with path.open(encoding="utf-8") as stream:
                indices = [json.loads(line)["index"] for line in stream if line.strip()]
            expected = expected_by_task[task]
            if len(indices) != expected or set(indices) != set(range(expected)):
                raise RuntimeError(f"Incomplete or duplicate predictions: {path} "
                                   f"({len(indices)}/{expected})")
            if not (root / name / "scores.json").exists():
                raise RuntimeError(f"Missing scores for {name}")
    write_summary(root, names, args.tasks)
    plot_summary(root)
    log.info("PARALLEL_RUN_DONE summary=%s", root / "curve_summary.csv")


def main():
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.window < 1 or args.kernel < 1 or args.kernel % 2 != 1:
        raise ValueError("--window must be positive and --kernel must be positive odd")
    root = Path(args.output_dir).expanduser().resolve()
    configure_logging(None)
    names = verify_inputs(args)
    if args.verify_only:
        log.info("VERIFY_ONLY_DONE no_gpu_model_loaded=true no_results_written=true")
        return
    if args.phase == "prepare":
        prepare(args, root)
    elif args.phase == "worker":
        worker(args, root)
    else:
        finalize(args, root, names)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("PARALLEL_PHASE_FAILED")
        raise
