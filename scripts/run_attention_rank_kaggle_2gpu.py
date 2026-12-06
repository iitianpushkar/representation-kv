#!/usr/bin/env python3
"""Run two Qwen2.5-3B ratio workers on Kaggle's two visible GPUs."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch

from representation_kv.chunked_attention import CHUNK_SIZE_ENV
from representation_kv.longbench import records
from representation_kv.progress import configure_logging, log
from plot_results import plot_summary
from run_attention_rank_curve import check_full_baseline
from run_attention_rank_kaggle import (
    compressor_factory, config_for, ensure_model_path, load_model,
    make_parser, output_name, verify_inputs,
)
from run_curve import ratio_name, write_summary
from run_longbench import run_condition
from score_longbench import score_condition


def result_root(args) -> Path:
    if args.output_dir is None:
        args.output_dir = f"/kaggle/working/{output_name(args)}"
    return Path(args.output_dir).expanduser().resolve()


def check_config(args, root: Path) -> Path:
    path = root / "run_config.json"
    config = config_for(args)
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise RuntimeError(f"Run configuration differs from {path}; use a new output directory")
    else:
        path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def internal_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--internal-phase", choices=("baseline", "worker"))
    parser.add_argument("--config-file")
    parser.add_argument("--worker-index", type=int)
    return parser.parse_known_args()[0]


def child_command(phase: str, config_file: Path, worker_index: int | None = None):
    command = [sys.executable, str(Path(__file__).resolve()),
               "--internal-phase", phase, "--config-file", str(config_file)]
    if worker_index is not None:
        command.extend(("--worker-index", str(worker_index)))
    return command


def child_environment(device: str):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = device
    return env


def visible_devices():
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select Kaggle's two-GPU accelerator; exactly two GPUs are required")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [value.strip() for value in visible.split(",")] if visible else ["0", "1"]
    if len(devices) != 2 or not all(devices):
        raise RuntimeError(f"Expected two CUDA_VISIBLE_DEVICES entries, got {visible!r}")
    return devices


def child_main(internal):
    if internal.config_file is None:
        raise ValueError("Internal phase requires --config-file")
    config_file = Path(internal.config_file).resolve()
    args = argparse.Namespace(**json.loads(config_file.read_text()))
    args.method = getattr(args, "method", "attention_rank")
    args.snapkv_kernel = getattr(args, "snapkv_kernel", 5)
    os.environ[CHUNK_SIZE_ENV] = str(args.prefill_chunk_size)
    root = result_root(args)
    args.tasks = [args.task]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each child must see exactly one GPU")
    if internal.internal_phase == "baseline":
        configure_logging(root / "baseline.log")
        model, tokenizer = load_model(args.model_path)
        check_full_baseline(args, root, model, tokenizer,
                            compressor_factory=compressor_factory(args))
        return

    index = internal.worker_index
    if index not in (0, 1):
        raise ValueError("Worker index must be 0 or 1")
    configure_logging(root / f"worker_{index}.log")
    report = root / "baseline_check.json"
    if not report.exists() or json.loads(report.read_text()).get("matched") is not True:
        raise RuntimeError("Successful baseline check required before workers")
    ratios = args.ratios[index::2]
    log.info("WORKER_START index=%d ratios=%s visible=%s", index, ratios,
             os.environ.get("CUDA_VISIBLE_DEVICES"))
    # Loading on CPU precedes the move to cuda:0; serialize two model loads.
    with (root / ".model_load.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model, tokenizer = load_model(args.model_path)
        fcntl.flock(lock, fcntl.LOCK_UN)
    for ratio in ratios:
        name = ratio_name(ratio)
        condition = argparse.Namespace(**vars(args))
        condition.mode = "compressed"
        condition.ratio = ratio
        condition.output_dir = str(root / name)
        log.info("CONDITION_START worker=%d name=%s", index, name)
        run_condition(condition, model=model, tokenizer=tokenizer,
                      compressor_factory=compressor_factory(args))
        score_condition(args.longbench_code, condition.output_dir, args.tasks)
        log.info("CONDITION_DONE worker=%d name=%s", index, name)
    log.info("WORKER_DONE index=%d", index)


def verify_complete(args, root: Path, names: list[str]):
    total = sum(1 for _ in records(args.data_dir, args.task))
    expected = min(total, args.limit) if args.limit else total
    for name in names:
        path = root / name / f"{args.task}.jsonl"
        if not path.exists():
            raise RuntimeError(f"Missing predictions: {path}")
        with path.open(encoding="utf-8") as stream:
            indices = [json.loads(line)["index"] for line in stream if line.strip()]
        if len(indices) != expected or set(indices) != set(range(expected)):
            raise RuntimeError(f"Incomplete or duplicate predictions: {path} "
                               f"({len(indices)}/{expected})")
        if not (root / name / "scores.json").exists():
            raise RuntimeError(f"Missing LongBench score for {name}")


def run_workers(config_file: Path, devices: list[str]):
    processes = []
    try:
        for index in range(2):
            processes.append(subprocess.Popen(
                child_command("worker", config_file, index),
                env=child_environment(devices[index])))
        while any(process.poll() is None for process in processes):
            failed = [index for index, process in enumerate(processes)
                      if process.poll() not in (None, 0)]
            if failed:
                raise RuntimeError(f"Kaggle GPU worker(s) failed: {failed}")
            time.sleep(2)
        failed = [index for index, process in enumerate(processes)
                  if process.returncode != 0]
        if failed:
            raise RuntimeError(f"Kaggle GPU worker(s) failed: {failed}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()


def main():
    internal = internal_args()
    if internal.internal_phase:
        child_main(internal)
        return

    args = make_parser().parse_args()
    if args.method.startswith("cross_layer_"):
        raise ValueError("Use run_snapkv_shared_kaggle_2gpu.py for cross-layer methods")
    root = result_root(args)
    configure_logging(None if args.verify_only else root / "run.log")
    names = verify_inputs(args)
    if args.verify_only:
        log.info("VERIFY_ONLY_DONE no_gpu_model_loaded=true no_results_written=true")
        return
    devices = visible_devices()
    args.model_path = ensure_model_path(args.model_path)
    verify_inputs(args)
    root.mkdir(parents=True, exist_ok=True)
    config_file = check_config(args, root)
    plan = {str(index): [ratio_name(ratio) for ratio in args.ratios[index::2]]
            for index in range(2)}
    (root / "parallel_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    log.info("PARALLEL_PLAN devices=%s assignments=%s", devices, plan)
    report = root / "baseline_check.json"
    if not report.exists() or json.loads(report.read_text()).get("matched") is not True:
        subprocess.run(child_command("baseline", config_file),
                       env=child_environment(devices[0]), check=True)
    run_workers(config_file, devices)
    verify_complete(args, root, names)
    write_summary(root, names, [args.task])
    plot_summary(root)
    log.info("RUN_DONE summary=%s", root / "curve_summary.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("KAGGLE_PARALLEL_FAILED")
        raise
