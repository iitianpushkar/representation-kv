#!/usr/bin/env python3
"""Two T4 workers split examples; each example shares one prefill across jobs."""

from __future__ import annotations

import argparse
from dataclasses import replace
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
import torch.nn.functional as F

from representation_kv.chunked_attention import CHUNK_SIZE_ENV
from representation_kv.attention_rank_qwen import SharedPrefillAttentionRankQwen
from representation_kv.longbench import encode_prompt, records, task_configs
from representation_kv.progress import configure_logging, log
from representation_kv.shared_snapkv_qwen import SharedPrefillSnapKVQwen
from representation_kv.snapkv_cross_head_fusion import (
    fused_snapkv_scores, rank_weighted_snapkv_scores,
)
from representation_kv.similarity_snapkv import (
    max_pool_with_anchors, similarity_aware_max_pool,
)
from plot_results import plot_summary
from run_attention_rank_curve import check_full_baseline
from run_attention_rank_kaggle import (
    compressor_factory, config_for, ensure_model_path, load_model,
    make_parser, output_name, verify_inputs,
)
from run_attention_rank_shared import prediction_row
from run_curve import ratio_name, write_summary
from score_longbench import score_condition


RATIOS = (0.10, 0.05, 0.01)
PYRAMID_RATIOS = (0.10, 0.05, 0.01, 0.005, 0.001)
PAIR_RATIOS = (0.70, 0.50, 0.30, 0.20, 0.10, 0.05, 0.01)
NEIGHBORHOOD_PAIR_RATIOS = (0.30, 0.20, 0.10, 0.05, 0.01)
FUSION_SWEEP_RATIOS = (0.30, 0.20, 0.10, 0.05, 0.01)
METHODS = ("snapkv", "snapkv_no_pool", "cross_head_snapkv", "cross_head_only",
           "global_raw_topk", "random_global_topk", "progressive_cross_head",
           "progressive_cross_head_neighborhood",
           "cross_head_pyramid",
           "cross_layer_cross_head", "cross_layer_stage2_only",
           "cross_layer_pooled_stage3", "cross_layer_ablation_pair",
           "cross_layer_pyramid", "direct_cross_snapkv_pair")
METHODS += ("similarity_snapkv_pair",)
METHODS += ("progressive_neighborhood_snapkv_maxpool_pair",)
METHODS += ("snapkv_cross_head_fusion_sweep",)
METHODS += ("snapkv_rank_weighted_fusion_sweep",)
PAIRED_LABELS = ("stage1_stage2_only", "stage1_stage3_pooled")
DIRECT_PAIR_LABELS = ("cross_head_only", "snapkv")
SIMILARITY_PAIR_LABELS = ("snapkv_maxpool", "snapkv_similarity_maxpool")
NEIGHBORHOOD_PAIR_LABELS = ("progressive_cross_head_neighborhood", "snapkv_maxpool")


def fusion_sweep_labels(alphas, method="snapkv_cross_head_fusion_sweep"):
    prefix = ("snapkv_rank_weighted_fusion" if method == "snapkv_rank_weighted_fusion_sweep"
              else "snapkv_cross_head_fusion")
    return tuple(f"{prefix}_a{round(alpha * 100):03d}"
                 for alpha in alphas)


def parse_args():
    parser = make_parser()
    parser.add_argument("--prune-pair-traces", action="store_true",
                        help="Remove old similarity-pair NPZ traces without loading a model")
    parser.set_defaults(ratios=None, method="cross_layer_cross_head")
    args = parser.parse_args()
    if args.ratios is None:
        args.ratios = list(ratios_for(args))
    return args


def ratios_for(args):
    if args.method == "progressive_neighborhood_snapkv_maxpool_pair":
        return NEIGHBORHOOD_PAIR_RATIOS
    if args.method in ("snapkv_cross_head_fusion_sweep",
                       "snapkv_rank_weighted_fusion_sweep"):
        return FUSION_SWEEP_RATIOS
    if args.method in ("direct_cross_snapkv_pair", "global_raw_topk",
                       "random_global_topk", "progressive_cross_head",
                       "progressive_cross_head_neighborhood",
                       "similarity_snapkv_pair"):
        return PAIR_RATIOS
    return PYRAMID_RATIOS if args.method == "cross_layer_pyramid" else RATIOS


def verify_shared_args(args):
    if args.method not in METHODS or tuple(args.ratios) != ratios_for(args):
        raise ValueError(f"This method requires ratios {ratios_for(args)}")
    if args.method == "random_global_topk" and args.random_seed < 0:
        raise ValueError("--random-seed must be nonnegative")
    if args.method in ("cross_layer_pyramid", "cross_head_pyramid") and (
            args.kernel != 1 or args.pyramid_beta < 1):
        raise ValueError("The pyramid experiment requires no pooling and beta >= 1")
    if args.method in ("cross_layer_pooled_stage3", "cross_layer_ablation_pair") \
            and args.snapkv_kernel != 5:
        raise ValueError("The pooled Stage 3 experiment uses kernel size 5")
    if args.method == "similarity_snapkv_pair" and (
            args.snapkv_kernel != 5 or not -1.0 <= args.similarity_threshold <= 1.0):
        raise ValueError("Similarity SnapKV requires width 5 and cosine threshold in [-1, 1]")
    if args.method == "progressive_neighborhood_snapkv_maxpool_pair" and (
            args.snapkv_kernel != 5 or args.neighborhood_width not in (3, 5)):
        raise ValueError("The paired run requires max-pool width 5 and neighborhood width 3 or 5")
    if args.method in ("snapkv_cross_head_fusion_sweep",
                       "snapkv_rank_weighted_fusion_sweep"):
        alphas = args.fusion_alphas
        if (args.snapkv_kernel != 5 or not alphas
                or alphas != sorted(alphas)
                or len(set(alphas)) != len(alphas)
                or any(not 0.0 <= alpha <= 1.0
                       or abs(alpha * 100 - round(alpha * 100)) > 1e-8
                       for alpha in alphas)):
            raise ValueError("Score fusion requires width 5 and unique ascending alphas in [0, 1] at percent precision")
    check = argparse.Namespace(**vars(args))
    check.ratios = [1.0, *args.ratios]
    verify_inputs(check)


def result_root(args):
    if args.output_dir is None:
        args.output_dir = f"/kaggle/working/{output_name(args)}_shared"
    return Path(args.output_dir).expanduser().resolve()


def read_config(path):
    args = argparse.Namespace(**json.loads(Path(path).read_text()))
    args.snapkv_kernel = getattr(args, "snapkv_kernel", 5)
    args.cross_head_low = getattr(args, "cross_head_low", 0.30)
    args.cross_head_high = getattr(args, "cross_head_high", 0.70)
    args.cross_head_closeness = getattr(args, "cross_head_closeness", 0.15)
    args.cross_head_candidate_multiplier = getattr(
        args, "cross_head_candidate_multiplier", 1.20)
    args.pyramid_beta = getattr(args, "pyramid_beta", 4.0)
    args.cross_head_normalization = getattr(args, "cross_head_normalization", "percentile")
    args.neighborhood_width = getattr(args, "neighborhood_width", 5)
    args.similarity_threshold = getattr(args, "similarity_threshold", 0.65)
    args.fusion_alphas = getattr(args, "fusion_alphas", [0.2, 0.5, 0.8, 1.0])
    return args


def child_command(phase, config_file, worker=None):
    command = [sys.executable, str(Path(__file__).resolve()),
               "--internal-phase", phase, "--config-file", str(config_file)]
    if worker is not None:
        command += ["--worker-index", str(worker)]
    return command


def child_env(device):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = device
    return env


def example_paths(root, name, task, index):
    condition = root / name
    return (condition / "examples" / task / f"{index:06d}.json",
            condition / "scores" / task / f"{index:06d}.npz")


def result_complete(row_path, trace_path, *, save_trace):
    return row_path.exists() and (not save_trace or trace_path.exists())


def prune_similarity_traces(root, task, window):
    """Migrate old paired-run diagnostics to JSON, then remove NPZ files."""
    import numpy as np

    removed = 0
    freed = 0
    for label in SIMILARITY_PAIR_LABELS:
        for ratio in PAIR_RATIOS:
            condition = root / label / ratio_name(ratio)
            trace_dir = condition / "scores" / task
            if not trace_dir.is_dir():
                continue
            changed = False
            for path in trace_dir.glob("*.npz"):
                row_path = condition / "examples" / task / f"{path.stem}.json"
                if row_path.exists():
                    row = json.loads(row_path.read_text())
                    if "prefill_scored_entries" not in row:
                        row["prefill_scored_entries"] = (
                            len(row["layer_counts_prefill"]) * 2
                            * max(row["prompt_tokens"] - window, 0))
                    if "prefill_excluded_entries" not in row or \
                            "prefill_fallback_entries" not in row:
                        with np.load(path) as trace:
                            scores = trace["prefill_scores"]
                            row["prefill_excluded_entries"] = (
                                int(np.isneginf(scores).sum())
                                if label == "snapkv_similarity_maxpool" else 0)
                            row["prefill_fallback_entries"] = int(
                                trace["prefill_fallback_selected"].sum())
                    row["score_trace"] = None
                    temporary = row_path.with_suffix(".json.tmp")
                    temporary.write_text(json.dumps(row, ensure_ascii=False) + "\n")
                    temporary.replace(row_path)
                    changed = True
                freed += path.stat().st_size
                path.unlink()
                removed += 1
            aggregate = condition / f"{task}.jsonl"
            if changed and aggregate.exists():
                temporary = aggregate.with_suffix(".jsonl.tmp")
                with aggregate.open(encoding="utf-8") as source, \
                        temporary.open("w", encoding="utf-8") as target:
                    for line in source:
                        if not line.strip():
                            continue
                        index = json.loads(line)["index"]
                        row_path = condition / "examples" / task / f"{index:06d}.json"
                        target.write(row_path.read_text() if row_path.exists() else line)
                temporary.replace(aggregate)
            for directory in (trace_dir, trace_dir.parent):
                try:
                    directory.rmdir()
                except OSError:
                    pass
    if removed:
        log.info("OLD_TRACES_REMOVED count=%d freed_mib=%.2f", removed, freed / 2**20)


def run_worker(args, root, worker):
    configure_logging(root / f"worker_{worker}.log")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see one GPU")
    report = root / "baseline_check.json"
    if args.method not in ("snapkv_cross_head_fusion_sweep",
                            "snapkv_rank_weighted_fusion_sweep") and (
            not report.exists() or json.loads(report.read_text()).get("matched") is not True):
        raise RuntimeError("Full-cache baseline check must pass first")
    with (root / ".model_load.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        model, tokenizer = load_model(args.model_path)
        fcntl.flock(lock, fcntl.LOCK_UN)
    paired = args.method == "cross_layer_ablation_pair"
    direct_pair = args.method == "direct_cross_snapkv_pair"
    similarity_pair = args.method == "similarity_snapkv_pair"
    neighborhood_pair = args.method == "progressive_neighborhood_snapkv_maxpool_pair"
    fusion_sweep = args.method in ("snapkv_cross_head_fusion_sweep",
                                   "snapkv_rank_weighted_fusion_sweep")
    save_trace = not (similarity_pair or fusion_sweep)
    if fusion_sweep:
        prefiller = SharedPrefillSnapKVQwen(model, "snapkv_no_pool", args.window, 1)
        decoders = {
            label: SharedPrefillSnapKVQwen(
                model, "snapkv_fused", args.window, args.snapkv_kernel)
            for label in fusion_sweep_labels(args.fusion_alphas, args.method)
        }
    elif neighborhood_pair:
        prefiller = SharedPrefillSnapKVQwen(
            model, "progressive_cross_head_neighborhood", args.window, 1,
            normalization=args.cross_head_normalization,
            neighborhood_width=args.neighborhood_width)
        decoders = {
            NEIGHBORHOOD_PAIR_LABELS[0]: prefiller,
            NEIGHBORHOOD_PAIR_LABELS[1]: SharedPrefillSnapKVQwen(
                model, "snapkv_maxpool", args.window, args.snapkv_kernel),
        }
    elif similarity_pair:
        prefiller = SharedPrefillSnapKVQwen(model, "snapkv_no_pool", args.window, 1)
        decoders = {
            label: SharedPrefillSnapKVQwen(
                model, label, args.window, args.snapkv_kernel)
            for label in SIMILARITY_PAIR_LABELS
        }
    elif direct_pair:
        prefiller = SharedPrefillSnapKVQwen(model, "cross_head_only", args.window, 1,
                                           args.cross_head_low, args.cross_head_high,
                                           args.cross_head_closeness, 1.0)
        decoders = {
            "cross_head_only": prefiller,
            "snapkv": SharedPrefillSnapKVQwen(model, "snapkv", args.window,
                                              args.snapkv_kernel),
        }
    elif paired:
        pooled = SharedPrefillSnapKVQwen(
            model, "cross_layer_pooled_stage3", args.window, args.snapkv_kernel)
        stage2 = SharedPrefillSnapKVQwen(
            model, "cross_layer_stage2_only", args.window, 1,
            args.cross_head_low, args.cross_head_high,
            args.cross_head_closeness, 1.0)
        decoders = dict(zip(PAIRED_LABELS, (stage2, pooled)))
        prefiller = pooled
    else:
        prefiller = (SharedPrefillAttentionRankQwen(
            model, args.window, args.kernel, args.pyramid_beta)
            if args.method == "cross_layer_pyramid" else SharedPrefillSnapKVQwen(
                model, args.method, args.window, args.snapkv_kernel,
                args.cross_head_low, args.cross_head_high,
                args.cross_head_closeness, args.cross_head_candidate_multiplier,
                args.pyramid_beta, args.cross_head_normalization,
                args.neighborhood_width))
        decoders = {None: prefiller}
    prompts, maximums = task_configs(args.longbench_code)
    max_new = args.max_new_tokens or maximums[args.task]
    max_prompt = min(args.max_context, model.config.max_position_embeddings) - max_new
    total = sum(1 for _ in records(args.data_dir, args.task))
    total = min(total, args.limit) if args.limit else total
    names = [ratio_name(ratio) for ratio in ratios_for(args)]
    conditions = [
        (label, ratio, name)
        for label in decoders for ratio, name in zip(ratios_for(args), names)
    ]
    if neighborhood_pair:
        conditions.insert(0, (None, 1.0, "r100"))
    prefills = 0
    for index, item in records(args.data_dir, args.task):
        if index >= total:
            break
        if index % 2 != worker:
            continue
        pending = [
            (label, ratio, name)
            for label, ratio, name in conditions
            if not result_complete(*example_paths(
                root / label if label else root, name, args.task, index),
                save_trace=save_trace)
        ]
        if not pending:
            continue
        prompt = prompts[args.task].format(**item)
        input_ids, original = encode_prompt(tokenizer, prompt, max_prompt)
        input_ids = input_ids.to("cuda:0")
        log.info("EXAMPLE_START worker=%d index=%d prompt_tokens=%d pending=%s",
                 worker, index, input_ids.shape[1],
                 [f"{label or args.method}:{name}" for label, _, name in pending])
        if args.method == "random_global_topk":
            snapshot = prefiller.prefill(
                input_ids,
                random_seed=args.random_seed + index * model.config.num_hidden_layers)
        else:
            snapshot = prefiller.prefill(input_ids)
        if fusion_sweep:
            torch.cuda.synchronize(input_ids.device)
            score_start = time.perf_counter()
            components = []
            for scores in snapshot.scores:
                if args.method == "snapkv_rank_weighted_fusion_sweep":
                    _, pooled_pct, _, cross_head, _ = rank_weighted_snapkv_scores(
                        scores, args.snapkv_kernel, 0.0)
                else:
                    _, pooled_pct, _, cross_head = fused_snapkv_scores(
                        scores, args.snapkv_kernel, 0.0)
                components.append((pooled_pct, cross_head))
            torch.cuda.synchronize(input_ids.device)
            components_seconds = time.perf_counter() - score_start
            snapshots = {}
            for alpha, label in zip(args.fusion_alphas,
                                    fusion_sweep_labels(args.fusion_alphas, args.method)):
                score_start = time.perf_counter()
                fused = [(1.0 - alpha) * pooled_pct + alpha * cross_head
                         for pooled_pct, cross_head in components]
                torch.cuda.synchronize(input_ids.device)
                blend_seconds = time.perf_counter() - score_start
                snapshots[label] = replace(
                    snapshot, scores=fused,
                    seconds=snapshot.seconds + components_seconds + blend_seconds)
        elif neighborhood_pair:
            pooled = [max_pool_with_anchors(scores, args.snapkv_kernel)[0]
                      for scores in snapshot.scores]
            snapshots = {
                NEIGHBORHOOD_PAIR_LABELS[0]: snapshot,
                NEIGHBORHOOD_PAIR_LABELS[1]: replace(snapshot, scores=pooled),
            }
        elif similarity_pair:
            max_scores = []
            aware_scores = []
            excluded_entries = 0
            scored_entries = 0
            for scores, value in zip(snapshot.scores, snapshot.values):
                pooled, _ = max_pool_with_anchors(scores, args.snapkv_kernel)
                aware, _, excluded = similarity_aware_max_pool(
                    scores, value, args.similarity_threshold, args.snapkv_kernel)
                max_scores.append(pooled)
                aware_scores.append(aware)
                excluded_entries += int(excluded.sum().item())
                scored_entries += excluded.numel()
            snapshots = {
                SIMILARITY_PAIR_LABELS[0]: replace(snapshot, scores=max_scores),
                SIMILARITY_PAIR_LABELS[1]: replace(
                    snapshot, scores=aware_scores, raw_scores=max_scores),
            }
        elif direct_pair:
            pooled = [F.avg_pool1d(scores.unsqueeze(0),
                                   kernel_size=args.snapkv_kernel, stride=1,
                                   padding=args.snapkv_kernel // 2)[0]
                      for scores in snapshot.scores]
            snapshots = {"cross_head_only": snapshot,
                         "snapkv": replace(snapshot, scores=pooled)}
        elif paired:
            assert snapshot.raw_scores is not None
            snapshots = {PAIRED_LABELS[0]: replace(snapshot, scores=snapshot.raw_scores),
                         PAIRED_LABELS[1]: snapshot}
        else:
            snapshots = {None: snapshot}
        prefills += 1
        log.info("SHARED_PREFILL_DONE worker=%d index=%d seconds=%.2f",
                 worker, index, snapshot.seconds)
        for label, ratio, name in pending:
            decoder = prefiller if neighborhood_pair and label is None else decoders[label]
            condition_snapshot = snapshot if neighborhood_pair and label is None else snapshots[label]
            result = decoder.decode_ratio(condition_snapshot, ratio, max_new,
                                          tokenizer.eos_token_id)
            method_root = root / label if label else root
            row_path, trace_path = example_paths(method_root, name, args.task, index)
            if not save_trace:
                relative_trace = None
            else:
                trace_path.parent.mkdir(parents=True, exist_ok=True)
                decoder.cache.save_trace(trace_path)
                relative_trace = f"scores/{args.task}/{index:06d}.npz"
            row = prediction_row(index, item, input_ids, original, max_prompt,
                                 result, relative_trace)
            row["pred"] = tokenizer.decode(result.token_ids, skip_special_tokens=True)
            if similarity_pair:
                row["prefill_scored_entries"] = scored_entries
                row["prefill_excluded_entries"] = (
                    excluded_entries if label == "snapkv_similarity_maxpool" else 0)
                row["prefill_fallback_entries"] = sum(
                    int(mask.sum()) for mask in decoder.cache.fallback_trace)
            if result.head_counts_prefill is not None:
                row["head_counts_prefill"] = result.head_counts_prefill
                row["head_counts_final"] = result.head_counts_final
            row_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = row_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(row_path)
            log.info("RATIO_DONE worker=%d index=%d method=%s ratio=%s kv_mib=%.2f",
                     worker, index, label or args.method, name,
                     result.kv_bytes_final / 2**20)
        del snapshot
    log.info("WORKER_DONE worker=%d shared_prefills=%d", worker, prefills)


def finalize(args, root):
    total = sum(1 for _ in records(args.data_dir, args.task))
    total = min(total, args.limit) if args.limit else total
    names = [ratio_name(ratio) for ratio in ratios_for(args)]
    labels = (fusion_sweep_labels(args.fusion_alphas, args.method)
              if args.method in ("snapkv_cross_head_fusion_sweep",
                                 "snapkv_rank_weighted_fusion_sweep")
              else (None, *NEIGHBORHOOD_PAIR_LABELS)
              if args.method == "progressive_neighborhood_snapkv_maxpool_pair"
              else SIMILARITY_PAIR_LABELS if args.method == "similarity_snapkv_pair"
              else DIRECT_PAIR_LABELS if args.method == "direct_cross_snapkv_pair"
              else PAIRED_LABELS if args.method == "cross_layer_ablation_pair"
              else (None,))
    for label in labels:
        method_root = root / label if label else root
        method_names = ["r100"] if (args.method == "progressive_neighborhood_snapkv_maxpool_pair"
                                   and label is None) else names
        for name in method_names:
            rows = []
            for index in range(total):
                row_path, trace_path = example_paths(
                    method_root, name, args.task, index)
                if not result_complete(
                        row_path, trace_path,
                        save_trace=args.method not in (
                            "similarity_snapkv_pair", "snapkv_cross_head_fusion_sweep",
                            "snapkv_rank_weighted_fusion_sweep")):
                    raise RuntimeError(f"Incomplete result: {row_path} / {trace_path}")
                row = json.loads(row_path.read_text())
                if row["index"] != index:
                    raise RuntimeError(f"Wrong example index: {row_path}")
                rows.append(row)
            output = method_root / name / f"{args.task}.jsonl"
            temporary = output.with_suffix(".jsonl.tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(output)
            score_condition(args.longbench_code, method_root / name, [args.task])
        write_summary(method_root, method_names, [args.task])
        if args.method not in ("snapkv_cross_head_fusion_sweep",
                                "snapkv_rank_weighted_fusion_sweep") and (
                label is not None
                or args.method != "progressive_neighborhood_snapkv_maxpool_pair"):
            plot_summary(method_root)
        log.info("METHOD_DONE method=%s summary=%s", label or args.method,
                 method_root / "curve_summary.csv")
    log.info("RUN_DONE examples=%d ratios=%s methods=%s", total, names, labels)


def main():
    internal = argparse.ArgumentParser(add_help=False)
    internal.add_argument("--internal-phase", choices=("baseline", "worker"))
    internal.add_argument("--config-file")
    internal.add_argument("--worker-index", type=int)
    phase = internal.parse_known_args()[0]
    if phase.internal_phase:
        args = read_config(phase.config_file)
        os.environ[CHUNK_SIZE_ENV] = str(args.prefill_chunk_size)
        root = result_root(args)
        if phase.internal_phase == "worker":
            run_worker(args, root, phase.worker_index)
        else:
            configure_logging(root / "baseline.log")
            model, tokenizer = load_model(args.model_path)
            args.tasks = [args.task]
            baseline_args = argparse.Namespace(**vars(args))
            if args.method in ("direct_cross_snapkv_pair", "global_raw_topk",
                               "random_global_topk", "progressive_cross_head",
                               "progressive_cross_head_neighborhood",
                               "similarity_snapkv_pair",
                               "progressive_neighborhood_snapkv_maxpool_pair"):
                baseline_args.method = "snapkv"
            check_full_baseline(args, root, model, tokenizer,
                                compressor_factory=compressor_factory(baseline_args))
        return

    args = parse_args()
    root = result_root(args)
    configure_logging(None if args.verify_only or args.prune_pair_traces
                      else root / "run.log")
    verify_shared_args(args)
    if args.prune_pair_traces:
        if args.method != "similarity_snapkv_pair" or not root.is_dir():
            raise ValueError("Trace cleanup requires an existing similarity-pair output directory")
        prune_similarity_traces(root, args.task, args.window)
        log.info("TRACE_CLEANUP_DONE root=%s", root)
        return
    if args.verify_only:
        log.info("VERIFY_ONLY_DONE method=%s ratios=%s", args.method, ratios_for(args))
        return
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select Kaggle GPU T4 ×2")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [x.strip() for x in visible.split(",")] if visible else ["0", "1"]
    if len(devices) != 2:
        raise RuntimeError("Expected two visible GPU IDs")
    args.model_path = ensure_model_path(args.model_path)
    verify_shared_args(args)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "run_config.json"
    config = config_for(args)
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise RuntimeError(f"Run configuration differs from {config_path}")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    if args.method == "similarity_snapkv_pair":
        prune_similarity_traces(root, args.task, args.window)
    (root / "parallel_plan.json").write_text(json.dumps({
        "0": "even example indices", "1": "odd example indices",
        "ratios_per_example": [ratio_name(ratio) for ratio in ratios_for(args)],
        "shared_full_cache_condition": (
            "r100" if args.method == "progressive_neighborhood_snapkv_maxpool_pair"
            else None),
        "methods_per_example": (list(fusion_sweep_labels(args.fusion_alphas, args.method))
                                if args.method in ("snapkv_cross_head_fusion_sweep",
                                                   "snapkv_rank_weighted_fusion_sweep")
                                else list(NEIGHBORHOOD_PAIR_LABELS)
                                if args.method == "progressive_neighborhood_snapkv_maxpool_pair"
                                else list(SIMILARITY_PAIR_LABELS) if args.method == "similarity_snapkv_pair"
                                else list(DIRECT_PAIR_LABELS) if args.method == "direct_cross_snapkv_pair"
                                else list(PAIRED_LABELS) if args.method == "cross_layer_ablation_pair"
                                else [args.method]),
        "prefills_per_example": 1,
        "stage1_passes_per_example": 1 if args.method == "cross_layer_ablation_pair"
                                      else None,
    }, indent=2) + "\n")
    report = root / "baseline_check.json"
    if args.method not in ("snapkv_cross_head_fusion_sweep",
                            "snapkv_rank_weighted_fusion_sweep") and (
            not report.exists() or json.loads(report.read_text()).get("matched") is not True):
        subprocess.run(child_command("baseline", config_path),
                       env=child_env(devices[0]), check=True)
    processes = [subprocess.Popen(child_command("worker", config_path, worker),
                                  env=child_env(devices[worker]))
                 for worker in range(2)]
    try:
        while any(process.poll() is None for process in processes):
            if any(process.poll() not in (None, 0) for process in processes):
                raise RuntimeError("A Kaggle worker failed")
            time.sleep(2)
        if any(process.returncode != 0 for process in processes):
            raise RuntimeError("A Kaggle worker failed")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
    finalize(args, root)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("SHARED_SNAPKV_KAGGLE_FAILED")
        raise
