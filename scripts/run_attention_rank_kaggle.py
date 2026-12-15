#!/usr/bin/env python3
"""Single-GPU Qwen2.5-3B attention-rank curve on one LongBench task.

The repository may be mounted read-only under /kaggle/input. All generated
files go to --output-dir, which defaults to /kaggle/working.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoTokenizer, Qwen2ForCausalLM

from representation_kv.attention_rank_qwen import AttentionRankQwen
from representation_kv.snapkv_qwen import SnapKVQwen
from representation_kv.cross_head_snapkv_qwen import CrossHeadSnapKVQwen
from representation_kv.chunked_attention import (
    CHUNK_SIZE_ENV, prefill_chunk_size, register_qwen_chunked_attention,
)
from representation_kv.longbench import DEFAULT_TASKS, official_root, task_configs
from representation_kv.progress import configure_logging, log
from plot_results import plot_summary
from run_attention_rank_curve import check_full_baseline
from run_curve import ratio_name, write_summary
from run_longbench import run_condition
from score_longbench import score_condition


DEFAULT_RATIOS = (1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.01)
MODEL_REPO = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_MODEL_PATH = Path("/kaggle/working/qwen2.5-3b-instruct")


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=None,
                        help="Optional local checkpoint; otherwise download from Hugging Face")
    parser.add_argument("--task", choices=DEFAULT_TASKS, default="hotpotqa")
    parser.add_argument("--longbench-code", default=str(REPO_ROOT / "third_party/LongBench"))
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "datasets/longbench-v1"))
    parser.add_argument("--output-dir", default=None,
                        help="Defaults to /kaggle/working with a task-specific name")
    parser.add_argument("--ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS))
    parser.add_argument("--method", choices=("attention_rank", "snapkv",
                                             "snapkv_no_pool", "cross_head_snapkv",
                                             "cross_head_only", "global_raw_topk",
                                             "random_global_topk", "progressive_cross_head",
                                             "progressive_cross_head_neighborhood",
                                             "cross_head_pyramid",
                                             "cross_layer_cross_head",
                                             "cross_layer_stage2_only",
                                             "cross_layer_pooled_stage3",
                                             "cross_layer_ablation_pair",
                                             "direct_cross_snapkv_pair",
                                             "similarity_snapkv_pair",
                                             "progressive_neighborhood_snapkv_maxpool_pair",
                                             "snapkv_cross_head_fusion_sweep",
                                             "snapkv_rank_weighted_fusion_sweep",
                                             "cross_layer_pyramid"),
                        default="attention_rank")
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--kernel", type=int, default=1,
                        help="Optional odd-width max pooling; 1 disables pooling")
    parser.add_argument("--snapkv-kernel", type=int, default=5,
                        help="Odd-width average pooling kernel for SnapKV")
    parser.add_argument("--similarity-threshold", type=float, default=0.65,
                        help="Cosine cutoff for similarity-aware SnapKV pooling")
    parser.add_argument("--fusion-alphas", nargs="+", type=float,
                        default=[0.2, 0.5, 0.8, 1.0],
                        help="Cross-head weights for the shared-prefill SnapKV fusion sweep")
    parser.add_argument("--random-seed", type=int, default=12345,
                        help="Base seed for global random KV selection")
    parser.add_argument("--cross-head-normalization", choices=("percentile",),
                        default="percentile")
    parser.add_argument("--neighborhood-width", type=int, choices=(3, 5), default=5,
                        help="Same-head expansion width for progressive cross-head neighborhoods")
    parser.add_argument("--pyramid-beta", type=float, default=4.0,
                        help="PyramidKV arithmetic layer-budget slope")
    parser.add_argument("--cross-head-low", type=float, default=0.30)
    parser.add_argument("--cross-head-high", type=float, default=0.70)
    parser.add_argument("--cross-head-closeness", type=float, default=0.15)
    parser.add_argument("--cross-head-candidate-multiplier", type=float, default=1.20)
    parser.add_argument("--max-context", type=int, default=8192,
                        help="Model context including reserved generation tokens")
    parser.add_argument("--prefill-chunk-size", type=int, default=128,
                        help="Query block size for memory-bounded prefill attention")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="First N examples for a smoke run")
    parser.add_argument("--verify-only", action="store_true")
    return parser


def parse_args():
    return make_parser().parse_args()


def checkpoint_files_present(model_path: Path) -> bool:
    if not (model_path / "config.json").exists() or not (model_path / "tokenizer_config.json").exists():
        return False
    index_path = model_path / "model.safetensors.index.json"
    if index_path.exists():
        try:
            shards = set(json.loads(index_path.read_text())["weight_map"].values())
        except (KeyError, ValueError, TypeError):
            return False
        return bool(shards) and all((model_path / name).exists() for name in shards)
    return (model_path / "model.safetensors").exists()


def ensure_model_path(model_path: str | None) -> str:
    if model_path is not None:
        return str(Path(model_path).expanduser().resolve())
    destination = DEFAULT_MODEL_PATH
    if not checkpoint_files_present(destination):
        log.info("MODEL_DOWNLOAD_START repo=%s destination=%s", MODEL_REPO, destination)
        start = time.perf_counter()
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=MODEL_REPO, local_dir=str(destination),
                              ignore_patterns=["*.bin", "*.h5", "*.msgpack", "*.onnx", "*.tflite", "*.gguf"])
        except Exception as exc:
            raise RuntimeError(
                f"Could not download {MODEL_REPO}. Enable Kaggle Internet or pass "
                "--model-path with an attached checkpoint."
            ) from exc
        log.info("MODEL_DOWNLOAD_DONE seconds=%.2f destination=%s",
                 time.perf_counter() - start, destination)
    else:
        log.info("MODEL_DOWNLOAD_SKIPPED checkpoint=%s", destination)
    return str(destination)


def verify_inputs(args):
    names = [ratio_name(ratio) for ratio in args.ratios]
    if not names or args.ratios[0] != 1.0:
        raise ValueError("The first ratio must be 1.0 for the full-cache check")
    if len(names) != len(set(names)) or args.ratios != sorted(args.ratios, reverse=True):
        raise ValueError("Ratios must be unique percentages in descending order")
    if (args.window < 1 or args.kernel < 1 or args.kernel % 2 != 1
            or args.snapkv_kernel < 1 or args.snapkv_kernel % 2 != 1):
        raise ValueError("Window must be positive and pooling kernels must be positive odd")
    if not (0 <= args.cross_head_low < args.cross_head_high <= 1
            and args.cross_head_closeness >= 0
            and args.cross_head_candidate_multiplier >= 1):
        raise ValueError("Invalid cross-head score bands or candidate multiplier")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be positive")
    if args.prefill_chunk_size < 1:
        raise ValueError("--prefill-chunk-size must be positive")

    model_path = Path(args.model_path).expanduser().resolve() if args.model_path else None
    max_position_embeddings = 32768
    if model_path is not None:
        config_path = model_path / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing model config: {config_path}")
        config = json.loads(config_path.read_text())
        if config.get("model_type") != "qwen2" or config.get("num_hidden_layers") != 36:
            raise ValueError("Expected Qwen2.5-3B-Instruct (36 Qwen2 layers)")
        if not checkpoint_files_present(model_path):
            raise FileNotFoundError(f"Missing tokenizer or safetensors checkpoint under {model_path}")
        max_position_embeddings = config["max_position_embeddings"]

    prompts, maximums = task_configs(args.longbench_code)
    if args.task not in prompts or args.task not in maximums:
        raise ValueError(f"Missing official LongBench config for {args.task}")
    max_new = args.max_new_tokens or maximums[args.task]
    if not max_new < args.max_context <= max_position_embeddings:
        raise ValueError("max-context must exceed generation length and fit the model")
    source = Path(args.data_dir).expanduser().resolve() / f"{args.task}.jsonl"
    if not source.exists():
        raise FileNotFoundError(f"Missing LongBench task: {source}")
    with source.open(encoding="utf-8") as stream:
        first = next((json.loads(line) for line in stream if line.strip()), None)
    if first is None or not {"context", "input", "answers", "all_classes"} <= first.keys():
        raise ValueError(f"Invalid LongBench task file: {source}")
    official_root(args.longbench_code)
    log.info("INPUT_READY model=%s method=%s task=%s ratios=%s max_context=%d",
             model_path or f"{MODEL_REPO} (download on run)",
             args.method, args.task, ",".join(names), args.max_context)
    return names


def compressor_factory(args):
    if args.method == "snapkv":
        return lambda model, ratio: SnapKVQwen(
            model, ratio, args.window, args.snapkv_kernel)
    if args.method == "snapkv_no_pool":
        return lambda model, ratio: SnapKVQwen(model, ratio, args.window, 1)
    if args.method in ("cross_head_snapkv", "cross_head_only",
                       "cross_head_pyramid", "cross_layer_cross_head",
                       "cross_layer_stage2_only"):
        return lambda model, ratio: CrossHeadSnapKVQwen(
            model, ratio, args.window, args.cross_head_low,
            args.cross_head_high, args.cross_head_closeness,
            1.0 if args.method in ("cross_head_only", "cross_head_pyramid",
                                   "cross_layer_stage2_only")
            else args.cross_head_candidate_multiplier)
    if args.method in ("cross_layer_pooled_stage3", "cross_layer_ablation_pair"):
        return lambda model, ratio: SnapKVQwen(
            model, ratio, args.window, args.snapkv_kernel)
    return lambda model, ratio: AttentionRankQwen(
        model, ratio, args.window, args.kernel)


def output_name(args):
    if args.method == "snapkv":
        return f"qwen2_5_3b_snapkv_{args.task}"
    if args.method == "snapkv_no_pool":
        return f"qwen2_5_3b_snapkv_no_pool_{args.task}"
    if args.method == "cross_head_snapkv":
        return f"qwen2_5_3b_cross_head_snapkv_{args.task}"
    if args.method == "cross_head_only":
        return f"qwen2_5_3b_cross_head_only_{args.task}"
    if args.method == "global_raw_topk":
        return f"qwen2_5_3b_global_raw_topk_{args.task}"
    if args.method == "random_global_topk":
        return f"qwen2_5_3b_random_global_topk_{args.task}"
    if args.method == "progressive_cross_head":
        return f"qwen2_5_3b_progressive_cross_head_per_head_{args.task}"
    if args.method == "progressive_cross_head_neighborhood":
        return (f"qwen2_5_3b_progressive_cross_head_neighborhood"
                f"_w{args.neighborhood_width}_{args.task}")
    if args.method == "cross_head_pyramid":
        return f"qwen2_5_3b_cross_head_pyramid_{args.task}"
    if args.method == "cross_layer_cross_head":
        return f"qwen2_5_3b_cross_layer70_cross_head_{args.task}"
    if args.method == "cross_layer_stage2_only":
        return f"qwen2_5_3b_cross_layer70_stage2_{args.task}"
    if args.method == "cross_layer_pooled_stage3":
        return f"qwen2_5_3b_cross_layer70_pooled_stage3_{args.task}"
    if args.method == "cross_layer_ablation_pair":
        return f"qwen2_5_3b_cross_layer70_two_stage_ablations_{args.task}"
    if args.method == "direct_cross_snapkv_pair":
        return f"qwen2_5_3b_direct_cross_snapkv_{args.task}"
    if args.method == "similarity_snapkv_pair":
        return f"qwen2_5_3b_similarity_snapkv_maxpool_{args.task}"
    if args.method == "progressive_neighborhood_snapkv_maxpool_pair":
        return (f"qwen2_5_3b_progressive_neighborhood_snapkv_maxpool"
                f"_w{args.neighborhood_width}_{args.task}")
    if args.method == "snapkv_cross_head_fusion_sweep":
        return f"qwen2_5_3b_snapkv_cross_head_fusion_only_sweep_w{args.snapkv_kernel}_{args.task}"
    if args.method == "snapkv_rank_weighted_fusion_sweep":
        return f"qwen2_5_3b_snapkv_rank_weighted_fusion_sweep_w{args.snapkv_kernel}_{args.task}"
    if args.method == "cross_layer_pyramid":
        return f"qwen2_5_3b_cross_layer_pyramid_{args.task}"
    return f"qwen2_5_3b_attention_rank_no_pool_{args.task}"


def config_for(args):
    config = {key: value for key, value in vars(args).items() if key != "verify_only"}
    config.pop("prune_pair_traces", None)
    if args.method != "similarity_snapkv_pair":
        config.pop("similarity_threshold", None)
    if args.method not in ("snapkv_cross_head_fusion_sweep",
                           "snapkv_rank_weighted_fusion_sweep"):
        config.pop("fusion_alphas", None)
    if args.method != "random_global_topk":
        config.pop("random_seed", None)
    if args.method not in ("progressive_cross_head",
                           "progressive_cross_head_neighborhood",
                           "progressive_neighborhood_snapkv_maxpool_pair"):
        config.pop("cross_head_normalization", None)
    if args.method not in ("progressive_cross_head_neighborhood",
                           "progressive_neighborhood_snapkv_maxpool_pair"):
        config.pop("neighborhood_width", None)
    if args.method not in ("cross_layer_pyramid", "cross_head_pyramid"):
        config.pop("pyramid_beta", None)
    if args.method in ("cross_layer_cross_head", "cross_layer_stage2_only",
                       "cross_layer_pooled_stage3", "cross_layer_ablation_pair"):
        config["cross_layer_stage1_retention"] = 0.70
    if args.method == "cross_layer_ablation_pair":
        config["paired_methods"] = ["cross_layer_stage2_only",
                                    "cross_layer_pooled_stage3"]
        config["prefills_per_example"] = 1
        config["stage1_passes_per_example"] = 1
    if args.method == "direct_cross_snapkv_pair":
        config["paired_methods"] = ["cross_head_only", "snapkv"]
        config["prefills_per_example"] = 1
        config["score_passes_per_example"] = 1
    if args.method == "similarity_snapkv_pair":
        config["paired_methods"] = ["snapkv_maxpool", "snapkv_similarity_maxpool"]
        config["prefills_per_example"] = 1
        config["score_passes_per_example"] = 1
    if args.method == "progressive_neighborhood_snapkv_maxpool_pair":
        config["paired_methods"] = ["progressive_cross_head_neighborhood", "snapkv_maxpool"]
        config["shared_full_cache_condition"] = "r100"
        config["prefills_per_example"] = 1
        config["score_passes_per_example"] = 1
        config["max_pooling_width"] = args.snapkv_kernel
    if args.method == "snapkv_cross_head_fusion_sweep":
        config["sweep_methods"] = [
            f"snapkv_cross_head_fusion_a{round(alpha * 100):03d}"
            for alpha in args.fusion_alphas]
        config["save_score_traces"] = False
        config["prefills_per_example"] = 1
        config["score_passes_per_example"] = 1
        config["fusion_formula"] = "(1-alpha)*percentile(maxpool(raw))+alpha*(1+percentile(raw)-mean_other_heads(percentile(raw)))/2"
        config["max_pooling_width"] = args.snapkv_kernel
    if args.method == "snapkv_rank_weighted_fusion_sweep":
        config["sweep_methods"] = [
            f"snapkv_rank_weighted_fusion_a{round(alpha * 100):03d}"
            for alpha in args.fusion_alphas]
        config["save_score_traces"] = False
        config["prefills_per_example"] = 1
        config["score_passes_per_example"] = 1
        config["fusion_formula"] = "(1-alpha)*percentile(maxpool(raw))+alpha*percentile(raw)*(H-rank+1)/H"
        config["max_pooling_width"] = args.snapkv_kernel
    if args.method in ("progressive_cross_head",
                       "progressive_cross_head_neighborhood"):
        config["prefills_per_example"] = 1
        config["score_passes_per_example"] = 1
        config["historical_budget"] = "floor(ratio * kv_heads * historical_positions)"
        config["per_head_budget"] = "even_split_of_historical_budget_remainder_by_head_index"
        config["selection_order"] = "cross_head_rank_then_per_head_percentile"
        config["observation_window"] = "protected_per_kv_head_per_layer"
        if args.method == "progressive_cross_head_neighborhood":
            config["neighborhood_score"] = "max_center_percentile_within_same_head"
            config["final_selection"] = "per_head_topk_propagated_percentile_center_first_on_ties"
    if args.method == "cross_layer_pyramid":
        config["pyramid_budget_scope"] = "historical_prefix_layers_1_to_35"
        config["layer_zero"] = "full"
        config["observation_window"] = "protected_per_layer"
    if args.method == "cross_head_pyramid":
        config["pyramid_budget_scope"] = "historical_prefix_all_layers"
        config["observation_window"] = "protected_per_kv_head_per_layer"
    if args.method in ("cross_head_only", "global_raw_topk", "random_global_topk",
                       "progressive_cross_head", "progressive_cross_head_neighborhood",
                       "cross_head_pyramid",
                       "cross_layer_stage2_only",
                       "cross_layer_ablation_pair", "direct_cross_snapkv_pair"):
        config["cross_head_candidate_multiplier"] = 1.0
    if args.method == "attention_rank":
        config.pop("method", None)
        config.pop("snapkv_kernel", None)
    if args.method in ("snapkv_no_pool", "cross_head_snapkv", "cross_head_only",
                       "global_raw_topk", "random_global_topk", "progressive_cross_head",
                       "progressive_cross_head_neighborhood",
                       "cross_head_pyramid",
                       "cross_layer_cross_head", "cross_layer_stage2_only"):
        config.pop("snapkv_kernel", None)
    if args.method == "cross_layer_pyramid":
        config.pop("snapkv_kernel", None)
    if args.method not in ("cross_head_snapkv", "cross_head_only",
                           "cross_head_pyramid",
                           "cross_layer_cross_head",
                           "cross_layer_stage2_only", "cross_layer_ablation_pair",
                           "direct_cross_snapkv_pair"):
        for name in ("cross_head_low", "cross_head_high", "cross_head_closeness",
                     "cross_head_candidate_multiplier"):
            config.pop(name, None)
    return config


def load_model(model_path: str):
    dtype = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8
             and torch.cuda.is_bf16_supported() else torch.float16)
    log.info("MODEL_LOAD_START path=%s dtype=%s", model_path, dtype)
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    attention_backend = register_qwen_chunked_attention()
    log.info("ATTENTION_BACKEND name=%s prefill_chunk_size=%d",
             attention_backend, prefill_chunk_size())
    model = Qwen2ForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=dtype,
        attn_implementation=attention_backend,
    ).to(torch.device("cuda:0")).eval()
    if model.config.model_type != "qwen2" or model.config.num_hidden_layers != 36:
        raise ValueError("Expected Qwen2.5-3B-Instruct")
    log.info("MODEL_LOAD_DONE seconds=%.2f dtype=%s", time.perf_counter() - start, dtype)
    return model, tokenizer


def main():
    args = parse_args()
    if args.method.startswith("cross_layer_") or args.method in (
            "global_raw_topk", "random_global_topk", "progressive_cross_head",
            "progressive_cross_head_neighborhood", "similarity_snapkv_pair",
            "progressive_neighborhood_snapkv_maxpool_pair",
            "snapkv_cross_head_fusion_sweep", "snapkv_rank_weighted_fusion_sweep"):
        raise ValueError("Use run_snapkv_shared_kaggle_2gpu.py for this method")
    if args.output_dir is None:
        args.output_dir = f"/kaggle/working/{output_name(args)}"
    root = Path(args.output_dir).expanduser().resolve()
    configure_logging(None if args.verify_only else root / "run.log")
    names = verify_inputs(args)
    if args.verify_only:
        log.info("VERIFY_ONLY_DONE no_gpu_model_loaded=true no_results_written=true")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU accelerator before running")
    os.environ[CHUNK_SIZE_ENV] = str(args.prefill_chunk_size)
    args.model_path = ensure_model_path(args.model_path)
    verify_inputs(args)
    root.mkdir(parents=True, exist_ok=True)
    run_config = config_for(args)
    config_path = root / "run_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != run_config:
        raise RuntimeError(f"Run configuration differs from {config_path}; use a new output directory")
    config_path.write_text(json.dumps(run_config, indent=2) + "\n")

    model, tokenizer = load_model(args.model_path)
    args.tasks = [args.task]
    report = root / "baseline_check.json"
    if not report.exists() or json.loads(report.read_text()).get("matched") is not True:
        check_full_baseline(args, root, model, tokenizer,
                            compressor_factory=compressor_factory(args))
    for step, (ratio, name) in enumerate(zip(args.ratios, names), start=1):
        log.info("CONDITION_START name=%s step=%d/%d", name, step, len(names))
        condition = argparse.Namespace(**vars(args))
        condition.mode = "compressed"
        condition.ratio = ratio
        condition.output_dir = str(root / name)
        run_condition(condition, model=model, tokenizer=tokenizer,
                      compressor_factory=compressor_factory(args))
        score_condition(args.longbench_code, condition.output_dir, args.tasks)
        write_summary(root, names, args.tasks)
        try:
            plot_summary(root)
        except Exception:
            log.exception("PLOTS_FAILED condition=%s", name)
        log.info("CONDITION_DONE name=%s", name)
    log.info("RUN_DONE summary=%s", root / "curve_summary.csv")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("KAGGLE_RUN_FAILED")
        raise
