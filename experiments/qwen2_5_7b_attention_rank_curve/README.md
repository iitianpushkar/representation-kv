# Qwen2.5-7B cross-layer attention-rank retention

This experiment selects persistent prompt K/V after each layer's **full causal
prefill attention**. It does not prune hidden states or generated-token K/V.
The runner follows the existing LongBench protocol and writes to a separate
output directory.

## Method

At each layer, the final 32 prompt queries vote for earlier prefix keys using
causally masked attention probabilities. The votes are summed across queries,
averaged across query heads, and converted to percentile ranks among prefix
tokens. Query heads in a GQA group share the corresponding KV head. There is
no positional max pooling in the default method. An optional `--kernel 7`
ablation applies pooling before head averaging.

Layer 1 retains every token and initializes each prefix token's reference
percentile. At each later layer, a prefix token's score is its current
percentile minus its percentile at the **last layer where it was retained**.
The top `ceil(ratio * prefix_tokens)` prefix tokens are stored, plus the entire
observation window. The reference is updated only for selected tokens; a token
not kept in one layer remains eligible at the next layer. Tied scores favor
earlier positions. If the prompt is shorter than the observation window, all
tokens are retained. All generated K/V are appended without pruning.

The requested ratio applies to the prefix in layers after Layer 1. Measured
global retention is higher because Layer 1 and the observation window are
fully retained, and it rises during generation as all new K/V are appended.
Compare conditions using measured KV bytes or measured global retention.

## Setup and execution

On the login node, follow the root README to create `.venv`, install this
package, and download the Qwen2.5-7B-Instruct checkpoint to
`models/qwen2.5-7b-instruct/`. The LongBench v1 files are committed here.
From the repository root:

```bash
source .venv/bin/activate
python scripts/verify_attention_rank_small.py
python scripts/verify_attention_rank_shared_small.py
python scripts/run_attention_rank_shared.py --verify-only
```

The preflight checks model and data paths without loading the GPU model or
writing results. In an H100 allocation, run a separate smoke experiment:

```bash
python -u scripts/run_attention_rank_shared.py \
  --output-dir results/qwen2_5_7b_attention_rank_smoke \
  --tasks hotpotqa --limit 2 --max-context 4096 --max-new-tokens 16
```

Submit the full run **from the repository root**:

```bash
sbatch jobs/run_attention_rank_curve_1gpu.slurm
```

This cluster-specific Slurm file requests one `3g.40gb` H100 MIG GPU, one
task, four CPUs, 48 GiB host RAM, and 24 hours. It activates the cluster
virtual environment and runs `scripts/run_attention_rank_shared.py` with the
same five tasks and eight ratios as the four-GPU job. For each prompt, the
runner performs one full-context prefill, computes attention percentiles once
per layer, and builds each ratio's cache from those shared tensors. It decodes
the ratios separately and writes each prediction and trace immediately. If a
job stops midway through a prompt, resubmission repeats only that prompt's
prefill and skips its completed ratios. Outputs and `run_config.json` remain
compatible with the older ratio-by-ratio script when arguments are identical.
The per-condition `prefill_seconds` includes the shared attention pass and
that ratio's cache build. The prediction rows also record those parts as
`shared_attention_prefill_seconds` and `cache_build_seconds`. Sum shared
attention once per example, then add each ratio's cache build and decode time
to estimate actual work; summing `prefill_seconds` across ratios repeats the
shared portion.

The default ratios are 100%, 70%, 50%, 30%, 20%, 10%, 5%, and 1%. The five
default tasks are Qasper, HotpotQA, 2WikiMultihopQA, GovReport, and
PassageRetrieval-en. The checkpoint loads once for the entire sweep. A
100%-retention token comparison against unmodified Qwen runs before the sweep.

### Four-GPU single-node run

For the cluster paths and MIG GPU type supplied for this experiment, submit:

```bash
sbatch jobs/run_attention_rank_curve_4gpu.slurm
```

This requests one node with four `3g.40gb` H100 MIG devices via
`--gpus-per-node`, four tasks, four CPUs per task, 48 GiB host RAM, and 48
hours. The `srun` step binds one allocated GPU to each task. Worker model
loads are serialized with a file lock to avoid four simultaneous CPU copies;
inference still runs in parallel after each model reaches its GPU. The job first checks
the 100% cache against unmodified Qwen on one GPU. It then launches four
independent processes through `srun`; each loads Qwen once on its own visible
GPU and runs two ratios. The default assignment is:

| Worker | Ratios |
| --- | --- |
| 0 | 100%, 20% |
| 1 | 70%, 10% |
| 2 | 50%, 5% |
| 3 | 30%, 1% |

Each ratio writes to its usual `rXXX/` directory, so workers do not write the
same prediction or score files. After all workers finish successfully, the
job checks that every task has its expected example indices and score file,
then writes the combined summary and plots. A worker failure stops the job
before finalization. Resubmitting the same script resumes finished examples;
the successful baseline check is reused. `worker_0.log` through
`worker_3.log` provide separate progress logs. `parallel_plan.json` records
the ratio assignment. The batch script uses the project and virtualenv paths
from the supplied cluster example; adjust them if those paths differ.

The shared output directory and run configuration are compatible with the
single-GPU script when its arguments match. Do not run single-GPU and
four-GPU jobs simultaneously against the same output directory. Confirm that
the chosen node can allocate four of the requested MIG devices; the resource
name and per-node availability are cluster specific. A 40 GiB MIG device is
still responsible for a complete Qwen model and one condition at a time.

## Outputs and limits

The default run root is `results/qwen2_5_7b_attention_rank_no_pool_curve/`.
It is separate from any earlier pooled run; do not combine their result files.
The root contains
`run.log`, `run_config.json`, `baseline_check.json`, `curve_summary.csv`,
`curve_summary.json`, plots, and a truncation report. Each ratio directory
contains prediction JSONL, official LongBench `scores.json`, and per-example
NPZ traces. Traces record each prompt token's percentile, signed difference,
selection decision, and previous retained layer. Observation-window values
are NaN because they are protected rather than ranked. The decode trace
records that all processed generated tokens were retained.

The method adds an observation-query attention calculation after full prefill
attention. Prefill FLOPs and peak memory are not reduced. This research path
supports one unpadded sequence, greedy decoding, and the pinned Qwen2.5 and
Transformers versions. The smoke run's shortened prompts and answers are for
correctness checks, not quality comparison. No full Qwen run is included in
this repository.
