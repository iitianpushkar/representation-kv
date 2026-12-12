# Qwen2.5-3B attention-rank experiment on Kaggle

The [progressive-neighborhood versus SnapKV LongBench report](progressive_neighborhood_vs_snapkv_longbench_report.md)
compiles the method, full reported results for four tasks, and comparison
findings. Its [results CSV](progressive_neighborhood_vs_snapkv_results.csv)
preserves the supplied scores, prefill KV memory, and available decode speeds.

## GovReport and PassageRetrieval-en paired runs

Import [`progressive_neighborhood_vs_snapkv_maxpool_gov_report_passage_retrieval_en_2gpu_kaggle.ipynb`](progressive_neighborhood_vs_snapkv_maxpool_gov_report_passage_retrieval_en_2gpu_kaggle.ipynb)
to run both tasks sequentially in one Kaggle session. Each runs all 200 examples with
one prefill and attention-score pass per example, one shared `r100` baseline,
and separate 30%, 20%, 10%, 5%, and 1% decodes for progressive cross-head
neighborhood selection and width-5 max-pooled SnapKV. The notebooks use each
task's official answer length: 512 tokens for GovReport and 32 for
PassageRetrieval-en. The combined notebook includes two-example smoke tests,
separate resumable task roots, a combined comparison CSV, and two-panel PNG
plots against measured KV retention and prefill KV memory. The
[`GovReport`](progressive_neighborhood_vs_snapkv_maxpool_gov_report_2gpu_kaggle.ipynb)
and [`PassageRetrieval-en`](progressive_neighborhood_vs_snapkv_maxpool_passage_retrieval_en_2gpu_kaggle.ipynb)
single-task notebooks remain available.

## Qasper neighborhood versus max-pooled SnapKV

Import [`progressive_neighborhood_vs_snapkv_maxpool_qasper_2gpu_kaggle.ipynb`](progressive_neighborhood_vs_snapkv_maxpool_qasper_2gpu_kaggle.ipynb)
for the same paired comparison on all 200 LongBench Qasper examples. It uses
one prefill and attention-score pass per example, one shared `r100` baseline,
and separate 30%, 20%, 10%, 5%, and 1% decodes for progressive cross-head
neighborhood selection and width-5 max-pooled SnapKV. It uses Qasper's official
128-token answer limit. A two-example smoke test precedes the full two-T4 run.
Outputs include `paired_summary.csv`, `paired_comparison.csv`, and PNG plots
of score versus measured KV retention and prefill KV memory.

## 2Wiki neighborhood versus max-pooled SnapKV with one full-cache baseline

Import [`progressive_neighborhood_vs_snapkv_maxpool_2wikimqa_2gpu_kaggle.ipynb`](progressive_neighborhood_vs_snapkv_maxpool_2wikimqa_2gpu_kaggle.ipynb)
to compare progressive cross-head neighborhoods with width-5 max-pooled
SnapKV on all 200 LongBench 2WikiMultihopQA examples. A single model prefill
and unpooled attention-score pass per example serves both methods. Each
example gets one shared `r100` prediction under the output root, followed by
separate 30%, 20%, 10%, 5%, and 1% cache builds and decodes under
the two method directories. The progressive neighborhood width is 5 by
default and can be set to 3; SnapKV's max-pooling width remains 5. The
notebook runs CPU checks, a two-example GPU smoke test, the full two-T4 run,
and a combined summary with the shared baseline appearing once. SnapKV uses
`ceil(ratio * historical_positions)` per head; the progressive method splits
`floor(ratio * heads * historical_positions)` across heads, so use measured
KV MiB for close comparisons.

## Similarity-aware SnapKV max pooling on HotpotQA

Import [`similarity_aware_snapkv_maxpool_2gpu_kaggle.ipynb`](similarity_aware_snapkv_maxpool_2gpu_kaggle.ipynb)
to compare only width-5 max-pool SnapKV and similarity-aware width-5
max-pool SnapKV. Both use per-KV-head Top-K with the same seven historical
budgets, protected 32-token observation window, and one shared prefill and
attention-score pass per example. For each historical position, the new rule
compares its same-head value vector with the maximum-attention position in
its own centered window. Non-anchor positions at or above cosine threshold
0.65 are excluded; dissimilar positions receive the window maximum score.
If fewer than K candidates remain, ordinary max-pooled scores refill the
budget. Small prediction records contain exclusion and refill counts; this
paired run writes no per-example NPZ traces and removes old traces when
resuming in the same output directory. The notebook also includes an optional
`--prune-pair-traces` command to reclaim an existing folder without loading
the model. It includes CPU verification, a two-example GPU smoke run, the 200
example paired run, and a measured-memory comparison.

## Progressive cross-head ranks with neighborhood expansion on HotpotQA

The same neighborhood method is available for all 200 LongBench
2WikiMultihopQA examples in
[`progressive_cross_head_neighborhood_2wikimqa_2gpu_kaggle.ipynb`](progressive_cross_head_neighborhood_2wikimqa_2gpu_kaggle.ipynb).
It uses the same two-T4 shared-prefill runner, seven ratios, configurable
width 3 or 5, 32,768-token context, and 32-token answer limit. Its output
directory is separate from the HotpotQA run.

Import [`progressive_cross_head_neighborhood_hotpotqa_2gpu_kaggle.ipynb`](progressive_cross_head_neighborhood_hotpotqa_2gpu_kaggle.ipynb)
to run the neighborhood variant on the same 200 HotpotQA examples and seven
ratios as the per-head progressive experiment below. It shares one full
prefill and unpooled attention-score pass across ratios for each example.
After each head fills its historical quota by cross-head rank and within-head
percentile, every selected center propagates its percentile to same-head
neighbors in an odd-width window. Overlapping windows keep the maximum score.
A final per-head Top-K of propagated scores restores the original per-head
quota; ties favor selected centers, then earlier positions. The notebook uses
width 5 and can be switched to width 3. The last 32 prompt positions remain
protected outside the historical budget. Score traces save center masks,
expanded masks, propagated percentiles, and final masks for comparison with
the previous method. The notebook runs a CPU check and a two-example GPU smoke
test before the full curve.

## Progressive cross-head rank selection on HotpotQA

Import [`progressive_cross_head_hotpotqa_2gpu_kaggle.ipynb`](progressive_cross_head_hotpotqa_2gpu_kaggle.ipynb)
to run the new method on all 200 HotpotQA examples with two T4 workers. One
full prefill and unpooled attention-vote pass per example serves 70%, 50%,
30%, 20%, 10%, 5%, and 1% historical-retention conditions. Within each head,
historical scores become percentiles; at each position, heads are ranked by
percentile, then raw score, then head index. The historical KV-entry budget is
`floor(ratio * heads * prefix)` in every layer, split as evenly as possible
between heads. Each head fills its own quota from its Rank 1 candidates,
then Rank 2 and later ranks as needed; within a rank it takes the highest
percentiles for that head. No neighborhood expansion is applied. The latest
32 prompt positions stay protected in every head,
outside that budget. Generated K/V entries are appended during decoding.
The notebook runs a CPU check, two-example GPU smoke test, full experiment,
and result inspection. Score traces include the zero-based cross-head rank.

## Random global Top-K over historical KV entries

Import [`random_global_topk_2wikimqa_2gpu_kaggle.ipynb`](random_global_topk_2wikimqa_2gpu_kaggle.ipynb)
to run a seeded random-selection control on the same 200 LongBench
2WikiMultihopQA examples and seven ratios as the global raw-score experiment.
Each layer draws one uniform priority for every KV-head × historical-position
entry and retains the highest `heads × ceil(ratio × historical_positions)`.
The latest 32 positions remain protected in every head. The draw is fixed per
example and layer and shared across ratios, so selected sets are nested.
No attention-vote score pass is used for the selection. The total retained
KV count matches the direct cross-head, SnapKV, and raw global Top-K runs.

## Global raw-score Top-K over all historical KV entries

Import [`global_raw_topk_2wikimqa_2gpu_kaggle.ipynb`](global_raw_topk_2wikimqa_2gpu_kaggle.ipynb)
to run a 2WikiMultihopQA experiment that ranks all head × historical-position
KV entries within each layer by their unpooled attention votes. It retains
the highest `heads × ceil(ratio × historical_positions)` entries at 70%, 50%,
30%, 20%, 10%, 5%, and 1%. The latest 32 prompt positions are excluded from
Top-K and remain protected in every head.
One prefill and score pass per example serves all ratios. The total retained
KV count matches the earlier methods at each ratio, though head counts differ.

## Direct cross-head versus SnapKV on 2WikiMultihopQA

Import [`direct_cross_vs_snapkv_2wikimqa_2gpu_kaggle.ipynb`](direct_cross_vs_snapkv_2wikimqa_2gpu_kaggle.ipynb)
to compare direct cross-head selection with original width-5 pooled SnapKV on
the 200 staged LongBench 2WikiMultihopQA examples. It runs 70%, 50%, 30%,
20%, 10%, 5%, and 1% historical retention with a protected 32-token window,
32,768-token context, and 32-token answer limit. Both methods and all ratios
reuse one full model prefill and unpooled attention score pass per example.
The paired runner pools those scores for SnapKV and leaves them unpooled for
direct cross-head selection. Two T4 workers split the examples; each method
gets its own result directory under the common output root.

## Direct cross-head selection with PyramidKV budgets

Import [`cross_head_pyramid_2gpu_kaggle.ipynb`](cross_head_pyramid_2gpu_kaggle.ipynb)
to run the direct cross-head method at only 10%, 5%, and 1% average historical
retention per layer. Set `BETA` once in the setup cell (currently 2.0) to
control PyramidKV's arithmetic schedule, which distributes the
same total historical budget across all 36 layers. The cross-head decision
fills each layer's combined two-head budget directly. Layer 0 participates
in the pyramid, and the latest 32 prompt positions stay protected per head.
There is no cross-layer token mask or subsequent within-head selection.
One prefill per example serves all three ratios. Results go to
`/kaggle/working/cross_head_pyramid_beta2_10_5_1/` with the current setting;
the folder name follows `BETA` automatically.

## Cross-layer Stage 1 with PyramidKV budgets

Import [`cross_layer_pyramid_only_2gpu_kaggle.ipynb`](cross_layer_pyramid_only_2gpu_kaggle.ipynb)
to run only cross-layer attention-rank selection with arithmetic PyramidKV
budgets at 10%, 5%, 1%, 0.5%, and 0.1% average historical retention per
compressed layer. Layer 0 remains full; layers 1–35 share the requested
historical budget in a descending schedule with beta 4. The final 32 prompt
tokens remain protected in every layer. The method preserves the existing
cross-layer percentile-change ranking and has no later selection stage.
One prefill per example serves all five ratios. Actual global retention is
higher than the requested per-layer average because of the full layer 0 and
protected window. Output conditions are `r010`, `r005`, `r001`, `r0005`, and
`r0001` under `/kaggle/working/cross_layer_pyramid_beta4_10_5_1_0p5_0p1/`.

## Direct cross-head selection

Import [`cross_head_only_2gpu_kaggle.ipynb`](cross_head_only_2gpu_kaggle.ipynb)
to run only the direct cross-head method at 10%, 5%, and 1% final historical
KV budgets on 200 HotpotQA examples. It scores both KV heads at every prompt
position, compares their percentile ranks, and fills the final combined
head-token budget in one selection pass. It has no cross-layer mask, pooling,
or subsequent within-head pass. One prefill per example serves all three
ratios; layer 0 follows the same cross-head selection as other layers.

## Two cross-layer ablations

Import [`cross_layer70_two_stage_ablations_2gpu_kaggle.ipynb`](cross_layer70_two_stage_ablations_2gpu_kaggle.ipynb)
to run only two methods at final 10%, 5%, and 1% budgets on the same 200
HotpotQA examples. Both begin with the existing 70% cross-layer rule, keeping
layer 0 full during Stage 1. The Stage 1 + Stage 2 method lets the cross-head
decision fill the final budget directly. The Stage 1 + Stage 3 method first
compacts to the Stage 1 positions, then recomputes SnapKV attention votes over
that retained cache, applies width-5 average pooling in retained-token order,
and independently selects each KV head's final entries. Both protect the
latest 32 prompt positions. A single prefill and Stage 1 pass per example
serves both methods and all three final ratios; post-Stage 1 pooled scores
are computed from that same prefill. The notebook writes the two methods to
separate folders under
`/kaggle/working/cross_layer70_two_stage_ablations_10_5_1/`.

## Three-stage cross-layer and cross-head experiment

Import [`cross_layer70_cross_head_2gpu_kaggle.ipynb`](cross_layer70_cross_head_2gpu_kaggle.ipynb)
for the hybrid-only run. It performs one full prefill and one 70% cross-layer
candidate pass per HotpotQA example, then reuses them for final 10%, 5%, and 1%
cross-head cache builds and decodes. Stage 1 keeps layer 0 full and retains
70% of historical prefix positions in later layers; the latest 32 positions
remain protected. Stage 2 compares unpooled KV-head scores only at the shared
Stage 1 positions. Stage 3 applies within-head selection to the same combined
final KV budget as SnapKV. No control method runs in this notebook.

The full output root is
`/kaggle/working/cross_layer70_cross_head_10_5_1/`, with `r010/`, `r005/`,
and `r001/` condition folders. A separate `_smoke` root holds the two-example
check. Each NPZ trace records all three selection masks.

## Cross-head SnapKV experiment

Import [`cross_head_snapkv_2gpu_kaggle.ipynb`](cross_head_snapkv_2gpu_kaggle.ipynb)
to run standard SnapKV, no-pooling independent SnapKV, and two-stage cross-head
selection at only 10%, 5%, and 1% on the same 200 HotpotQA prompts. The new
`run_snapkv_shared_kaggle_2gpu.py` launcher partitions examples between T4s.
Within each method, one full prompt prefill and score pass serves all three
ratios of an example. The new method scores both KV heads
at every original prompt position before pruning. It compares per-head score
percentiles to create an oversized candidate mask, then applies each head's
original unpooled attention scores within that mask. The combined final
historical K/V count matches independent SnapKV. The latest 32 prompt positions
are protected in both heads. The notebook runs the CPU check, two-example GPU
smoke tests, full two-T4 curves, and a measured-memory comparison.

The Stage 1 cutoffs are low percentile 0.30, high percentile 0.70, closeness
0.15, and candidate multiplier 1.20. These are command-line parameters and
are saved in each run's configuration and score traces. Stage 1 may restore
the highest-scoring rejected pairs if needed to meet the requested candidate
and final cache budgets; inspect `stage1_candidates` in each NPZ trace to
observe this case. No pooling is applied to the cross-head scores.

## SnapKV comparison on the same HotpotQA setup

Import [`snapkv_2gpu_kaggle.ipynb`](snapkv_2gpu_kaggle.ipynb) after attaching
an updated copy of this repository as a Kaggle Dataset. Select GPU T4 ×2 and
enable Internet. The notebook uses the same Qwen2.5-3B-Instruct checkpoint,
200 staged HotpotQA records, 32,768-token context, 32-token answer limit,
128-query prefill chunks, greedy decoding, two-GPU ratio split, scoring, and
requested ratios as the attention-rank notebook. It downloads the model on
the first actual run and writes to a separate SnapKV output directory.

The SnapKV baseline selects historical prompt K/V independently per layer and
KV head. It uses the last 32 prompt queries, causal attention votes, and the
official implementation's average pooling with kernel 5. The most recent 32
tokens remain in each layer. During decoding, generated K/V is appended, as
in the existing prefill-only experiment. For GQA, votes from query heads that
share a KV head are averaged before that KV head's Top-K selection. Its first
layer is compressed, unlike the cross-layer method, so compare the measured
`global_retention_prefill` or `kv_mib_prefill` in each curve summary rather
than matching rows by their `rXXX` names alone.

Run the same launcher without the notebook if desired:

```bash
python3 -u scripts/run_attention_rank_kaggle_2gpu.py \
  --method snapkv --task hotpotqa --max-context 32768 \
  --prefill-chunk-size 128 \
  --output-dir /kaggle/working/qwen3b_hotpotqa_snapkv_2gpu_ctx32768_chunk128
```

This runs the same **prefill-only, no-pooling, cross-layer Top-K** method as the
7B experiment, using [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
and one LongBench v1 task.
HotpotQA is the default task. All prompt tokens receive full causal attention
at each layer; only persistent prompt K/V are selected after attention.
Generated K/V are retained. The default eight ratios remain 100%, 70%, 50%,
30%, 20%, 10%, 5%, and 1%.

The 3B checkpoint has 36 Qwen2 layers, whereas the cluster experiment checks
for 28 layers. Use `scripts/run_attention_rank_kaggle.py` for this model.
The runner chooses BF16 when the selected GPU supports it and FP16 otherwise.
On a T4 it uses FP16. `run_attention_rank_kaggle.py` uses one GPU; the
two-GPU launcher below uses both T4s independently.

## Kaggle notebook setup

For a ready-to-import notebook, use
[`attention_rank_2gpu_kaggle.ipynb`](attention_rank_2gpu_kaggle.ipynb).
It installs dependencies, checks the attached Dataset, runs a two-example
smoke test, and launches the full HotpotQA curve on both T4s at the model's
32,768-token context limit. With 32 tokens reserved for generation, none of
the 200 staged HotpotQA prompts exceeds the 32,736-token prompt limit; the
longest prompt is 17,684 tokens. The smoke test includes a 17,322-token
prompt to check whether the selected T4 environment can handle long prefill.
The Kaggle runners split prefill attention into 128-query blocks while each
query still attends to its full causal history. This bounds the temporary
attention workspace that exhausted GPU memory in the unblocked 11,787-token
baseline. The notebook uses new output directories for this revised run.
Attach the updated repository Dataset, enable Internet, and select GPU T4 ×2
before running all cells.

1. Attach this repository as a Kaggle Dataset. Its directory under
   `/kaggle/input` is read-only.
2. Enable Internet and a GPU accelerator (two T4s for the two-GPU launcher).
   The runner downloads the model from Hugging Face when the actual run starts.
   Alternatively, attach the checkpoint as a Kaggle input and pass `--model-path`.
3. Run the following cells.

Find the attached repository:

```python
from pathlib import Path
matches = list(Path("/kaggle/input").rglob("scripts/run_attention_rank_kaggle.py"))
assert len(matches) == 1, matches
repo = matches[0].parents[1]
print(repo)
```

Install the packages needed by the runner while retaining Kaggle's CUDA-enabled
PyTorch build. The code imports directly from the read-only dataset, so an
editable package install is not needed:

```python
import subprocess, sys
subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers==4.57.1", "accelerate>=1.0,<2", "huggingface-hub>=0.34,<1",
    "rouge>=1.0.1,<2", "jieba>=0.42,<1", "fuzzywuzzy>=0.18,<1",
    "nltk>=3.8,<4", "matplotlib>=3.8,<4",
], check=True)
```

`--verify-only` checks the task data and arguments without downloading or
loading the model. The first actual run downloads the checkpoint to
`/kaggle/working/qwen2.5-3b-instruct`; later runs in the same session reuse it.
Then run a two-example smoke test in its own output directory:

```python
runner = str(repo / "scripts/run_attention_rank_kaggle.py")
subprocess.run([sys.executable, runner, "--verify-only"], check=True)
subprocess.run([
    sys.executable, runner,
    "--task", "hotpotqa", "--limit", "2", "--max-context", "4096",
    "--max-new-tokens", "16", "--output-dir",
    "/kaggle/working/qwen3b_hotpotqa_smoke",
], check=True)
```

Run the full 200-example HotpotQA task at the runner's eight default ratios:

```python
subprocess.run([sys.executable, runner, "--task", "hotpotqa"], check=True)
```

### Use both Kaggle T4 GPUs

After updating the attached repository Dataset to include
`scripts/run_attention_rank_kaggle_2gpu.py`, run the two-GPU launcher instead
of the single-GPU full-run cell above. With the Dataset path supplied for this
project:

```python
repo = Path("/kaggle/input/datasets/pushkarsingh2005/kv-cache")
runner2 = str(repo / "scripts/run_attention_rank_kaggle_2gpu.py")
assert Path(runner2).exists(), "Refresh the attached repo Dataset version"
subprocess.run([sys.executable, runner2, "--verify-only"], check=True)
```

First check the two-GPU path on two examples in a separate directory:

```python
subprocess.run([
    sys.executable, runner2,
    "--task", "hotpotqa", "--limit", "2", "--max-context", "4096",
    "--max-new-tokens", "16", "--output-dir",
    "/kaggle/working/qwen3b_hotpotqa_2gpu_smoke",
], check=True)
```

Then run all 200 HotpotQA examples and eight ratios:

```python
subprocess.run([sys.executable, runner2, "--task", "hotpotqa"], check=True)
```

The launcher runs the baseline check on T4 number 0, then starts two model
processes with separate `CUDA_VISIBLE_DEVICES` settings. Worker 0 handles
100%, 50%, 20%, and 5%; worker 1 handles 70%, 30%, 10%, and 1%. The workers
load their models one at a time to limit CPU RAM peaks, but infer concurrently.
Each owns different `rXXX/` directories. After both succeed, the launcher
checks that every example is present and writes the combined summary and
plots. Repeating the same command resumes completed examples. Worker logs and
`parallel_plan.json` are written under the output root. The single- and
two-GPU runners can resume each other's output with identical settings, but
must not run simultaneously against the same directory.

For an attached offline checkpoint, add `"--model-path", "/kaggle/input/.../model"`
to the runner command. The directory must contain `config.json`, tokenizer
files, and the safetensors checkpoint. This skips the Hugging Face download.

Each T4 must hold its own model and attention calculation. The default 8192
token context may be too large for some T4 software configurations; start with
the 4096-token smoke run. If the full run runs out of memory, retry with
`--max-context 4096` and a new output directory. This changes prompt
truncation and therefore the experiment condition.

For a shorter first curve, add `"--ratios", "1", "0.5", "0.2", "0.1"` to that
call and use a new `--output-dir`. Do not mix different ratios or context
limits in the same result directory. The default model context limit is 8192
tokens, including the task's 32 reserved generation tokens. Prompts exceeding
the limit are truncated in the middle and recorded in the outputs. Increasing
`--max-context` toward 32768 needs more GPU memory and time.
Because this default context is shorter than the 7B cluster experiment's 32K
limit, its task scores are not a direct model-size comparison with that run.

## Outputs and resuming

The default output is
`/kaggle/working/qwen2_5_3b_attention_rank_no_pool_hotpotqa/`.
It contains the full-cache baseline check, `run_config.json`, task predictions,
LongBench scores, per-example NPZ traces, curve summaries, plots, and logs.
Running the same command again in the same environment skips completed
examples. A changed run configuration is rejected.

Kaggle [saves files from `/kaggle/working`](https://www.kaggle.com/docs/notebooks)
as notebook output when the notebook version is saved. To resume in a later notebook session, attach the previous
output as an input and copy its experiment directory into `/kaggle/working`
before rerunning the exact same command. The full eight-ratio run may need
multiple Kaggle sessions; first use the smoke run to measure time and GPU
memory. The model download also occupies working-disk space unless the model
is attached as an input dataset.
