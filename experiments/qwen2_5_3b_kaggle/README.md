# Qwen2.5-3B attention-rank experiment on Kaggle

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
One GPU is used even if the Kaggle accelerator provides two.

## Kaggle notebook setup

1. Attach this repository as a Kaggle Dataset. Its directory under
   `/kaggle/input` is read-only.
2. Enable a GPU accelerator. Enable Internet if you need to install packages
   or download the model. Alternatively, attach the model checkpoint as a
   separate Kaggle input.
3. Run the following cells. Replace the model path in the offline option with
   the actual attached checkpoint directory.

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

Obtain the model with Internet enabled:

```python
from huggingface_hub import snapshot_download
model_path = snapshot_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct",
    local_dir="/kaggle/working/qwen2.5-3b-instruct",
)
```

For an attached offline model dataset, set `model_path` to its directory
instead. It must contain `config.json`, tokenizer files, and the safetensors
shards or index.

Check inputs without loading the model on GPU, then run a two-example smoke
test in its own output directory:

```python
runner = str(repo / "scripts/run_attention_rank_kaggle.py")
subprocess.run([sys.executable, runner, "--model-path", str(model_path),
                "--verify-only"], check=True)
subprocess.run([
    sys.executable, runner, "--model-path", str(model_path),
    "--task", "hotpotqa", "--limit", "2", "--max-context", "4096",
    "--max-new-tokens", "16", "--output-dir",
    "/kaggle/working/qwen3b_hotpotqa_smoke",
], check=True)
```

Run the full 200-example HotpotQA task at the runner's eight default ratios:

```python
subprocess.run([sys.executable, runner, "--model-path", str(model_path),
                "--task", "hotpotqa"], check=True)
```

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
