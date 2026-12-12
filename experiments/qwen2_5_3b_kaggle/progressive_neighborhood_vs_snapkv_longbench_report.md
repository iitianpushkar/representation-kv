# Progressive cross-head neighborhoods versus max-pooled SnapKV on LongBench

**Status:** Four of the five staged LongBench tasks have reported results. GovReport is pending. This report transcribes the aggregate results supplied in the conversation; the underlying Kaggle prediction files were not available in this checkout. The complete numeric transcription, including available decode speeds, is in [progressive_neighborhood_vs_snapkv_results.csv](progressive_neighborhood_vs_snapkv_results.csv).

## Research question and experimental design

The experiment asks whether cross-head token importance followed by same-head neighborhood expansion retains more useful KV entries than width-5 max-pooled SnapKV at comparable cache sizes. Both methods prune *historical prompt KV entries* after full prefill; the most recent 32 prompt positions remain protected in every KV head. Generated-token KV entries are appended during decoding.

The model is Qwen2.5-3B-Instruct. Each reported task has 200 LongBench v1 examples. The maximum context is 32,768 tokens, generation is greedy, and the task-specific LongBench answer limits are 32 tokens for HotpotQA, 2WikiMultihopQA, and PassageRetrieval-en, and 128 for Qasper. The official metrics are QA F1 for the three question-answering tasks and the LongBench retrieval score for PassageRetrieval-en. That retrieval metric gives partial credit when a prediction contains several numbers. The requested historical retention ratios are 1%, 5%, 10%, 20%, and 30% for all four tasks; HotpotQA also has 50% and 70%. Requested ratios exclude the protected recent window, so measured total retention is slightly higher.

The 2WikiMultihopQA, Qasper, and PassageRetrieval-en paired runs use **one full model prefill and one unpooled attention-score pass per example** across both methods and all ratios. Each has one shared full-cache `r100` decode; compressed caches are built and decoded separately. HotpotQA's progressive and SnapKV results came from separate runs, and no HotpotQA full-cache result was supplied with them. The reported prefill KV memory is measured, not inferred from the ratio label.

### Progressive cross-head neighborhood selection

1. At each transformer layer, the last 32 prompt queries contribute causal attention votes over earlier positions. Query heads sharing a KV head are averaged to obtain one raw importance score per `(KV head, historical position)`.
2. Raw scores are converted to percentile ranks **within each KV head**. At each historical position, the KV heads are ranked by percentile. Equal percentiles are broken by higher raw attention score, then head index.
3. For `H` KV heads and `W` historical positions, the total budget is `floor(r × H × W)`. It is divided as evenly as possible among heads. Each head fills its quota from its own Rank 1 entries, then Rank 2 and later entries; within a rank, higher percentile comes first. These entries are neighborhood centers.
4. Each center expands to a width-5 window in the **same head**. Its percentile is propagated to neighboring candidates. Where windows overlap, a candidate receives the maximum propagated percentile.
5. Each head takes a final Top-K of expanded candidates using its original center count as K. Equal propagated scores favor centers and then earlier positions. The protected recent 32 positions are added afterward.

The implementation is in [cross_head_snapkv.py](../../representation_kv/cross_head_snapkv.py) and the paired runner in [run_snapkv_shared_kaggle_2gpu.py](../../scripts/run_snapkv_shared_kaggle_2gpu.py).

### SnapKV comparison

SnapKV uses the same unpooled attention votes in the paired runs, applies width-5 **max pooling within each KV head**, then selects that head's highest-scoring historical positions. It uses `ceil(r × W)` entries per head and protects the same recent 32 positions. This small rounding difference explains the tiny measured memory differences between methods. The max-pool implementation is in [similarity_snapkv.py](../../representation_kv/similarity_snapkv.py).

## Reported scores and prefill KV memory

The difference column is **progressive score minus SnapKV score**; positive values favor progressive. Memory columns are MiB. Scores should be compared *within* each task because QA F1 and the retrieval score are different metrics.

### 2WikiMultihopQA — QA F1

Full-cache `r100`: **36.33** score, **266.31 MiB**.

| Ratio | Progressive | SnapKV | Difference | Progressive MiB | SnapKV MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 30.06 | 30.30 | -0.24 | 3.77 | 3.79 |
| 5% | 33.79 | 35.30 | -1.51 | 14.38 | 14.40 |
| 10% | 34.42 | 35.42 | -1.00 | 27.64 | 27.66 |
| 20% | 35.13 | 36.13 | -1.00 | 54.15 | 54.18 |
| 30% | 35.81 | 36.17 | -0.36 | 80.67 | 80.70 |

SnapKV leads at every reported ratio. Its 30% score is 0.16 points below the full-cache score.

### Qasper — QA F1

Full-cache `r100`: **37.13** score, **183.57 MiB**.

| Ratio | Progressive | SnapKV | Difference | Progressive MiB | SnapKV MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 17.70 | 19.87 | -2.17 | 2.94 | 2.97 |
| 5% | 28.64 | 26.43 | +2.21 | 10.24 | 10.26 |
| 10% | 32.14 | 32.16 | -0.02 | 19.36 | 19.39 |
| 20% | 35.74 | 35.67 | +0.07 | 37.61 | 37.63 |
| 30% | 35.85 | 36.12 | -0.27 | 55.85 | 55.87 |

The clearest progressive gain is at 5% (+2.21 points). The two methods are nearly tied from 10% through 30%; SnapKV's 30% score is 1.01 points below full cache.

### PassageRetrieval-en — LongBench retrieval score

Full-cache `r100`: **50.00** score, **455.07 MiB**. The official metric can award fractional credit within an example, so a 0.5-point difference does not necessarily mean one changed example.

| Ratio | Progressive | SnapKV | Difference | Progressive MiB | SnapKV MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 33.50 | 35.50 | -2.00 | 5.66 | 5.68 |
| 5% | 46.00 | 50.50 | -4.50 | 23.81 | 23.84 |
| 10% | 46.00 | 50.00 | -4.00 | 46.51 | 46.54 |
| 20% | 49.00 | 50.00 | -1.00 | 91.91 | 91.93 |
| 30% | 50.50 | 50.00 | +0.50 | 137.30 | 137.32 |

SnapKV leads at 1% through 20%. At 5%, its 50.50 score matches progressive's 30% score while using about **5.8 times less** prefill KV memory. Both 50.50 results exceed the full-cache score by only 0.5 points; that small difference alone is not evidence of a general improvement over full cache.

### HotpotQA — QA F1

The supplied HotpotQA comparison has no full-cache `r100` score.

| Ratio | Progressive | SnapKV | Difference | Progressive MiB | SnapKV MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 37.57 | 39.83 | -2.26 | 5.84 | 5.87 |
| 5% | 43.72 | 45.60 | -1.88 | 24.75 | 24.77 |
| 10% | 46.49 | 46.00 | +0.49 | 48.38 | 48.40 |
| 20% | 46.68 | 45.93 | +0.75 | 95.64 | 95.66 |
| 30% | 46.56 | 46.47 | +0.09 | 142.90 | 142.93 |
| 50% | 46.19 | 46.59 | -0.40 | 237.44 | 237.44 |
| 70% | 46.61 | 46.45 | +0.16 | 331.95 | 331.98 |

SnapKV leads at 1%, 5%, and 50%. Progressive leads at 10%, 20%, 30%, and 70%, with its largest HotpotQA lead at 20% (+0.75 points).

## What the comparison shows

- **Aggressive pruning favors SnapKV more often.** SnapKV leads at 1% on all four reported tasks and at 5% on three of four. Qasper at 5% is the notable exception, favoring progressive by 2.21 points.
- **Moderate budgets are task dependent.** At 20%, progressive leads on HotpotQA and narrowly on Qasper, while SnapKV leads on 2WikiMultihopQA and PassageRetrieval-en. At 30%, each method leads on two tasks.
- **Quality differences are selection effects at nearly equal cache size.** At each reported task and ratio, prefill KV memory differs by at most about 0.03 MiB. The requested ratio and rounding policy are therefore not enough to explain multi-point score gaps.
- **SnapKV decodes faster in the paired runs.** At 5%, its measured decode rates are 22.84 versus 19.06 tokens/s on 2WikiMultihopQA, 23.12 versus 19.36 on Qasper, and 22.43 versus 18.95 on PassageRetrieval-en—about 18–20% higher. HotpotQA decode rates were not supplied.

These aggregates establish no consistent overall quality gain for progressive cross-head neighborhoods over max-pooled SnapKV. The method appears useful on particular task–budget combinations, especially Qasper at 5% and HotpotQA at 10–20%, while SnapKV is more reliable at the smallest budgets in these reports.

## Evidence limits and next result

The scores above are aggregate results from one run per condition, with no per-example predictions or uncertainty estimates included here. Differences such as 0.02–0.75 points should not be treated as statistically resolved. A paired per-example analysis would show whether gains come from many examples or a few. GovReport, the fifth staged task, has a prepared [combined Kaggle notebook](progressive_neighborhood_vs_snapkv_maxpool_gov_report_passage_retrieval_en_2gpu_kaggle.ipynb) but no reported result yet. Its ROUGE-L scores should be added as a separate task section when available.
