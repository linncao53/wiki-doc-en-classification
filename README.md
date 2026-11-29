# Wiki-Doc Classification

This project asks when visual information improves document classification enough to justify the extra computation. It grew out of a proof of concept on older, degraded scans, where pages that remained readable to a person could become hard for a model to classify. English WIKI-DOC provides a controlled setting for comparing OCR text, page images, and spatial layout before evaluating how those findings transfer to real scans.

**[Fusion highlight](#fusion-and-selective-routing).** On the original split, the DistilBERT–DiT fixed-weight cascade reached **93.78% macro-F1** using DiT scores on **26.96% of test pages**. Across four splits, confidence routing beat random routing by **1.27–2.21 macro-F1 points** at matched DiT usage.

## Table of contents

- [Dataset and evaluation setup](#dataset-and-evaluation-setup)
- [Standalone model comparison](#standalone-model-comparison)
  - [Test F1 across splits](#test-f1-across-splits)
  - [Runtime and compute](#runtime-and-compute)
  - [Training curves and reliability](#training-curves-and-reliability)
  - [Per-class performance](#per-class-performance)
- [Fusion and selective routing (main contributions)](#fusion-and-selective-routing)
  - [Original-split fusion results](#original-split-fusion-results)
  - [Confidence routing versus random routing](#confidence-routing-versus-random-routing)
  - [Fusion pipelines](#fusion-pipelines)
- [Reproducibility and code examples](#reproducibility-and-code-examples)
- [Research references](#research-references)

## Dataset and evaluation setup

The experiments use the English WIKI-DOC subset of 217,866 documents across 110 classes, with 152,506 training, 32,680 validation, and 32,680 test documents. Each model uses the first page. I precomputed docTR OCR and cached the words, pixel-coordinate bounding boxes, and page dimensions so the text and multimodal runs could reuse the same OCR output.

DistilBERT reads the OCR words as a text sequence. LayoutXLM aligns OCR tokens with their bounding boxes and also receives the page image. Both models cap the text input at 512 tokens, so OCR text near the end of long pages can be dropped. DiT takes the RGB page resized to 224 × 224 pixels, which can make small text and fine visual details harder to distinguish.

| Model | Inputs |
| --- | --- |
| DistilBERT | Text extracted with docTR |
| DiT | Page images |
| LayoutXLM | OCR text, token bounding boxes, and page images |

![Three classification pipelines for OCR text, page images, and multimodal inputs](assets/pipeline.png)

### Experiment configuration

<details>
<summary>Training settings by model</summary>

| Setting | DistilBERT | DiT | LayoutXLM |
| --- | --- | --- | --- |
| Pretrained checkpoint | `distilbert-base-multilingual-cased` | `microsoft/dit-base` | `microsoft/layoutxlm-base` |
| Input | Cached docTR text, up to 512 tokens | First-page RGB image resized to 224 × 224 | First-page RGB image and up to 512 OCR tokens with aligned bounding boxes |
| Maximum optimizer steps | 20,000 | 20,000 | 10,000 |
| Original-split training batch per device | 16 | 32 | 2 (8 gradient-accumulation steps) |
| Learning rate | 5 × 10⁻⁵ | 5 × 10⁻⁵ | 5 × 10⁻⁵ |
| Warmup and validation cadence | 300 warmup steps, validation every 300 steps | 300 warmup steps, validation every 300 steps | 300 warmup steps, validation every 300 steps |
| Training seed and checkpoint selection | 42, best validation macro F1 | 42, best validation macro F1 | 42, best validation macro F1 |

</details>

The experiments use `wiki-doc-en-merged` from the [Amazon Science dataset release](https://huggingface.co/datasets/AmazonScience/MultilingualMultiModalClassification). Fujinuma et al. (2023) introduced WIKI-DOC in [*A Multi-Modal Multilingual Benchmark for Document Image Classification*](https://cdn.amazon.science/b0/1f/5bb340bf41f9acd3ff144c2f8448/a-multi-modal-multilingual-benchmark-for-document-image-classification.pdf).

### Sample pages from English WIKI-DOC

These first-page renders come from the benchmark’s training partition. Each image links to its original export.

| Volcano | OfficeHolder | Newspaper |
| :---: | :---: | :---: |
| [![Volcano training page](assets/wikidoc-samples/volcano.png)](https://drive.google.com/file/d/1Aqbf0jhfqIQJsM0KBM5xg2MNfb8_tBIW/view?usp=drivesdk) | [![OfficeHolder training page](assets/wikidoc-samples/officeholder.png)](https://drive.google.com/file/d/1aoDw9dItyz-Dg9uhEND8lGqMnSvitTBX/view?usp=drivesdk) | [![Newspaper training page](assets/wikidoc-samples/newspaper.png)](https://drive.google.com/file/d/1kZdkec6HoTmQ0AWGm4IdeqBd30pxeWAs/view?usp=drivesdk) |

### Repeated holdout protocol

For split seeds 42, 43, and 44, I pooled the original partitions, shuffled document positions within each class, and restored the original train, validation, and test counts for that class. The same saved assignments were used across models for each seed. Validation macro F1 guided checkpoint selection, and the test sets were held out for evaluation. Test documents can recur across repeats, so the split ranges describe observed sensitivity to document assignment.

## Standalone model comparison

These standalone experiment exports provide the baseline for the fusion study. The aligned fusion evaluation below reports its own original-split baseline scores.

Both tables report test F1 (%) on the original held-out split and three class-stratified repeated holdouts. The seed columns identify the data splits.

### Test F1 across splits

#### Macro F1

Macro F1 gives each class equal weight.

| Model | Original split | Split seed 42 | Split seed 43 | Split seed 44 |
| --- | ---: | ---: | ---: | ---: |
| DistilBERT | 90.23 | 93.74 | 87.74 | 89.54 |
| DiT | 76.20 | 84.63 | 81.00 | 82.85 |
| LayoutXLM | 92.24 | 93.99 | 92.39 | 94.52 |

LayoutXLM scored highest among the standalone models on each evaluated split. Across the three repeated holdouts, the best-to-worst macro F1 spread was 2.13 percentage points for LayoutXLM, 3.63 for DiT, and 6.00 for DistilBERT. These are descriptive ranges across three splits. DistilBERT came within 0.25 percentage points of LayoutXLM on split seed 42.

#### Weighted F1

Weighted F1 averages the per-class F1 scores, weighting each class by its number of examples in the test split.

| Model | Original split | Split seed 42 | Split seed 43 | Split seed 44 |
| --- | ---: | ---: | ---: | ---: |
| DistilBERT | 95.39 | 96.91 | 95.30 | 95.62 |
| DiT | 89.97 | 93.21 | 92.09 | 92.71 |
| LayoutXLM | 96.36 | 97.18 | 96.48 | 97.28 |

### Runtime and compute

<details>
<summary>Original-split runtime and Colab compute units</summary>

Experiments ran on Google Colab Pro+ using NVIDIA L4 and A100 GPUs. Compute costs are reported in Colab compute units (CU).

| Measurement | DistilBERT | DiT | LayoutXLM |
| --- | ---: | ---: | ---: |
| Test macro F1 | 90.23% | 76.20% | 92.24% |
| Shared OCR precompute | 2,319 min (L4) | N/A | 2,319 min (L4) |
| Training including validation | 185 min | 1,092 min | 1,685 min |
| Test evaluation and export | 9 min | 121 min | 143 min |
| GPU for training and evaluation | L4 | A100 | A100 |
| Compute units (CU) | 64.50 | 107.15 | 221.00 |

DistilBERT and LayoutXLM reused the same OCR cache. The OCR row shows the shared precompute time for each pipeline that used it. These are recorded runtimes on different GPUs, and the test timing includes export. At the time of these experiments, the hourly GPU rates were 1.54 CU/hour for the L4 and 5.30 CU/hour for the A100.

</details>

### Training curves and reliability

Expand each model to see its original Matplotlib figures for training and performance across splits.

<details>
<summary>DistilBERT</summary>

**Original split**

![DistilBERT original-split training curves](assets/training-curves/distilbert-original-training.png)

**Repeated holdouts (split seeds 42, 43, and 44)**

![DistilBERT repeated-split training curves](assets/training-curves/distilbert-repeated-training.png)

**Overall reliability**

![DistilBERT overall reliability plot](assets/training-curves/distilbert-overall-reliability.png)

</details>

<details>
<summary>DiT</summary>

**Original split**

![DiT original-split training curves](assets/training-curves/dit-original-training.png)

**Repeated holdouts (split seeds 42, 43, and 44)**

![DiT repeated-split training curves](assets/training-curves/dit-repeated-training.png)

**Overall reliability**

![DiT overall reliability plot](assets/training-curves/dit-overall-reliability.png)

</details>

<details>
<summary>LayoutXLM</summary>

**Original split**

![LayoutXLM original-split training curves](assets/training-curves/layoutxlm-original-training.png)

**Repeated holdouts (split seeds 42, 43, and 44)**

![LayoutXLM repeated-split training curves](assets/training-curves/layoutxlm-repeated-training.png)

**Overall reliability**

![LayoutXLM overall reliability plot](assets/training-curves/layoutxlm-overall-reliability.png)

</details>

### Per-class performance

The heatmap shows the four classes with the lowest mean F1 across models and the four remaining classes with the largest gap between their highest and lowest model scores. Test-page counts show how many examples support each row.

![Per-class F1 heatmap for eight selected WIKI-DOC classes across all three baselines](assets/per-class-f1.png)

OfficeHolder was difficult for all three models, with F1 below 41% despite 242 test pages. Baronet shows a different pattern. DistilBERT scored 14.8%, DiT 79.2%, and LayoutXLM 97.0% across 50 test pages.

#### Discussion

**Class imbalance.** The `Other` class accounts for 16,793 of 32,680 original test documents (51.4%). Strong performance on that class contributes heavily to weighted F1. Macro F1 gives small classes the same weight as `Other`, making class-level failures easier to see alongside the aggregate result.

**Sensitivity to document assignment.** DistilBERT's Baronet F1 rose from 14.8% on the original test split to 86.7–92.6% across the repeats. CanadianFootballTeam moved in the opposite direction, from 90.0% on the original split to zero on seeds 43 and 44, with 11 test examples per split. Class counts were fixed by design, so these comparisons show how results can change when the documents within a class change. They do not identify which document characteristics drove the changes.

**Complementarity and input limits.** DiT scored 79.2% on Baronet against DistilBERT's 14.8%, while DistilBERT scored 98.4% on Cycad against DiT's 21.6%. These class-level reversals motivate checking whether the two models make complementary errors on the same pages. OCR quality, text truncation, image resizing, and differences in model architecture can all affect the comparison.

## Fusion and selective routing

The DistilBERT–DiT **confidence-gated cascade with a fixed-weight geometric ensemble** uses temperature-scaled DistilBERT confidence to decide which pages receive a DistilBERT–DiT blend. It keeps the text prediction at or above 0.98 confidence. Below that cutoff, it applies a normalized geometric blend with weights 0.60 for DistilBERT and 0.40 for DiT. Temperature was selected on each validation split.

### Original-split fusion results

Same 32,680 test pages for all rows. The standalone scores here come from the aligned fusion evaluation.

![Macro F1, weighted F1, and accuracy for standalone models and fusion strategies on the original WIKI-DOC split](assets/original-split-fusion-f1.png)

| Configuration | Macro F1 (%) | Weighted F1 (%) | Second-stage use |
| --- | ---: | ---: | --- |
| DistilBERT | 91.39 | 96.08 | — |
| DiT | 76.27 | 90.02 | — |
| LayoutXLM | 92.24 | 96.36 | — |
| DistilBERT–DiT fixed-weight cascade | 93.78 | 97.04 | 26.96% DiT |
| DistilBERT–DiT learned-weight ensemble | 94.02 | 97.11 | 100% DiT |
| DistilBERT–DiT feature-level fusion | 93.58 | 97.08 | 100% DiT |
| DistilBERT–LayoutXLM hard-switch cascade | 92.50 | 96.51 | 26.96% LayoutXLM |
| DistilBERT–LayoutXLM fixed-weight cascade | 93.65 | 96.93 | 26.96% LayoutXLM |

### Confidence routing versus random routing

At the evaluated cutoff, confidence routing scored **1.27–2.21 macro-F1 points above uniform random routing** across four test splits. Both policies used the same blend and selected exactly the same number of pages per split. The random baseline used 100 draws without replacement per split. The always-on fixed-weight ensemble applies the same geometric combination to every page.

| Test split | Pages selected for DiT | Confidence macro-F1 | Random mean macro-F1 | Always-on fixed-weight ensemble macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Original | 8,810 (26.96%) | 0.93779 | 0.92072 | 0.93777 |
| Seed 42 | 6,331 (19.37%) | 0.95289 | 0.94015 | 0.95313 |
| Seed 43 | 8,338 (25.51%) | 0.90721 | 0.88512 | 0.90743 |
| Seed 44 | 7,469 (22.85%) | 0.91813 | 0.90076 | 0.91850 |

Confidence routing stayed within 0.04 macro-F1 points of applying the blend to every page. It captured 97.0–99.5% of the pages on which the fixed blend corrected a DistilBERT error. On the original split, it corrected 403 pages and introduced 116 errors. Blending the skipped pages would have corrected two additional pages and introduced three additional errors. These results use cached predictions and quantify model selection. End-to-end runtime with conditional execution remains unmeasured.

The original-split fusion evaluation used aligned DistilBERT and DiT predictions, with standalone macro-F1 of 91.39% and 76.27% respectively. Those values come from the fusion evaluation. The standalone tables above report the earlier baseline exports.

The DistilBERT–DiT **always-on learned-weight geometric ensemble** computes a page-specific weight from DistilBERT outputs. The **always-on feature-level fusion** variant trains a classifier on concatenated text and image features. Both variants used DiT on every test page.

The two DistilBERT–LayoutXLM cascades share a confidence gate. The **hard-switch cascade** uses LayoutXLM’s prediction directly on routed pages. The **fixed-weight geometric ensemble** combines both models’ probabilities on those pages. At the same 26.96% routing rate on the original split, the LayoutXLM fixed-weight cascade reached 93.65% macro-F1, the hard-switch cascade reached 92.50%, and the DiT fixed-weight cascade reached 93.78%.

### Fusion pipelines

<details>
<summary>DistilBERT–DiT fixed-weight cascade</summary>

![DistilBERT–DiT fixed-weight cascade pipeline](assets/fusion-pipelines/fixed.png)

</details>

<details>
<summary>DistilBERT–DiT learned-weight ensemble</summary>

![DistilBERT–DiT learned-weight ensemble pipeline](assets/fusion-pipelines/learned.png)

</details>

<details>
<summary>DistilBERT–DiT feature-level fusion</summary>

![DistilBERT–DiT feature-level fusion pipeline](assets/fusion-pipelines/joint.png)

</details>

<details>
<summary>DistilBERT–LayoutXLM hard-switch cascade</summary>

![DistilBERT–LayoutXLM hard-switch cascade pipeline](assets/fusion-pipelines/switch.png)

</details>

<details>
<summary>DistilBERT–LayoutXLM fixed-weight cascade</summary>

![DistilBERT–LayoutXLM fixed-weight cascade pipeline](assets/fusion-pipelines/layoutblend.png)

</details>

## Reproducibility and code examples

### Routing example

[Aggregate routing results](results/dit-routing-cutoff.csv) include the random-draw percentile range and paired correction and regression counts. The [routing example](examples/route_blend.py) illustrates the gate, geometric blend, and matched-budget evaluation on synthetic logits using Python 3.9 or newer.

```sh
python examples/route_blend.py
```

Among the standalone models, LayoutXLM led both macro and weighted F1 across the four evaluated splits, but the size of its advantage varied. It also required more compute than DistilBERT in the recorded benchmark runs. That tradeoff motivates a text-first approach that adds visual processing selectively.

I built the reusable docTR OCR cache, implemented split checks, and trained and evaluated the three baselines.

This repository includes selected examples for OCR inspection and model evaluation, along with results and prediction exports from the original WIKI-DOC test split. The full training pipeline is currently kept private.

### Split integrity example

[Run the Python example](examples/check_splits.py) to see how a shared manifest can catch document overlap between partitions and mismatched assignments across models for the same split seed. It uses three synthetic documents and Python 3.9 or newer.

```sh
python examples/check_splits.py
```

### Reproduce the original-split F1 scores

The [per-class results CSV](results/original-split-per-class.csv) contains F1 and test-page counts for all 110 classes and each model on the original split. The [aggregation example](examples/summarize_f1.py) reproduces the original-split macro and weighted F1 values from these saved scores using Python 3.9 or newer.

```sh
python examples/summarize_f1.py
```

### Additional runnable examples

- [Compare per-class F1](examples/compare_classes.py) ranks absolute differences between two baselines using the original test results. The signed gap is the second model’s F1 minus the first model’s F1, in percentage points. A minimum test-page count lets readers inspect gaps among better-supported classes.
- [Fuse aligned probabilities](examples/fuse_probabilities.py) shows how a weighted average combines two sets of class scores after validating document IDs and class labels. The inputs are synthetic.

```sh
python examples/compare_classes.py DistilBERT DiT --min-support 50 --top 5
python examples/fuse_probabilities.py
```

#### Inspect OCR on one page

[Inspect a first-page image](examples/inspect_ocr_page.py) with docTR to see the
recognized words and their pixel boxes. The script saves an overlay and JSON with
the joined text for DistilBERT and word boxes scaled to LayoutXLM's 0–1000
coordinate range. The JSON shows the input before tokenization and truncation.

```sh
python -m pip install python-doctr
python examples/inspect_ocr_page.py assets/wikidoc-samples/volcano.png --output-dir ocr-demo
```

The first run downloads pretrained docTR weights. The [saved JSON](examples/sample-data/ocr.json)
and overlay below show docTR output for `166798.png` from the English WIKI-DOC test split
(row 0 of `test-00000-of-00044.parquet`).

![docTR word boxes on an English WIKI-DOC test page](examples/sample-data/overlay.png)

#### Compare errors on the same documents

The [DistilBERT](examples/sample-data/original-test-distilbert.csv) and
[DiT](examples/sample-data/original-test-dit.csv) prediction exports cover the
same 32,680 pages from the original WIKI-DOC test split. The
[comparison script](examples/compare_document_errors.py) matches rows by
`sample_id` and checks that the ground-truth labels agree.

```sh
python examples/compare_document_errors.py examples/sample-data/original-test-distilbert.csv examples/sample-data/original-test-dit.csv
```

| Outcome | Test pages |
| --- | ---: |
| Both correct | 28,676 |
| Only DistilBERT correct | 2,542 |
| Only DiT correct | 777 |
| Both wrong | 685 |

DiT got 777 of the 1,462 pages DistilBERT missed correct (53.1%).

## Research references

- Fujinuma et al. (2023). WIKI-DOC benchmark. [A Multi-Modal Multilingual Benchmark for Document Image Classification](https://aclanthology.org/2023.findings-emnlp.958/)
- Wang et al. (2022). Confidence cascades that retain earlier predictions. [Wisdom of Committees](https://openreview.net/forum?id=MvO2t0vbs4-)
- Heskes. Geometric pooling of predictive distributions. [Selecting Weighting Factors in Logarithmic Opinion Pools](https://proceedings.neurips.cc/paper_files/paper/1997/file/59f51fd6937412b7e56ded1ea2470c25-Paper.pdf)
- Guo et al. (2017). Temperature scaling. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
- Jacobs et al. (1991). Input-dependent gating. [Adaptive Mixtures of Local Experts](https://pubmed.ncbi.nlm.nih.gov/31141872/)
- Baltrušaitis et al. (2019). Feature-level and decision-level fusion. [Multimodal Machine Learning: A Survey and Taxonomy](https://pubmed.ncbi.nlm.nih.gov/29994351/)
- Ong et al. (2025). Random routing as a matched-budget baseline. [RouteLLM](https://arxiv.org/abs/2406.18665)
- Jitkrittum et al. (2023). When uncertainty predicts the benefit of deferral. [When Does Confidence-Based Cascade Deferral Suffice?](https://papers.neurips.cc/paper_files/paper/2023/hash/1f09e1ee5035a4c3fe38a5681cae5815-Abstract-Conference.html)
