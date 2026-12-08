# IRIS — Universal Medical Image Segmentation via In-Context Learning

A from-scratch PyTorch reimplementation of **Iris**, the framework introduced in
[*Show and Segment: Universal Medical Image Segmentation via In-Context Learning*](https://arxiv.org/abs/2503.19359)
(Gao et al., CVPR 2025).

Iris segments a **query** volume by being *shown* one or more **support** (image, label) pairs at
inference time. A lightweight task-encoding module distills those pairs into a compact task
embedding, which then conditions the mask decoder. Because the task definition is decoupled from
query inference, a single trained model can target a new organ or class without any gradient update
to its backbone.

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.5-ee4c2c)
![Status](https://img.shields.io/badge/status-research%20prototype-orange)

---

## Visuals

<table>
  <tr>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/14a5c470-5d8c-48d2-b3fe-16521a69931b" width="620" alt="IRIS Home" />
    </td>
    <td align="center">
      <img src="https://github.com/user-attachments/assets/095480d2-6df7-41e8-b8c7-693594bfcf9f" width="420" alt="IRIS Live Demo" />
    </td>
  </tr>
  <tr>
    <td align="center"><strong>Analytics dashboard</strong> — training curves, variant comparisons, architecture map.</td>
    <td align="center"><strong>Live demo</strong> — upload support/query images, pick an inference strategy, inspect metrics.</td>
  </tr>
</table>

<p align="center">
  <img src="https://github.com/user-attachments/assets/d0e20e70-f001-4553-8bb8-d2747b40b768" width="880" alt="IRIS in-context learning on a brain tumor case" />
</p>

---

## What's implemented

All five components of the paper's architecture, plus all four of its inference strategies.

| Paper component | Module | Notes |
| --- | --- | --- |
| Medical 3D UNet encoder | `src/iris/model/encoder.py` | 4-stage residual downsampling, `InstanceNorm3d`, LeakyReLU(0.01), 128³ volumes |
| Task encoding module | `src/iris/model/task_encoding.py` | Mask-pooled foreground embedding + contextual tokens via 3D pixel shuffle/unshuffle, then cross- and self-attention over 8 learnable query tokens |
| Mask decoder | `src/iris/model/decoder.py` | Bidirectional cross-attention (tokens ↔ features) with FiLM-modulated UNet decoder stages |
| Class memory bank | `src/iris/model/memory.py` | Per-class EMA store of task embeddings, so seen classes need no support pair at test time |
| In-context tuning | `src/iris/model/tuning.py` | Freezes every network weight and optimizes **only** the task embedding with Adam |

**Inference strategies** (`src/iris/training/evaluation.py`):

1. `one_shot` — a single support pair
2. `context_ensemble` — average task embeddings over *k* support pairs
3. `object_retrieval` — pull the class embedding from the memory bank
4. `in_context_tuning` — test-time optimization of the task embedding alone

**Episodic training** (`src/iris/training/pipeline.py`, `scripts/training/train_with_metrics.py`):
Lamb optimizer, combined Dice + BCE loss, exponential LR decay, gradient clipping, random class
dropping (p=0.15), query noise injection (σ=0.05), and intensity/rotation/translation augmentation.
A `ConcatDataset` with per-dataset class-ID offsets lets several datasets share one memory bank.

---

## Model size

Measured by instantiating `IrisModel` and summing `numel()`:

| Config | Encoder | Task encoder | Decoder | **Total** |
| --- | --- | --- | --- | --- |
| `base_channels=16` (training default) | 3.58M | 2.63M | 3.07M | **9.27M** |
| `base_channels=32` (module default) | 14.31M | 6.30M | 12.26M | **32.87M** |

The 9.27M configuration trains on a **4GB consumer GPU** (GTX 1650) at 128³ — the memory budget is
what motivated the smaller width.

Reproduce:

```bash
PYTHONPATH=src python -c "
from iris.model.core import IrisModel
m = IrisModel(base_channels=16, volume_shape=(128,128,128))
print(f'{sum(p.numel() for p in m.parameters()):,}')"
```

---

## Results

> **Read this first.** The numbers below are the per-case Dice scores recorded in the JSON summaries
> under `visualization_outputs/`. They come from short training runs on a 4GB GPU — far short of the
> paper's 80k iterations at batch size 32 — and each is an average over only 4–10 cases. They
> demonstrate that the pipeline works end to end. They are **not** a reproduction of the paper's
> benchmarks, and this repo contains **no baseline comparison** against nnU-Net, MedSAM or SAM-Med.

| Dataset | Task | Mean Dice | Cases | Source |
| --- | --- | --- | --- | --- |
| Chest X-ray | Lung | **94.4%** | 5 | `chest_xray_masks_iris_context/` |
| ACDC | Cardiac MRI (RV, myocardium, LV) | **86.2%** | 5 | `acdc_clear/` |
| MSD Brain Tumor | Tumor | **82.5%** | 5 | `msd_brain_tumor_clear/` |
| ISIC | Skin lesion | **76.5%** | 5 | `isic_iris_context/` |
| Kvasir-SEG | Polyp | 64.2% | 10 | `kvasir_clear/` |
| Brain tumor (2D) | Tumor | 53.6% | 10 | `brain_tumor_clear/` |
| DRIVE | Retinal vessel | 20.0% | 4 | `drive_iris_context/` |
| MSD Pancreas | Pancreas | 0.0% | 5 | `msd_pancreas_clear/` |

Honest reading of that table: Iris does well on large, high-contrast, anatomically consistent
targets (lung fields, cardiac chambers) and degrades sharply on thin or low-contrast structures.
DRIVE (one-voxel-wide vessels) and MSD Pancreas (small, low-contrast, highly variable) both fail —
unsurprising for a model trained this briefly at 128³, where fine structures are largely resampled
away.

`visualization_outputs/` holds 98 rendered figures: support/query/prediction panels, per-strategy
variant comparisons, and error overlays.

### Known-bad artifacts

Two result files in this repo are degenerate and should not be cited:

- `isic_variants_comparison/` reports exactly `1.000` Dice for all three variants — a masking bug, not a result.
- `inference_summary.json` is from an untrained model (Dice ≈ 1e-4).

---

## Install

```bash
git clone https://github.com/Divwardhan/iris-in-context-segmentation.git
cd iris-in-context-segmentation

python3.10 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The package is not installed; add `src` to the path for every entry point:

```bash
export PYTHONPATH=src             # Windows PowerShell: $env:PYTHONPATH = "src"
```

### Sanity check

```bash
PYTHONPATH=src python -m pytest tests -q
```

12 of 14 tests pass on a 4GB GPU. The two failures are environmental, not logic:
`test_lamb_training_step` runs out of VRAM, and `test_evaluation_suite_runs` asserts a CUDA device.
Both pass on a larger card.

---

## Datasets

Six adapters are registered in `src/iris/data/datasets/`. Place data under `datasets/`
(git-ignored) and the loaders will discover it.

| Key | Dataset | Modality | Classes |
| --- | --- | --- | --- |
| `acdc` | ACDC cardiac | MRI | RV, myocardium, LV |
| `amos` | AMOS abdominal | CT/MRI | multi-organ |
| `segthor` | SegTHOR thoracic | CT | heart, aorta, trachea, esophagus |
| `msd_pancreas` | MSD Task07 | CT | pancreas, tumor |
| `msd_spleen` | MSD Task09 | CT | spleen |
| `msd_brain_tumor` | MSD Task01 | MRI | tumor subregions |

Expected ACDC layout (100 patients, 200 volumes — ED and ES frames):

```
datasets/acdc/
├── imagesTr/patient001_frame01.nii.gz
└── labelsTr/patient001_frame01_gt.nii.gz
```

MSD tasks use the same `imagesTr/` + `labelsTr/` convention.

---

## Usage

### Train

```bash
PYTHONPATH=src python scripts/training/train_with_metrics.py \
  --dataset acdc \
  --iterations 2000 \
  --batch-size 2 \
  --lr 1e-4
```

`--dataset` accepts several keys at once; each gets a distinct class-ID offset so they share one
memory bank:

```bash
PYTHONPATH=src python scripts/training/train_with_metrics.py \
  --dataset acdc msd_spleen msd_brain_tumor \
  --iterations 5000
```

Other flags: `--eval-every`, `--max-samples`, `--output-dir`, `--early-stopping-patience`,
`--dataset-root`. Writes `training_metrics.json` and checkpoints to
`outputs/training_with_metrics/<dataset>/`.

> The default LR is `1e-4`, lowered from the paper's `2e-3`, which diverged in the shared-memory-bank
> multi-dataset setup. The paper's full schedule (80k iterations, batch 32, warmup 2k) is encoded in
> `EpisodicTrainingConfig` but has not been run here.

### Evaluate across all four strategies

```python
from iris.training.evaluation import MedicalEvaluationSuite, EvaluationConfig

suite = MedicalEvaluationSuite(
    model,
    EvaluationConfig(
        in_distribution=[acdc_val],
        out_of_distribution=[segthor_val],
        novel_classes=[msd_spleen_val],
        num_episodes=16,
        ensemble_size=4,
    ),
)
results = suite.evaluate()   # Dice + Hausdorff per strategy, per group
```

### Visualize

```bash
PYTHONPATH=src python scripts/visualization/visualize_iris_context.py \
  --dataset acdc --checkpoint outputs/.../final_model.pt --num-cases 5
```

### Web demo

```bash
PYTHONPATH=src python web_app/launch.py     # http://localhost:7860
```

A five-tab Gradio app: training analytics, variant comparisons, a performance dashboard, an
in-context gallery, and interactive inference on your own uploads.

---

## Repository layout

```
src/iris/              4,051 LOC — the framework
├── model/             encoder, task_encoding, decoder, memory, tuning, core
├── data/              base dataset, 6 adapters, augmentations, preprocessing, samplers
└── training/          episodic pipeline, evaluation suite, Lamb, demo, visualization
scripts/               4,429 LOC — training, visualization, report generation
web_app/               2,480 LOC — Gradio demo, inference wrapper, Plotly charts
tests/                   371 LOC — 14 pytest tests
visualization_outputs/    98 figures + per-run JSON summaries
nii_files/             NIfTI extraction and inspection helpers
```

---

## Limitations

- **No trained checkpoint ships with this repo.** The figures in `visualization_outputs/` were
  produced by runs whose checkpoints are not version-controlled, so those exact numbers cannot be
  regenerated without retraining.
- Training runs are orders of magnitude shorter than the paper's.
- No baseline comparison has been run in this repo.
- `src/iris/data/io.py` resamples every volume to 128³, which erases thin structures — the likely
  cause of the DRIVE and MSD Pancreas failures.
- `pyproject.toml` is a stub; dependencies live in `requirements.txt`.

---

## Citation

The architecture is from:

```bibtex
@inproceedings{gao2025iris,
  title     = {Show and Segment: Universal Medical Image Segmentation via In-Context Learning},
  author    = {Gao, Yunhe and others},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025}
}
```

This repository is an independent reimplementation and is not affiliated with the paper's authors.

---

## Status

A research prototype, not clinical software. It has no regulatory clearance and must not be used for
diagnosis.

No license file is included yet, so all rights are reserved for now.
