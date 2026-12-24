# Agentic Cell Segmentation

Research on deep-learning approaches to cell instance segmentation in microscopy images, using the LIVECell dataset. The broader project investigates an agentic framework, a hybrid system, and an end-to-end baseline. This repository contains selected training experiments, contour-based curation, hybrid RF-DETR and SAM pipelines, comparative evaluation, and recorded results. The complete agentic orchestration is not included.

## Contents

| Path | Description |
| --- | --- |
| `notebooks/yolo_rfdetr_comparison.ipynb` | Class-agnostic mask matching, per-image F1 comparison and visualization |
| `notebooks/yolo_instance_experiments.ipynb` | Selected historical YOLO instance segmentation experiments (Colab reference) |
| `results/model_comparison.csv` | Recorded model comparison, transcribed from the cleaned results sheet |
| `docs/iou_threshold_analysis.md` | Supplementary discussion of AP and AR across IoU thresholds |

| `notebooks/rfdetr_training.ipynb` | RF-DETR-Seg Nano training and evaluation with 1250 queries |
| `notebooks/yolo_training.ipynb` | Recent YOLO instance training, early stopping and evaluation |
| `notebooks/mask_rcnn_finetuning.ipynb` | Detectron2 fine-tuning and cell-line evaluation |
| `notebooks/rfdetr_curation_hybrid.ipynb` | Patch preparation, mid/high/dense specialist training and hybrid inference |
| `notebooks/sam_curation.ipynb` | SAM hybrid experiments and separate evaluation |
| `notebooks/prediction_error_analysis.ipynb` | False-positive and mask visualization analysis using saved predictions |
| `src/curation_tool.py` | Background estimation, foreground extraction and contour-perimeter grouping |
| `src/sam_curation_tool.py` | SAM patch inference, filtering, stitching, NMS and COCO evaluation |

## Setup

From the repository root, create a Python environment and install dependencies:

```bash
python -m venv .venv
# Activate the environment for your operating system
python -m pip install -r requirements.txt
python -m notebook
```

A compatible PyTorch/CUDA environment is recommended for inference. Dependency versions were not recorded in the archive; the environment is not a verified lockfile.

Download LIVECell from the [official dataset repository](https://github.com/sartorius-research/LIVECell). Prepare the RF-DETR-style COCO directory described in [data/README.md](data/README.md), and obtain the exact trained checkpoints described in [weights/README.md](weights/README.md). Alternatively, set the environment variables `LIVECELL_ROOT`, `YOLO_WEIGHTS`, and `RFDETR_WEIGHTS`. Run the comparison notebook with its working directory set to the repository root. The historical YOLO notebook retains Colab paths and requires adaptation and earlier setup; it is not a standalone training pipeline.

Install a compatible PyTorch build first if GPU support is needed. For SAM and Mask R-CNN, install the optional packages from their official repositories following their platform-specific instructions:

- [Segment Anything](https://github.com/facebookresearch/segment-anything)
- [Detectron2](https://github.com/facebookresearch/detectron2)

For RF-DETR training, install `rfdetr[train,loggers]` in a compatible environment.

## Curation workflow

The contour-based tool estimates background intensity, extracts foreground contours and groups regions by perimeter. The RF-DETR hybrid notebook prepares patch datasets and trains mid/high/dense specialists before hybrid evaluation. The SAM script uses curation and patch-level mask generation, filters masks, stitches predictions and evaluates COCO segmentation.

From the repository root, after obtaining the dataset and SAM ViT-H checkpoint:

```bash
python src/sam_curation_tool.py
```

The script accepts `SAM_CHECKPOINT`, `LIVECELL_TEST_IMAGES`, `LIVECELL_TEST_JSON`, and `SAM_OUTPUT_DIR` environment variables. Default paths are under `data/`, `weights/`, and `outputs/`.

## Evaluation

The comparison uses confidence-ordered, one-to-one mask matching at IoU 0.50 and computes per-image F1 from true positives, false positives and false negatives. It ranks images by RF-DETR F1 minus YOLO F1 and visualizes selected RF-DETR wins. These selected images are not representative of aggregate performance. The evaluation skips missing images and images where inference fails.

Selected recorded standalone-model results:

| Model | mAP 0.50:0.95 | mAP 0.50 | AR |
| --- | ---: | ---: | ---: |
| Mask R-CNN | 0.191 | 0.304 | 0.218 |
| YOLO | 0.136 | 0.392 | 0.468 |
| RF-DETR | 0.231 | 0.5228 | 0.3637 |
| SAM (pretrained) | 0.037 | 0.070 | 0.0704 |

These are historical reported values, not newly reproduced measurements. The CSV also includes curation configurations. The supplement describes stronger AP/AR performance for the agentic and hybrid systems at low-to-moderate IoU thresholds.

## Limitations

This repository includes the RF-DETR training, curation, and hybrid inference code. The complete agentic workflow and pretrained model weights are not included. Some notebooks are designed to run in Google Colab and may require modifications to run locally. The YOLO and Mask R-CNN weights have not been verified against those used in the reported experiments. Model inference has not been rerun since the comparison notebook was updated.
