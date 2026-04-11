# ENSF 617 Final Project
# Group 14 - Sodeeq Alli, Peter Osaade, Zhanzhi Chen

Comparative study of U-Net-based models for polyp segmentation on Kvasir-SEG.

## Files

```text
configs/                      experiment configs
src/polypseg/                 dataset, models, losses, metrics, utilities
train.py                      training entry point
evaluate.py                   evaluation entry point
slurm/                        TALC job scripts
scripts/setup_talc_env.sh     TALC environment setup
runs/                         training histories, test metrics, sample predictions
report/generated/             report-ready tables and figures
report/final_report.pdf       submitted final report PDF
```

## Dataset

Expected dataset path:

```text
data/raw/Kvasir-SEG/
  images/
  masks/
```

Dataset reference: [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/)

## Setup

Install PyTorch separately for your machine, then:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt
```

TALC setup:

```bash
bash scripts/setup_talc_env.sh
```

## Train

```bash
python train.py --config configs/unet_resnet34_scratch.yaml
python train.py --config configs/unet_resnet34.yaml
python train.py --config configs/unetplusplus_resnet34.yaml
```

## Evaluate

After training, evaluate with the checkpoint saved in the matching run directory. Example:

```bash
python evaluate.py \
  --config configs/unet_resnet34.yaml \
  --checkpoint runs/unet_resnet34/best.pt
```

Outputs are written into the matching run directory:

```text
runs/<experiment>/
  history.csv
  test_metrics.json
  test_visualizations/
```

## Final Test Results

| Model | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| U-Net (scratch) | 0.8351 | 0.7505 | 0.8666 | 0.8557 |
| U-Net (pretrained) | 0.8988 | 0.8362 | **0.9290** | 0.9015 |
| U-Net++ (pretrained) | **0.9025** | **0.8398** | 0.9258 | **0.9064** |

Relevant result files:

```text
runs/unet_resnet34_scratch/test_metrics.json
runs/unet_resnet34/test_metrics.json
runs/unetplusplus_resnet34/test_metrics.json
report/generated/model_comparison.csv
report/generated/model_comparison.md
report/generated/training_curves_column.png
report/generated/qualitative_main_comparison.png
report/generated/qualitative_boundary_zoom.png
report/final_report.pdf
```
