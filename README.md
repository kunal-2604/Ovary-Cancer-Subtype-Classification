# Ovarian Cancer Subtype Classification

PyTorch-based pipeline for histopathology image classification and interpretability.
This repo contains training notebooks, pre-trained weights, evaluation code, MC-Dropout uncertainty analysis, and cross-XAI (GradCAM × LIME) visualisations.

**Repository Structure**
- `data_preprocessing & training.ipynb`: Notebook to prepare data, define augmentations and models, and train (EfficientNet-B4, ResNet50) with improvements (weighted sampling, focal loss, warmup+cosine scheduler).
- `mc_dropout & xai.ipynb`: Evaluation notebook — TTA, threshold tuning, MC Dropout uncertainty, GradCAM+LIME XAI, final comparisons and saved outputs.
- `predict_xai.py`: Single-image CLI inference script producing GradCAM and LIME visualisations and an agreement analysis (see Usage below).
- `models/`: Pretrained state_dicts included: `resnet_best.pth`, `effnet_best.pth`.
- `test/`: Example/test images organized by subtype folders (CC, EC, HGSC, LGSC, MC).
- `analysis & outputs/`: Example outputs (XAI grids, plots) produced by notebooks / scripts.

**Overview**
The project classifies ovarian cancer histology into five subtypes: `CC`, `EC`, `HGSC`, `LGSC`, `MC`. Training improvements applied include class balancing via `WeightedRandomSampler`, a focal loss implementation for class imbalance, stain normalization (optional), strong Albumentations augmentations, TTA, and progressive unfreezing.

**Quick Start — Inference**
1. Install dependencies (PyTorch should be installed according to your CUDA version — see https://pytorch.org):

```bash
pip install torch torchvision timm pytorch-grad-cam lime scikit-learn albumentations opencv-python pillow numpy matplotlib seaborn tqdm staintools
```

2. Run single-image XAI inference (uses included models in `models/` by default):

```bash
python predict_xai.py --image "test/CC/1170.png"
# Optional flags: --output (default: xai_output.png), --lime_samples (default: 512)
```

3. Output: A plotted image showing Original / GradCAM / LIME / Agreement / Disagreement panels is displayed and saved (default: `xai_output.png`).

**Train / Reproduce**
- Open and run `data_preprocessing & training.ipynb` (Google Colab recommended). Steps include installing packages, configuring Kaggle API token, downloading the dataset, building dataloaders, training with warmup+cosine scheduler, and saving best checkpoints.
- Kaggle dataset used in the notebooks: `sunilthite/ovarian-cancer-classification-dataset` (the notebooks include the Kaggle download commands and instructions to upload `kaggle.json`).
- The training notebook contains the augmentation pipelines, model builders (`build_resnet50`, `build_efficientnet_b4`), `FocalLoss`, and the `train_model()` loop.

**Evaluation & XAI**
- Use `mc_dropout & xai.ipynb` to run TTA evaluation, threshold calibration, MC Dropout uncertainty estimation, and cross-XAI visualisations (GradCAM × LIME). The notebook also includes helper utilities for safe checkpoint loading, agreement computation, and plotting.

**Notes & Known Issues**
- Class ordering used across scripts/notebooks: `['CC', 'EC', 'HGSC', 'LGSC', 'MC']`. Keep this consistent when preparing labels or inference.
- The notebooks call optional `staintools` for Macenko stain normalization. If you enable `USE_STAIN_NORM = True`, make sure `staintools` is installed and compatible with your environment.
- The training notebook contains a documented saving bug (accidentally saving `resnet_model` to multiple checkpoint files). The evaluation notebook provides a `safe_load_state_dict()` helper that detects architecture mismatches and prints an actionable error message — fix the save calls in the training notebook if you re-train.

**Tips**
- GPU recommended for training and for running `predict_xai.py` with GradCAM/LIME for speed.
- LIME can be slow on large `num_samples`; reduce `--lime_samples` for faster runs.
- For reproducibility, set seeds and run notebooks in Colab as-provided (the notebooks were developed with Colab in mind).

**Where to look next**
- `predict_xai.py` — compact inference + XAI CLI.
- `data_preprocessing & training.ipynb` — complete training pipeline and configuration.
- `mc_dropout & xai.ipynb` — evaluation, MC Dropout, and XAI analysis.

---
If you'd like, I can also:
- add a `requirements.txt` with the exact pins (recommended),
- create a short example script that runs inference on the entire `test/` folder and saves per-image outputs, or
- run quick checks to build a minimal `conda`/`venv` environment instruction.

If you want any of those, tell me which one to add next.
