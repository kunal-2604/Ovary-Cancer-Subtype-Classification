"""
predict_xai.py
==============
Single-image inference + GradCAM & LIME cross-XAI
for ResNet50 and EfficientNet-B4 ovarian cancer classifiers.

Usage
-----
python predict_xai.py --image test/CC/1170.png

Requirements
------------
pip install torch torchvision timm grad-cam lime scikit-learn albumentations opencv-python pillow numpy matplotlib
"""

import argparse
import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as models
import timm

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from lime import lime_image

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
IMG_SIZE   = 224
DROPOUT_P  = 0.3
MEAN       = [0.485, 0.456, 0.406]
STD        = [0.229, 0.224, 0.225]
MEAN_NP    = np.array(MEAN, dtype=np.float32)
STD_NP     = np.array(STD,  dtype=np.float32)
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# Class names — must match training label encoder order
CLASS_NAMES = ["CC", "EC", "HGSC", "LGSC", "MC"]

RESNET_PATH  = os.path.join("models", "resnet_best.pth")
EFFNET_PATH  = os.path.join("models", "effnet_best.pth")

# ── Model Builders (exact match to training notebook) ────────────────────────
def build_resnet50(num_classes: int, dropout_p: float = DROPOUT_P) -> nn.Module:
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features          # 2048, captured before replacement
    model.fc = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_efficientnet_b4(num_classes: int, dropout_p: float = DROPOUT_P) -> nn.Module:
    model = timm.create_model(
        "efficientnet_b4", pretrained=False, num_classes=0, global_pool="avg"
    )
    in_features = model.num_features             # 1792
    model.classifier = nn.Sequential(
        nn.BatchNorm1d(in_features),
        nn.Dropout(p=dropout_p),
        nn.Linear(in_features, 512),
        nn.GELU(),
        nn.Dropout(p=dropout_p * 0.5),
        nn.Linear(512, num_classes),
    )
    return model


def load_model(build_fn, ckpt_path: str, num_classes: int) -> nn.Module:
    model = build_fn(num_classes).to(DEVICE)
    ckpt  = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt)
    model.eval()
    print(f"  ✅  Loaded  {ckpt_path}")
    return model


# ── Image Helpers ─────────────────────────────────────────────────────────────
def preprocess(img_rgb: np.ndarray) -> torch.Tensor:
    """float32 HWC [0,1] → normalised CHW tensor with batch dim."""
    norm = (img_rgb - MEAN_NP) / STD_NP
    return torch.tensor(norm, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)


def load_image(path: str):
    """Return (img_rgb float32 HWC [0,1], img_tensor NCHW on DEVICE)."""
    img_pil = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    img_rgb = np.array(img_pil, dtype=np.float32) / 255.0
    return img_rgb, preprocess(img_rgb).to(DEVICE)


# ── XAI ───────────────────────────────────────────────────────────────────────
def get_gradcam(model: nn.Module, img_tensor: torch.Tensor,
                target_class: int, arch: str) -> np.ndarray:
    if arch == "resnet":
        target_layers = [model.layer4[-1]]
    else:                                        # efficientnet
        target_layers = [model.blocks[-1][-1]]

    cam = GradCAM(model=model, target_layers=target_layers)
    gc  = cam(input_tensor=img_tensor,
               targets=[ClassifierOutputTarget(target_class)])
    return gc[0]                                 # H×W float32


def get_lime(model: nn.Module, img_rgb: np.ndarray,
             target_class: int, num_samples: int = 512) -> np.ndarray:
    """Return binary mask: 1 = positive (prediction-supporting) superpixel."""
    def predict_fn(images):
        tensors = torch.stack(
            [preprocess(im.astype(np.float32)).squeeze(0) for im in images]
        ).to(DEVICE)
        model.eval()
        with torch.no_grad():
            return torch.softmax(model(tensors).float(), dim=1).cpu().numpy()

    explainer   = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        img_rgb.astype(np.double), predict_fn,
        top_labels=len(CLASS_NAMES), hide_color=0, num_samples=num_samples,
    )
    _, mask = explanation.get_image_and_mask(
        target_class, positive_only=True, num_features=10, hide_rest=False
    )
    return mask.astype(np.float32)               # H×W binary {0, 1}


def compute_agreement(gc_map: np.ndarray, lime_map: np.ndarray,
                      gc_threshold: float = 0.4):
    """
    GradCAM: continuous heatmap — high value = important.
    LIME:    binary mask rendered with RdBu — 0 = positive (red), 1 = negative (blue).
             So we flip: lime_pos = (lime_map < 0.5).

    Score = precision of GradCAM w.r.t. LIME:
            fraction of GradCAM-active pixels that LIME also confirms.
    """
    def norm(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    h, w     = gc_map.shape
    lime_r   = np.array(
        Image.fromarray(lime_map).resize((w, h), Image.NEAREST)
    )

    gc_n     = norm(gc_map)
    lime_pos = (norm(lime_r) < 0.5).astype(np.uint8)   # flip: 0 = positive in RdBu
    gc_b     = (gc_n >= gc_threshold).astype(np.uint8)

    agree    = (gc_b & lime_pos).astype(np.float32)
    disagr   = (gc_b & (~lime_pos.astype(bool))).astype(np.float32)
    soft     = norm(gc_n * lime_pos.astype(np.float32))

    # Precision: what fraction of GradCAM hotspot does LIME confirm?
    score    = float((gc_b & lime_pos).sum() / (gc_b.sum() + 1e-8))

    return agree, disagr, soft, score


# ── Visualisation ─────────────────────────────────────────────────────────────
def _overlay(ax, base_rgb, heatmap, cmap, alpha=0.6, title=""):
    ax.imshow(base_rgb)
    ax.imshow(heatmap, cmap=cmap, alpha=alpha)
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.axis("off")


def plot_results(img_rgb, results: dict, save_path: str):
    """
    results = {
        model_tag: {
            probs, pred_idx, pred_cls,
            gc_map, lime_map, agree, disagr, soft, score
        }
    }
    """
    n_models = len(results)                      # 2
    n_cols   = 7                                 # Original | GradCAM | LIME | Soft | Agree | Disagree | Info
    fig = plt.figure(figsize=(n_cols * 3.8, n_models * 3.6))
    fig.patch.set_facecolor("#1a1a2e")

    outer = gridspec.GridSpec(n_models, 1, figure=fig, hspace=0.35)

    for row_idx, (tag, R) in enumerate(results.items()):
        inner = gridspec.GridSpecFromSubplotSpec(
            1, n_cols, subplot_spec=outer[row_idx], wspace=0.05
        )
        axes = [fig.add_subplot(inner[0, c]) for c in range(n_cols)]

        # ── Original ──
        axes[0].imshow(img_rgb)
        axes[0].set_title("Original", fontsize=9, color="white", fontweight="bold")
        axes[0].axis("off")

        # ── GradCAM ──
        _overlay(axes[1], img_rgb, R["gc_map"],   "jet",    title="GradCAM")

        # ── LIME ──
        _overlay(axes[2], img_rgb, R["lime_map"], "RdBu",   title="LIME")

        # ── Soft Agreement ──
        _overlay(axes[3], img_rgb, R["soft"],     "YlGn",   title="Soft Agreement")

        # ── Agreement ──
        _overlay(axes[4], img_rgb, R["agree"],    "Greens", title="Agreement")

        # ── Disagreement ──
        _overlay(axes[5], img_rgb, R["disagr"],   "Reds",   title="Disagreement")

        # ── Info panel ──
        axes[6].set_facecolor("#f9f3d0")
        axes[6].axis("off")
        probs_str = "\n".join(
            f"  {CLASS_NAMES[i]}: {R['probs'][i]*100:5.1f}%"
            for i in np.argsort(R["probs"])[::-1]
        )
        info = (
            f"Model : {tag}\n"
            f"Pred  : {R['pred_cls']}\n\n"
            f"Probabilities:\n{probs_str}\n\n"
            f"XAI Agreement\n"
            f"(precision): {R['score']:.3f}"
        )
        axes[6].text(
            0.08, 0.5, info,
            fontsize=8.5, va="center", fontfamily="monospace",
            transform=axes[6].transAxes,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#f9f3d0", edgecolor="#aaa"),
        )

        # Row label
        fig.text(
            0.01,
            (n_models - row_idx - 0.5) / n_models,
            tag, va="center", ha="left",
            fontsize=11, color="white", fontweight="bold",
            rotation=90,
        )

    fig.suptitle("Cross-XAI — GradCAM × LIME", fontsize=15,
                 color="white", fontweight="bold", y=1.01)
    plt.savefig(save_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print(f"\n  💾  Saved → {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Single-image XAI prediction")
    parser.add_argument("--image",  required=True,  help="Path to input image")
    parser.add_argument("--output", default="xai_output.png",
                        help="Where to save the result plot (default: xai_output.png)")
    parser.add_argument("--lime_samples", type=int, default=512,
                        help="LIME perturbation samples (default: 512, lower = faster)")
    args = parser.parse_args()

    if not os.path.isfile(args.image):
        raise FileNotFoundError(f"Image not found: {args.image}")

    num_classes = len(CLASS_NAMES)

    print(f"\n{'='*55}")
    print(f"  Device      : {DEVICE}")
    print(f"  Image       : {args.image}")
    print(f"  Classes     : {CLASS_NAMES}")
    print(f"  LIME samples: {args.lime_samples}")
    print(f"{'='*55}\n")

    # ── Load models ──
    print("Loading models…")
    resnet = load_model(build_resnet50,        RESNET_PATH, num_classes)
    effnet = load_model(build_efficientnet_b4, EFFNET_PATH, num_classes)

    # ── Load image ──
    print(f"\nLoading image: {args.image}")
    img_rgb, img_tensor = load_image(args.image)

    results = {}

    for tag, model, arch in [
        ("ResNet50",        resnet, "resnet"),
        ("EfficientNet-B4", effnet, "effnet"),
    ]:
        print(f"\n── {tag} ──")

        # Prediction
        model.eval()
        with torch.no_grad():
            logits   = model(img_tensor)
            probs    = torch.softmax(logits.float(), dim=1).cpu().numpy()[0]
            pred_idx = int(probs.argmax())
            pred_cls = CLASS_NAMES[pred_idx]

        print(f"  Prediction : {pred_cls}  ({probs[pred_idx]*100:.1f}%)")
        for i, (cn, p) in enumerate(zip(CLASS_NAMES, probs)):
            marker = " ◀" if i == pred_idx else ""
            print(f"    {cn}: {p*100:5.1f}%{marker}")

        # GradCAM
        print("  Running GradCAM…")
        try:
            gc_map = get_gradcam(model, img_tensor, pred_idx, arch)
        except Exception as e:
            print(f"  ⚠ GradCAM failed: {e}")
            gc_map = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

        # LIME
        print(f"  Running LIME ({args.lime_samples} samples)…")
        try:
            lime_map = get_lime(model, img_rgb, pred_idx, args.lime_samples)
        except Exception as e:
            print(f"  ⚠ LIME failed: {e}")
            lime_map = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

        # Agreement
        agree, disagr, soft, score = compute_agreement(gc_map, lime_map)
        print(f"  XAI Agreement (precision): {score:.3f}")

        results[tag] = dict(
            probs=probs, pred_idx=pred_idx, pred_cls=pred_cls,
            gc_map=gc_map, lime_map=lime_map,
            agree=agree, disagr=disagr, soft=soft, score=score,
        )

    # ── Plot ──
    print("\nGenerating plot…")
    plot_results(img_rgb, results, save_path=args.output)

    print("\n✅  Done!")
    print(f"{'='*55}")
    for tag, R in results.items():
        print(f"  {tag:<18}  pred={R['pred_cls']}  "
              f"conf={R['probs'][R['pred_idx']]*100:.1f}%  "
              f"agreement={R['score']:.3f}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    main()
