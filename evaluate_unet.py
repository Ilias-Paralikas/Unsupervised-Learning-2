"""
Evaluate a trained UNet by running k-means on its feature maps and plotting
the segmentation next to the original image.

Usage
-----
  python evaluate_unet.py --mae_path  runs/mae_disc/v5 \
                          --unet_path runs/unet_seg/v1  \
                          --k 8

  # More options:
  python evaluate_unet.py --mae_path runs/mae_disc/v5 \
                          --unet_path runs/unet_seg/v1 \
                          --k 8 --n_images 8 --gpu 0   \
                          --save_path my_seg.png
"""

import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--mae_path",  required=True,
                    help="Versioned MAE run folder (e.g. runs/mae_disc/v5)")
parser.add_argument("--unet_path", required=True,
                    help="Versioned UNet run folder (e.g. runs/unet_seg/v1)")
parser.add_argument("--k",         type=int, default=5,
                    help="Number of k-means clusters")
parser.add_argument("--n_images",  type=int, default=4,
                    help="Number of images to segment and plot")
parser.add_argument("--gpu",       default="0")
parser.add_argument("--save_path", default="segmentation.png")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

import yaml
import torch
import numpy as np
from sklearn.cluster import MiniBatchKMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../ECCV"))
from CityScapes.datasets import CityscapesDataset
from models import MAE, UNet

# ── Load configs ──────────────────────────────────────────────────────────────
with open(os.path.join(args.mae_path, "config.yaml")) as f:
    mae_cfg = yaml.safe_load(f)
with open(os.path.join(args.mae_path, "meta.yaml")) as f:
    mae_epoch = yaml.safe_load(f)["epoch"]

with open(os.path.join(os.path.dirname(__file__), "config_unet.yaml")) as f:
    unet_cfg = yaml.safe_load(f)
with open(os.path.join(args.unet_path, "meta.yaml")) as f:
    unet_epoch = yaml.safe_load(f)["epoch"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}  |  GPU: {args.gpu}")

# ── Build and load MAE ────────────────────────────────────────────────────────
mm = mae_cfg["model"]
mae = MAE(
    img_size          = mae_cfg["data"]["img_size"],
    patch_size        = mm["patch_size"],
    in_channels       = mm["in_channels"],
    encoder_embed_dim = mm["encoder_embed_dim"],
    encoder_depth     = mm["encoder_depth"],
    encoder_num_heads = mm["encoder_num_heads"],
    decoder_embed_dim = mm["decoder_embed_dim"],
    decoder_depth     = mm["decoder_depth"],
    decoder_num_heads = mm["decoder_num_heads"],
    mlp_ratio         = mm["mlp_ratio"],
    mask_ratio        = mm["mask_ratio"],
    dropout           = mm["dropout"],
).to(device)
mae.load_state_dict(torch.load(
    os.path.join(args.mae_path, f"mae_e{mae_epoch:03d}.pt"), map_location=device,
    weights_only=False))
mae.eval()
for p in mae.parameters():
    p.requires_grad_(False)
print(f"Loaded MAE  from {args.mae_path}  (epoch {mae_epoch})")

# ── Build and load UNet ───────────────────────────────────────────────────────
um = unet_cfg["model"]
unet = UNet(
    in_channels  = mm["in_channels"],
    out_channels = um["unet_out_channels"],
    base_ch      = um["unet_base_ch"],
).to(device)
unet.load_state_dict(torch.load(
    os.path.join(args.unet_path, f"unet_e{unet_epoch:03d}.pt"), map_location=device,
    weights_only=False))
unet.eval()
print(f"Loaded UNet from {args.unet_path}  (epoch {unet_epoch})")

# ── Data ──────────────────────────────────────────────────────────────────────
d = mae_cfg["data"]
dataset = CityscapesDataset(data_dir=d["data_dir"], get_labels=False)
loader  = DataLoader(dataset, batch_size=args.n_images, shuffle=True)
imgs, _ = next(iter(loader))
imgs    = imgs.to(device)

# ── Helpers ───────────────────────────────────────────────────────────────────
_denorm = lambda t: t.mul(0.5).add(0.5).clamp(0, 1)


def segmentation_map(feat_maps: torch.Tensor, k: int) -> np.ndarray:
    """
    Run k-means jointly across all images in the batch so cluster indices are
    consistent across images.

    feat_maps : (B, C, H, W)
    returns   : (B, H, W)  int cluster labels in [0, k-1]
    """
    B, C, H, W = feat_maps.shape
    pixels = feat_maps.permute(0, 2, 3, 1).reshape(-1, C).cpu().numpy()
    km     = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=5, max_iter=300)
    labels = km.fit_predict(pixels)
    return labels.reshape(B, H, W)


def visualize_segmentation(imgs, unet, k, save_path):
    with torch.no_grad():
        feats = unet(imgs)                     # (B, out_c, H, W)

    segs = segmentation_map(feats, k)          # (B, H, W)
    B    = imgs.shape[0]

    fig, axes = plt.subplots(B, 2, figsize=(6, 3 * B))
    if B == 1:
        axes = axes[None]

    for i in range(B):
        axes[i, 0].imshow(_denorm(imgs[i]).cpu().permute(1, 2, 0).numpy())
        axes[i, 0].set_title("Image")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(segs[i], cmap="tab10", vmin=0, vmax=k - 1,
                          interpolation="nearest")
        axes[i, 1].set_title(f"Segmentation  k={k}")
        axes[i, 1].axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {save_path}")


# ── Run ───────────────────────────────────────────────────────────────────────
visualize_segmentation(imgs, unet, k=args.k, save_path=args.save_path)
