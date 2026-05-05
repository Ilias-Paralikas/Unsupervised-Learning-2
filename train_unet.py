"""
Usage
-----
  python train_unet.py --mae_path runs/mae_disc/default_mae
  python train_unet.py --mae_path runs/mae_disc/v27 --gpu 1
  python train_unet.py --mae_path runs/mae_disc/v1 --load_run 3   # resume UNet run v3
  python train_unet.py --mae_path runs/mae_disc/v1 --k 12         # k-means clusters
  python train_unet.py --mae_path runs/mae_disc/v1 --attn_ratio 0.7

--mae_path  : versioned MAE run folder (e.g. runs/mae_disc/v1); architecture and
              weights are loaded from there automatically.
--k         : number of k-means clusters used in segmentation plots (default 8).
--attn_ratio: override the decoder's attention_geometric_ratio (default: use
              whatever was baked into the checkpoint).
All UNet hyperparameters live in config_unet.yaml.
"""

import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--mae_path", default=None,
                    help="Path to a versioned MAE run folder (e.g. runs/mae_disc/v1); "
                         "required for new runs, loaded from saved config when resuming")
parser.add_argument("--gpu",      default="1",  help="CUDA_VISIBLE_DEVICES value")
parser.add_argument("--load_run", default=None, type=int,
                    help="Resume from an existing versioned UNet run folder")
parser.add_argument("--k",         default=8,   type=int,
                    help="Number of k-means clusters for segmentation plots")
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

import gc
import sys
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from sklearn.cluster import MiniBatchKMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../ECCV"))
from CityScapes.datasets import CityscapesDataset

from models          import MAE, UNet
from file_management import get_version_folder, save_config, load_config
from augmentations   import AugmentedDataset

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_FILE = os.path.join(os.path.dirname(__file__), "config_unet.yaml")
OUTPUT_BASE = os.path.join(os.path.dirname(__file__), "runs")

with open(CONFIG_FILE) as f:
    cfg = yaml.safe_load(f)

version_folder = get_version_folder(OUTPUT_BASE, cfg["run_name"], load_run=args.load_run)

if args.load_run is not None:
    cfg = load_config(version_folder)
    mae_path = cfg["mae_path"]
    print(f"Resuming with MAE from saved config: {mae_path}")
else:
    if args.mae_path is None:
        raise ValueError("--mae_path is required when starting a new run")
    cfg["mae_path"] = args.mae_path
    save_config(cfg, version_folder)
    mae_path = args.mae_path

d = cfg["data"]
m = cfg["model"]
t = cfg["training"]

# ── Load MAE config from the provided run folder ──────────────────────────────
if not os.path.isdir(mae_path):
    raise FileNotFoundError(f"MAE run folder not found: {mae_path}")
with open(os.path.join(mae_path, "config.yaml")) as f:
    mae_cfg = yaml.safe_load(f)
mm      = mae_cfg["model"]   # MAE architecture params
mae_aug = mae_cfg.get("augmentation", {})
img_size = mae_cfg["data"]["img_size"]   # UNet sees same image size as MAE

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}  |  GPU: {args.gpu}  |  img_size: {img_size}")

# ── Dataset — geometric augmentations matching the MAE's training config ──────
# AugmentedDataset returns (appearance_input, geometric_target, label).
# We use the geometric_target (crop + flip + rotation, no colour jitter/blur)
# so the frozen MAE sees spatial configurations consistent with its training.
dataset = AugmentedDataset(
    CityscapesDataset(data_dir=d["data_dir"], get_labels=False),
    enabled      = mae_aug.get("enabled",        True),
    crop_size    = img_size,
    p_flip       = mae_aug.get("p_flip",         0.5),
    max_rotation = mae_aug.get("max_rotation",   5.0),
    # appearance augmentations — zero-out so target == geometric-only
    jitter_brightness  = 0.0,
    jitter_contrast    = 0.0,
    jitter_saturation  = 0.0,
    jitter_hue         = 0.0,
    blur_sigma         = (0.0, 0.0),
)
loader  = DataLoader(
    dataset,
    batch_size=d["batch_size"],
    shuffle=True,
    num_workers=d["num_workers"],
    pin_memory=True,
    drop_last=True,
)
print(f"Dataset: {len(dataset)} samples  |  {len(loader)} batches/epoch")

# ── Models ────────────────────────────────────────────────────────────────────
mae = MAE(
    img_size          = img_size,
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

unet = UNet(
    in_channels  = mm["in_channels"],
    out_channels = m["unet_out_channels"],
    base_ch      = m["unet_base_ch"],
    cut_skips    = m.get("cut_skips", 0),
).to(device)

print(f"MAE params:  {sum(p.numel() for p in mae.parameters()):,}")
mae.set_geometric_sequence_gamma(t['geometric_sequence_gamma'])
print(f"UNet params: {sum(p.numel() for p in unet.parameters() if p.requires_grad):,}")

# ── Load pretrained MAE weights (frozen) ─────────────────────────────────────
with open(os.path.join(mae_path, "meta.yaml")) as f:
    mae_meta = yaml.safe_load(f)
mae_epoch = mae_meta["epoch"]
mae.load_state_dict(torch.load(
    os.path.join(mae_path, f"mae_e{mae_epoch:03d}.pt"), map_location=device))
mae.eval()
for p in mae.parameters():
    p.requires_grad_(False)

print(f"Loaded MAE from {mae_path}  (epoch {mae_epoch})")

# ── Optimiser ─────────────────────────────────────────────────────────────────
opt_unet = optim.AdamW(unet.parameters(), lr=t["unet_lr"], weight_decay=t["weight_decay"])

# ── Resume checkpoint ─────────────────────────────────────────────────────────
start_epoch = 0
if args.load_run is not None:
    meta_path = os.path.join(version_folder, "meta.yaml")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = yaml.safe_load(f)
        last_epoch = meta.get("epoch", 0)
        unet.load_state_dict(torch.load(
            os.path.join(version_folder, f"unet_e{last_epoch:03d}.pt"), map_location=device))
        start_epoch = last_epoch + 1
        print(f"Resumed from epoch {last_epoch}, continuing at {start_epoch}")

# ── TensorBoard ───────────────────────────────────────────────────────────────
writer    = SummaryWriter(log_dir=os.path.join(version_folder, "tb"))
plots_dir = os.path.join(version_folder, "plots")
os.makedirs(plots_dir, exist_ok=True)

# ── Loss helpers ──────────────────────────────────────────────────────────────
patch_size = mm["patch_size"]


def extract_patch_features(feat_map: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(B, C, H, W) → (B, N, C) by average-pooling within each patch."""
    B, C, H, W = feat_map.shape
    gs = H // patch_size
    x  = feat_map.reshape(B, C, gs, patch_size, gs, patch_size)
    x  = x.permute(0, 2, 4, 1, 3, 5).reshape(B, gs * gs, C, patch_size * patch_size)
    return x.mean(dim=-1)


def attention_contrastive_loss(unet_out, attn, ids_keep, ids_masked, patch_size, top_x_pct):
    """
    For each masked patch:
      positives — top-x% visible patches by attention weight → maximise cosine similarity
      negatives — bottom-x% visible patches by attention weight → minimise cosine similarity
    Cosine similarities are weighted by attention magnitude, re-normalised within each group.
    """
    patch_feats = extract_patch_features(unet_out, patch_size)   # (B, N, C)
    B, N, C = patch_feats.shape
    n_vis   = ids_keep.shape[1]
    n_mask  = ids_masked.shape[1]

    vis_feats = torch.gather(
        patch_feats, 1,
        ids_keep.unsqueeze(-1).expand(-1, -1, C),
    )                                                             # (B, n_vis, C)
    msk_feats = torch.gather(
        patch_feats, 1,
        ids_masked.unsqueeze(-1).expand(-1, -1, C),
    )                                                             # (B, n_mask, C)

    # Attention from each masked patch to each visible patch, detach MAE signal
    A = torch.gather(attn, 1, ids_masked.unsqueeze(-1).expand(-1, -1, N))
    A = torch.gather(A,    2, ids_keep.unsqueeze(1).expand(-1, n_mask, -1))
    A = A.detach()                                                # (B, n_mask, n_vis)

    cos_sim = torch.bmm(
        F.normalize(msk_feats, dim=-1),
        F.normalize(vis_feats, dim=-1).transpose(1, 2),
    )                                                             # (B, n_mask, n_vis)

    k = max(1, int(n_vis * top_x_pct / 100.0))

    _, top_idx = A.topk(k, dim=-1, largest=True)
    _, bot_idx = A.topk(k, dim=-1, largest=False)

    top_w = torch.gather(A, 2, top_idx)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    bot_w = 1.0 - torch.gather(A, 2, bot_idx)
    bot_w = bot_w / bot_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    top_sim = torch.gather(cos_sim, 2, top_idx)
    bot_sim = torch.gather(cos_sim, 2, bot_idx)

    loss_pos = (1.0 - (top_w * top_sim).sum(dim=-1)).mean()
    loss_neg = (1.0 + (bot_w * bot_sim).sum(dim=-1)).mean()

    return loss_pos, loss_neg


# ── Plot helpers ──────────────────────────────────────────────────────────────
_denorm = lambda t: t.mul(0.5).add(0.5).clamp(0, 1)


def _draw_attn_overlay(ax, img_disp, attn_row, mask_row, query_idx, h_grid, P):
    """
    Overlay the attention weights of one query patch on the image.

    attn_row  : (N,) attention from query to all patches (already averaged over
                heads and layers by the decoder)
    mask_row  : (N,) 1 = masked, 0 = visible
    query_idx : int  patch index of the query (should be masked)
    """
    H, W = h_grid * P, h_grid * P

    # Restrict to visible patches and re-normalise
    visible   = (1.0 - mask_row.float())
    attn      = (attn_row * visible)
    attn      = (attn / attn.sum().clamp(min=1e-8)).reshape(h_grid, h_grid).numpy()
    heatmap   = np.kron(attn, np.ones((P, P)))                    # (H, W)

    ax.imshow(img_disp)
    im = ax.imshow(heatmap, alpha=0.6, cmap="viridis", vmin=0, vmax=heatmap.max())

    # Red rectangle on the query patch
    qi, qj = query_idx // h_grid, query_idx % h_grid
    rect = plt.Rectangle(
        (qj * P - 0.5, qi * P - 0.5), P, P,
        linewidth=2, edgecolor="red", facecolor="red", alpha=0.4,
    )
    ax.add_patch(rect)
    ax.axis("off")
    return im


def _save_plot(unet, fixed_imgs, random_imgs, save_path, k):
    """
    6 columns per image row:
      Fixed image | Fixed seg | Fixed attn | Random image | Random seg | Random attn

    Attention query patch is chosen at random from each image's masked patches.
    K-means is run jointly on fixed + random features so cluster colours are
    directly comparable.
    """
    unet.eval()
    with torch.no_grad():
        xf = fixed_imgs[:4].to(device)
        xr = random_imgs[:4].to(device)

        latent_f, mask_f, ids_restore_f, _, _ = mae.encoder(xf)
        _, attn_f = mae.decoder(latent_f, ids_restore_f, return_attn=True)

        latent_r, mask_r, ids_restore_r, _, _ = mae.encoder(xr)
        _, attn_r = mae.decoder(latent_r, ids_restore_r, return_attn=True)

        feat_f = unet(xf)                                          # (B, out_c, H, W)
        feat_r = unet(xr)

    B, out_c, H, W = feat_f.shape
    h_grid = H // patch_size

    # K-means jointly on fixed + random so clusters are comparable
    pix_f  = feat_f.permute(0, 2, 3, 1).reshape(-1, out_c).cpu().numpy()
    pix_r  = feat_r.permute(0, 2, 3, 1).reshape(-1, out_c).cpu().numpy()
    km     = MiniBatchKMeans(n_clusters=k, random_state=0, n_init=5)
    labels = km.fit_predict(np.concatenate([pix_f, pix_r], axis=0))
    segs_f = labels[:B * H * W].reshape(B, H, W)
    segs_r = labels[B * H * W:].reshape(B, H, W)

    fig, axes = plt.subplots(B, 6, figsize=(18, 3 * B))
    if B == 1:
        axes = axes[None]

    for i in range(B):
        img_f_disp = _denorm(xf[i]).cpu().permute(1, 2, 0).numpy()
        img_r_disp = _denorm(xr[i]).cpu().permute(1, 2, 0).numpy()

        # Random query patch from masked patches
        masked_idx_f = mask_f[i].nonzero(as_tuple=True)[0]
        query_f      = masked_idx_f[torch.randint(len(masked_idx_f), (1,)).item()].item()

        masked_idx_r = mask_r[i].nonzero(as_tuple=True)[0]
        query_r      = masked_idx_r[torch.randint(len(masked_idx_r), (1,)).item()].item()

        # Col 0 — fixed image
        axes[i, 0].imshow(img_f_disp)
        axes[i, 0].set_title("Fixed image"); axes[i, 0].axis("off")

        # Col 1 — fixed segmentation
        axes[i, 1].imshow(segs_f[i], cmap="tab10", vmin=0, vmax=k - 1,
                          interpolation="nearest")
        axes[i, 1].set_title(f"Fixed seg  k={k}"); axes[i, 1].axis("off")

        # Col 2 — fixed attention (random query)
        im = _draw_attn_overlay(
            axes[i, 2], img_f_disp,
            attn_f[i, query_f].cpu(), mask_f[i].cpu(),
            query_f, h_grid, patch_size,
        )
        axes[i, 2].set_title(f"Fixed attn  q={query_f}")
        divider = make_axes_locatable(axes[i, 2])
        cax = divider.append_axes("left", size="5%", pad=0.05)
        fig.colorbar(im, cax=cax); cax.yaxis.set_ticks_position("left")

        # Col 3 — random image
        axes[i, 3].imshow(img_r_disp)
        axes[i, 3].set_title("Random image"); axes[i, 3].axis("off")

        # Col 4 — random segmentation
        axes[i, 4].imshow(segs_r[i], cmap="tab10", vmin=0, vmax=k - 1,
                          interpolation="nearest")
        axes[i, 4].set_title(f"Random seg  k={k}"); axes[i, 4].axis("off")

        # Col 5 — random attention (random query)
        im = _draw_attn_overlay(
            axes[i, 5], img_r_disp,
            attn_r[i, query_r].cpu(), mask_r[i].cpu(),
            query_r, h_grid, patch_size,
        )
        axes[i, 5].set_title(f"Random attn  q={query_r}")
        divider = make_axes_locatable(axes[i, 5])
        cax = divider.append_axes("left", size="5%", pad=0.05)
        fig.colorbar(im, cax=cax); cax.yaxis.set_ticks_position("left")

    fig.tight_layout()
    fig.savefig(save_path, dpi=80, bbox_inches="tight")
    plt.close(fig)
    unet.train()


# ── Training ──────────────────────────────────────────────────────────────────
gc.collect()
torch.cuda.empty_cache()

plot_every  = t.get("plot_every", 0)
_KMEANS_K   = args.k
global_step  = 0
_plot_batch  = None

for epoch in range(start_epoch, t["epochs"]):
    unet.train()

    totals    = dict(loss=0.0, pos=0.0, neg=0.0)
    n_batches = 0

    loop = tqdm(loader, desc=f"Epoch {epoch}/{t['epochs'] - 1}",
                dynamic_ncols=True, leave=True)

    for _, imgs, _ in loop:
        # imgs = geometric target (crop+flip+rotation, no colour jitter/blur)
        if _plot_batch is None:
            _plot_batch = imgs.detach().cpu()
        imgs = imgs.to(device, non_blocking=True)

        with torch.no_grad():
            latent, mask, ids_restore, ids_keep, ids_masked = mae.encoder(imgs)
            _, attn = mae.decoder(latent, ids_restore, return_attn=True)

        unet_out          = unet(imgs)
        loss_pos, loss_neg = attention_contrastive_loss(
            unet_out, attn, ids_keep, ids_masked, patch_size, t["top_x_pct"])
        loss_unet         = t["loss_weight"] * (loss_pos + loss_neg)

        opt_unet.zero_grad()
        loss_unet.backward()
        if t["grad_clip"] > 0:
            nn.utils.clip_grad_norm_(unet.parameters(), t["grad_clip"])
        opt_unet.step()

        totals["loss"] += loss_unet.item()
        totals["pos"]  += loss_pos.item()
        totals["neg"]  += loss_neg.item()
        n_batches      += 1
        global_step    += 1

        writer.add_scalar("train/loss", loss_unet.item(), global_step)
        writer.add_scalar("train/pos",  loss_pos.item(),  global_step)
        writer.add_scalar("train/neg",  loss_neg.item(),  global_step)

        if plot_every > 0 and global_step % plot_every == 0 and _plot_batch is not None:
            ep_dir = os.path.join(plots_dir, f"e{epoch:03d}")
            os.makedirs(ep_dir, exist_ok=True)
            save_path = os.path.join(ep_dir, f"s{global_step:06d}.png")
            _save_plot(unet, _plot_batch, imgs.detach().cpu(), save_path, k=_KMEANS_K)

        loop.set_postfix({
            "pos": f"{loss_pos.item():.4f}",
            "neg": f"{loss_neg.item():.4f}",
        })


    if (epoch + 1) % t["save_every"] == 0 or epoch == t["epochs"] - 1:
        torch.save(unet.state_dict(),
                   os.path.join(version_folder, f"unet_e{epoch:03d}.pt"))
        with open(os.path.join(version_folder, "meta.yaml"), "w") as f:
            yaml.dump({"epoch": epoch}, f)
        print(f"  Saved checkpoint at epoch {epoch}")

writer.close()
print("Training complete.")
