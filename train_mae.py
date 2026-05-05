"""
Usage
-----
  python train_mae.py                      
  python train_mae.py --gpu 1               
  python train_mae.py --gpu 0 --load_run 3  

All hyperparameters live in config_mae.yaml.
"""

import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--gpu",      default="1",  help="CUDA_VISIBLE_DEVICES value")
parser.add_argument("--config",   default=os.path.join(os.path.dirname(__file__), "config_mae.yaml"),
                    help="Path to YAML config file")
parser.add_argument("--load_run", default=None, type=int,
                    help="Resume from an existing versioned run folder")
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../ECCV"))
from CityScapes.datasets import CityscapesDataset

from models          import MAE, PatchDiscriminator
from file_management import get_version_folder, save_config, load_config
from augmentations   import AugmentedDataset

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_FILE = args.config
OUTPUT_BASE = os.path.join(os.path.dirname(__file__), "runs")

with open(CONFIG_FILE) as f:
    cfg = yaml.safe_load(f)

version_folder = get_version_folder(OUTPUT_BASE, cfg["run_name"], load_run=args.load_run)

if args.load_run is not None:
    cfg = load_config(version_folder)
else:
    save_config(cfg, version_folder)

d = cfg["data"]
m = cfg["model"]
t = cfg["training"]
a = cfg.get("augmentation", {})

use_disc     = t["n_critic"] > 0
use_mae_feat = t.get("mae_feat_weight", 0) > 0
use_mse      = t.get("mse_weight", 0) > 0

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}  |  GPU: {args.gpu}")

# ── Dataset ───────────────────────────────────────────────────────────────────
dataset = AugmentedDataset(
    CityscapesDataset(data_dir=d["data_dir"], get_labels=False),
    enabled            = a.get("enabled",           True),
    crop_size          = d["img_size"],
    p_flip             = a.get("p_flip",             0.5),
    jitter_brightness  = a.get("jitter_brightness",  0.2),
    jitter_contrast    = a.get("jitter_contrast",    0.2),
    jitter_saturation  = a.get("jitter_saturation",  0.2),
    jitter_hue         = a.get("jitter_hue",         0.05),
    blur_sigma         = (a.get("blur_sigma_min", 0.1), a.get("blur_sigma_max", 0.5)),
    max_rotation       = a.get("max_rotation",       5.0),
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
    img_size          = d["img_size"],
    patch_size        = m["patch_size"],
    in_channels       = m["in_channels"],
    encoder_embed_dim = m["encoder_embed_dim"],
    encoder_depth     = m["encoder_depth"],
    encoder_num_heads = m["encoder_num_heads"],
    decoder_embed_dim = m["decoder_embed_dim"],
    decoder_depth     = m["decoder_depth"],
    decoder_num_heads = m["decoder_num_heads"],
    mlp_ratio         = m["mlp_ratio"],
    mask_ratio        = m["mask_ratio"],
    dropout           = m["dropout"],
).to(device)

if use_disc:
    disc = PatchDiscriminator(
        in_channels = m["in_channels"],
        base_ch     = m["disc_base_ch"],
        patch_size  = m["patch_size"],
    ).to(device)

print(f"MAE params:  {sum(p.numel() for p in mae.parameters()  if p.requires_grad):,}")
if use_disc:
    print(f"Disc params: {sum(p.numel() for p in disc.parameters() if p.requires_grad):,}")

# ── Optimisers ────────────────────────────────────────────────────────────────
opt_mae = optim.AdamW(mae.parameters(), lr=t["mae_lr"], weight_decay=t["weight_decay"])
if use_disc:
    opt_disc = optim.Adam(
        disc.parameters(),
        lr    = t["disc_lr"],
        betas = (t["disc_beta1"], t["disc_beta2"]),
    )

# ── Resume checkpoint ─────────────────────────────────────────────────────────
start_epoch = 0
if args.load_run is not None:
    meta_path = os.path.join(version_folder, "meta.yaml")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = yaml.safe_load(f)
        last_epoch = meta.get("epoch", 0)
        mae.load_state_dict(torch.load(
            os.path.join(version_folder, f"mae_e{last_epoch:03d}.pt"), map_location=device))
        if use_disc:
            disc.load_state_dict(torch.load(
                os.path.join(version_folder, f"disc_e{last_epoch:03d}.pt"), map_location=device))
        start_epoch = last_epoch + 1
        print(f"Resumed from epoch {last_epoch}, continuing at {start_epoch}")

# ── TensorBoard ───────────────────────────────────────────────────────────────
writer    = SummaryWriter(log_dir=os.path.join(version_folder, "tb"))
plots_dir = os.path.join(version_folder, "plots")
os.makedirs(plots_dir, exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
patch_size  = m["patch_size"]
in_channels = m["in_channels"]


def get_masked_patches(imgs, pred, ids_masked):
    """
    Extract real and denormalized fake patches at masked positions.

    imgs        : (B, C, H, W)
    pred        : (B, N, C*P*P)  — MAE output in per-patch-normalised space
    ids_masked  : (B, n_mask)

    Returns
    -------
    real_patches : (B*n_mask, C, P, P)
    fake_patches : (B*n_mask, C, P, P)  — denormalized to match real pixel range
    """
    B, C, H, W = imgs.shape
    P         = patch_size
    h, w      = H // P, W // P
    N         = h * w
    n_mask    = ids_masked.shape[1]
    patch_dim = C * P * P

    real_all    = imgs.reshape(B, C, h, P, w, P).permute(0, 2, 4, 1, 3, 5).reshape(B, N, patch_dim)

    idx         = ids_masked.unsqueeze(-1).expand(-1, -1, patch_dim)
    real_masked = torch.gather(real_all, 1, idx)   # (B, n_mask, patch_dim)
    fake_masked = torch.gather(pred,    1, idx)    # (B, n_mask, patch_dim)

    pmean       = real_masked.mean(dim=-1, keepdim=True)
    pstd        = (real_masked.var(dim=-1, keepdim=True, unbiased=False) + 1e-6).sqrt()
    fake_denorm = fake_masked * pstd + pmean

    return (
        real_masked.reshape(B * n_mask, C, P, P),
        fake_denorm.reshape(B * n_mask, C, P, P),
    )


def gradient_penalty(disc, real, fake):
    B     = real.shape[0]
    alpha = torch.rand(B, 1, 1, 1, device=real.device)
    interp = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    d_interp, _ = disc(interp)
    grad = torch.autograd.grad(
        outputs=d_interp,
        inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
    )[0]
    return ((grad.norm(2, dim=(1, 2, 3)) - 1.0) ** 2).mean()


_denorm = lambda t: t.mul(0.5).add(0.5).clamp(0, 1)


def _save_progress_plot(mae, imgs, targets, save_path):
    mae.eval()
    with torch.no_grad():
        x   = imgs[:4]
        tgt = targets[:4]
        pred, mask, _, _ = mae(x)

        B, C, H, W = tgt.shape
        P  = patch_size
        h  = H // P

        tgt_patches = tgt.reshape(B, C, h, P, h, P).permute(0, 2, 4, 1, 3, 5).reshape(B, h*h, C*P*P)
        tgt_ch      = tgt_patches.reshape(B, h*h, C, P*P)
        pmean       = tgt_ch.mean(dim=-1, keepdim=True)
        pstd        = (tgt_ch.var(dim=-1, keepdim=True, unbiased=False) + 1e-6).sqrt()
        pred_denorm = (pred.reshape(B, h*h, C, P*P) * pstd + pmean).reshape(B, h*h, C*P*P)

        m_exp       = mask.unsqueeze(-1)
        masked_view = mae.unpatchify(tgt_patches * (1 - m_exp))
        blended     = mae.unpatchify(tgt_patches * (1 - m_exp) + pred_denorm * m_exp)

    fig, axes = plt.subplots(B, 4, figsize=(12, 3 * B))
    if B == 1:
        axes = axes[None]
    for i in range(B):
        axes[i, 0].imshow(_denorm(x[i]).cpu().permute(1, 2, 0).numpy())
        axes[i, 0].set_title("Input (augmented)"); axes[i, 0].axis("off")
        axes[i, 1].imshow(_denorm(tgt[i]).cpu().permute(1, 2, 0).numpy())
        axes[i, 1].set_title("Target");            axes[i, 1].axis("off")
        axes[i, 2].imshow(_denorm(masked_view[i]).cpu().permute(1, 2, 0).numpy())
        axes[i, 2].set_title("Masked target");     axes[i, 2].axis("off")
        axes[i, 3].imshow(_denorm(blended[i]).cpu().permute(1, 2, 0).numpy())
        axes[i, 3].set_title("MAE Recon");         axes[i, 3].axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=80, bbox_inches="tight")
    plt.close(fig)
    mae.train()


# ── Training ──────────────────────────────────────────────────────────────────
gc.collect()
torch.cuda.empty_cache()

plot_every  = t.get("plot_every", 0)
global_step = 0

for epoch in range(start_epoch, t["epochs"]):
    mae.train()
    if use_disc:
        disc.train()

    totals    = {}
    if use_disc:
        totals.update(disc=0.0, wgan=0.0, gp=0.0, drift=0.0, disc_feat=0.0)
    if use_mae_feat:
        totals["mae_feat"] = 0.0
    if use_mse:
        totals["mse"] = 0.0
    n_batches = 0

    loop = tqdm(loader, desc=f"Epoch {epoch}/{t['epochs'] - 1}",
                dynamic_ncols=True, leave=True)

    for imgs, targets, _ in loop:
        imgs    = imgs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # ── Discriminator steps ───────────────────────────────────────────
        if use_disc:
            for p in disc.parameters():
                p.requires_grad_(True)

            with torch.no_grad():
                pred_d, _, _, ids_masked_d = mae(imgs)
            real_p, fake_p = get_masked_patches(targets, pred_d, ids_masked_d)

            wgan_acc = gp_acc = drift_acc = feat_acc = 0.0
            for _ in range(t["n_critic"]):
                d_real, feat_real = disc(real_p)
                d_fake, feat_fake = disc(fake_p)

                wgan_loss  = d_fake.mean() - d_real.mean()
                gp         = gradient_penalty(disc, real_p, fake_p)
                drift_loss = (d_real ** 2 + d_fake ** 2).mean()
                feat_dist  = 1.0 - F.cosine_similarity(feat_real, feat_fake, dim=-1).mean()

                disc_loss = (wgan_loss
                             + t["lambda_gp"]    * gp
                             + t["lambda_drift"] * drift_loss
                             - t["lambda_feat"]  * feat_dist)

                opt_disc.zero_grad()
                disc_loss.backward()
                opt_disc.step()

                wgan_acc  += wgan_loss.item()
                gp_acc    += gp.item()
                drift_acc += drift_loss.item()
                feat_acc  += feat_dist.item()

            n_c = t["n_critic"]
            totals["disc"]      += disc_loss.item()
            totals["wgan"]      += wgan_acc  / n_c
            totals["gp"]        += gp_acc    / n_c
            totals["drift"]     += drift_acc / n_c
            totals["disc_feat"] += feat_acc  / n_c

        # ── MAE step ──────────────────────────────────────────────────────
        if use_disc:
            for p in disc.parameters():
                p.requires_grad_(False)

        pred, _, _, ids_masked = mae(imgs)
        mae_loss = torch.tensor(0.0, device=device)

        if use_mae_feat:
            real_p_mae, fake_p_mae = get_masked_patches(targets, pred, ids_masked)
            with torch.no_grad():
                _, feat_real_target = disc(real_p_mae)
            _, feat_fake_mae = disc(fake_p_mae)
            mae_feat_loss = t["mae_feat_weight"] * (
                1.0 - F.cosine_similarity(feat_fake_mae, feat_real_target, dim=-1).mean()
            )
            mae_loss = mae_loss + mae_feat_loss
            totals["mae_feat"] += mae_feat_loss.item()

        if use_mse:
            B, C, H, W = targets.shape
            h = H // patch_size
            P = patch_size
            target  = targets.reshape(B, C, h, P, h, P).permute(0, 2, 4, 1, 3, 5).reshape(B, h*h, C*P*P)
            tgt_ch  = target.reshape(B, h*h, C, P*P)
            pmean   = tgt_ch.mean(dim=-1, keepdim=True)                          # (B, N, C, 1)
            pstd    = (tgt_ch.var(dim=-1, keepdim=True, unbiased=False) + 1e-6).sqrt()
            target_norm = ((tgt_ch - pmean) / pstd).reshape(B, h*h, C*P*P)
            idx = ids_masked.unsqueeze(-1).expand(-1, -1, C * P * P)
            mse_loss = t["mse_weight"] * F.mse_loss(
                torch.gather(pred, 1, idx),
                torch.gather(target_norm, 1, idx),
            )
            mae_loss = mae_loss + mse_loss
            totals["mse"] += mse_loss.item()

        opt_mae.zero_grad()
        mae_loss.backward()
        opt_mae.step()

        n_batches   += 1
        global_step += 1

        if plot_every > 0 and global_step % plot_every == 0:
            ep_dir = os.path.join(plots_dir, f"e{epoch:03d}")
            os.makedirs(ep_dir, exist_ok=True)
            _save_progress_plot(
                mae, imgs, targets,
                save_path=os.path.join(ep_dir, f"s{global_step:06d}.png"),
            )

        postfix = {k: f"{v / n_batches:.4f}" for k, v in totals.items()}
        loop.set_postfix(postfix)

    for key, total in totals.items():
        writer.add_scalar(f"train/{key}", total / n_batches, epoch)

    # ── Checkpoint ────────────────────────────────────────────────────────
    if (epoch + 1) % t["save_every"] == 0 or epoch == t["epochs"] - 1:
        torch.save(mae.state_dict(),
                   os.path.join(version_folder, f"mae_e{epoch:03d}.pt"))
        if use_disc:
            torch.save(disc.state_dict(),
                       os.path.join(version_folder, f"disc_e{epoch:03d}.pt"))
        with open(os.path.join(version_folder, "meta.yaml"), "w") as f:
            yaml.dump({"epoch": epoch}, f)
        print(f"  Saved checkpoint at epoch {epoch}")

writer.close()
print("Training complete.")
