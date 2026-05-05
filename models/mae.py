import torch
import torch.nn as nn

from .mae_encoder import MAEEncoder
from .mae_decoder import MAEDecoder


class MAE(nn.Module):
    """
    Masked Autoencoder.

    Forward pass returns predictions, the binary mask, and the patch-index
    tensors needed by the UNet consistency loss.  When return_attn=True it
    also returns the geometrically-decayed decoder attention map.

    Returns (return_attn=False)
    ---------------------------
    pred        : (B, N, patch_dim)   pixel predictions for all N patches
    mask        : (B, N)              1 = masked, 0 = visible
    ids_keep    : (B, N_vis)          original patch indices of visible patches
    ids_masked  : (B, N_mask)         original patch indices of masked patches

    Returns (return_attn=True)
    --------------------------
    pred, mask, ids_keep, ids_masked, attn
        attn : (B, N, N)  decoder attention (rows/cols = original patch positions)
    """

    def __init__(
        self,
        img_size:          int   = 224,
        patch_size:        int   = 16,
        in_channels:       int   = 3,
        encoder_embed_dim: int   = 768,
        encoder_depth:     int   = 12,
        encoder_num_heads: int   = 12,
        decoder_embed_dim: int   = 512,
        decoder_depth:     int   = 8,
        decoder_num_heads: int   = 16,
        mlp_ratio:         float = 4.0,
        mask_ratio:        float = 0.75,
        dropout:           float = 0.0,
    ):
        super().__init__()
        self.img_size   = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels

        num_patches = (img_size // patch_size) ** 2

        self.encoder = MAEEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=encoder_embed_dim,
            depth=encoder_depth,
            num_heads=encoder_num_heads,
            mlp_ratio=mlp_ratio,
            mask_ratio=mask_ratio,
            dropout=dropout,
        )

        self.decoder = MAEDecoder(
            num_patches=num_patches,
            encoder_embed_dim=encoder_embed_dim,
            decoder_embed_dim=decoder_embed_dim,
            depth=decoder_depth,
            num_heads=decoder_num_heads,
            mlp_ratio=mlp_ratio,
            patch_size=patch_size,
            in_channels=in_channels,
            dropout=dropout,
        )

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) → (B, N, C*P*P)"""
        P = self.patch_size
        C = self.in_channels
        B, _, H, W = imgs.shape
        h, w = H // P, W // P
        x = imgs.reshape(B, C, h, P, w, P)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(B, h * w, C * P * P)
        return x

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """(B, N, C*P*P) → (B, C, H, W)
        Inverse of patchify: patches are stored C-first (B, h, w, C, P, P).
        """
        P = self.patch_size
        C = self.in_channels
        H = W = self.img_size
        h = w = H // P
        x = patches.reshape(patches.shape[0], h, w, C, P, P)   # C-first, matches patchify
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()           # (B, C, h, P, w, P)
        return x.reshape(patches.shape[0], C, H, W)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        latent, mask, ids_restore, ids_keep, ids_masked = self.encoder(x)

        if return_attn:
            pred, attn = self.decoder(latent, ids_restore, return_attn=True)
            return pred, mask, ids_keep, ids_masked, attn

        pred = self.decoder(latent, ids_restore)
        return pred, mask, ids_keep, ids_masked

    def set_geometric_sequence_gamma(self, gamma):
        self.decoder.geometric_sequence_gamma = gamma