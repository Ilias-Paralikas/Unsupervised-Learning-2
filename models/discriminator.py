import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    """
    Small CNN discriminator for 16×16 patches.
    No BatchNorm — required for WGAN-GP.
    Returns (score, features) where features are pre-head activations.
    """

    def __init__(self, in_channels: int = 3, base_ch: int = 32, patch_size: int = 16):
        super().__init__()
        c = base_ch
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, c,   3, padding=1),               # P × P
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c,       c * 2, 3, stride=2, padding=1),       # P/2 × P/2
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c * 2,   c * 4, 3, stride=2, padding=1),       # P/4 × P/4
            nn.LeakyReLU(0.2, inplace=True),
        )
        feat_dim = c * 4 * (patch_size // 4) ** 2
        self.head = nn.Linear(feat_dim, 1)

    def forward(self, x: torch.Tensor):
        """x: (B, C, P, P)  →  score (B, 1), features (B, feat_dim)"""
        feat  = self.features(x).flatten(1)
        score = self.head(feat)
        return score, feat
