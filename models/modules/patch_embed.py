import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """
    Splits an image into non-overlapping patches and linearly projects each patch.
    Implemented as a strided convolution.

    Input:  (B, C, H, W)
    Output: (B, N, embed_dim)  where N = (H // patch_size)^2
    """

    def __init__(
        self,
        img_size:    int = 224,
        patch_size:  int = 16,
        in_channels: int = 3,
        embed_dim:   int = 768,
    ):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size   = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size, bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)          # (B, embed_dim, H/P, W/P)
        x = x.flatten(2)          # (B, embed_dim, N)
        x = x.transpose(1, 2)     # (B, N, embed_dim)
        return x
