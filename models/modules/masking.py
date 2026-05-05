import torch
import torch.nn as nn


class RandomMasking(nn.Module):
    """
    Random per-sample patch masking via shuffle-and-drop.

    Returns
    -------
    x_visible   (B, N_vis, D)
    mask        (B, N)         1 = masked, 0 = visible
    ids_restore (B, N)         inverse permutation to recover original order
    ids_keep    (B, N_vis)     original patch indices of visible patches
    ids_masked  (B, N_mask)    original patch indices of masked patches
    """

    def __init__(self, mask_ratio: float = 0.75):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, x: torch.Tensor):
        B, N, D  = x.shape
        num_keep = int(N * (1.0 - self.mask_ratio))

        noise       = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)                       # (B, N)
        ids_restore = torch.argsort(ids_shuffle, dim=1)                 # (B, N)

        ids_keep   = ids_shuffle[:, :num_keep]                          # (B, N_vis)
        ids_masked = ids_shuffle[:, num_keep:]                          # (B, N_mask)

        x_visible = torch.gather(
            x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D)
        )                                                               # (B, N_vis, D)

        mask = torch.ones(B, N, device=x.device)
        mask[:, :num_keep] = 0.0
        mask = torch.gather(mask, dim=1, index=ids_restore)             # (B, N)

        return x_visible, mask, ids_restore, ids_keep, ids_masked

    def restore(self, x_visible, mask_token, ids_restore):
        """Insert mask tokens and un-shuffle to original order. Returns (B, N, D)."""
        B, N_vis, D = x_visible.shape
        N_mask = ids_restore.shape[1] - N_vis

        mask_tokens = mask_token.expand(B, N_mask, -1)
        x_full      = torch.cat([x_visible, mask_tokens], dim=1)
        x_full      = torch.gather(
            x_full, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, D)
        )
        return x_full
