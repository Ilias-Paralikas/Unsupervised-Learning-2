import torch
import torch.nn as nn

from .modules import TransformerBlock, build_2d_sincos_pos_embed


class MAEDecoder(nn.Module):
    """
    MAE Decoder — no CLS token.

    Normal forward
    --------------
    pred = decoder(latent, ids_restore)
        → (B, N, patch_dim)

    Attention-tracking forward
    --------------------------
    pred, attn_weights = decoder(latent, ids_restore, return_attn=True)
        attn_weights : (B, N, N)  — geometrically-decayed average over heads and
                       layers (layer 0 has weight 1, layer 1 has 0.5, etc.).
                       Rows/cols correspond to original patch positions.

    Used to build the UNet consistency loss: rows for masked patches tell us
    which visible patches they attended to during reconstruction.
    """

    def __init__(
        self,
        num_patches:          int,
        encoder_embed_dim:    int   = 768,
        decoder_embed_dim:    int   = 512,
        depth:                int   = 8,
        num_heads:            int   = 16,
        mlp_ratio:            float = 4.0,
        patch_size:           int   = 16,
        in_channels:          int   = 3,
        dropout:              float = 0.0,
        geometric_sequence_gamma: float = 0.5,
    ):
        super().__init__()
        self.geometric_sequence_gamma  = geometric_sequence_gamma

        self.decoder_embed_dim = decoder_embed_dim
        self.num_patches       = num_patches
        self.grid_size         = int(num_patches ** 0.5)
        self.patch_dim         = in_channels * patch_size * patch_size

        self.proj       = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        pos_embed = build_2d_sincos_pos_embed(
            embed_dim=decoder_embed_dim,
            grid_size=self.grid_size,
            cls_token=False,
        )
        self.register_buffer("pos_embed", pos_embed)

        self.blocks = nn.ModuleList([
            TransformerBlock(decoder_embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm      = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.pred_head = nn.Linear(decoder_embed_dim, self.patch_dim, bias=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def _restore_full_sequence(self, latent, ids_restore):
        """
        Fills masked positions with self.mask_token and un-shuffles to
        original patch order. Returns (B, N, D_dec).
        """
        B, N_vis, D = latent.shape
        N            = ids_restore.shape[1]
        N_mask       = N - N_vis

        mask_tokens  = self.mask_token.expand(B, N_mask, -1)
        tokens_full  = torch.cat([latent, mask_tokens], dim=1)           # (B, N, D)

        tokens_full  = torch.gather(
            tokens_full, dim=1,
            index=ids_restore.unsqueeze(-1).expand(-1, -1, D),
        )                                                                 # (B, N, D)
        return tokens_full

    def forward(
        self,
        latent:      torch.Tensor,
        ids_restore: torch.Tensor,
        return_attn: bool = False,
    ):
        """
        Parameters
        ----------
        latent      : (B, N_vis, D_enc)
        ids_restore : (B, N)
        return_attn : also return geometrically-decayed attention (B, N, N)

        Returns
        -------
        pred         : (B, N, patch_dim)
        attn_weights : (B, N, N)   — only when return_attn=True
        """
        latent = self.proj(latent)                                        # (B, N_vis, D_dec)
        tokens = self._restore_full_sequence(latent, ids_restore)         # (B, N, D_dec)
        tokens = tokens + self.pos_embed

        all_attns = []
        for block in self.blocks:
            if return_attn:
                tokens, attn = block(tokens, return_attn=True)            # attn: (B, H, N, N)
                all_attns.append(attn)
            else:
                tokens = block(tokens)

        tokens = self.norm(tokens)
        pred   = self.pred_head(tokens)                                   # (B, N, patch_dim)

        if return_attn:
            # geometric decay: layer 0 weight=1, layer 1=0.5, layer 2=0.25, ...
            n = len(all_attns)
            w = torch.tensor(
                [self.geometric_sequence_gamma ** i for i in range(n)],
                dtype=all_attns[0].dtype, device=all_attns[0].device,
            )
            w = w / w.sum()
            stacked  = torch.stack(all_attns, dim=0)                     # (n, B, H, N, N)
            avg_attn = (stacked * w[:, None, None, None, None]).sum(0)   # (B, H, N, N)
            avg_attn = avg_attn.mean(dim=1)                              # (B, N, N) avg over heads
            return pred, avg_attn

        return pred
