import torch


def build_2d_sincos_pos_embed(
    embed_dim: int,
    grid_size: int,
    cls_token: bool = False,
) -> torch.Tensor:
    """
    2-D fixed sinusoidal positional embedding (MAE-style).

    Returns (1, N, embed_dim) or (1, N+1, embed_dim) when cls_token=True.
    embed_dim must be divisible by 4.
    """
    assert embed_dim % 4 == 0

    grid_w = torch.arange(grid_size, dtype=torch.float32)
    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="xy")  # (G, G)

    quarter = embed_dim // 4
    omega   = 1.0 / (10000 ** (torch.arange(quarter, dtype=torch.float32) / quarter))

    pos_h = grid_h.reshape(-1, 1) * omega.reshape(1, -1)  # (N, D/4)
    pos_w = grid_w.reshape(-1, 1) * omega.reshape(1, -1)

    pos_embed = torch.cat(
        [torch.sin(pos_h), torch.cos(pos_h), torch.sin(pos_w), torch.cos(pos_w)],
        dim=1,
    ).unsqueeze(0)  # (1, N, embed_dim)

    if cls_token:
        pos_embed = torch.cat([torch.zeros(1, 1, embed_dim), pos_embed], dim=1)

    return pos_embed
