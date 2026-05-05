import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """Position-wise two-layer MLP with GELU: Linear → GELU → Dropout → Linear → Dropout."""

    def __init__(
        self,
        embed_dim:  int,
        mlp_ratio:  float = 4.0,
        dropout:    float = 0.0,
        bias:       bool  = True,
    ):
        super().__init__()
        hidden = int(embed_dim * mlp_ratio)
        self.fc1   = nn.Linear(embed_dim, hidden,    bias=bias)
        self.act   = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2   = nn.Linear(hidden,    embed_dim, bias=bias)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x)))
        x = self.drop2(self.fc2(x))
        return x
