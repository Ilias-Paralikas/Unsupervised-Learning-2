import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch,  out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """
    U-Net with configurable skip-connection cutoff.

    Input:  (B, in_channels,  H, W)
    Output: (B, out_channels, H, W)  — same spatial resolution as input.

    Args
    ----
    in_channels  : image channels (e.g. 3 for RGB)
    out_channels : number of output feature channels per pixel
    base_ch      : channel count at the first encoder level; doubles each level
    cut_skips    : drop this many skip connections starting from the shallowest
                   (closest to the image).  0 = standard U-Net, 2 = drop enc1
                   and enc2 skips to suppress high-frequency edge detail.
    """

    def __init__(
        self,
        in_channels:  int = 3,
        out_channels: int = 64,
        base_ch:      int = 64,
        cut_skips:    int = 0,
    ):
        super().__init__()
        c = base_ch
        self.cut_skips = cut_skips

        # Encoder
        self.enc1 = _DoubleConv(in_channels, c)
        self.enc2 = _DoubleConv(c,     c * 2)
        self.enc3 = _DoubleConv(c * 2, c * 4)
        self.enc4 = _DoubleConv(c * 4, c * 8)

        # Bottleneck
        self.bottleneck = _DoubleConv(c * 8, c * 16)

        # Decoder — input channels depend on which skips are active.
        # Skips are numbered 1 (shallowest) to 4 (deepest); skip i is active
        # when cut_skips < i.
        self.dec4 = _DoubleConv(c * 16 + (c * 8 if cut_skips < 4 else 0), c * 8)
        self.dec3 = _DoubleConv(c * 8  + (c * 4 if cut_skips < 3 else 0), c * 4)
        self.dec2 = _DoubleConv(c * 4  + (c * 2 if cut_skips < 2 else 0), c * 2)
        self.dec1 = _DoubleConv(c * 2  + (c     if cut_skips < 1 else 0), c)

        self.out_conv = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        e4 = self.enc4(F.max_pool2d(e3, 2))

        b = self.bottleneck(F.max_pool2d(e4, 2))

        def up(feat, skip, use_skip):
            feat = F.interpolate(feat, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            return torch.cat([feat, skip], dim=1) if use_skip else feat

        d4 = self.dec4(up(b,  e4, self.cut_skips < 4))
        d3 = self.dec3(up(d4, e3, self.cut_skips < 3))
        d2 = self.dec2(up(d3, e2, self.cut_skips < 2))
        d1 = self.dec1(up(d2, e1, self.cut_skips < 1))

        return self.out_conv(d1)
