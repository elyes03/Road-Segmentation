# src/models/unet_efficientnet_b3.py

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError as e:
    raise ImportError(
        "UNetEfficientNetB3 requires the 'timm' package. "
        "Install it with: pip install timm"
    ) from e


class DoubleConv(nn.Module):
    """
    Basic DoubleConv block used in the decoder.

    Conv2d -> BatchNorm -> ReLU -> Conv2d -> BatchNorm -> ReLU
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetEfficientNetB3(nn.Module):
    """
    U-Net-like architecture with EfficientNet-B3 encoder.

    Encoder:
        - EfficientNet-B3 (from timm) in 'features_only' mode.
        - We request multiple feature maps at different resolutions.

    Decoder:
        - U-Net style decoder with 4 stages:
            f4 -> up + concat f3 -> dec4
            -> up + concat f2 -> dec3
            -> up + concat f1 -> dec2
            -> up -> dec1
        - Final 1x1 Conv2d to get 'out_channels' logits,
          then upsample to input spatial resolution if needed.

    Input:
        x : (B, 3, H, W)

    Output:
        logits : (B, 1, H, W)  -- raw logits (for BCEWithLogitsLoss)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        assert in_channels == 3, "UNetEfficientNetB3 expects 3-channel RGB input."

        # ----- EfficientNet-B3 encoder from timm -----
        # features_only=True: returns a list of feature maps at given out_indices.
        # out_indices=(1,2,3,4) -> we get 4 multi-scale features f1..f4.
        self.encoder = timm.create_model(
            "efficientnet_b3",
            features_only=True,
            pretrained=pretrained,
            out_indices=(1, 2, 3, 4),
        )

        # Channels of each feature map (from timm metadata)
        # enc_channels: [c1, c2, c3, c4]
        self.enc_channels = self.encoder.feature_info.channels()
        assert len(self.enc_channels) == 4, "Expected 4 feature maps from EfficientNet-B3."
        c1, c2, c3, c4 = self.enc_channels

        # ----- Decoder -----
        # We design a 4-stage decoder:
        # - d4: up from f4 and fuse with f3 -> channels c3
        # - d3: up from d4 and fuse with f2 -> channels c2
        # - d2: up from d3 and fuse with f1 -> channels c1
        # - d1: up from d2 with no skip -> channels c1

        # Stage 4: from c4 -> c3, concat with c3 -> DoubleConv(2*c3 -> c3)
        self.up4 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c3 + c3, c3)

        # Stage 3: from c3 -> c2, concat with c2 -> DoubleConv(2*c2 -> c2)
        self.up3 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c2 + c2, c2)

        # Stage 2: from c2 -> c1, concat with c1 -> DoubleConv(2*c1 -> c1)
        self.up2 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c1 + c1, c1)

        # Stage 1: from c1 -> c1, no skip, just refine
        self.up1 = nn.ConvTranspose2d(c1, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1, c1)

        # Final 1x1 conv to get logits
        self.final_conv = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        x: (B, 3, H, W)
        returns: logits (B, out_channels, H, W)
        """

        # ----- Encoder -----
        # features is a list: [f1, f2, f3, f4]
        # with decreasing spatial sizes and increasing channels.
        features = self.encoder(x)
        assert len(features) == 4, "Expected 4 feature maps from EfficientNet-B3."

        f1, f2, f3, f4 = features  # from shallow to deep

        # ----- Decoder -----

        # Stage 4: start from deepest feature f4, upsample and fuse with f3
        d4 = self.up4(f4)
        if d4.shape[2:] != f3.shape[2:]:
            d4 = F.interpolate(d4, size=f3.shape[2:], mode="bilinear", align_corners=False)
        d4 = torch.cat([f3, d4], dim=1)
        d4 = self.dec4(d4)  # channels: c3

        # Stage 3: upsample d4 and fuse with f2
        d3 = self.up3(d4)
        if d3.shape[2:] != f2.shape[2:]:
            d3 = F.interpolate(d3, size=f2.shape[2:], mode="bilinear", align_corners=False)
        d3 = torch.cat([f2, d3], dim=1)
        d3 = self.dec3(d3)  # channels: c2

        # Stage 2: upsample d3 and fuse with f1
        d2 = self.up2(d3)
        if d2.shape[2:] != f1.shape[2:]:
            d2 = F.interpolate(d2, size=f1.shape[2:], mode="bilinear", align_corners=False)
        d2 = torch.cat([f1, d2], dim=1)
        d2 = self.dec2(d2)  # channels: c1

        # Stage 1: upsample d2, refine without skip
        d1 = self.up1(d2)  # (B,c1,H',W')
        # We want roughly H/?, but we'll ultimately match input size with interpolate.
        d1 = self.dec1(d1)  # (B,c1,H',W')

        logits = self.final_conv(d1)  # (B,out_channels,H',W')

        # Upsample logits to the original spatial resolution if needed
        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(
                logits, size=x.shape[2:], mode="bilinear", align_corners=False
            )

        return logits
