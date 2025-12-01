from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from .unet_baseline import DoubleConv


class UNetResNet34(nn.Module):
    """
    UNet-like architecture with a ResNet-34 encoder (pretrained on ImageNet).

    Input:
        x : (B, 3, H, W)

    Output:
        logits : (B, 1, H, W)  -- raw logits (use with BCEWithLogitsLoss)

    Encoder (ResNet-34):
        - encoder0: conv1 + bn1 + relu              -> x0  (64, H/2,  W/2)
        - pool0 + encoder1: maxpool + layer1        -> x1  (64, H/4,  W/4)
        - encoder2: layer2                          -> x2  (128, H/8,  W/8)
        - encoder3: layer3                          -> x3  (256, H/16, W/16)
        - encoder4: layer4                          -> x4  (512, H/32, W/32)

    Decoder:
        - up4: upsample x4, concat with x3, DoubleConv(512 -> 256)
        - up3: upsample d4, concat with x2, DoubleConv(256 -> 128)
        - up2: upsample d3, concat with x1, DoubleConv(128 -> 64)
        - up1: upsample d2, concat with x0, DoubleConv(128 -> 64)
        - final_conv: Conv2d(64 -> out_channels), then upsample to original H, W.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        assert (
            in_channels == 3
        ), "UNetResNet34 expects 3 input channels (RGB). Can adapt"

        # ----- ResNet-34 encoder -----
        # Handle both newer (weights=...) and older (pretrained=...) torchvision APIs
        try:
            resnet = models.resnet34(
                weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            )
        except AttributeError:
            resnet = models.resnet34(pretrained=pretrained)

        # We reuse ResNet layers as encoder blocks
        self.encoder0 = nn.Sequential(
            resnet.conv1,  # (B, 64, H/2, W/2)
            resnet.bn1,
            resnet.relu,
        )
        self.pool0 = resnet.maxpool          # (B, 64, H/4, W/4)

        self.encoder1 = resnet.layer1        # (B, 64, H/4,  W/4)
        self.encoder2 = resnet.layer2        # (B, 128, H/8,  W/8)
        self.encoder3 = resnet.layer3        # (B, 256, H/16, W/16)
        self.encoder4 = resnet.layer4        # (B, 512, H/32, W/32)

        # ----- Decoder -----
        # Channels from encoder:
        # x0: 64  (encoder0)
        # x1: 64  (encoder1 output)
        # x2: 128 (encoder2 output)
        # x3: 256 (encoder3 output)
        # x4: 512 (encoder4 output, bottleneck)

        # Up from 512 -> 256, concat with x3 (256) => 512 -> DoubleConv(512 -> 256)
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(512, 256)

        # Up from 256 -> 128, concat with x2 (128) => 256 -> DoubleConv(256 -> 128)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)

        # Up from 128 -> 64, concat with x1 (64) => 128 -> DoubleConv(128 -> 64)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)

        # Up from 64 -> 64, concat with x0 (64) => 128 -> DoubleConv(128 -> 64)
        self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        # Final 1x1 conv -> out_channels (1 for road / not road)
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        x: (B, 3, H, W)
        returns: logits (B, out_channels, H, W)
        """

        # ----- Encoder -----
        # x0: after conv1 + bn1 + relu
        x0 = self.encoder0(x)           # (B, 64, H/2,  W/2)

        # x1: after maxpool + layer1
        x1 = self.pool0(x0)             # (B, 64, H/4,  W/4)
        x1 = self.encoder1(x1)          # (B, 64, H/4,  W/4)

        # x2: layer2
        x2 = self.encoder2(x1)          # (B,128, H/8,  W/8)

        # x3: layer3
        x3 = self.encoder3(x2)          # (B,256, H/16, W/16)

        # x4: layer4 (bottleneck)
        x4 = self.encoder4(x3)          # (B,512, H/32, W/32)

        # ----- Decoder -----

        # Stage 4: upsample x4 and fuse with x3
        d4 = self.up4(x4)               # (B,256, ~H/16, ~W/16)
        if d4.shape[2:] != x3.shape[2:]:
            d4 = F.interpolate(d4, size=x3.shape[2:], mode="bilinear", align_corners=False)
        d4 = torch.cat([x3, d4], dim=1)  # (B,256+256=512, H/16, W/16)
        d4 = self.dec4(d4)               # (B,256, H/16, W/16)

        # Stage 3: upsample d4 and fuse with x2
        d3 = self.up3(d4)               # (B,128, H/8, W/8)
        if d3.shape[2:] != x2.shape[2:]:
            d3 = F.interpolate(d3, size=x2.shape[2:], mode="bilinear", align_corners=False)
        d3 = torch.cat([x2, d3], dim=1)  # (B,128+128=256, H/8, W/8)
        d3 = self.dec3(d3)               # (B,128, H/8, W/8)

        # Stage 2: upsample d3 and fuse with x1
        d2 = self.up2(d3)               # (B,64, H/4, W/4)
        if d2.shape[2:] != x1.shape[2:]:
            d2 = F.interpolate(d2, size=x1.shape[2:], mode="bilinear", align_corners=False)
        d2 = torch.cat([x1, d2], dim=1)  # (B,64+64=128, H/4, W/4)
        d2 = self.dec2(d2)               # (B,64, H/4, W/4)

        # Stage 1: upsample d2 and fuse with x0
        d1 = self.up1(d2)               # (B,64, H/2, W/2)
        if d1.shape[2:] != x0.shape[2:]:
            d1 = F.interpolate(d1, size=x0.shape[2:], mode="bilinear", align_corners=False)
        d1 = torch.cat([x0, d1], dim=1)  # (B,64+64=128, H/2, W/2)
        d1 = self.dec1(d1)               # (B,64, H/2, W/2)

        # Final conv: (B,64,H/2,W/2) -> (B,out_channels,H/2,W/2)
        logits = self.final_conv(d1)

        # Upsample back to original spatial resolution if needed
        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(
                logits, size=x.shape[2:], mode="bilinear", align_corners=False
            )

        return logits
