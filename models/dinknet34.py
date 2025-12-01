# src/models/dinknet34.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from .unet_baseline import DoubleConv


class DilatedCenter(nn.Module):
    """
    Center block with a sequence of dilated convolutions.

    The goal is to enlarge the receptive field without further
    downsampling the feature map.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()

        # We use four dilated convolutions with increasing dilation rates.
        # Each step: Conv -> BatchNorm -> ReLU.
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, kernel_size=3, padding=8, dilation=8, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, kernel_size=3, padding=16, dilation=16, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DinkNet34(nn.Module):
    """
    DinkNet34-like architecture for road segmentation.

    Encoder: ResNet-34 (pretrained on ImageNet)
    Center: DilatedCenter block (dilated convolutions)
    Decoder: U-Net style upsampling with skip connections.

    Input:
        x : (B, 3, H, W)

    Output:
        logits : (B, 1, H, W)  -- raw logits (use with BCEWithLogitsLoss)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        pretrained: bool = True,
    ) -> None:
        super().__init__()

        assert in_channels == 3, "DinkNet34 expects 3-channel RGB input."

        # ----- ResNet-34 encoder -----
        try:
            resnet = models.resnet34(
                weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            )
        except AttributeError:
            resnet = models.resnet34(pretrained=pretrained)

        # We reuse ResNet layers as encoder blocks (similar to UNetResNet34)
        self.encoder0 = nn.Sequential(
            resnet.conv1,  # (B, 64, H/2, W/2)
            resnet.bn1,
            resnet.relu,
        )
        self.pool0 = resnet.maxpool          # (B, 64, H/4, W/4)
        self.encoder1 = resnet.layer1        # (B, 64, H/4, W/4)
        self.encoder2 = resnet.layer2        # (B,128, H/8, W/8)
        self.encoder3 = resnet.layer3        # (B,256, H/16,W/16)
        self.encoder4 = resnet.layer4        # (B,512, H/32,W/32)

        # ----- Center: dilated convolutions on the bottleneck (x4) -----
        self.center = DilatedCenter(512)     # (B,512,H/32,W/32)

        # ----- Decoder -----
        # We follow a U-Net style decoder but starting from the dilated center.

        # up from 512 -> 256, concat with x3 (256) => 512 -> DoubleConv(512->256)
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(512, 256)

        # up from 256 -> 128, concat with x2 (128) => 256 -> DoubleConv(256->128)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)

        # up from 128 -> 64, concat with x1 (64) => 128 -> DoubleConv(128->64)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)

        # up from 64 -> 64, concat with x0 (64) => 128 -> DoubleConv(128->64)
        self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        # final 1x1 conv to produce out_channels (e.g., 1)
        self.final_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        x: (B, 3, H, W)
        returns: logits (B, out_channels, H, W)
        """

        # ----- Encoder -----
        x0 = self.encoder0(x)           # (B, 64, H/2,  W/2)
        x1 = self.pool0(x0)             # (B, 64, H/4,  W/4)
        x1 = self.encoder1(x1)          # (B, 64, H/4,  W/4)
        x2 = self.encoder2(x1)          # (B,128, H/8,  W/8)
        x3 = self.encoder3(x2)          # (B,256, H/16, W/16)
        x4 = self.encoder4(x3)          # (B,512, H/32, W/32)

        # ----- Center with dilated convolutions -----
        c = self.center(x4)             # (B,512, H/32, W/32)

        # ----- Decoder -----

        # Stage 4: upsample c and fuse with x3
        d4 = self.up4(c)                # (B,256, ~H/16, ~W/16)
        if d4.shape[2:] != x3.shape[2:]:
            d4 = F.interpolate(d4, size=x3.shape[2:], mode="bilinear", align_corners=False)
        d4 = torch.cat([x3, d4], dim=1)   # (B,256+256=512, H/16, W/16)
        d4 = self.dec4(d4)                # (B,256, H/16, W/16)

        # Stage 3: upsample d4 and fuse with x2
        d3 = self.up3(d4)               # (B,128, H/8, W/8)
        if d3.shape[2:] != x2.shape[2:]:
            d3 = F.interpolate(d3, size=x2.shape[2:], mode="bilinear", align_corners=False)
        d3 = torch.cat([x2, d3], dim=1)   # (B,128+128=256, H/8, W/8)
        d3 = self.dec3(d3)                # (B,128, H/8, W/8)

        # Stage 2: upsample d3 and fuse with x1
        d2 = self.up2(d3)               # (B,64, H/4, W/4)
        if d2.shape[2:] != x1.shape[2:]:
            d2 = F.interpolate(d2, size=x1.shape[2:], mode="bilinear", align_corners=False)
        d2 = torch.cat([x1, d2], dim=1)   # (B,64+64=128, H/4, W/4)
        d2 = self.dec2(d2)                # (B,64, H/4, W/4)

        # Stage 1: upsample d2 and fuse with x0
        d1 = self.up1(d2)               # (B,64, H/2, W/2)
        if d1.shape[2:] != x0.shape[2:]:
            d1 = F.interpolate(d1, size=x0.shape[2:], mode="bilinear", align_corners=False)
        d1 = torch.cat([x0, d1], dim=1)   # (B,64+64=128, H/2, W/2)
        d1 = self.dec1(d1)                # (B,64, H/2, W/2)

        # Final conv and upsample to original size
        logits = self.final_conv(d1)    # (B,out_ch,H/2,W/2)
        if logits.shape[2:] != x.shape[2:]:
            logits = F.interpolate(
                logits, size=x.shape[2:], mode="bilinear", align_corners=False
            )

        return logits
