from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Block: (Conv2d -> BatchNorm2d -> ReLU) * 2

    This is the basic building block of the UNet encoder/decoder.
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


class UNetBaseline(nn.Module):
    """
    UNet-like architecture for binary road segmentation.

    Input tensor shape:
        (B, 3, H, W)

    Output tensor shape:
        (B, 1, H, W)  -- raw logits (use with BCEWithLogitsLoss)

    - Encoder: sequence of DoubleConv + MaxPool2d
    - Bottleneck: DoubleConv
    - Decoder: ConvTranspose2d (upsample) + concat skip connection + DoubleConv
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        feature_channels: Sequence[int] = (64, 128, 256, 512),
    ) -> None:
        super().__init__()

        # ----- Encoder -----
        self.down_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        prev_channels = in_channels
        for out_ch in feature_channels:
            # DoubleConv: extract features at this resolution
            self.down_blocks.append(DoubleConv(prev_channels, out_ch))
            # MaxPool: downsample spatial resolution by factor 2
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            prev_channels = out_ch

        # ----- Bottleneck -----
        # At the bottom of the "U", we double the number of channels
        bottleneck_channels = feature_channels[-1] * 2
        self.bottleneck = DoubleConv(feature_channels[-1], bottleneck_channels)

        # ----- Decoder -----
        self.up_transpose_convs = nn.ModuleList()
        self.up_blocks = nn.ModuleList()

        # Decoder mirrors the encoder, using reversed feature_channels
        decoder_in_channels = bottleneck_channels
        for out_ch in reversed(feature_channels):
            # 1) Upsample: ConvTranspose2d doubles H and W
            self.up_transpose_convs.append(
                nn.ConvTranspose2d(
                    in_channels=decoder_in_channels,
                    out_channels=out_ch,
                    kernel_size=2,
                    stride=2,
                )
            )
            # 2) After concatenation of skip + upsampled, we have 2 * out_ch channels
            self.up_blocks.append(
                DoubleConv(in_channels=out_ch * 2, out_channels=out_ch)
            )
            decoder_in_channels = out_ch

        # ----- Final 1x1 conv to get the desired number of output channels -----
        self.final_conv = nn.Conv2d(
            in_channels=feature_channels[0],
            out_channels=out_channels,
            kernel_size=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, 3, H, W).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (B, 1, H, W) with raw logits.
        """
        # ----- Encoder -----
        skip_connections = []
        for down_block, pool in zip(self.down_blocks, self.pools):
            x = down_block(x)           # DoubleConv
            skip_connections.append(x)  # save for skip connection
            x = pool(x)                 # downsample

        # ----- Bottleneck -----
        x = self.bottleneck(x)

        # Reverse skip connections to start from the deepest one
        skip_connections = list(reversed(skip_connections))

        # ----- Decoder -----
        for idx, (up_transpose, up_block) in enumerate(
            zip(self.up_transpose_convs, self.up_blocks)
        ):
            x = up_transpose(x)  # upsample (ConvTranspose2d)

            skip = skip_connections[idx]

            # In case of slight spatial mismatch due to rounding, resize
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(
                    x,
                    size=skip.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )

            # Concatenate along channel dimension: [B, C_skip + C_up, H, W]
            x = torch.cat((skip, x), dim=1)

            # DoubleConv to fuse skip + upsampled features
            x = up_block(x)

        # ----- Final 1x1 convolution -----
        logits = self.final_conv(x)
        return logits
