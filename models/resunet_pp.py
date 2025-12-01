import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvBlock(nn.Module):
    """
    Residual convolutional block:
    Input:  (B, in_channels, H, W)
    Output: (B, out_channels, H, W)

    Structure:
      x -> Conv -> BN -> ReLU -> Conv -> BN
      + shortcut (1x1 conv if in/out differ)
      -> ReLU
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        # If number of channels changes, we adapt the shortcut
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(
                in_channels, out_channels, kernel_size=1, bias=False
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.conv_block(x)
        out = out + residual
        out = self.relu(out)
        return out


class SqueezeExcitation(nn.Module):
    """
    Simple Squeeze-and-Excitation block for channel attention.

    It aggregates spatial information via global average pooling
    and learns per-channel scaling factors.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        # Global average pooling: (B,C,H,W) -> (B,C)
        y = x.mean(dim=(2, 3))
        # MLP -> (B,C)
        y = self.fc(y)
        # Reshape and scale
        y = y.view(b, c, 1, 1)
        return x * y


class AttentionBlock(nn.Module):
    """
    Attention gate for skip connections.

    - g: gating signal from decoder (low-res, deep features)
    - x: skip features from encoder (same spatial size as g after upsample)

    Produces an attention map that modulates x before concatenation.
    """

    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int) -> None:
        super().__init__()

        self.theta_g = nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False)
        self.phi_x = nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1, bias=False)

        self.bn_g = nn.BatchNorm2d(inter_channels)
        self.bn_x = nn.BatchNorm2d(inter_channels)

        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        g: gating signal from decoder  (B, Cg, H, W)
        x: skip features from encoder  (B, Cx, H, W)
        """
        g1 = self.bn_g(self.theta_g(g))
        x1 = self.bn_x(self.phi_x(x))

        # Assume g1 and x1 have same spatial size
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        psi = self.sigmoid(psi)  # (B,1,H,W)

        return x * psi  # modulate skip features


class DecoderBlock(nn.Module):
    """
    Decoder block with:
    - ConvTranspose2d upsampling
    - Attention on skip connection
    - ResidualConvBlock + SqueezeExcitation

    in_channels_dec: channels of decoder input
    in_channels_skip: channels of encoder skip features
    out_channels: output channels after fusion
    """

    def __init__(
        self,
        in_channels_dec: int,
        in_channels_skip: int,
        out_channels: int,
    ) -> None:
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels_dec, out_channels, kernel_size=2, stride=2
        )

        # Attention gate uses 'out_channels' as gate_channels
        self.att = AttentionBlock(
            gate_channels=out_channels,
            skip_channels=in_channels_skip,
            inter_channels=out_channels // 2,
        )

        # After upsampling and attention, concat along channel dim:
        #   [attended_skip (in_channels_skip), upsampled (out_channels)]
        self.res_block = ResidualConvBlock(
            in_channels=in_channels_skip + out_channels,
            out_channels=out_channels,
        )
        self.se = SqueezeExcitation(out_channels)

    def forward(self, dec_input: torch.Tensor, enc_skip: torch.Tensor) -> torch.Tensor:
        # Upsample decoder feature map
        dec_up = self.up(dec_input)

        # Resize if small mismatch in spatial size
        if dec_up.shape[2:] != enc_skip.shape[2:]:
            dec_up = F.interpolate(
                dec_up, size=enc_skip.shape[2:], mode="bilinear", align_corners=False
            )

        # Apply attention to encoder skip
        enc_att = self.att(g=dec_up, x=enc_skip)

        # Concatenate along channels
        x = torch.cat([enc_att, dec_up], dim=1)

        # Residual conv + SE
        x = self.res_block(x)
        x = self.se(x)
        return x


class ResUNetPP(nn.Module):
    """
    Simplified ResUNet++ architecture for binary road segmentation.

    Encoder: series of ResidualConvBlocks with downsampling (MaxPool2d).
    Center: ResidualConvBlock + SqueezeExcitation.
    Decoder: DecoderBlocks with attention gates and SE inside.

    Input:
        x : (B, 3, H, W)

    Output:
        logits : (B, 1, H, W) -- raw logits (for BCEWithLogitsLoss)
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        feature_channels=(64, 128, 256, 512),
    ) -> None:
        super().__init__()

        assert in_channels == 3, "ResUNetPP expects 3-channel RGB input."

        # ----- Encoder -----
        self.enc1 = ResidualConvBlock(in_channels, feature_channels[0])   # 3 -> 64
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)               # H/2

        self.enc2 = ResidualConvBlock(feature_channels[0], feature_channels[1])  # 64 -> 128
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)                       # H/4

        self.enc3 = ResidualConvBlock(feature_channels[1], feature_channels[2])  # 128 -> 256
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)                       # H/8

        self.enc4 = ResidualConvBlock(feature_channels[2], feature_channels[3])  # 256 -> 512
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)                       # H/16

        # ----- Center -----
        self.center = ResidualConvBlock(feature_channels[3], feature_channels[3])
        self.center_se = SqueezeExcitation(feature_channels[3])

        # ----- Decoder -----
        # From center(512) with skip enc4(512) -> dec4(256)
        self.dec4 = DecoderBlock(
            in_channels_dec=feature_channels[3],
            in_channels_skip=feature_channels[3],
            out_channels=feature_channels[2],  # 256
        )

        # From dec4(256) with skip enc3(256) -> dec3(128)
        self.dec3 = DecoderBlock(
            in_channels_dec=feature_channels[2],
            in_channels_skip=feature_channels[2],
            out_channels=feature_channels[1],  # 128
        )

        # From dec3(128) with skip enc2(128) -> dec2(64)
        self.dec2 = DecoderBlock(
            in_channels_dec=feature_channels[1],
            in_channels_skip=feature_channels[1],
            out_channels=feature_channels[0],  # 64
        )

        # From dec2(64) with skip enc1(64) -> dec1(64)
        self.dec1 = DecoderBlock(
            in_channels_dec=feature_channels[0],
            in_channels_skip=feature_channels[0],
            out_channels=feature_channels[0],  # 64
        )

        # Final 1x1 conv to get logits
        self.final_conv = nn.Conv2d(feature_channels[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, 3, H, W)
        returns: logits (B, 1, H, W)
        """

        # ----- Encoder -----
        e1 = self.enc1(x)          # (B,64,H,  W)
        p1 = self.pool1(e1)        # (B,64,H/2,W/2)

        e2 = self.enc2(p1)         # (B,128,H/2, W/2)
        p2 = self.pool2(e2)        # (B,128,H/4, W/4)

        e3 = self.enc3(p2)         # (B,256,H/4, W/4)
        p3 = self.pool3(e3)        # (B,256,H/8, W/8)

        e4 = self.enc4(p3)         # (B,512,H/8, W/8)
        p4 = self.pool4(e4)        # (B,512,H/16,W/16)

        # ----- Center -----
        c = self.center(p4)        # (B,512,H/16,W/16)
        c = self.center_se(c)      # channel attention

        # ----- Decoder -----
        d4 = self.dec4(c, e4)      # (B,256,H/8, W/8)
        d3 = self.dec3(d4, e3)     # (B,128,H/4, W/4)
        d2 = self.dec2(d3, e2)     # (B,64, H/2, W/2)
        d1 = self.dec1(d2, e1)     # (B,64, H,  W)

        logits = self.final_conv(d1)  # (B,1,H,W)
        return logits
