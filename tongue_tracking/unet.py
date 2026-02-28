"""Segmentation architectures: U-Net and U-Net++."""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Shared building block ──────────────────────────────────────────────────────


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── U-Net ─────────────────────────────────────────────────────────────────────


class UNet(nn.Module):
    """Standard U-Net with configurable depth.

    Args:
        in_channels: Number of input channels (1 for grayscale).
        features: Channel counts for each encoder stage.
                  Length determines network depth (each stage halves spatial dims).
    """

    def __init__(
        self,
        in_channels: int = 1,
        features: tuple[int, ...] = (64, 128, 256, 512),
    ) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)

        # Encoder: downsample path
        self.encoders = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            ch = f

        # Bottleneck (deepest layer)
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder: upsample path
        self.upconvs = nn.ModuleList()
        self.dec_convs = nn.ModuleList()
        ch = features[-1] * 2
        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(ch, f, kernel_size=2, stride=2))
            self.dec_convs.append(DoubleConv(f * 2, f))  # f*2 because of skip concat
            ch = f

        # Final 1x1 projection → single channel logit (binary segmentation)
        self.head = nn.Conv2d(ch, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Collect skip connections during encoding
        skips: list[torch.Tensor] = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        # Decode with skip connections (reversed encoder order)
        for up, dec, skip in zip(self.upconvs, self.dec_convs, reversed(skips)):
            x = up(x)
            # Handle odd spatial dims from non-power-of-2 inputs
            if x.shape != skip.shape:
                x = F.interpolate(
                    x, size=skip.shape[2:], mode="bilinear", align_corners=False
                )
            x = dec(torch.cat([skip, x], dim=1))

        return self.head(x)


# ── U-Net++ ───────────────────────────────────────────────────────────────────


class UNetPP(nn.Module):
    """U-Net++ with nested dense skip connections.

    Replaces the single skip from encoder level i to decoder level i with a
    dense sub-network of intermediate nodes X[i][j].  Every node receives all
    previous same-level nodes concatenated with the upsampled output of the
    node directly below it, so the path from encoder to decoder is smoothed
    through a series of progressively re-aggregated features.

    Node naming follows Zhou et al. (2018):
        X[i][j]  — depth i (0 = shallowest), column j (0 = encoder)
        X[i][0]  — standard encoder output
        X[i][j≥1] — intermediate/decoder node
        X[D][0]  — bottleneck (D = len(features))

    Input channels to X[i][j] (j ≥ 1):
        j  previous same-level nodes  →  j  × features[i]
        1  upsampled node from below  →  1  × features[i]   (after upconv)
        Total = (j+1) × features[i]

    With deep_supervision=True (default) the forward pass returns the average
    logit across all decoder columns X[0][1..D], which implements the deep
    supervision described in the paper and gives the model more gradient signal
    during training.  At inference the averaged logit is still a valid single
    prediction — no change to the calling code is needed.

    Args:
        in_channels: Input channels (1 for grayscale).
        features: Channel widths per encoder depth level.
        deep_supervision: Average logits over all decoder columns (recommended).
    """

    def __init__(
        self,
        in_channels: int = 1,
        features: tuple[int, ...] = (64, 128, 256, 512),
        deep_supervision: bool = True,
    ) -> None:
        super().__init__()
        D = len(features)
        self.D = D
        self.deep_supervision = deep_supervision
        self.pool = nn.MaxPool2d(2)

        # ── Encoder: X[i][0] for i = 0 … D-1 ────────────────────────────────
        self.encoders = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            ch = f

        # ── Bottleneck: X[D][0] ───────────────────────────────────────────────
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # ── Nested nodes: X[i][j] for i ∈ [0,D-1], j ∈ [1, D-i] ─────────────
        # Indexed by string key "i_j" inside ModuleDicts.
        self.upconvs = nn.ModuleDict()
        self.dense_convs = nn.ModuleDict()

        for i in range(D):
            for j in range(1, D - i + 1):
                key = f"{i}_{j}"

                # Upconv: upsample X[i+1][j-1] → features[i] channels.
                # Source channel count:
                #   i+1 == D  (only when j==1): bottleneck has features[-1]*2 channels
                #   i+1  < D : encoder/intermediate node has features[i+1] channels
                src_ch = features[-1] * 2 if i + 1 == D else features[i + 1]
                self.upconvs[key] = nn.ConvTranspose2d(src_ch, features[i], 2, 2)

                # Dense conv: takes (j+1) × features[i] channels → features[i]
                self.dense_convs[key] = DoubleConv((j + 1) * features[i], features[i])

        # ── Output heads ──────────────────────────────────────────────────────
        if deep_supervision:
            # One 1×1 head per decoder column (columns j = 1 … D)
            self.heads = nn.ModuleList([nn.Conv2d(features[0], 1, 1) for _ in range(D)])
        else:
            self.head = nn.Conv2d(features[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ── Encoder ───────────────────────────────────────────────────────────
        enc: list[torch.Tensor] = []
        for encoder in self.encoders:
            x = encoder(x)
            enc.append(x)
            x = self.pool(x)

        bottleneck = self.bottleneck(x)

        # ── Dense nested nodes ────────────────────────────────────────────────
        # nodes[i] accumulates X[i][0], X[i][1], … as columns are filled.
        nodes: list[list[torch.Tensor]] = [[e] for e in enc]

        for j in range(1, self.D + 1):
            for i in range(self.D - j + 1):
                key = f"{i}_{j}"

                # Source for the upconv: X[i+1][j-1]
                # When i+1 == D the only valid j is 1, so the source is the bottleneck.
                src = bottleneck if i + 1 == self.D else nodes[i + 1][j - 1]

                up = self.upconvs[key](src)

                # Align spatial dims for non-power-of-2 inputs
                ref = nodes[i][0]
                if up.shape[2:] != ref.shape[2:]:
                    up = F.interpolate(
                        up, size=ref.shape[2:], mode="bilinear", align_corners=False
                    )

                # Concatenate all j previous same-level nodes + upsampled
                x_ij = self.dense_convs[key](torch.cat(nodes[i][:j] + [up], dim=1))
                nodes[i].append(x_ij)

        # ── Output ────────────────────────────────────────────────────────────
        if self.deep_supervision:
            # Average logits from all D decoder columns (X[0][1] … X[0][D])
            logits = [self.heads[j - 1](nodes[0][j]) for j in range(1, self.D + 1)]
            return torch.stack(logits, dim=0).mean(dim=0)
        else:
            return self.head(nodes[0][-1])


# ── Factory ───────────────────────────────────────────────────────────────────


def build_model(
    name: str,
    features: tuple[int, ...] = (16, 32, 64, 128),
    in_channels: int = 1,
) -> nn.Module:
    """Instantiate a segmentation model by name.

    Supported names: ``"unet"``, ``"unetpp"``.
    """
    if name == "unet":
        return UNet(in_channels=in_channels, features=features)
    if name == "unetpp":
        return UNetPP(in_channels=in_channels, features=features)
    raise ValueError(f"Unknown model {name!r}. Choose 'unet' or 'unetpp'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
