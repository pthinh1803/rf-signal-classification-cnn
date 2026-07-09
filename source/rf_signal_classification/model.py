"""TFDACA-Lite Net model definition."""

from collections.abc import Callable

import torch
from torch import nn


class ACONC(nn.Module):
    """Channel-wise Activate-or-Not activation."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        shape = (1, channels, 1, 1)
        self.p1 = nn.Parameter(torch.ones(shape))
        self.p2 = nn.Parameter(torch.zeros(shape))
        self.beta = nn.Parameter(torch.ones(shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.p1 - self.p2
        return delta * x * torch.sigmoid(self.beta * delta * x) + self.p2 * x


class TFDACALite(nn.Module):
    """Time-frequency dual-axis attention with a quarter-width bottleneck."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.time_branch = nn.Conv2d(
            channels,
            reduced_channels,
            kernel_size=(3, 1),
            padding=(1, 0),
            bias=False,
        )
        self.frequency_branch = nn.Conv2d(
            channels,
            reduced_channels,
            kernel_size=(1, 3),
            padding=(0, 1),
            bias=False,
        )
        self.project = nn.Conv2d(
            reduced_channels, channels, kernel_size=1, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time_context = x.mean(dim=3, keepdim=True)
        frequency_context = x.mean(dim=2, keepdim=True)
        joint_context = self.time_branch(time_context) + self.frequency_branch(
            frequency_context
        )
        attention = torch.sigmoid(self.project(joint_context))
        return x * attention


def _activation_factory(name: str) -> Callable[[int], nn.Module]:
    normalized = name.lower()
    if normalized == "aconc":
        return ACONC
    if normalized == "relu":
        return lambda _channels: nn.ReLU(inplace=True)
    raise ValueError(f"Unsupported activation: {name!r}. Use 'aconc' or 'relu'.")


class ConvNormActivation(nn.Sequential):
    """Convolution followed by batch normalization and an activation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        groups: int,
        activation: Callable[[int], nn.Module],
    ) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            activation(out_channels),
        )


class InvertedResidualAttention(nn.Module):
    """Inverted residual block followed by TFDACA-Lite attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        activation: Callable[[int], nn.Module],
        expand_ratio: int = 2,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError("stride must be 1 or 2")

        hidden_channels = in_channels * expand_ratio
        self.expand = ConvNormActivation(
            in_channels,
            hidden_channels,
            kernel_size=1,
            stride=1,
            groups=1,
            activation=activation,
        )
        self.depthwise = ConvNormActivation(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            stride=stride,
            groups=hidden_channels,
            activation=activation,
        )
        self.project = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.attention = TFDACALite(out_channels)
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.attention(self.project(self.depthwise(self.expand(x))))
        if self.use_residual:
            output = output + x
        return output


class RaCoMAdvanced(nn.Module):
    """Lightweight 12-class spectrogram classifier."""

    def __init__(
        self,
        num_classes: int = 12,
        activation: str = "aconc",
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        make_activation = _activation_factory(activation)
        self.activation_name = activation.lower()

        self.stem = ConvNormActivation(
            3,
            16,
            kernel_size=3,
            stride=2,
            groups=1,
            activation=make_activation,
        )

        stages = []
        in_channels = 16
        for out_channels in (24, 32, 48, 64):
            stages.extend(
                (
                    InvertedResidualAttention(
                        in_channels,
                        out_channels,
                        stride=2,
                        activation=make_activation,
                    ),
                    InvertedResidualAttention(
                        out_channels,
                        out_channels,
                        stride=1,
                        activation=make_activation,
                    ),
                )
            )
            in_channels = out_channels
        self.stages = nn.Sequential(*stages)

        self.fuse = ConvNormActivation(
            64,
            80,
            kernel_size=1,
            stride=1,
            groups=1,
            activation=make_activation,
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(80, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.fuse(self.stages(self.stem(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.forward_features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(self.dropout(x))

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

