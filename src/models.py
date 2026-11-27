"""DeepONet architecture for discrete minimum-energy operator learning.

This module implements the exact 413,536-parameter dual-path DeepONet used
throughout the paper:
    - Branch Network (305,056 parameters): Residual CNN encoder with spatial
      coordinate concatenation (g, x_tilde, y_tilde) in [0, 1]^2, two initial
      3x3 convolutions (32 channels, InstanceNorm2d, ReLU), two stride-2
      residual blocks (32 -> 64 -> 128 channels), global average pooling,
      and a linear projection to p = 64 latent coefficients.
    - Trunk Network (108,480 parameters): Gated MLP with dual Tanh input
      encodings (U, V of width 128) and six gated hidden layers
      H <- (1 - Z) * U + Z * V evaluated on normalized coordinates
      (xi, eta) in [-1, 1]^2, followed by a linear projection to p = 64
      implicit basis functions.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def add_spatial_coord_channels(field_image: torch.Tensor) -> torch.Tensor:
    """Append normalized spatial coordinate channels (x_tilde, y_tilde) in [0, 1]^2.

    Parameters
    ----------
    field_image : torch.Tensor
        Prescribed background excitation image of shape ``(B, 1, H, W)``.

    Returns
    -------
    torch.Tensor
        Three-channel tensor of shape ``(B, 3, H, W)`` containing
        ``[g, x_tilde, y_tilde]``.
    """
    batch_size, _, height, width = field_image.shape
    device, dtype = field_image.device, field_image.dtype
    x_grid = (
        torch.linspace(0.0, 1.0, width, device=device, dtype=dtype)
        .view(1, 1, 1, width)
        .expand(batch_size, 1, height, width)
    )
    y_grid = (
        torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)
        .view(1, 1, height, 1)
        .expand(batch_size, 1, height, width)
    )
    return torch.cat([field_image, x_grid, y_grid], dim=1)


def _branch_norm2d(channels: int) -> nn.Module:
    """Use InstanceNorm2d to avoid cross-sample batch mixing in the CNN branch."""
    return nn.InstanceNorm2d(channels)


class ResidualBlock(nn.Module):
    """Two-layer convolutional residual block with optional stride-2 downsampling."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm_layer=None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = _branch_norm2d

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = norm_layer(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                norm_layer(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class CNNBranchResidual(nn.Module):
    """Residual convolutional branch encoder producing p expansion coefficients."""

    def __init__(self, in_channels: int = 3, output_dim: int = 64) -> None:
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            _branch_norm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            _branch_norm2d(32),
            nn.ReLU(inplace=True),
        )
        self.res_block1 = ResidualBlock(32, 64, stride=2, norm_layer=_branch_norm2d)
        self.res_block2 = ResidualBlock(64, 128, stride=2, norm_layer=_branch_norm2d)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial(x)
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.global_avg_pool(x).flatten(1)
        return self.fc(x)


class ModifiedMLPBlock(nn.Module):
    """Gated Tanh MLP trunk network generating implicit spatial basis functions."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_hidden_layers: int = 6,
    ) -> None:
        super().__init__()
        self.activation = nn.Tanh()
        self.encodeU = nn.Linear(input_dim, hidden_dim)
        self.encodeV = nn.Linear(input_dim, hidden_dim)
        self.In = nn.Linear(input_dim, hidden_dim)
        self.hidden_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_hidden_layers)]
        )
        self.out = nn.Linear(hidden_dim, output_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        gain = nn.init.calculate_gain("tanh")
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=gain)
                nn.init.zeros_(module.bias)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        u = self.activation(self.encodeU(coords))
        v = self.activation(self.encodeV(coords))
        hidden = self.activation(self.In(coords))
        for layer in self.hidden_layers:
            z = self.activation(layer(hidden))
            hidden = (1.0 - z) * u + z * v
        return self.out(hidden)


class DeepONet(nn.Module):
    """Dual-path Deep Operator Network synthesizing nodal relative fields."""

    def __init__(
        self,
        trunk_input_dim: int = 2,
        hidden_dim: int = 128,
        output_dim: int = 64,
        num_hidden_layers: int = 6,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.branch_net = CNNBranchResidual(in_channels=3, output_dim=output_dim)
        self.trunk_net = ModifiedMLPBlock(
            input_dim=trunk_input_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            num_hidden_layers=num_hidden_layers,
        )

    def forward(self, branch_input: torch.Tensor, trunk_input: torch.Tensor) -> torch.Tensor:
        branch_features = self.branch_net(add_spatial_coord_channels(branch_input))
        trunk_basis = self.trunk_net(trunk_input)
        return torch.einsum("bi,bni->bn", branch_features, trunk_basis)


def build_deeponet(
    seed: int = 123,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> DeepONet:
    """Instantiate a deterministically initialized DeepONet on the target device."""
    torch.manual_seed(seed)
    model = DeepONet(trunk_input_dim=2, hidden_dim=128, output_dim=64, num_hidden_layers=6)
    return model.to(device=device, dtype=dtype, memory_format=torch.channels_last)
