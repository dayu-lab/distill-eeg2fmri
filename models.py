from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DModel


class EEGEncoder(nn.Module):
    def __init__(self, in_channels: int = 20, image_size: int = 64) -> None:
        super().__init__()
        self.image_size = image_size
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, (1, 5), (1, 2), (0, 3)),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, (1, 5), (1, 2), (0, 3)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.conv4 = nn.Conv2d(128, 256, 3, 1, 1)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        value = self.conv4(self.conv3(self.conv2(self.conv1(eeg))))
        if value.shape[-2:] != (self.image_size, self.image_size):
            value = F.interpolate(
                value,
                size=(self.image_size, self.image_size),
                mode="bicubic",
                align_corners=False,
            )
        return value


class FMRIDecoder(nn.Module):
    def __init__(self, out_channels: int = 30) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(256, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.layers(latent)


class DistilledE2fNet(nn.Module):
    """E2fNet with an auxiliary teacher head used only during training."""

    def __init__(
        self,
        teacher_dim: int = 256,
        fmri_channels: int = 30,
        eeg_intervals: int = 20,
    ) -> None:
        super().__init__()
        self.teacher_dim = teacher_dim
        self.fmri_channels = fmri_channels
        self.eeg_intervals = eeg_intervals
        self.encoder = EEGEncoder(in_channels=eeg_intervals)
        self.unet = UNet2DModel(
            in_channels=256,
            out_channels=256,
            layers_per_block=1,
            block_out_channels=(256, 256),
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
        )
        self.decoder = FMRIDecoder(out_channels=fmri_channels)
        self.teacher_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, teacher_dim),
        )

    def encode(self, eeg: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(eeg)
        timestep = torch.zeros(
            encoded.shape[0], device=encoded.device, dtype=torch.long
        )
        return self.unet(sample=encoded, timestep=timestep).sample

    def forward(
        self, eeg: torch.Tensor, return_teacher: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(eeg)
        fmri = self.decoder(latent)
        if return_teacher:
            return fmri, self.teacher_head(latent)
        return fmri


def strip_teacher_head(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a deployment state dict without the training-only head."""
    return {
        key: value
        for key, value in state_dict.items()
        if not key.startswith("teacher_head.")
    }
