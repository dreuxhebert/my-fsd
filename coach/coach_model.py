"""Coach policy/value network: CNN over the top-down view plus speed and last controls, Beta action heads.
Imported by coach.coach_train and coach.coach_watch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from coach.coach_view import CHANNELS


class Coach(nn.Module):
    def __init__(self):
        super().__init__()
        self.see = nn.Sequential(                     # 128x128 -> 8x8
            nn.Conv2d(CHANNELS, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512), nn.ReLU(),
        )
        self.numbers = nn.Sequential(nn.Linear(5, 64), nn.ReLU())
        self.think = nn.Sequential(nn.Linear(512 + 64, 256), nn.ReLU())
        self.drive = nn.Linear(256, 4)                # Beta (alpha, beta) for steer and for gas/brake
        self.value = nn.Linear(256, 1)
        # start near a gentle policy (centered steering, light throttle) rather than random actions
        nn.init.uniform_(self.drive.weight, -0.003, 0.003)
        with torch.no_grad():
            self.drive.bias.copy_(torch.tensor([1.85, 1.85, 2.95, 1.85]))

    def forward(self, view, numbers):
        x = torch.cat([self.see(view.float() / 255), self.numbers(numbers)], 1)
        x = self.think(x)
        ab = F.softplus(self.drive(x)) + 1.0           # alpha, beta > 1 keeps the Beta unimodal
        return ab.view(-1, 2, 2), self.value(x).squeeze(1)


def choices(ab):
    """Beta distributions for steer and gas/brake; samples in (0, 1)."""
    return torch.distributions.Beta(ab[..., 0], ab[..., 1])


def to_controls(sample):
    """Map (0, 1) samples to [-1, 1] controls: steer, and brake (<0) / gas (>0)."""
    return sample * 2 - 1