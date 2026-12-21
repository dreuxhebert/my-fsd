import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

TIMES = [0.5, 1.0, 1.5, 2.0]
TOP, BOTTOM = 20, 220
FAR = 40.0     # it only has to notice cars and red lights closer than this, in meters

class Brain(nn.Module):
    """One set of eyes, three answers: where to drive, is there a car, is there a red light."""

    def __init__(self, ready_made=True):
        super().__init__()
        eyes = resnet18(weights=ResNet18_Weights.DEFAULT if ready_made else None)
        eyes.avgpool = nn.Identity()
        eyes.fc = nn.Identity()
        self.eyes = eyes
        # Keep a small grid instead of one average, so it knows WHERE things are in the picture
        self.squeeze = nn.Sequential(nn.Conv2d(512, 64, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 7 * 13, 512), nn.ReLU())
        self.feel = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(544, 256), nn.ReLU(), nn.Linear(256, len(TIMES) * 2)) for _ in range(4)
        ])
        self.notice = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 4))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("spread", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, picture, speed, command):
        x = (picture.float() / 255 - self.mean) / self.spread
        seen = self.squeeze(self.eyes(x).view(len(x), 512, 7, 13))
        both = torch.cat([seen, self.feel(speed.view(-1, 1) / 10)], 1)
        answers = torch.stack([head(both) for head in self.heads], 1)
        path = answers[torch.arange(len(command)), command].view(-1, len(TIMES), 2) * 10
        # notice: car there?, car distance, red light there?, red light distance
        return path, self.notice(seen)
