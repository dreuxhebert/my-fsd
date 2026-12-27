"""Camera network: one ResNet-18 shared by all camera views, a path head per navigation command, and car/red-light detection.
Imported by driver.pilot and driver.train.
"""
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from car.cameras import MAIN, NAMES

TIMES = [0.5, 1.0, 1.5, 2.0]     # s, predicted path points
FAR = 40.0     # m; detection range that is trained
CAMERAS = NAMES
VIEWS = len(CAMERAS) + 1      # every camera at half size, plus a full-detail crop of main

def views(pictures):
    """RGB pictures by camera name -> (VIEWS, 3, 200, 400) uint8. Mixed native sizes are resized first."""
    out = []
    for name in CAMERAS:
        p = pictures[name]
        half = p if p.shape[1] == 400 else cv2.resize(p, (400, 240), interpolation=cv2.INTER_AREA)
        out.append(half[20:220])
    main = pictures[MAIN]
    if main.shape[1] != 800:
        main = cv2.resize(main, (800, 480), interpolation=cv2.INTER_AREA)
    out.append(main[70:270, 200:600])
    return np.stack(out).transpose(0, 3, 1, 2)

class Brain(nn.Module):
    """Three outputs from all views together: path, car ahead, red light ahead."""

    def __init__(self, ready_made=True):
        super().__init__()
        eyes = resnet18(weights=ResNet18_Weights.DEFAULT if ready_made else None)
        eyes.avgpool = nn.Identity()
        eyes.fc = nn.Identity()
        self.eyes = eyes
        # 1x1 conv + flatten instead of global pooling, to keep where things are in the image
        self.squeeze = nn.ModuleList([
            nn.Sequential(nn.Conv2d(512, 64, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 7 * 13, 256), nn.ReLU())
            for _ in range(VIEWS)
        ])
        self.feel = nn.Sequential(nn.Linear(1, 32), nn.ReLU())
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(VIEWS * 256 + 32, 256), nn.ReLU(), nn.Linear(256, len(TIMES) * 2)) for _ in range(4)
        ])
        self.notice = nn.Sequential(nn.Linear(VIEWS * 256, 128), nn.ReLU(), nn.Linear(128, 4))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("spread", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pictures, speed, command):
        """pictures: (batch, VIEWS, 3, 200, 400), 0-255."""
        n = len(pictures)
        x = (pictures.flatten(0, 1).float() / 255 - self.mean) / self.spread
        x = self.eyes(x).view(n, VIEWS, 512, 7, 13)
        seen = torch.cat([squeeze(x[:, i]) for i, squeeze in enumerate(self.squeeze)], 1)
        both = torch.cat([seen, self.feel(speed.view(-1, 1) / 10)], 1)
        answers = torch.stack([head(both) for head in self.heads], 1)
        path = answers[torch.arange(n, device=command.device), command].view(-1, len(TIMES), 2) * 10
        # notice: [car logit, car distance / FAR, red logit, red distance / FAR]
        return path, self.notice(seen)

    def load_backbone(self, file, device="cpu"):
        """Copy only the ResNet-18 eyes (and ImageNet mean/spread) from an older checkpoint."""
        old = torch.load(file, map_location=device)
        mine = self.state_dict()
        take = {k: v for k, v in old.items() if k in mine and mine[k].shape == v.shape
                and (k.startswith("eyes.") or k in ("mean", "spread"))}
        if not any(k.startswith("eyes.") for k in take):
            raise RuntimeError(f"{file} has no compatible ResNet-18 backbone")
        mine.update(take)
        self.load_state_dict(mine)
        return len(take)
