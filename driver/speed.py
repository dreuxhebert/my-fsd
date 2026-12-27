"""Times picture loading and one training step under different settings. Takes 1-2 minutes and changes nothing.

python -m driver.speed
"""
import csv
import random
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from driver.model import Brain, VIEWS
from driver.train import BATCH, RULES, WORKERS, load

STEPS = 20


def loading():
    with open(RULES / "data.csv", newline="") as f:
        names = [f"{RULES}/{r['frame']}" for r in csv.DictReader(f)]
    with ThreadPoolExecutor(WORKERS) as pool:
        began = time.time()
        for _ in range(STEPS):
            np.stack(list(pool.map(load, random.sample(names, BATCH))))
    return (time.time() - began) / STEPS * 1000


def step_time(tuned=False, last=False, kind=torch.float16, fused=False):
    """Average ms for one training step on made-up pictures."""
    torch.backends.cudnn.benchmark = tuned
    brain = Brain(ready_made=False).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(brain.parameters(), lr=1e-5, fused=fused)
    scaler = torch.amp.GradScaler("cuda", enabled=kind == torch.float16)
    pictures = torch.randint(0, 255, (BATCH, VIEWS, 3, 200, 400), dtype=torch.uint8).cuda()  # VIEWS follows the rig
    speed, command = torch.rand(BATCH).cuda() * 10, torch.randint(0, 4, (BATCH,)).cuda()
    for n in range(STEPS + 5):
        if n == 5:                 # the first few are warm-up
            torch.cuda.synchronize()
            began = time.time()
        x = pictures.float()
        if last:
            x = x.flatten(0, 1).contiguous(memory_format=torch.channels_last).unflatten(0, (BATCH, VIEWS))
        with torch.autocast("cuda", dtype=kind):
            path, notice = brain(x, speed, command)
        loss = path.float().pow(2).mean() + notice.float().pow(2).mean()
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(brain.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    return (time.time() - began) / STEPS * 1000


if __name__ == "__main__":
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name()}")
    print(f"loading one batch: {loading():.0f} ms")
    for name, settings in (("now", {}),
                           ("tuned", {"tuned": True}),
                           ("tuned + channels last", {"tuned": True, "last": True}),
                           ("tuned + bfloat16", {"tuned": True, "kind": torch.bfloat16}),
                           ("tuned + channels last + bfloat16 + fused",
                            {"tuned": True, "last": True, "kind": torch.bfloat16, "fused": True})):
        print(f"training step, {name}: {step_time(**settings):.0f} ms")
        torch.cuda.empty_cache()