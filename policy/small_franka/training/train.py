"""Train small_franka on the demonstrations collect.py wrote.

    python policy/small_franka/training/train.py --device mps    # or cuda, cpu
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from moravec_policy.policy.small_franka.model import JOINTS, WEIGHTS, Network

DATA = Path(__file__).parent / "data"
SEED = 0


def shift(images: torch.Tensor) -> torch.Tensor:
    """Vary brightness and colour a little, one draw per image."""
    size = (*images.shape[:2], 3, 1, 1)
    gain = 1 + 0.15 * (torch.rand(size, device=images.device) - 0.5)
    return (images * gain + 0.08 * (torch.rand(size, device=images.device) - 0.5)).clamp(0, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    device = args.device

    files = [np.load(path) for path in sorted(DATA.glob("*.npz"))]
    images, states, tasks, actions = (
        torch.from_numpy(np.concatenate([f[k] for f in files])) for k in ("images", "states", "tasks", "actions"))
    print(f"{len(images)} samples, {images.nbytes / 1e9:.2f} GB of images", flush=True)
    offsets, closed = actions[..., :JOINTS] - states[:, None, :JOINTS], 1 - actions[..., JOINTS]

    net = Network().to(device)
    net.mean.copy_(states.mean(0))
    net.std.copy_(states.std(0).clamp(min=1e-2))
    net.scale.copy_(offsets.flatten(0, 1).std(0))
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f} M parameters", flush=True)
    average = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    optimizer = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, args.steps, pct_start=0.05)
    noise = torch.tensor([0.01] * JOINTS + [0.005] * 7 + [0.02], device=device)

    order, started, losses = torch.empty(0, dtype=torch.long), time.monotonic(), []
    for step in range(1, args.steps + 1):
        if len(order) < args.batch:
            order = torch.randperm(len(images))
        batch, order = order[: args.batch], order[args.batch :]
        x = shift(images[batch].to(device).permute(0, 1, 4, 2, 3).float() / 255)
        state = states[batch].to(device)
        # The offsets stay relative to the true joints: jitter only what the network reads.
        guess, logit = net(x, state + noise * torch.randn_like(state), tasks[batch].to(device))
        joint_loss = F.l1_loss(guess, offsets[batch].to(device) / net.scale)
        grip_loss = F.binary_cross_entropy_with_logits(logit, closed[batch].to(device))
        loss = joint_loss + 0.3 * grip_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        average.update_parameters(net)
        losses.append(torch.stack([joint_loss, grip_loss]).detach())
        if step % 500 == 0:
            joint, grip = torch.stack(losses).mean(0).tolist()
            losses = []
            print(f"step {step}: joints {joint:.4f}, gripper {grip:.4f}, {time.monotonic() - started:.0f} s", flush=True)
    torch.save({k: v.cpu() for k, v in average.module.state_dict().items()}, args.out)
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB, trained in {time.monotonic() - started:.0f} s")


if __name__ == "__main__":
    main()
