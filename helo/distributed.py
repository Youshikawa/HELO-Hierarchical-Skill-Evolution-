"""torchrun process group and sharded FP32 AdamW over a replicated rollout policy."""

import os
from datetime import timedelta

import torch
import torch.distributed as dist


class World:
    def __init__(self, device):
        self.size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        local = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = torch.device(f"cuda:{local}" if device == "cuda" else "cpu")
        if device == "cuda":
            torch.cuda.set_device(self.device)
        if self.size > 1:
            dist.init_process_group(
                backend={"cuda": "nccl", "cpu": "gloo"}[device], timeout=timedelta(days=7)
            )

    def parts(self, items):
        return items[self.rank :: self.size]

    def barrier(self):
        if self.size > 1:
            dist.barrier()

    def total(self, value):
        t = torch.as_tensor(value, device=self.device)
        if self.size > 1:
            dist.all_reduce(t)
        return t.item()

    def close(self):
        if self.size > 1:
            dist.destroy_process_group()


class ShardedAdam:
    """An owner reduces each gradient once per minibatch and publishes the updated weight.

    Master weights and Adam moments stay FP32 even when rollout weights use BF16.
    All ranks must process the same number of minibatches, not the same number of actions.
    """

    def __init__(self, model, hp, world):
        self.world, self.hp = world, hp
        self.params = sorted(
            (p for p in model.parameters() if p.requires_grad), key=lambda p: -p.numel()
        )
        loads = [0] * world.size
        self.owners, self.local = [], {}
        for i, p in enumerate(self.params):
            owner = min(range(world.size), key=loads.__getitem__)
            loads[owner] += p.numel()
            self.owners.append(owner)
            if owner == world.rank:
                self.local[i] = torch.nn.Parameter(p.detach().to(torch.float32, copy=True))
        self.adam = torch.optim.AdamW(
            self.local.values(),
            lr=hp["learning_rate"],
            weight_decay=hp["weight_decay"],
            foreach=False,
        )

    @torch.no_grad()
    def step(self, global_tokens):
        world = self.world
        norm_sq = torch.zeros((), device=world.device)
        for i, (p, owner) in enumerate(zip(self.params, self.owners)):
            grad = p.grad.float()
            p.grad = None
            if world.size > 1:
                dist.reduce(grad, dst=owner)
            if owner == world.rank:
                grad.div_(global_tokens)
                self.local[i].grad = grad
                norm_sq += torch.linalg.vector_norm(grad).square()
        norm = world.total(norm_sq) ** 0.5
        scale = min(1.0, self.hp["grad_clip"] / (norm + 1e-6))
        for master in self.local.values():
            master.grad.mul_(scale)
        self.adam.step()
        self.adam.zero_grad(set_to_none=True)
        for i, (p, owner) in enumerate(zip(self.params, self.owners)):
            if owner == world.rank:
                p.copy_(self.local[i])
            if world.size > 1:
                dist.broadcast(p, src=owner)
        return norm
