"""Two-rank AdamW equivalence test. See README for the torchrun command."""

from copy import deepcopy

import torch

from helo.distributed import ShardedAdam, World


def main():
    world = World("cpu")
    torch.manual_seed(11)
    policy = torch.nn.Sequential(torch.nn.Linear(3, 5), torch.nn.Tanh(), torch.nn.Linear(5, 2))
    reference = deepcopy(policy)
    hp = {"grad_clip": 0.3, "learning_rate": 0.01, "weight_decay": 0.01}
    sharded = ShardedAdam(policy, hp, world)
    optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, weight_decay=0.01)
    for _ in range(3):
        inputs = torch.randn(5, 3)
        local = world.parts(inputs)
        policy(local).square().sum().backward()
        sharded.step(world.total(len(local)))
        (reference(inputs).square().sum() / len(inputs)).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.3)
        optimizer.step()
        optimizer.zero_grad()
        for a, b in zip(policy.parameters(), reference.parameters()):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
    print(f"rank {world.rank}: sharded updates match the single-process reference")
    world.close()


if __name__ == "__main__":
    main()
