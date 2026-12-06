"""Fresh same-question groups, assistant-only GRPO and checkpoint selection."""

import json
import random
from dataclasses import asdict

import torch

from .data import save
from .distributed import ShardedAdam
from .hsso import cited
from .reward import alarm, credit, objective, score
from .runtime import rollout


def collect_group(example, library, policy, tools, cfg, log):
    hp = cfg["hpo"]
    trajectories, scores, failed, records = [], [], [], []
    for _ in range(hp["group"]):
        result = rollout(
            example.q, library, policy, tools, cfg, hp["horizon"], sample=True, record=True
        )
        trace = result.trace
        s = score(trace, example.answer, hp)
        record = {"trace": asdict(trace), "score": asdict(s)}
        steps = set()
        if not s.accuracy and hp["credit"] == "locus":
            verdict = tools.frozen.judge(example, record["trace"], result.images)
            record["judge"] = verdict.model_dump()
            steps = {loc["step"] for loc in cited(trace, verdict)}
        scores.append(s)
        failed.append(steps)
        records.append(record)
        trajectories.append(result.turns)
    weights = credit(scores, failed, list(map(len, trajectories)), hp)
    for turns, advantages, record in zip(trajectories, weights, records):
        for turn, a in zip(turns, advantages):
            turn.advantage = a
        record["advantages"] = advantages
        print(json.dumps(record, ensure_ascii=False), file=log)
    return trajectories


def update(policy, trajectories, optimizer, hp, rng):
    # Materialize every denominator before the first parameter update.
    with torch.no_grad():
        for turns in trajectories:
            for turn in turns:
                turn.old_logp = policy.statistics(turn)[0].cpu()
    world = optimizer.world
    per_rank = hp["minibatch"] // world.size
    policy.model.train()
    policy.model.model.visual.eval()
    updates = []
    for epoch in range(hp["epochs"]):
        rng.shuffle(trajectories)
        for i in range(0, len(trajectories), per_rank):
            actions = [t for row in trajectories[i : i + per_rank] for t in row]
            tokens = world.total(sum(t.n_output for t in actions))
            total_loss = torch.zeros((), device=world.device)
            for turn in actions:
                logp, entropy = policy.statistics(turn)
                loss = objective(logp, turn.old_logp.to(world.device), entropy, turn.advantage, hp)
                loss.backward()
                total_loss += loss.detach()
            norm = optimizer.step(tokens)
            updates.append(
                {
                    "epoch": epoch + 1,
                    "tokens": tokens,
                    "grad_norm": norm,
                    "loss": world.total(total_loss) / tokens,
                }
            )
    policy.model.eval()
    return updates


def batches(train, hp, world, seed):
    n, g, m = hp["batch"], hp["group"], hp["minibatch"]
    if n % (g * world.size) or n % m or m % world.size:
        raise ValueError("Need whole question groups per rank and whole minibatches per batch")
    questions = n // g
    order = list(train)
    random.Random(seed).shuffle(order)
    if len(order) < questions:
        raise ValueError(f"One HPO batch requires {questions} distinct training questions")
    for start in range(0, len(order) - questions + 1, questions):
        yield world.parts(order[start : start + questions])


def train_block(policy, tools, library, train, evaluate, cfg, world, directory, seed):
    hp = cfg["hpo"]
    base = evaluate(library, "policy-base")
    best, selected = base["accuracy"], None
    policy.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    optimizer = ShardedAdam(policy.model, hp, world)
    rng = random.Random(seed + world.rank)
    groups = list(batches(train, hp, world, seed))
    checks = []
    with (directory / f"groups-{world.rank}.jsonl").open("w") as log:
        for step, questions in enumerate(groups, 1):
            samples = []
            for x in questions:
                samples.extend(collect_group(x, library, policy, tools, cfg, log))
            updates = update(policy, samples, optimizer, hp, rng)
            del samples
            log.flush()
            if world.rank == 0:
                print(
                    f"{directory.name} batch {step}/{len(groups)} loss {updates[-1]['loss']:.5f}",
                    flush=True,
                )
                with (directory / "updates.jsonl").open("a") as f:
                    print(json.dumps({"batch": step, "updates": updates}), file=f)
            if step % hp["eval_every"] == 0 or step == len(groups):
                name = f"policy-{step}"
                current = evaluate(library, name)
                rejected = alarm(base, current, hp["xi"])
                checks.append({"step": step, "metrics": current, "alarm": rejected})
                if not rejected and current["accuracy"] > best:
                    best, selected = current["accuracy"], directory / name
                    if world.rank == 0:
                        policy.save(selected)
                if world.rank == 0:
                    save(
                        directory / "selection.json",
                        {
                            "base": base,
                            "checks": checks,
                            "selected": selected.name if selected else None,
                        },
                    )
                world.barrier()
    return selected
