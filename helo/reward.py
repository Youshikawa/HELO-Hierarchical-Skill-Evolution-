"""Exact-match scoring, shaped return and independent validation selection."""

from dataclasses import asdict, dataclass
from statistics import mean, pstdev

import torch


@dataclass(frozen=True)
class Score:
    accuracy: float
    evidence: float
    citation: float
    violation: float
    cost: float
    reward: float


def score(t, reference, hp):
    z = float(t.answer is not None and t.answer == reference)
    v = len(t.violations)
    counts = (t.tools, len(t.steps), t.frames, t.inputs, t.outputs)
    limits = (hp["tools"], hp["calls"], t.budget, hp["inputs"], hp["outputs"])
    cost = sum(w * min(n / d, 1) for w, n, d in zip(hp["cost_weights"], counts, limits))
    cost = min(1.0, max(0.0, cost))
    return Score(
        z,
        len(t.ledger),
        float(bool(t.citations)),
        v,
        cost,
        z - hp["lambda_v"] * v - hp["lambda_c"] * cost,
    )


def aggregate(rows):
    return {key: mean(r["score"][key] for r in rows) for key in Score.__annotations__}


def report(rows):
    suites = sorted({r["suite"] for r in rows})
    by_suite = {s: aggregate([r for r in rows if r["suite"] == s]) for s in suites}
    out = {
        "micro": aggregate(rows),
        "suites": by_suite,
        "macro_accuracy": mean(m["accuracy"] for m in by_suite.values()),
    }
    official = ["MVBench", "Video-MME", "LongVideoBench", "LVBench", "MLVU"]
    if set(official) <= set(suites):
        out["five_suite_mean"] = mean(by_suite[s]["accuracy"] for s in official)
    return out


def validation_row(trace, reference, hp):
    return {
        "id": trace.id,
        "suite": trace.suite,
        "opened": sorted(set(trace.opened)),
        "score": asdict(score(trace, reference, hp)),
    }


def alarm(base, new, xi):
    return new["reward"] > base["reward"] and (
        new["accuracy"] < base["accuracy"] or new["citation"] < base["citation"] - xi
    )


def credit(scores, loci, lengths, hp):
    returns = [s.reward for s in scores]
    center, scale = mean(returns), pstdev(returns) + hp["eps_advantage"]
    weights = []
    for s, steps, n in zip(scores, loci, lengths):
        a = (s.reward - center) / scale
        if hp["credit"] == "standard":
            values = [a] * n
        elif s.accuracy:
            values = [max(a, 0)] * n
        else:
            # Eq. for empty L: no invented failure step, uniform negative credit.
            values = [
                min(a, 0) * (1 if not steps or i in steps else hp["gamma"]) for i in range(1, n + 1)
            ]
        weights.append(values)
    return weights


def objective(logp, old_logp, entropy, advantage, hp):
    ratio = (logp - old_logp).exp()
    clipped = ratio.clamp(1 - hp["clip"], 1 + hp["clip"])
    gain = torch.minimum(ratio * advantage, clipped * advantage)
    return -(gain + hp["entropy"] * entropy).sum()
