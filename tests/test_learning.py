from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from helo.hpo import batches
from helo.hsso import apply, cited, promote, propose
from helo.reward import Score, alarm, credit, objective, score
from helo.runtime import Trace
from helo.services import Lesson, Locus, Review, Verdict


def test_cost_credit_and_entropy(cfg):
    hp = cfg["hpo"]
    t = Trace(
        "1",
        "custom",
        "mcq",
        64,
        ["mcq"],
        steps=[{}] * 6,
        frames=64,
        tools=9,
        inputs=24000,
        outputs=1024,
        violations=["invalid_skill"],
    )
    bad = score(t, "A", hp)
    assert bad.cost == pytest.approx(1)
    assert bad.reward == pytest.approx(-0.4)
    good = Score(1, 2, 1, 0, 0, 1)
    a, b = credit([good, bad], [set(), {2}], [2, 3], hp)
    assert a == pytest.approx([1, 1])
    assert b == pytest.approx([-0.25, -1, -0.25])
    _, uniform = credit([good, bad], [set(), set()], [1, 3], hp)
    assert uniform == pytest.approx([-1, -1, -1])
    assert credit([good, good], [set(), set()], [1, 1], hp) == [[0], [0]]
    logp = torch.log(torch.tensor([1.5, 0.5]))
    old = torch.zeros(2)
    entropy = torch.ones(2)
    assert objective(logp, old, entropy, 1, hp).item() == pytest.approx(-1.72)
    assert objective(logp, old, entropy, -1, hp).item() == pytest.approx(2.28)


def test_integrity_alarm():
    base = {"accuracy": 0.7, "citation": 0.8, "reward": 0.6}
    assert alarm(base, {"accuracy": 0.69, "citation": 0.8, "reward": 0.61}, 0.01)
    assert alarm(base, {"accuracy": 0.75, "citation": 0.78, "reward": 0.63}, 0.01)
    assert not alarm(base, {"accuracy": 0.75, "citation": 0.79, "reward": 0.63}, 0.01)
    assert not alarm(base, {"accuracy": 0.65, "citation": 0.6, "reward": 0.5}, 0.01)


def test_same_question_batches(cfg):
    world = SimpleNamespace(size=16, parts=lambda xs: xs[::16])
    assert [len(x) for x in batches(range(32), cfg["hpo"], world, 2)] == [1, 1]


def test_citations_and_contrast(cfg, library):
    t = Trace(
        "1",
        "custom",
        "mcq",
        64,
        ["mcq", "survey", "compare"],
        steps=[{"action": "LOOK frames 0 1 2 | door", "result": {"evidence": {"id": "e1"}}}],
        ledger={"e1": {"modality": "visual", "tool": "frames"}},
    )
    loc = Locus(layer="P", step=1, evidence=["e1"], reason="did not inspect the end")
    verdict = Verdict(
        verdict="fail",
        loci=[
            loc,
            loc.model_copy(update={"step": 2}),
            loc.model_copy(update={"evidence": ["e44"]}),
        ],
    )
    assert cited(t, verdict) == [loc.model_dump()]
    bad = {
        "trace": asdict(t),
        "question": "What happened?",
        "correct": False,
        "signature": 4,
        "judge": verdict.model_dump(),
        "cited": cited(t, verdict),
    }
    good = bad | {
        "trace": asdict(t) | {"id": "2"},
        "correct": True,
        "judge": {"verdict": "pass"},
        "cited": [],
    }

    class Teacher:
        def ask(self, instruction, payload, schema):
            if schema is Lesson:
                return Lesson(
                    pattern="missed ending",
                    triggers=["door"],
                    procedure="Inspect both ends",
                    failure_modes=["stopping too early"],
                    tools=["frames"],
                )
            return Review(admissible=True, same_structure=True, reason="perception only")

    assert not propose([bad], library, cfg["hsso"], Teacher())[0]
    assert not propose([bad | {"cited": []}, good], library, cfg["hsso"], Teacher())[0]
    edits, _ = propose([bad, good], library, cfg["hsso"] | {"low": 1.0, "high": 1.0}, Teacher())
    (name,) = edits
    edited = apply(library, edits)
    assert name in edited["relations"]["mcq"] and name not in edited["relations"]["intent"]
    assert name not in library["skills"]
    patches, _ = propose([bad, good], library, cfg["hsso"] | {"high": 0.0}, Teacher())
    (key,) = patches
    assert patches[key]["skill"]["version"] == 2
    assert patches[key]["skill"]["parent"] == key + "@1"


@pytest.mark.parametrize("regress", [True, False])
def test_two_pass_pruning_and_regression_gate(library, cfg, regress):
    edits = {
        k: {"kind": "patch", "task": "mcq", "skill": library["skills"][k] | {"version": 2}}
        for k in ["compare", "survey", "detail"]
    }

    def row(i, value, *opened):
        return {"id": str(i), "score": {"accuracy": value}, "opened": opened}

    calls = []

    def evaluate(candidate, phase):
        calls.append(phase)
        if phase == "baseline":
            return [row(1, 0), row(2, 0), row(3, 1)]
        if phase == "candidate":
            return [row(1, 1, "survey", "compare"), row(2, 1, "survey"), row(3, 0, "detail")]
        assert candidate["skills"]["detail"]["version"] == 1
        return [row(1, 1), row(2, 1), row(3, int(not regress))]

    chosen, metrics = promote(library, edits, evaluate, cfg["hsso"])
    assert calls == ["baseline", "candidate", "rebuilt"]
    assert metrics["attribution"] == {"compare": 0.5, "survey": 1.5, "detail": -1.0}
    assert metrics["accepted"] is not regress
    assert chosen["skills"]["survey"]["version"] == (1 if regress else 2)
