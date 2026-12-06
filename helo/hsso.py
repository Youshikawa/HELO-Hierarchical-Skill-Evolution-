"""Algorithm 1: diagnose, contrast, propose, attribute, rebuild and promote."""

import json
import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from math import sqrt
from statistics import mean

from .services import Lesson, Review


def cited(trace, verdict):
    """Only substantiated layer/step pairs can create edits or receive focused credit."""
    result = []
    for loc in verdict.loci:
        if not 1 <= loc.step <= len(trace.steps) or not loc.reason.strip():
            continue
        step = trace.steps[loc.step - 1]
        op = step["action"].partition(" ")[0]
        roles = {"OPEN": "PL", "LOOK": "P", "THINK": "L", "ANSWER": "T"}
        if op in roles and loc.layer not in roles[op]:
            continue
        available = {
            s["result"]["evidence"]["id"]
            for s in trace.steps[: loc.step]
            if "evidence" in s["result"]
        }
        if set(loc.evidence) <= available:
            result.append(loc.model_dump())
    return result


def experience(example, rollout, frozen):
    t = rollout.trace
    trace = asdict(t)
    verdict = frozen.judge(example, trace, rollout.images)
    return {
        "trace": trace,
        "question": example.q.question,
        "signature": len(example.q.options),
        "correct": t.answer == example.answer,
        "judge": verdict.model_dump(),
        "cited": cited(t, verdict),
    }


def similarity(a, b):
    return len(a & b) / sqrt(len(a) * len(b)) if a and b else 0.0


def fingerprint(item):
    trace = item["trace"]
    evidence = frozenset((e["tool"], e["modality"]) for e in trace["ledger"].values())
    ops = [s["action"].partition(" ")[0] for s in trace["steps"]]
    pattern = frozenset(zip(["START"] + ops, ops))
    return evidence, pattern


def affinity(x, y):
    return mean(similarity(a, b) if a or b else 1.0 for a, b in zip(x, y))


def clusters(records, cfg):
    """Compress equal fingerprints before comparing cluster representatives."""
    failures, good = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for item in records:
        trace = item["trace"]
        key = (trace["task"], item["signature"])
        fp = fingerprint(item)
        if item["correct"] and item["judge"]["verdict"] == "pass":
            bucket = good[key][fp]
            if len(bucket) < cfg["success_cap"]:
                bucket.append(item)
        if not item["correct"] and item["judge"]["verdict"] == "fail":
            for layer in sorted({c["layer"] for c in item["cited"]}):
                bucket = failures[key, layer][fp]
                if len(bucket) < cfg["fail_cap"]:
                    bucket.append(item)

    for (key, layer), by_pattern in failures.items():
        groups = {}
        for fp, items in by_pattern.items():
            match = next(
                (
                    ref
                    for ref in groups
                    if affinity(fp, ref) >= cfg["cluster"]
                    and similarity(fp[1], ref[1]) >= cfg["sub"]
                ),
                fp,
            )
            group = groups.setdefault(match, [])
            group.extend(items[: cfg["fail_cap"] - len(group)])
        for fp, bad in groups.items():
            matches = [(affinity(fp, other), rows) for other, rows in good[key].items()]
            matches.sort(key=lambda p: -p[0])
            # Round robin favors different action/evidence patterns over duplicates.
            successes = [
                rows[i]
                for i in range(cfg["success_cap"])
                for s, rows in matches
                if s >= cfg["match"] and i < len(rows)
            ][: cfg["success_cap"]]
            yield key[0], layer, bad, successes


def compact(item, layer):
    t = item["trace"]
    return {
        "id": t["id"],
        "question": item["question"],
        "opened": t["opened"],
        "actions": [s["action"] for s in t["steps"]],
        "evidence": t["ledger"],
        "loci": [c for c in item["cited"] if c["layer"] == layer],
    }


def words(parts):
    return set(re.findall(r"[a-z0-9]+", " ".join(parts).lower()))


def retrieve(lesson, candidates):
    query = words([lesson.pattern, lesson.procedure, *lesson.triggers, *lesson.failure_modes])

    def score(skill):
        text = words([skill["procedure"], *skill["triggers"], *skill["failure_modes"]])
        return similarity(query, text)

    best = max(candidates, key=score)
    return best, score(best)


def propose(records, library, cfg, frozen):
    edits, audit = {}, []
    for task, layer, bad, good in clusters(records, cfg):
        case = {
            "task": task,
            "layer": layer,
            "failed": [compact(r, layer) for r in bad],
            "passed": [compact(r, layer) for r in good],
        }
        log = {
            "task": task,
            "layer": layer,
            "failures": [r["id"] for r in case["failed"]],
            "successes": [r["id"] for r in case["passed"]],
        }
        audit.append(log)
        if not good:
            log["decision"] = "unmatched"
            continue
        scope = [task] + library["relations"][task]
        candidates = [library["skills"][s] for s in scope if library["skills"][s]["layer"] == layer]
        tools = sorted({t for s in candidates for t in s["tools"]})
        lesson = frozen.ask(
            "Contrast the cited failures with diverse successes. Propose ONE generalizable "
            "lesson for this layer and task. P collects observations only, L interprets "
            "registered evidence and uncertainty only, T maps a supported judgment to an "
            "option. Return short lexical triggers, a complete replacement procedure, "
            "failure modes and a subset of the supplied tools. Never encode a label, "
            "example identity, answer, or scene-specific shortcut.",
            case | {"available_tools": tools},
            Lesson,
        )
        near, sim = retrieve(lesson, candidates)
        review = frozen.ask(
            "Check the lesson against the cited steps and task. Reject label shortcuts, "
            "case-specific instructions, unsupported conclusions, invented capabilities "
            "and cross-layer authority. P may only observe, L may only reason over cited "
            "observations, T may only map supported judgments. Decide whether the new "
            "procedure has the same structure and tool contract as the retrieved skill.",
            {"contrast": case, "lesson": lesson.model_dump(), "nearest": near},
            Review,
        )
        log.update(
            lesson=lesson.model_dump(),
            nearest=near["id"],
            similarity=sim,
            review=review.model_dump(),
        )
        patch = sim >= cfg["high"] or (sim >= cfg["low"] and review.same_structure)
        allowed = near["tools"] if patch else tools
        text = json.dumps(lesson.model_dump())
        shortcut = re.search(
            r"\b(?:option|choice|answer|submit)\s*[:=]?\s*[A-Z]\b", text, re.IGNORECASE
        )
        if (
            not review.admissible
            or shortcut
            or not set(lesson.tools) <= set(allowed)
            or not lesson.triggers
            or (layer == "P" and not lesson.tools)
        ):
            log["decision"] = "inadmissible"
            continue
        fields = lesson.model_dump(include={"triggers", "procedure", "failure_modes"})
        if patch:
            name = near["id"]
            new = (
                near
                | fields
                | {"parent": f"{name}@{near['version']}", "version": near["version"] + 1}
            )
        else:
            digest = sha256(f"{task}:{layer}:{text}".encode()).hexdigest()[:10]
            name = f"{layer.lower()}_{digest}"
            new = near | fields | {"id": name, "tools": lesson.tools, "version": 1, "parent": None}
            if layer == "P":
                new["outputs"] = sorted({out for s in candidates for out in s["outputs"]})
        if name in edits or (not patch and name in library["skills"]):
            log["decision"] = "already_proposed"
            continue
        kind = "patch" if patch else "create"
        edits[name] = {"kind": kind, "task": task, "skill": new, "sources": log["failures"]}
        log.update(decision=kind, target=name)
    return edits, audit


def apply(library, edits):
    candidate = deepcopy(library)
    for key, edit in edits.items():
        skill, task = edit["skill"], edit["task"]
        candidate["skills"][key] = skill
        if edit["kind"] == "create":
            if skill["layer"] == "T":
                candidate["relations"][key] = list(library["relations"][task])
            else:
                candidate["relations"][task].append(key)
    return candidate


def deltas(before, after):
    base = {r["id"]: r["score"]["accuracy"] for r in before}
    return [r["score"]["accuracy"] - base[r["id"]] for r in after]


def promote(library, edits, evaluate, cfg):
    base = evaluate(library, "baseline")
    first = evaluate(apply(library, edits), "candidate")
    attribution = dict.fromkeys(edits, 0.0)
    for row, change in zip(first, deltas(base, first)):
        opened = set(row["opened"]) & edits.keys()
        for key in opened:
            attribution[key] += change / len(opened)
    positive = {k: e for k, e in edits.items() if attribution[k] > 0}
    rebuilt = apply(library, positive)
    final = evaluate(rebuilt, "rebuilt")
    changes = deltas(base, final)
    gain = mean(changes)
    regressions = sum(d <= -cfg["delta"] for d in changes)
    accepted = gain >= cfg["epsilon"] and regressions <= cfg["rho"]
    report = {
        "attribution": attribution,
        "positive": sorted(positive),
        "gain": gain,
        "regressions": regressions,
        "accepted": accepted,
    }
    return (rebuilt if accepted else library), report
