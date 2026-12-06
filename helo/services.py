"""Frozen, schema-constrained vision, judgment and skill editing service."""

import base64
import io
import json
from typing import Literal

import httpx
from pydantic import BaseModel, Field


class Reading(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1)


class Interval(Reading):
    first_frame: int
    last_frame: int


class Grounding(Reading):
    frame: int
    box: tuple[int, int, int, int]


class Locus(BaseModel):
    layer: Literal["P", "L", "T"]
    step: int
    evidence: list[str]
    reason: str


class Verdict(BaseModel):
    verdict: Literal["pass", "fail"]
    loci: list[Locus]


class Lesson(BaseModel):
    pattern: str
    triggers: list[str]
    procedure: str
    failure_modes: list[str]
    tools: list[str]


class Review(BaseModel):
    admissible: bool
    same_structure: bool
    reason: str


def data_url(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class Frozen:
    def __init__(self, settings):
        self.settings = settings
        self.http = httpx.Client(timeout=600)

    def ask(self, instruction, payload, schema, images=()):
        content = [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}]
        content.extend({"type": "image_url", "image_url": {"url": data_url(im)}} for im in images)
        response = self.http.post(
            self.settings["url"],
            json={
                "model": self.settings["model"],
                "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": content},
                ],
                "temperature": 0,
                "max_tokens": 1536,
                "chat_template_kwargs": {"enable_thinking": False},
                "structured_outputs": {"json": schema.model_json_schema()},
            },
        )
        response.raise_for_status()
        return schema.model_validate_json(response.json()["choices"][0]["message"]["content"])

    def judge(self, example, trace, images):
        return self.ask(
            "Audit the logged policy actions against the reference after rollout. Images follow "
            "ledger order. P means missing or bad observations, L means misinterpretation of "
            "available evidence, T means a grounding or answer-format error. Cite only actual "
            "1-based failed assistant steps and existing evidence IDs. Explain each diagnosis "
            "with respect to the reference. Missing evidence may have no ID. If attribution "
            "is unsupported, leave loci empty. Do not propose edits or assign a numeric reward.",
            {
                "question": example.q.question,
                "choices": example.q.choices,
                "reference": example.answer,
                "trace": trace,
            },
            Verdict,
            images,
        )
