"""Keep the exact tokens and vision inputs seen by each sampled assistant turn."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


@dataclass
class Turn:
    text: str
    prompt: dict
    tokens: torch.Tensor
    old_logp: torch.Tensor | None = None
    advantage: float = 0.0

    @property
    def n_input(self):
        return self.prompt["input_ids"].size(1)

    @property
    def n_output(self):
        return self.tokens.size(1)

    def inputs(self, device):
        full = {k: v.to(device) for k, v in self.prompt.items()}
        full["input_ids"] = torch.cat([full["input_ids"], self.tokens.to(device)], dim=1)
        full["attention_mask"] = F.pad(full["attention_mask"], (0, self.n_output), value=1)
        full["mm_token_type_ids"] = F.pad(full["mm_token_type_ids"], (0, self.n_output))
        return full


class Policy:
    def __init__(self, model, processor, cfg):
        self.model = model.eval()
        self.model.model.visual.requires_grad_(False)
        self.processor = processor
        self.cfg = cfg
        self.device = model.device

    @classmethod
    def load(cls, path, cfg, device):
        dtype = {"cpu": torch.float32, "cuda": torch.bfloat16}[device.type]
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            path, dtype=dtype, device_map={"": str(device)}
        )
        return cls(model, AutoProcessor.from_pretrained(path), cfg)

    def save(self, path):
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)

    @torch.no_grad()
    def generate(self, history, sample):
        prompt = self.processor.apply_chat_template(
            history,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(self.device) for k, v in prompt.items()}
        params = (
            {k: self.cfg["hpo"][k] for k in ("temperature", "top_p", "top_k")} if sample else {}
        )
        sequence = self.model.generate(
            **inputs, do_sample=sample, max_new_tokens=self.cfg["max_new_tokens"], **params
        )
        tokens = sequence[:, prompt["input_ids"].shape[1] :].cpu()
        text = self.processor.decode(tokens[0], skip_special_tokens=True).strip()
        return Turn(text, dict(prompt), tokens)

    def statistics(self, turn):
        # The logit just before the first generated token predicts that token.
        # Prompt, observation, skill and image targets never enter this slice.
        logits = (
            self.model(
                **turn.inputs(self.device),
                use_cache=False,
                logits_to_keep=turn.n_output + 1,
            )
            .logits[0, :-1]
            .float()
        )
        logdist = logits.log_softmax(-1)
        logp = logdist.gather(-1, turn.tokens.to(self.device).T).squeeze(-1)
        entropy = -(logdist.exp() * logdist).sum(-1)
        return logp, entropy
