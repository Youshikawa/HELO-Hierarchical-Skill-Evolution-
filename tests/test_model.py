"""Tiny real Qwen3.5 with a local vocabulary. No network or pretrained weights."""

import random

import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessor,
    Qwen3_5Config,
    Qwen3_5ForConditionalGeneration,
    Qwen3VLProcessor,
    Qwen3VLVideoProcessor,
)

from helo.distributed import ShardedAdam, World
from helo.hpo import update
from helo.policy import Policy
from helo.runtime import message


def tiny(cfg):
    torch.set_num_threads(1)
    torch.manual_seed(9)
    words = [
        "[UNK]",
        "[PAD]",
        "[EOS]",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "red",
        "blue",
        "question",
        "answer",
    ]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token=words[0],
        pad_token=words[1],
        eos_token=words[2],
        additional_special_tokens=words[3:7],
    )
    template = """{% for msg in messages %}{% for c in msg.content %}{% if c.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% else %} {{ c.text }} {% endif %}{% endfor %}{% endfor %} answer"""
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(
            patch_size=16, merge_size=2, min_pixels=1024, max_pixels=4096
        ),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
        chat_template=template,
    )
    config = Qwen3_5Config(
        text_config={
            "vocab_size": 32,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "pad_token_id": 1,
            "eos_token_id": 2,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [1, 1, 0],
                "partial_rotary_factor": 0.25,
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        image_token_id=5,
        video_token_id=6,
        vision_start_token_id=3,
        vision_end_token_id=4,
    )
    cfg["max_new_tokens"] = 3
    return Policy(Qwen3_5ForConditionalGeneration(config), processor, cfg)


def test_real_qwen_multimodal_update_and_reload(cfg, tmp_path):
    policy = tiny(cfg)
    hp = cfg["hpo"] | {"minibatch": 2, "learning_rate": 0.001, "top_k": 8}
    text = policy.generate([message("user", "question")], False)
    visual = policy.generate(
        [message("user", "question", [Image.new("RGB", (64, 64), "red")])], True
    )
    assert visual.prompt["pixel_values"].numel() > 0
    assert visual.prompt["mm_token_type_ids"].sum() > 0
    logp, entropy = policy.statistics(visual)
    assert logp.shape == entropy.shape == (visual.n_output,)
    with torch.no_grad():
        full = policy.model(**visual.inputs(policy.device), use_cache=False).logits
        expected = full[0, visual.n_input - 1 : -1].log_softmax(-1).gather(1, visual.tokens.T)
    torch.testing.assert_close(logp, expected[:, 0])
    text.advantage, visual.advantage = -0.5, 1.0
    model = policy.model
    before = model.lm_head.weight.detach().clone()
    vision = [p.detach().clone() for p in model.model.visual.parameters()]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    stats = update(
        policy, [[text], [visual]], ShardedAdam(model, hp, World("cpu")), hp, random.Random(5)
    )
    assert len(stats) == 2 and stats[0]["grad_norm"] > 0
    assert not torch.equal(before, model.lm_head.weight)
    assert all(torch.equal(x, y) for x, y in zip(vision, model.model.visual.parameters()))
    policy.save(tmp_path)
    restored = Policy.load(tmp_path, cfg, torch.device("cpu"))
    torch.testing.assert_close(restored.statistics(visual)[0], policy.statistics(visual)[0])
