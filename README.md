# HELO · Hierarchical Skill Evolution for Long-Video Understanding

[Quickstart](#quickstart) · [Training](#training) · [Batch inference and evaluation](#batch-inference-and-evaluation) · [Data guide](docs/data.md) · [Method](docs/method.md) · [Chinese version](README.zh-CN.md)

HELO answers multiple-choice questions about long videos. It selects a skill, inspects relevant frames or audio, and records timestamped evidence. Each answer cites the observations that support it. You can inspect the full sequence of actions to see where a prediction went wrong.

This repository implements *Hierarchical Skill Evolution for Long-Video Understanding through Library and Policy Optimization*. It includes the [initial skill library](configs/library.json), [experiment settings](configs/paper.toml), training and inference code, and converters for seven evaluation suites.

**Reproduction status.** The implementation starts from [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). The manuscript left some details unspecified, including the original skill files, judge prompts, and exact video splits. The [implementation notes](docs/method.md#implementation-choices) document the choices made here. Trained HELO weights and independently reproduced benchmark scores are unavailable.

## Quickstart

Use Python 3.12 and a BF16-capable NVIDIA GPU. Install FFmpeg on your `PATH` for speech transcription and the audio tests. Run the commands below from the repository root after cloning.

```bash
git clone https://github.com/Youshikawa/HELO-Hierarchical-Skill-Evolution-.git HELO
cd HELO
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[benchmarks,dev]'
helo --help
```

### Ask a question with one model

Generate a four-second video of a square changing from red to blue. The [example library](examples/frames.json) uses local frame extraction, clips, and crops, so this example runs without a separate judge.

```bash
python examples/prepare_demo.py
helo ask --library examples/frames.json \
  --video data/demo/square.mp4 \
  --question "What color is the square at the end?" \
  --options Red Blue Green Yellow
```

The first run downloads the base model. To use a local checkpoint, set the top-level `model` in [configs/paper.toml](configs/paper.toml) to its absolute directory. Pass `--config path/to/config.toml` to select a different configuration. Use `--device cpu` for FP32 execution if you have sufficient memory.

Options are labeled A, B, C, and so on in the order supplied. The reference answer for this video is **B**. To try your own video, replace the file path, question, and options. Quote each option that contains spaces.

### Read the evidence trace

| Field | What it tells you |
| --- | --- |
| `answer`, `citations` | The selected letter and the evidence IDs supporting it. If the action budget expires without a grounded answer, the result is `null` with no citations and scores zero. |
| `ledger` | The modality, clip-relative time span, frame timestamps, region, content, and confidence of each observation. |
| `steps`, `opened` | The sequence of assistant actions, tool results, and skills opened. |
| `violations` | Protocol violations such as premature answers, invalid skill IDs, and duplicate calls. |
| `frames`, `inputs`, `outputs` | Frames inspected and cumulative input and output token counts. |

## Full tool library and frozen judge

The full library adds subtitles, speech recognition, OCR, event localization, temporal grounding, and visual grounding. OCR and grounding share a frozen multimodal service with the failure judge and skill editor. During diagnosis, the service receives training references alongside the relevant frames and trace. Run it on infrastructure authorized to process those inputs.

Start [vLLM with structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) in a separate environment. This example reserves GPU 0 for the frozen model.

```bash
python3.12 -m venv .venv-judge
.venv-judge/bin/pip install vllm
CUDA_VISIBLE_DEVICES=0 .venv-judge/bin/vllm serve Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 --max-model-len 65536 \
  --limit-mm-per-prompt '{"image":160,"video":0}'
```

In a second terminal, run the policy on GPU 1 with the full library.

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=1 helo ask --video data/demo/square.mp4 \
  --question "What color is the square at the end?" --options Red Blue Green Yellow
```

For a remote service, set `services.url` to its `/v1/chat/completions` endpoint and `services.model` to the served model name. Every worker must be able to reach it. Speech recognition loads [Whisper Small](https://huggingface.co/openai/whisper-small) on CPU when requested. Service and decoder errors stop the run.

## Prepare data

Store one question per line in a UTF-8 JSONL manifest. Relative media paths resolve from the manifest directory. The quickstart writes the following record to `data/demo/qa.jsonl`.

```json
{"id":"square-color","video_id":"demo/square","suite":"custom","video":"square.mp4","question":"What color is the square at the end?","options":["Red","Blue","Green","Yellow"],"answer":"B"}
```

Use a stable `video_id` for every clip from the same source. See the [manifest format](docs/data.md#jsonl-format) for clip boundaries, JPEG frame directories, and subtitles.

1. Download `train.csv`, `map_vid_vidorID.json`, and the videos from [NExT-QA](https://github.com/doc-doc/NExT-QA).
2. Download `STAR_train.json` and the Charades videos from [STAR](https://github.com/csbobby/STAR_Benchmark).
3. Follow the [directory layout](docs/data.md#training-data) and build the training pool.

```bash
helo prepare --nextqa data/nextqa --next-videos data/NExTVideo \
  --star data/star --star-videos data/Charades_v1_480 --out data/pool.jsonl
```

The optional split below reserves 5% of source videos for local validation. If you already have a fixed validation split, use your own disjoint manifests.

```bash
helo split --input data/pool.jsonl --fraction 0.05 --seed 42 \
  --train data/train.jsonl --val data/val.jsonl
```

Prepare a separate evaluation manifest. This example uses LVBench. The [benchmark guide](docs/data.md#benchmark-conversion) covers all seven suites.

```bash
python -m helo.benchmarks LVBench --annotations data/lv/video_info.meta.jsonl \
  --videos data/lv/videos --out data/eval.jsonl
```

Training checks video IDs and resolved file paths across all three splits. Training examples drive edits and gradients. Validation determines which edits and checkpoints to keep. Run final evaluation separately on the held-out videos.

## Training

The default schedule runs three blocks. Each block edits the library with a fixed policy, collects fresh trajectories with the selected library, then updates the language parameters while keeping the vision module frozen.

| Mode | What changes |
| --- | --- |
| `--mode hsso` | Hierarchical Skill Self-Optimization edits skills, attributes validation gains to individual edits, prunes, and evaluates the rebuilt library. |
| `--mode hpo` | Hierarchical Policy Optimization trains the policy with group-relative advantages weighted by the steps implicated in each failure. |
| `--mode joint` | HSSO and HPO alternate, with fresh rollouts at every switch. |

The example uses 16 policy GPUs and a separate frozen service. All workers need access to the same filesystem. Choose a new output directory for each run.

```bash
torchrun --standalone --nproc-per-node=16 -m helo train \
  --mode joint --config configs/paper.toml --library configs/library.json \
  --train data/train.jsonl --val data/val.jsonl --eval data/eval.jsonl \
  --out runs/helo
```

The default batch contains 16 questions × 8 trajectories. Each minibatch contains 16 trajectories, with two GRPO epochs per batch. The worker count must divide both the number of questions per batch and the number of trajectories per minibatch. See [distributed training](docs/method.md#distributed-training) for multi-node commands and [controlled experiments](docs/method.md#controlled-experiments) for ablations.

### Use the selected checkpoint

**Use `runs/helo/selected.json` for inference.** It pairs the selected policy with its skill library. If no eligible checkpoint improves validation accuracy, the previous policy stays selected. The bundle reads the saved `config.json` unless you supply `--config`. Keep the run directory together when moving it.

```text
runs/helo/
├── config.json              # Resolved experiment settings
├── inputs.json              # SHA-256 digests of the three manifests
├── initial-library.json
├── selected.json            # Selected policy and library
├── block-1.json             # Pair selected at the end of block 1
└── block-1/
    ├── traces-0.jsonl       # Training traces and cited failure diagnoses
    ├── lessons.jsonl        # Matched traces and edit reviews
    ├── edits.json           # Proposed skill changes
    ├── gate.json            # Attribution, regressions, and promotion decision
    ├── library.json         # Selected skill library
    ├── groups-0.jsonl       # Fresh HPO rollouts, rewards, and advantages
    ├── updates.jsonl        # Loss, token counts, and gradient norms
    └── selection.json       # Validation metrics and checkpoint eligibility
```

Each worker writes its own trace files. Checkpoints that improve the best eligible score are saved under `policy-<step>/`. Pass `--bundle runs/helo/block-1.json` to evaluate a specific block or start a new training run from it. Each HPO block starts with a fresh optimizer.

## Batch inference and evaluation

Use `predict` for unlabeled data and `evaluate` for a manifest with reference letters. To use the base policy, omit `--bundle`. For the single-model example, replace it with `--library examples/frames.json`.

```bash
helo predict --bundle runs/helo/selected.json \
  --input data/eval.jsonl --out runs/predictions

helo evaluate --bundle runs/helo/selected.json \
  --input data/eval.jsonl --out runs/report
```

Both commands write ordered answers and citations to `predictions.jsonl` and full traces to `traces-*.jsonl`. Evaluation also writes `metrics.json`. The [metrics guide](docs/data.md#metrics) explains exact match, citation rate, resource costs, suite averages, MLVU task averages, and Video-MME-v2 group scores.

## Local verification

The tests generate short videos and use a tiny, randomly initialized Qwen3.5 model. They exercise multimodal inference, gradient updates, checkpoint reload, skill promotion, and checkpoint selection. The two-worker test compares sharded updates against single-process AdamW.

```bash
python -m pytest -q
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 \
  --master-port=29831 tests/distributed_step.py
```

To investigate an unexpected prediction, follow its citations through the [runtime](helo/runtime.py) and [media tools](helo/media.py). For training decisions, inspect [HSSO](helo/hsso.py), [HPO](helo/hpo.py), and the [block schedule](helo/schedule.py).
