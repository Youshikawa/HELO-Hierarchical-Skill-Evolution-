# HELO · Hierarchical Skill Evolution for Long-Video Understanding

[中文首页](README.md) · [Experiment settings](configs/paper.toml) · [Initial skills](configs/library.json)

HELO answers multiple-choice questions by collecting observations, making a judgment from cited evidence, and submitting a choice through a task-specific gate. The repository implements the runtime and both optimization stages from *Hierarchical Skill Evolution for Long-Video Understanding through Library and Policy Optimization*.

- **HSSO** holds the model fixed and edits versioned skills using failure diagnoses and matched successful traces. It attributes validation changes to individual edits, prunes, rebuilds, and evaluates again.
- **HPO** holds the promoted library fixed and updates the language parameters with failure-localized GRPO. The visual tower stays frozen.
- **Joint training** alternates both stages. Each switch collects fresh trajectories. Selection uses a video-disjoint validation set.

This is a reconstruction from the manuscript. The initial skills, action syntax, judge prompts, tool backends, split membership and unspecified settings are implementation choices. The repository contains no trained HELO weights or independently reproduced benchmark results.

## Install and ask a question

Use Python 3.12, FFmpeg and a BF16-capable NVIDIA GPU. Run all commands from the repository root.

```bash
git clone https://github.com/Youshikawa/HELO-Hierarchical-Skill-Evolution-.git HELO
cd HELO
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[benchmarks,dev]'
python examples/prepare_demo.py
helo ask --library examples/frames.json \
  --video data/demo/square.mp4 \
  --question "What color is the square at the end?" \
  --options Red Blue Green Yellow
```

The first call loads [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). To use local weights, set the top-level `model` in the TOML file to an absolute directory. The example library uses only frames, clips and crops. The square ends blue, so B is the reference. Read `answer`, follow `citations` into `ledger`, and inspect `steps` to see how each observation was collected. A trajectory that exhausts its action budget without a grounded answer has `answer: null` and scores zero.

## Full tools and training

Run a separate frozen [vLLM service with structured outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) for OCR, grounding, diagnosis, editing and review. The service receives relevant inputs including frames and, during diagnosis, training references. Keep it on infrastructure authorized to process your data.

```bash
python3.12 -m venv .venv-judge
.venv-judge/bin/pip install vllm
CUDA_VISIBLE_DEVICES=0 .venv-judge/bin/vllm serve Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 --max-model-len 65536 \
  --limit-mm-per-prompt '{"image":160,"video":0}'
```

Set `services.url` to the endpoint visible to every worker. Use a separate set of devices for the trainable policy. Speech transcription uses FFmpeg and [Whisper Small](https://huggingface.co/openai/whisper-small) on CPU by default.

### Manifests

Each UTF-8 JSONL line describes one question. Paths are relative to the manifest. Use a stable source-level `video_id` across clips. Optional `start` and `end` are source seconds. To read numbered JPEG frames, point `video` to a directory and specify `fps`. Supply timed subtitles as a list of `start`, `end` and `text` records in clip-relative seconds.

```json
{"id":"square-color","video_id":"demo/square","suite":"custom","video":"square.mp4","question":"What color is the square at the end?","options":["Red","Blue","Green","Yellow"],"answer":"B"}
```

Place [NExT-QA](https://github.com/doc-doc/NExT-QA) train.csv and map_vid_vidorID.json under `data/nextqa`. Place [STAR](https://github.com/csbobby/STAR_Benchmark) STAR_train.json under `data/star`. Point the video arguments at the original VidOR and Charades trees. The optional split command below holds out 5% of source videos. Use your fixed validation manifest instead if reproducing a particular split.

```bash
helo prepare --nextqa data/nextqa --next-videos data/NExTVideo \
  --star data/star --star-videos data/Charades_v1_480 --out data/pool.jsonl
helo split --input data/pool.jsonl --fraction 0.05 --seed 42 \
  --train data/train.jsonl --val data/val.jsonl
python -m helo.benchmarks LVBench --annotations data/lv/video_info.meta.jsonl \
  --videos data/lv/videos --out data/eval.jsonl
```

See [conversion commands for all seven suites](docs/data.md#评测集转换). The training command checks source IDs and resolved paths across all three splits. Only training data drives edits and gradients. Validation gates edits and selects weights. Score the held-out evaluation manifest separately.

### Train and evaluate

The example uses 16 policy workers with the fixed service running separately. All workers need the same shared filesystem. Each output path must be a new directory.

```bash
torchrun --standalone --nproc-per-node=16 -m helo train \
  --mode joint --train data/train.jsonl --val data/val.jsonl \
  --eval data/eval.jsonl --out runs/helo

helo predict --bundle runs/helo/selected.json \
  --input data/eval.jsonl --out runs/predictions
helo evaluate --bundle runs/helo/selected.json \
  --input data/eval.jsonl --out runs/report
```

Use `--mode hsso` for library learning alone, `--mode hpo` for policy learning alone, or `blocks = 1` in a separate config for a single joint block. Set `hpo.credit = "standard"` in TOML for standard group advantages. Bundles load the saved run configuration. Pass `--config` to override it. The default batch has 16 questions × 8 trajectories, with 16 trajectories per minibatch and two GRPO epochs. The worker count must divide both 16-question batches and 16-trajectory minibatches.

`selected.json` pairs the selected weights and library. Keep the run directory together. Each block records edit proposals, attribution, regressions, validation metrics and checkpoint eligibility. To start a new run from a completed block, pass its `block-N.json` as `--bundle`. Each new HPO block initializes a fresh optimizer.

`predict` accepts unlabeled input and writes ordered `predictions.jsonl` plus per-worker traces. `evaluate` also writes `metrics.json` with exact match, citation rate, resource use and per-suite aggregates. Grouped Video-MME-v2 scores and MLVU task averages are reported separately when their metadata is present.

## Verify locally

```bash
python -m pytest -q
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 \
  --master-port=29831 tests/distributed_step.py
```

The tests use generated video and a tiny randomly initialized Qwen3.5 model. They cover token alignment, forward and backward passes, checkpoint reload, frozen vision weights, skill promotion, selection, data conversion and distributed optimizer equivalence. Full-scale training requires the datasets, pretrained model and frozen service.
