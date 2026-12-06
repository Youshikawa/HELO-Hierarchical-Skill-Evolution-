# Training and reproduction notes

[Back to the README](../README.md) · [Data preparation](data.md) · [Full configuration](../configs/paper.toml)

## How a trajectory works

The [runtime](../helo/runtime.py) matches trigger words in the question to a task skill. The policy sees the selected task, summaries of the skills it can open, and the tools available for this video. It emits one action per turn. These four actions illustrate the sequence for the demo video.

```text
OPEN detail compare
LOOK frames 0 4 4 | inspect the object at the beginning and end
THINK clear e1 | The square is blue in the final frames.
ANSWER B e1
```

1. `OPEN` selects one perception skill and one logic skill. The model can now read their full procedures and known failure modes.
2. `LOOK` calls a tool over a time window in seconds. The fourth argument is the frame count. Use 0 for text and audio tools. The runtime assigns each observation an ID such as `e1` or `e2` and adds any images to the conversation alongside the tool response.
3. `THINK` cites a comma-separated list of registered IDs to support an intermediate judgment. An `uncertain` or `conflict` judgment requires a new observation.
4. `ANSWER` submits one valid option letter. It may cite only evidence from a `clear` judgment that satisfies the task requirements. The runtime records a violation for invalid citations or missing required modalities. The trajectory ends when the runtime accepts an answer or the action budget runs out.

In the [skill library](../configs/library.json), `skills` stores each skill's ID, layer, triggers, procedure, failure modes, tools, inputs, outputs, version, parent version, and status. The `relations` map lists which perception and logic skills each task can open. Every element of the task's `inputs` array must be satisfied. Within one element, `|` separates alternative modalities. The gate checks provenance, citations, and modality coverage. The quality of the observations and the model's interpretation still determine whether the answer is correct.

### Tools and frame budgets

| Tool | Operation |
| --- | --- |
| `survey` | Sample a coarse grid, then inspect intervals with larger changes using the suite's sampling strategy. |
| `frames`, `clip` | Sample evenly within the interval or take a short sequence centered on its midpoint at the source frame rate. |
| `crop` | Inspect a region using top-left and bottom-right coordinates scaled to 0–1000, as in `LOOK crop 0 4 3 \| 100 100 700 900`. |
| `ocr`, `asr`, `subtitles` | Read visible text, transcribe an FFmpeg audio segment with Whisper, or retrieve subtitles that overlap the window. |
| `event`, `tvg`, `vg` | Use the frozen vision model to locate an event, a time interval matching a description, or a target region in the sampled frames. |

All tool calls within a trajectory share one frame budget. The limits and `survey` strategies follow Appendix Table A3.

| Suite | Frame limit | Sampling strategy |
| --- | ---: | --- |
| MVBench | 64 | Uniform sampling with event refinement |
| EgoSchema | 96 | Uniform sampling with event refinement |
| Video-MME | 96 | Uniform sampling with scene changes |
| Video-MME-v2 | 128 | Event refinement with OCR |
| LongVideoBench, LVBench | 160 | Hierarchical sampling |
| MLVU | 144 | Hierarchical sampling |

## HSSO and Algorithm 1

[Hierarchical Skill Self-Optimization](../helo/hsso.py) holds the policy fixed while updating the external skill library. Each round follows five steps.

1. Collect one trajectory per question, allowing up to 16 actions. After generation, a frozen judge reads the reference answer and trajectory and identifies failed perception, logic, or task steps. Diagnoses without a matching step remain in the audit log and cannot trigger edits.
2. Group failures by task, layer, and answer space. Cluster them by observation fingerprints and action transitions, using thresholds of 0.82 for subpatterns and 0.86 for clusters. Keep up to eight failures per cluster and contrast them with up to four successful traces with similarity of at least 0.60.
3. Extract a lesson and retrieve skills in the same layer. Patch the closest skill at similarity 0.82 or above. Create a skill below 0.55. Between these thresholds, use the structural review to decide. Reject edits that exceed the layer's authority, encode answer shortcuts, or lack support in the cited failures.
4. Evaluate the original and candidate libraries on the same validation questions. For each question, divide the change in exact-match score equally among the distinct edited skills opened in the candidate trajectory. Sum each edit's contributions, remove edits with a total at or below zero, rebuild the library, and evaluate it again.
5. Promote the rebuilt library only if mean accuracy improves by at least 0.02 and no question's score drops by 0.30 or more. Carry the selected library into the next round. Validation scores come from exact match, independently of the judge.

## HPO and Algorithm 2

[Hierarchical Policy Optimization](../helo/hpo.py) freezes the selected library and samples fresh groups of eight trajectories per question, each with up to six actions. Sampling uses temperature 0.7, top-p 0.90, top-k 50, and a cap of 768 tokens per generation. The reference answer enters [scoring and attribution](../helo/reward.py) only after the trajectory ends.

Let $z$ be the exact-match score for the option letter, $V$ the number of protocol violations, and $C$ the resource cost. The reward is

$$
r = z - 0.2 V - 0.2 C, \qquad C = \operatorname{clip}_{[0,1]}\left(\sum_j w_j \min(n_j / d_j, 1)\right).
$$

| Resource | Weight | Denominator |
| --- | ---: | ---: |
| Tool calls | 0.35 | 8 |
| Policy calls | 0.20 | 6 |
| Frames inspected | 0.25 | Suite frame budget |
| Input tokens | 0.15 | 20,000 |
| Output tokens | 0.05 | 1,024 |

Within each group, subtract the mean reward and divide by the population standard deviation plus $10^{-7}$. Correct trajectories retain only positive advantages. Incorrect trajectories retain only negative advantages. Steps identified by the judge receive the full negative advantage, and other steps receive 0.25 times that value. When the judge identifies no valid failure step, the paper assigns the same negative advantage to every assistant step in that trajectory.

The [policy implementation](../helo/policy.py) saves the actual input tensors and generated tokens for each turn. Before the first update, it computes and fixes the old policy's log probabilities for the entire batch. Only assistant output tokens contribute to the objective. Tool responses, images, injected skills, and conversation history serve as context. The objective uses a PPO ratio clip of 0.2 and an entropy bonus of 0.01, with no reference-policy KL term. The visual module stays frozen. AdamW updates the language parameters with a learning rate of 1e-6, weight decay of 0.01, and a global gradient norm limit of 1.0.

The initial policy and candidate checkpoints use the same library during validation. A checkpoint is ineligible if mean reward rises while accuracy falls or the valid citation rate drops by more than `xi`. The highest-accuracy eligible checkpoint replaces the initial policy only if it strictly improves accuracy. Each stage transition starts with fresh rollouts. Saved traces serve only as audit records.

## Distributed training

The default batch contains 128 trajectories from 16 questions. Training uses minibatches of 16 trajectories over two epochs. Each worker collects entire groups for its assigned questions. The worker count must divide both the number of questions per batch and the number of trajectories per minibatch. Each HPO block makes one pass through the shuffled training set and omits the final incomplete global batch.

The [sharded optimizer](../helo/distributed.py) keeps a BF16 policy replica on each GPU and distributes FP32 master weights and Adam states by parameter size. Workers accumulate gradients over actions, reduce them, normalize by the global assistant token count, and clip the global gradient norm. Each worker updates the parameters it owns and broadcasts their new values.

For two machines with eight policy GPUs each, run the following command on both machines. Set `MASTER_ADDR` to the same address on both nodes and set `NODE_RANK` to 0 on one node and 1 on the other. Use the same shared directory and a frozen service endpoint reachable from both machines.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 -m helo train \
  --mode joint --train data/train.jsonl --val data/val.jsonl \
  --eval data/eval.jsonl --out runs/helo
```

To continue from a completed block, start a new run with `--bundle runs/helo/block-1.json`, choose a fresh output directory, and pass a TOML file with the desired number of additional blocks via `--config`. This loads the selected model and library at a block boundary. Each HPO stage initializes a new optimizer. Mid-minibatch optimizer state is not restored.

### Controlled experiments

- **Static library.** Run `helo evaluate --library configs/library.json` with an input manifest and output directory.
- **Library or policy optimization alone.** Set the training mode to `hsso` or `hpo`, respectively.
- **One HSSO → HPO pass.** Set `blocks = 1` and use `--mode joint`.
- **Standard GRPO.** Set `hpo.credit` to `"standard"` and keep other settings fixed. Every assistant token in a trajectory then receives the same group-standardized advantage.

## Implementation choices

The manuscript leaves some settings unspecified and does not include all original artifacts. Record the following choices alongside the configuration, dataset versions, and model revisions when reporting a run.

| Component | Choice in this repository |
| --- | --- |
| Initial skills and prompts | A hand-written library, keyword routing, and one action per line. See [runtime.py](../helo/runtime.py), [services.py](../helo/services.py), and [hsso.py](../helo/hsso.py) for the prompts. |
| Judge, editor, and vision tools | A separate frozen Qwen3.5-9B service at temperature 0. Whisper Small handles speech recognition. |
| Retrieval and clustering | The number of options represents the answer space. Binary cosine similarity compares sets of tool–modality pairs and action transitions. Successful examples rotate across patterns. Skill retrieval uses cosine similarity over word sets. |
| Video sampling | Images have a maximum long edge of 384 pixels. Low-resolution frame differences or changes in mean color guide finer sampling after the coarse pass. NExT-QA and STAR each use a 64-frame budget. |
| Training and validation | Each joint block contains one HSSO round and one HPO pass through the training pool. HSSO and evaluation use greedy decoding. Evaluation allows 16 actions. Validation runs every 100 batches and at stage end. The default tolerance is `xi=0.01` and the seed is 42. |
| Violations and citations | Each action protocol violation counts once. The valid citation rate is the fraction of all questions with an accepted answer citing evidence. |
| Data and results | Input manifests determine the training and validation videos. The original split lists and trained weights were unavailable. Tiny-model tests verify the computation and do not estimate 9B accuracy. |
