# Videos, annotations and evaluation

[Back to the README](../README.md) · [Training methods](method.md)

## Training data

Download the multiple-choice `train.csv`, `map_vid_vidorID.json` and NExTVideo files from [NExT-QA](https://github.com/doc-doc/NExT-QA). Follow the [STAR instructions](https://github.com/csbobby/STAR_Benchmark) to obtain `STAR_train.json` and the original 480p Charades videos. Keep the original filenames and directory structure so the annotations resolve to the right videos.

```text
data/
├── nextqa/
│   ├── train.csv
│   └── map_vid_vidorID.json
├── NExTVideo/
│   └── <relative path from the mapping file>.mp4
├── star/
│   └── STAR_train.json
└── Charades_v1_480/
    └── <video_id>.mp4
```

For NExT-QA, `helo prepare` reads the `video`, `qid`, `question`, `a0` through `a4`, `answer` and `type` columns, then looks up each video in the mapping file. For STAR, it uses the annotated `start` and `end` times to restrict the visible interval. All clips from the same Charades file share one source video ID.

```bash
helo prepare --nextqa data/nextqa --next-videos data/NExTVideo \
  --star data/star --star-videos data/Charades_v1_480 --out data/pool.jsonl
```

## JSONL format

Use one UTF-8 JSON object per question. Training, validation and scoring require a reference answer. For prediction, you can omit it. Paths may be absolute or relative to the manifest's directory. The converters write absolute paths.

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | String | Unique question ID within the manifest |
| `video_id` | String | Stable source video ID shared by all clips from that recording |
| `suite` | String | A name from the `suites` section of the [configuration](../configs/paper.toml). Use `custom` for your own videos |
| `video` | String | Video file or directory of zero-padded `.jpg` frames sorted by filename |
| `question` | String | Question text |
| `options` | Array of strings | Option text in order. HELO assigns letters starting at A |
| `answer` | String | One uppercase option letter |
| `start`, `end` | Numbers | Boundaries in seconds on the source timeline. Omit both for the full video |
| `fps` | Number | Frames per second, required only for frame directories |
| `subtitles` | Array | Entries containing `start`, `end` and `text`, with times relative to the start of the clip |
| `category` | String | Task name used for per-task MLVU results |

This example uses a 25-second clip that starts two minutes into the source video.

```json
{"id":"talk-7","video_id":"talk","suite":"custom","video":"video/talk.mp4","start":120,"end":145,"question":"Which day does the speaker mention?","options":["Monday","Tuesday"],"subtitles":[{"start":1.2,"end":2.8,"text":"See you on Tuesday"}],"answer":"B"}
```

The tools see a timeline from 0 to 25 seconds. Evidence at 1.2 seconds corresponds to 121.2 seconds in the source. The policy sees the question, options, clip duration, skills, tool instructions and observations. Reference answers and annotated event locations stay out of its prompt.

### Split discipline

- **Training** accepts only `NExT-QA` and `STAR`. Use `helo prepare` to build the pool from the two official training annotation files.
- **Validation** determines which edits and policy checkpoints to keep. Supply a fixed manifest or reserve whole source videos with `helo split`.
- **Evaluation** is reserved for final reporting. Before training, HELO compares both `video_id` and resolved media paths across all three splits. It does not fingerprint video content.

Different datasets can refer to the same online recording. Assign the same source ID to copies, re-encodings, renamed files and clips before combining manifests. Freeze the splits before starting an experiment.

## Benchmark conversion

Run `python -m pip install -e '.[benchmarks]'` from the repository root. The commands below convert local annotations and write one manifest per invocation. Obtain the videos under each publisher's terms and adjust the paths to match your directories.

### MVBench and MLVU

[MVBench](https://github.com/OpenGVLab/Ask-Anything/blob/main/video_chat2/MVBENCH.md) and [MLVU](https://github.com/JUNJIE99/MLVU) use one JSON array per multiple-choice task. Pass the task's media directory and an annotation file containing `video`, `question`, `candidates` and `answer`. Some MVBench tasks also specify clip boundaries. For frame directories, supply the actual frame rate with `--fps`.

```bash
python -m helo.benchmarks MVBench --annotations data/mv/json/action_sequence.json \
  --videos data/mv/video/star/Charades_v1_480 --out data/mv-sequence.jsonl
python -m helo.benchmarks MLVU --annotations data/mlvu/json/1_plotQA.json \
  --videos data/mlvu/video/1_plotQA --out data/mlvu-plot.jsonl
```

The converter uses the annotation filename without its extension as `category`. Combine the manifests for all multiple-choice tasks selected for the experiment. The scorer excludes open-ended generation tasks.

### EgoSchema

[EgoSchema](https://github.com/egoschema/EgoSchema) provides the full question set and answers for a public subset. Supplying `--answers` exports only that labeled subset. Omit the flag to export the full unlabeled set for `helo predict`.

```bash
python -m helo.benchmarks EgoSchema --annotations data/ego/questions.json \
  --answers data/ego/subset_answers.json --videos data/ego/videos --out data/ego.jsonl
```

### Video-MME and Video-MME-v2

[Video-MME](https://huggingface.co/datasets/lmms-lab/Video-MME) pairs `<videoID>.mp4` with a matching SRT file. [Video-MME-v2](https://github.com/MME-Benchmarks/Video-MME-v2) uses three-digit video IDs for both MP4 videos and word-level JSONL subtitles. Omit `--subtitles` to disable subtitle access. Keep the subtitle setting consistent across runs. The v2 group metric requires all four questions for each video.

```bash
python -m helo.benchmarks Video-MME --annotations data/mme/test.parquet \
  --videos data/mme/data --subtitles data/mme/subtitle --out data/mme.jsonl
python -m helo.benchmarks Video-MME-v2 --annotations data/mme2/test.parquet \
  --videos data/mme2/videos --subtitles data/mme2/subtitle --out data/mme2.jsonl
```

### LongVideoBench and LVBench

[LongVideoBench](https://github.com/longvideobench/LongVideoBench) indexes options from zero. HELO applies the annotated subtitle offset to align the text with the clip. Use `helo predict` when test annotations omit `correct_choice`. [LVBench](https://github.com/zai-org/LVBench) pairs `video_info.meta.jsonl` with `<key>.mp4` files. The converter extracts the choices labeled `(A)`, `(B)` and so on from the question text.

```bash
python -m helo.benchmarks LongVideoBench --annotations data/long/lvb_val.json \
  --videos data/long/videos --subtitles data/long/subtitles --out data/long.jsonl
python -m helo.benchmarks LVBench --annotations data/lv/video_info.meta.jsonl \
  --videos data/lv/videos --out data/lv.jsonl
```

### Combine manifests and score predictions

This example combines two labeled suites. Include each task file once. Use the same frozen manifest for `--eval` during training and `--input` during final evaluation.

```bash
cat data/long.jsonl data/lv.jsonl > data/eval.jsonl
helo evaluate --input data/eval.jsonl --bundle runs/helo/selected.json --out runs/report
```

## Metrics

| Field | Definition |
| --- | --- |
| `micro.accuracy` | Exact letter match across all questions, with equal weight per question. Unanswered questions count as errors |
| `suites` | Per-suite accuracy, mean evidence count, valid citation rate, protocol violations, cost and reward |
| `macro_accuracy` | Unweighted mean of the suite accuracies in the manifest |
| `five_suite_mean` | Unweighted mean for MVBench, Video-MME, LongVideoBench, LVBench and MLVU when all five are present |
| `mlvu_m_avg` | Unweighted mean accuracy across MLVU multiple-choice tasks. See `mlvu_task_accuracy` for individual scores |
| `video_mme_v2_group_score` | Relevance and logical dependency scores under the [publisher's group scoring rules](https://github.com/MME-Benchmarks/Video-MME-v2/blob/main/evaluation/test_video_mme_v2.py), normalized to 0–1 |

When reporting results, specify the dataset versions, video coverage, subtitle settings and splits. The five-suite mean describes how scores were averaged. Confirm that the data and evaluation protocol match the paper before comparing results. Report EgoSchema and Video-MME-v2 separately. For hidden labels, follow the publisher's prediction submission instructions.
