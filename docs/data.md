# 视频、标注与评测

[返回 README](../README.md) · [训练方法](method.md)

## 训练数据目录

从 [NExT-QA 发布页](https://github.com/doc-doc/NExT-QA)下载多选题的 `train.csv`、`map_vid_vidorID.json` 和 NExTVideo。从 [STAR 发布页](https://github.com/csbobby/STAR_Benchmark)下载 `STAR_train.json` 和 Charades 480p 原始视频。保持发布方的文件名和映射关系。

```text
data/
├── nextqa/
│   ├── train.csv
│   └── map_vid_vidorID.json
├── NExTVideo/
│   └── <映射表中的相对路径>.mp4
├── star/
│   └── STAR_train.json
└── Charades_v1_480/
    └── <video_id>.mp4
```

`helo prepare` 读取 NExT-QA 的 `video,qid,question,a0…a4,answer,type` 列，按映射表查找原始视频。STAR 使用标注中的 `start`、`end` 裁定可见时间段。同一 Charades 文件的不同片段共享视频标识。转换命令见 [README](../README.md#准备数据)。

## JSONL 约定

UTF-8 编码，每行一道题。训练和验证要求有答案，预测可以省略。清单中的文件路径可用绝对路径，也可相对于该清单。转换脚本输出绝对路径。

| 字段 | 类型 | 内容 |
| --- | --- | --- |
| `id` | 字符串 | 同一清单内唯一的题号 |
| `video_id` | 字符串 | 原视频的稳定标识。同一原片剪出的片段应使用相同标识 |
| `suite` | 字符串 | [配置](../configs/paper.toml)的 `suites` 中的名称，自有视频用 `custom` |
| `video` | 字符串 | 视频文件，或按文件名排序的零填充 `.jpg` 序列所在目录 |
| `question` | 字符串 | 问题正文 |
| `options` | 字符串数组 | 依照选项顺序填写正文，字母由程序分配 |
| `answer` | 字符串 | 单个大写选项字母 |
| `start`、`end` | 数值 | 原片时间轴上的秒数，省略表示整段视频 |
| `fps` | 数值 | 仅帧目录使用，每秒帧数 |
| `subtitles` | 数组 | 每段含 `start`、`end` 和 `text`，时间相对于片段起点 |
| `category` | 字符串 | 任务名称，MLVU 逐任务统计使用此字段 |

例如，一个从原片第 120 秒开始的问题可写为

```json
{"id":"talk-7","video_id":"talk","suite":"custom","video":"video/talk.mp4","start":120,"end":145,"question":"Which day does the speaker mention?","options":["Monday","Tuesday"],"subtitles":[{"start":1.2,"end":2.8,"text":"See you on Tuesday"}],"answer":"B"}
```

此时工具看到的有效时间为 0 至 25 秒。证据中的 1.2 秒对应原片的 121.2 秒。模型输入只含问题、选项、视频时长、技能和工具返回的观察。参考答案与标注中的事件定位信息不进入策略提示。

### 划分与防泄漏

- `train` 只接受 `NExT-QA` 和 `STAR` 两种来源。官方训练池由 `helo prepare` 从两个指定的训练标注文件构建。
- `val` 用于编辑晋级与策略选择。可以提供自己的固定清单，也可以显式运行 `helo split` 按原片预留验证视频。
- `eval` 仅用于最终报告。训练开始前会比较三个集合的 `video_id` 和解析后的视频路径。复制、重编码或重新命名的视频需沿用同一标识。程序不做视频内容指纹比对。
- 多个数据集可能引用同一条网络视频。合并清单前请统一相同原片的标识，冻结划分后再开始实验。

## 评测集转换

安装 `pip install -e '.[benchmarks]'` 后在仓库根目录运行。目录名称可以自行调整。所有命令只转换本地标注，视频需按发布方的许可获取。每次调用写入一个清单，按需在转换后拼接。

### MVBench 与 MLVU

[MVBench](https://github.com/OpenGVLab/Ask-Anything/blob/main/video_chat2/MVBENCH.md) 和 [MLVU](https://github.com/JUNJIE99/MLVU) 的多选任务每个任务一个 JSON 数组。传入该任务的实际媒体根目录和含 `video`、`question`、`candidates`、`answer` 的标注。部分 MVBench 任务有时间边界。帧目录还需显式指定实际 `--fps`。

```bash
python -m helo.benchmarks MVBench --annotations data/mv/json/action_sequence.json \
  --videos data/mv/video/star/Charades_v1_480 --out data/mv-sequence.jsonl
python -m helo.benchmarks MLVU --annotations data/mlvu/json/1_plotQA.json \
  --videos data/mlvu/video/1_plotQA --out data/mlvu-plot.jsonl
```

每项任务的文件名会写入 `category`。复现实验时合并全部预先选定的多选任务。开放式生成任务不参与这个评分器。

### EgoSchema

[EgoSchema](https://github.com/egoschema/EgoSchema) 提供全量问题和公开子集的答案。给出 `--answers` 时仅导出有答案的子集，省略时导出全部无标签问题，用于 `helo predict`。

```bash
python -m helo.benchmarks EgoSchema --annotations data/ego/questions.json \
  --answers data/ego/subset_answers.json --videos data/ego/videos --out data/ego.jsonl
```

### Video-MME 与 Video-MME-v2

[Video-MME](https://huggingface.co/datasets/lmms-lab/Video-MME) 使用 `videoID.mp4` 和同名 SRT。[Video-MME-v2](https://github.com/MME-Benchmarks/Video-MME-v2) 使用三位视频编号命名的 MP4 和词级 JSONL。两者都可省略 `--subtitles` 关闭字幕来源。保持同一实验的字幕条件一致。v2 的分组指标要求保留每个视频的完整四道问题。

```bash
python -m helo.benchmarks Video-MME --annotations data/mme/test.parquet \
  --videos data/mme/data --subtitles data/mme/subtitle --out data/mme.jsonl
python -m helo.benchmarks Video-MME-v2 --annotations data/mme2/test.parquet \
  --videos data/mme2/videos --subtitles data/mme2/subtitle --out data/mme2.jsonl
```

### LongVideoBench 与 LVBench

[LongVideoBench](https://github.com/longvideobench/LongVideoBench) 的候选项索引从 0 开始。带字幕时按标注的时间偏移对齐片段。测试标注若没有 `correct_choice`，使用 `predict`。[LVBench](https://github.com/zai-org/LVBench) 使用 `video_info.meta.jsonl` 和 `<key>.mp4`。转换器将问题末尾的 `(A)`、`(B)` 等选项拆开。

```bash
python -m helo.benchmarks LongVideoBench --annotations data/long/lvb_val.json \
  --videos data/long/videos --subtitles data/long/subtitles --out data/long.jsonl
python -m helo.benchmarks LVBench --annotations data/lv/video_info.meta.jsonl \
  --videos data/lv/videos --out data/lv.jsonl
```

### 合并与评分

下面是合并两个带标签套件的示例。相同的任务文件只拼接一次。训练使用的 `--eval` 与最终评测的 `--input` 应指向同一份冻结清单。

```bash
cat data/long.jsonl data/lv.jsonl > data/eval.jsonl
helo evaluate --input data/eval.jsonl --bundle runs/helo/selected.json --out runs/report
```

## 指标

| 字段 | 定义 |
| --- | --- |
| `micro.accuracy` | 所有题等权的字母精确匹配率，未作答计错 |
| `suites` | 各套件的准确率、平均证据数、有效引用率、协议违规次数、成本和奖励 |
| `macro_accuracy` | 当前清单各套件逐题准确率的算术平均 |
| `five_suite_mean` | 同时存在 MVBench、Video-MME、LongVideoBench、LVBench、MLVU 时，取这五组的等权均值 |
| `mlvu_m_avg` | MLVU 各多选任务准确率的等权均值，逐任务明细在 `mlvu_task_accuracy` |
| `video_mme_v2_group_score` | 按[发布方的分组规则](https://github.com/MME-Benchmarks/Video-MME-v2/blob/main/evaluation/test_video_mme_v2.py)计算相关性与逻辑依赖得分，归一化至 0–1 |

报告成绩时请注明数据版本、视频覆盖范围、字幕设置和划分。五套件均值只定义聚合方式，无法证明数据与论文的官方协议一致。EgoSchema 和 Video-MME-v2 的结果单独列出。隐藏标签的评测按发布方要求提交预测。
