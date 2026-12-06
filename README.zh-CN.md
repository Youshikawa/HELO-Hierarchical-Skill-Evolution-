# HELO · 长视频问答的分层技能演化

[English](README.md) · [数据准备](docs/data.md) · [训练细节与复现边界](docs/method.md) · [默认配置](configs/paper.toml)

HELO 让视频问答模型先找证据，再解释证据，最后选择答案。每个回答都可以追溯到工具调用、视频时间和证据编号。这个仓库实现了论文 *Hierarchical Skill Evolution for Long-Video Understanding through Library and Policy Optimization* 的多选问答流程，包括 **HSSO 技能库优化**、**HPO 策略训练**和两者交替执行的调度器。

| 你想做什么 | 从哪里开始 |
| --- | --- |
| 在自己的视频上问一道选择题 | [单模型推理](#单模型推理) |
| 一次处理多段视频，查看证据和准确率 | [批量预测与评测](#批量预测与评测) |
| 从官方训练标注开始训练 | [准备数据](#准备数据) → [运行训练](#运行训练) |
| 复用训练选出的权重和技能库 | [读取训练产物](#读取训练产物) |
| 核对奖励、失败归因和模型选择 | [算法与实现对照](docs/method.md) |

**复现范围**　仓库提供可运行的算法实现、初始技能库、实验配置和测试。基础权重来自 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)。论文使用的起始技能文件、裁判提示词、精确划分和最终权重没有随稿件提供。相应的重建选择见[复现说明](docs/method.md#implementation-choices)。仓库没有发布经过完整训练的模型或独立复测的榜单成绩。

## 安装

推荐在 Linux、Python 3.12 和支持 BF16 的 NVIDIA GPU 上运行。以下命令从仓库根目录执行。FFmpeg 需要在 `PATH` 中，语音识别会调用它。

```bash
git clone https://github.com/Youshikawa/HELO-Hierarchical-Skill-Evolution-.git HELO
cd HELO
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[benchmarks,dev]'
helo --help
```

首次加载时，Transformers 会下载模型。使用本地权重时，在 [configs/paper.toml](configs/paper.toml) 中把顶层 `model` 改为模型目录的绝对路径。训练和推理均可显式传入 `--config 路径` 或 `--device cpu`。CPU 使用 FP32，运行 9B 模型需要较大内存。

## 单模型推理

生成一个 4 秒视频。画面中的方块由红变蓝，参考答案为 B。这个示例只用 [本地视觉技能库](examples/frames.json)，不依赖裁判服务。

```bash
python examples/prepare_demo.py
helo ask --library examples/frames.json \
  --video data/demo/square.mp4 \
  --question "What color is the square at the end?" \
  --options Red Blue Green Yellow
```

换成自己的文件即可提问。选项按输入顺序对应 A、B、C 等字母。含空格的选项用引号包住。示例的预期答案用于人工检查，模型实际生成的动作和答案由运行结果决定。

| 输出字段 | 如何阅读 |
| --- | --- |
| `answer`、`citations` | 已通过证据门控的选项字母和证据 ID。步数用尽仍未通过时为 `null` 和空列表 |
| `ledger` | 每条证据的模态、片段内秒数、实际帧时间、区域、内容和置信度 |
| `steps`、`opened` | 助手动作、工具返回值、打开的技能及顺序 |
| `violations` | 提前提交、无效技能、重复调用等协议违规 |
| `frames`、`inputs`、`outputs` | 实际检查的帧数和各轮累计输入、输出 token 数 |

## 完整工具与固定裁判

完整技能库支持抽帧、连续短片段、裁剪、字幕、ASR、OCR、事件定位、时间定位和区域定位。OCR 与定位工具、失败裁判和技能编辑器共用一个**固定权重的多模态服务**。训练过程中只有策略进程更新权重。服务会接收所需的提示、视频帧和训练诊断信息，请将地址配置到有权处理这些数据的设备上。

在独立 Python 环境和独立 GPU 上启动支持 Qwen3.5 与 [JSON 约束输出](https://docs.vllm.ai/en/latest/features/structured_outputs/)的 vLLM。下面以本机端口 8000 为例。

```bash
python3.12 -m venv .venv-judge
.venv-judge/bin/pip install vllm
CUDA_VISIBLE_DEVICES=0 .venv-judge/bin/vllm serve Qwen/Qwen3.5-9B \
  --host 127.0.0.1 --port 8000 --max-model-len 65536 \
  --limit-mm-per-prompt '{"image":160,"video":0}'
```

在另一个终端激活策略环境。下面的命令将推理进程放在另一块卡上。

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=1 helo ask --video data/demo/square.mp4 \
  --question "What color is the square at the end?" --options Red Blue Green Yellow
```

跨机器部署时，把配置中的 `services.url` 指向固定服务的 `/v1/chat/completions`，并保持 `services.model` 与服务名一致。ASR 按需加载 [Whisper Small](https://huggingface.co/openai/whisper-small)，默认使用 CPU。服务或解码器报错时进程直接报错。不会重试、补答案、切换模型或跳过样本。

## 准备数据

每行 JSON 表示一个问题。视频相对路径以清单所在目录为基准。带标签的最小示例可直接查看 `data/demo/qa.jsonl`。

```json
{"id":"square-color","video_id":"demo/square","suite":"custom","video":"square.mp4","question":"What color is the square at the end?","options":["Red","Blue","Green","Yellow"],"answer":"B"}
```

下载 [NExT-QA](https://github.com/doc-doc/NExT-QA) 和 [STAR](https://github.com/csbobby/STAR_Benchmark) 官方训练标注及视频，按[目录说明](docs/data.md)放置。以下命令合并两个训练集，再按视频留出 5% 作本地验证。这个比例是示例选择。有现成的独立验证清单时，直接使用它和完整的训练池。

```bash
helo prepare --nextqa data/nextqa --next-videos data/NExTVideo \
  --star data/star --star-videos data/Charades_v1_480 --out data/pool.jsonl
helo split --input data/pool.jsonl --fraction 0.05 --seed 42 \
  --train data/train.jsonl --val data/val.jsonl
```

另外准备一份视频互斥的 `data/eval.jsonl`。[七个评测集的转换命令](docs/data.md#benchmark-conversion)包括标注、字幕和帧目录的用法。训练只用这份清单检查划分并记录文件摘要。最终评分要单独运行 `helo evaluate`。

## 运行训练

在所有策略进程均可访问固定服务和同一文件系统的环境中运行。输出目录须为新目录。默认配置执行三轮，每轮先优化技能库，再固定技能库训练语言参数。论文报告的训练规模为 16 张 H20，约一周。本实现的吞吐和显存占用取决于视频、模型服务和设备。

```bash
torchrun --standalone --nproc-per-node=16 -m helo train \
  --mode joint --config configs/paper.toml --library configs/library.json \
  --train data/train.jsonl --val data/val.jsonl --eval data/eval.jsonl \
  --out runs/helo
```

16 个策略进程各占一张 GPU，以上命令假设固定服务另有资源。多节点启动、批大小约束和对照实验见[训练说明](docs/method.md#distributed-training)。在单进程下直接使用 `helo train`，需要能容纳完整权重、梯度和优化器状态。

| 训练模式 | 每轮更新 | 适用实验 |
| --- | --- | --- |
| `--mode hsso` | 固定策略，编辑技能，按验证结果剪枝并复测 | 测量技能库优化的收益 |
| `--mode hpo` | 固定输入库，更新语言参数，验证并选择权重 | 静态库或已有技能库上的策略训练 |
| `--mode joint` | HSSO 后重新采样，再执行 HPO | 论文的交替训练流程 |

### 读取训练产物

**推理时使用 `runs/helo/selected.json`。** 它记录了最后一轮选中的权重和技能库。加载时同时读取实验目录中的 `config.json`，可用 `--config` 显式指定另一份配置。如果一轮模型更新没有改善验证准确率，选中的模型会保持不变。使用同一目录下的 `block-1.json` 等文件可以评测指定轮次。移动实验时保留整个目录结构。

```text
runs/helo/
├── config.json              # 本次实验配置
├── inputs.json              # 三份数据清单的 SHA-256
├── initial-library.json
├── selected.json            # 当前选中的权重与技能库
├── block-1.json
└── block-1/
    ├── traces-0.jsonl       # HSSO 轨迹、诊断和引用
    ├── lessons.jsonl        # 失败与成功配对、编辑审核
    ├── edits.json           # 候选技能改动
    ├── gate.json            # 逐项贡献、回归数和晋级结果
    ├── library.json         # 本轮确定的技能库
    ├── groups-0.jsonl       # HPO 新轨迹、奖励和逐步优势
    ├── updates.jsonl        # 损失、token 数和梯度范数
    └── selection.json       # 验证指标、完整性告警和选中步骤
```

只有刷新最佳合格验证分数的权重才会另存为 `policy-<step>/`。轨迹按进程分文件保存以供审计，切换优化阶段时重新采样。

## 批量预测与评测

无标签清单可省略 `answer`。以下两条命令分别用于提交预测和本地评分。使用初始模型时，去掉 `--bundle` 即可。使用精简视觉示例时，将其换为 `--library examples/frames.json`。

```bash
helo predict --bundle runs/helo/selected.json \
  --input data/eval.jsonl --out runs/predictions

helo evaluate --bundle runs/helo/selected.json \
  --input data/eval.jsonl --out runs/report
```

`predictions.jsonl` 按输入顺序记录答案与证据编号，`traces-*.jsonl` 保留完整轨迹。`evaluate` 还会写入 `metrics.json`，各比率均以 0 到 1 表示。逐题准确率、套件宏平均、五套件均值、MLVU 任务均值和 Video-MME-v2 分组分数的含义见[指标说明](docs/data.md#metrics)。

## 本地验证

下面的测试会生成短视频，创建随机初始化的小型 Qwen3.5，执行图文前向、反向更新、保存和重载。测试无需下载 9B 权重。双进程测试将分片更新与单进程 AdamW 逐参数对比。

```bash
python -m pytest -q
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 \
  --master-port=29831 tests/distributed_step.py
```

要定位一次错误，先查 `steps` 中的首次违规和对应的 `ledger` 条目，再看 [运行环境](helo/runtime.py)、[工具实现](helo/media.py)、[HSSO](helo/hsso.py)、[HPO](helo/hpo.py) 与 [训练调度](helo/schedule.py)。
