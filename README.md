# IR 2026：混合检索、证据问答与小模型后训练

基于 `IR2026-BCP-200-v1` 数据集实现的复杂问题检索与证据问答系统，运行协议为 `ir2026.retrieval.v2`。

主要功能：

- SQLite FTS5 片段 BM25 与全文 TF-IDF 混合召回；
- 加权 Reciprocal Rank Fusion（RRF）与可选 LSA 消融；
- 基于 train-only Pairwise Learning-to-Rank（LTR）的候选文档重排；
- 使用远程大模型或本地 Qwen 模型生成答案与原文引用；
- 基于教师轨迹的 Qwen2.5-1.5B LoRA 后训练；
- 批量运行、断点续跑、结果检查、指标评测和逐题日志。

默认运行配置为 **BM25＋全文 TF-IDF 混合召回、Pairwise LTR 重排和阿里百炼 `qwen3.5-flash` 证据问答**。

## 项目结构

```text
.
├── agent/                         检索、重排、证据与问答实现
│   ├── solution.py                单题处理主流程
│   ├── retrieval.py               BM25 查询与排名
│   ├── hybrid.py                  全文 TF-IDF/LSA 与加权 RRF
│   ├── rerank.py                  Pairwise LTR 打分与模型加载
│   ├── evidence.py                原文片段与连续引用选取
│   ├── answer.py                  模型请求、解析与格式归一化
│   └── local_model.py             本地模型与 PEFT 适配器推理
├── configs/                       检索、问答、LTR 与 LoRA 配置
├── experiments/                   特征构造、训练与实验比较脚本
├── adapters/qwen25_lora_v1/        Qwen2.5-1.5B LoRA 适配器
├── docs/                          实验与后训练文档
├── tests/                         单元测试与命令行集成测试
├── run.sh                         统一 Shell 入口
├── run_full.py                    运行、汇总、检查和评测入口
├── run_qwen_hybrid.py             Qwen＋混合检索运行入口
├── run.py                         通用批量运行器
├── summarize_run.py               状态、耗时与 Token 汇总
├── check_results.py               结果格式与日志检查
├── evaluate.py                    train/dev 指标评测
├── build_index.py                 BM25 片段索引构建
├── build_hybrid_index.py          全文混合索引构建
├── requirements.txt               检索与问答依赖
└── requirements-posttraining.txt  后训练与本地推理依赖
```

## 环境准备

### Python 与依赖

检索和问答流程需要 Python 3.12+：

```bash
python3 -m pip install -r requirements.txt
```

本地训练和 Qwen2.5 推理还需要：

```bash
python3 -m pip install -r requirements-posttraining.txt
```

实验记录使用的后训练环境为 `torch 2.6.0+cu118`、`transformers 4.49.0`、`peft 0.14.0` 和 `accelerate 1.3.0`。PyTorch CUDA wheel 应根据本机驱动选择。

### 数据目录

将课程数据放在项目根目录：

```text
corpus/
├── docs/
└── documents.jsonl

datas/
├── train.jsonl
├── train_labels.jsonl
├── dev.jsonl
├── dev_labels.jsonl
└── test.jsonl
```

检查数据版本与完整性：

```bash
python3 verify_data.py --full
```

数据版本元信息见 `DATA_MANIFEST.json`，数据来源与许可见 `DATA_USE.md`。

### 构建索引

```bash
python3 build_index.py
python3 build_hybrid_index.py
```

生成：

```text
index/passages.sqlite3
index/hybrid.npz
```

索引只读取本地语料，不读取问题标签。语料指纹一致时可以复用索引；语料变化后需要重建。

## 快速开始

### 配置模型服务

百炼配置使用 `IR2026_API_KEY` 和与账号地域相符的 OpenAI 兼容地址。北京地域示例：

```bash
read -rsp "IR2026_API_KEY: " IR2026_API_KEY; echo
export IR2026_API_KEY
export IR2026_API_BASE="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

也可以按照 `.env.example` 在项目根目录的 `.env` 中配置。SiliconFlow 基线使用 `SILICONFLOW_API_KEY`。远程模型调用可能产生费用。

### 运行完整 dev 流程

```bash
bash run.sh
```

默认使用 `configs/qwen_bailian_ltr_v1.json`，输出到 `output/run_sh_dev/`，依次完成：

1. 运行全部 dev 问题；
2. 生成 `run_summary.json`；
3. 检查结果、预算与日志；
4. 计算 train/dev 评测指标。

显式指定配置和输出目录：

```bash
bash run.sh --split dev \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/my_ltr_dev
```

运行 SiliconFlow RRF 基线：

```bash
bash run.sh --split dev \
  --preset configs/qwen_hybrid_v1.json \
  --output output/my_rrf_dev
```

运行 test：

```bash
bash run.sh --split test \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/my_ltr_test
```

test 标签不在本地数据中，因此 test 流程只生成结果、汇总用量并执行格式检查，不计算本地指标。

### 断点续跑

使用与原运行相同的配置和输出目录：

```bash
bash run.sh --split dev \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/my_ltr_dev \
  --resume
```

续跑时会核对问题与配置，复用正常完成的记录，并重跑失败或未完成的题目。

### 仅检查已有结果

```bash
bash run.sh --split dev \
  --output output/my_ltr_dev \
  --check-only
```

该模式只调用 `check_results.py`，不会请求模型或重新评分。

### 命令参数

```text
--split train|dev|test  数据划分，默认 dev
--preset PATH          运行配置，默认 configs/qwen_bailian_ltr_v1.json
--output PATH          输出目录，默认 output/run_sh_<split>
--resume               断点续跑
--check-only           仅检查已有结果
-h, --help             显示帮助
```

输出目录应不存在或为空。也可以直接使用等效的 Python 入口：

```bash
python3 run_full.py --split dev \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/my_ltr_dev
```

通过 `PYTHON=python3.12 bash run.sh` 可以指定 Python 解释器。

## 检索与问答方法

默认流水线为：

```text
问题
  → 三组关键词的片段 BM25 召回
  → 全问题的全文 TF-IDF 召回
  → 加权 RRF 候选融合
  → Pairwise LTR 候选重排
  → 原文证据定位
  → 模型生成答案与证据编号
  → 引用原文对齐与结果检查
```

主要参数：

| 参数 | 默认值 |
|---|---:|
| BM25 权重 | 0.5 |
| TF-IDF 权重 | 1.0 |
| LSA 权重 | 0 |
| RRF 常数 | 30 |
| 每路候选数 | 100 |
| 最终文档数 | 最多 10 篇 |
| LTR 特征数 | 11 |
| LTR Logistic Regression C | 0.001 |
| 随机种子 | 2026 |

TF-IDF 使用 unigram＋bigram、次线性词频和 L2 归一化。LSA 仅用于可选消融，默认权重为 0，不参与正式推理。

## Pairwise LTR 训练与评测

LTR 使用 train 中同一查询的金标候选与非金标候选构造对称 Pairwise 特征差样本，训练无截距 Logistic Regression。交叉验证按查询划分，同一查询的样本不会分到不同折。

相关文件：

```text
experiments/build_rerank_features.py
experiments/train_pairwise_ltr.py
agent/rerank.py
configs/pairwise_ltr_v1_model.json
```

离线训练与消融：

```bash
python3 benchmark_hybrid.py --split train \
  --output output/ltr_train_candidates
python3 benchmark_hybrid.py --split dev \
  --output output/ltr_dev_candidates

python3 experiments/build_rerank_features.py --split train \
  --rankings output/ltr_train_candidates/rankings.jsonl \
  --output output/ltr_train_features
python3 experiments/build_rerank_features.py --split dev \
  --rankings output/ltr_dev_candidates/rankings.jsonl \
  --output output/ltr_dev_features

python3 experiments/train_pairwise_ltr.py \
  --train-features output/ltr_train_features/features.jsonl \
  --dev-features output/ltr_dev_features/features.jsonl \
  --output output/pairwise_ltr
```

更多候选池诊断、权重搜索和消融说明见 `docs/EXPERIMENTS.md`。

## 本地 Qwen2.5 与 LoRA 后训练

### 基础模型与适配器

本地配置默认从以下目录加载 `Qwen/Qwen2.5-1.5B-Instruct`：

```text
models/Qwen2.5-1.5B-Instruct
```

可以使用 Hugging Face CLI 下载：

```bash
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
  --local-dir models/Qwen2.5-1.5B-Instruct
```

已有 LoRA 适配器位于：

```text
adapters/qwen25_lora_v1/
├── adapter_config.json
└── adapter_model.safetensors
```

训练与推理使用 BF16、完整序列 SDPA、显式 attention mask 和确定性解码。本地答案输出经过统一的 JSON 格式归一化。

### 教师轨迹与 SFT 数据

教师轨迹由 train 问题、固定检索流程和教师模型生成。若需要重新采集：

```bash
bash run.sh --split train \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/qwen_bailian_ltr_v1_train_teacher
```

从教师轨迹构造 SFT 数据：

```bash
python3 experiments/build_sft_data.py \
  --run-dir output/qwen_bailian_ltr_v1_train_teacher \
  --output-dir output/sft_teacher_v1
```

数据构造脚本只读取 train 问题和 train 标签。问题与检索片段作为输入，下一步答案 JSON 作为监督目标，工具返回不作为生成目标。

### LoRA 训练

```bash
CUDA_VISIBLE_DEVICES=0 python3 experiments/train_lora.py \
  --config configs/lora_v1.json
```

默认配置：

| 参数 | 值 |
|---|---:|
| 最大序列长度 | 10752 |
| Epochs | 3 |
| 学习率 | 1e-4 |
| Micro batch size | 1 |
| 梯度累积 | 4 |
| LoRA rank | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| 随机种子 | 2026 |

目标模块为 Q/K/V/O 与 MLP gate/up/down，训练输出位置由 `configs/lora_v1.json` 中的 `output_dir` 决定。使用其他适配器进行推理时，可复制本地评测预设并修改适配器路径。

### 训练前后对照

基础模型：

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh --split dev \
  --preset configs/qwen25_base_ltr_v1.json \
  --output output/my_qwen25_base_dev
```

基础模型＋LoRA：

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh --split dev \
  --preset configs/qwen25_lora_v1.json \
  --output output/my_qwen25_lora_dev
```

汇总比较：

```bash
python3 experiments/compare_posttraining.py \
  --baseline output/my_qwen25_base_dev \
  --proposed output/my_qwen25_lora_dev \
  --output output/my_sft_comparison.json
```

详细数据筛选、训练记录与对照结果见 `docs/POSTTRAINING.md`。

## 输出、检查与评测

每次运行生成：

```text
<output>/
├── questions.jsonl       本次运行的问题
├── results.jsonl         每题答案、文档排序、证据与用量
├── run_info.json         配置、模型、协议与预算
├── run_summary.json      状态、耗时与 Token 汇总
├── traces/               每题实际检索和问答事件
├── metrics.json          train/dev 评测汇总
└── per_query.csv         train/dev 逐题指标
```

test 不生成 `metrics.json` 和 `per_query.csv`。

### 已有实验结果目录

本次实验结果使用以下目录。每个目录均包含 `results.jsonl`、`run_info.json`、`run_summary.json` 和 `traces/`；train/dev 目录还包含评测结果。

| 目录 | 数据划分 | 内容 |
|---|---|---|
| `output/qwen_bailian_ltr_v1_test/` | test，50 题 | 百炼＋Pairwise LTR 最终测试运行 |
| `output/qwen_bailian_ltr_v1_dev/` | dev，50 题 | 百炼＋Pairwise LTR 验证集运行与评测 |
| `output/qwen25_base_ltr_v1_dev/` | dev，50 题 | Qwen2.5-1.5B 基座模型对照 |
| `output/qwen25_lora_v1_dev/` | dev，50 题 | Qwen2.5-1.5B＋LoRA 对照 |
| `output/qwen_bailian_ltr_v1_train_teacher/` | train，100 题 | 教师轨迹与 SFT 数据来源 |

最终 test 的主要文件路径为：

```text
output/qwen_bailian_ltr_v1_test/results.jsonl
output/qwen_bailian_ltr_v1_test/run_info.json
output/qwen_bailian_ltr_v1_test/run_summary.json
output/qwen_bailian_ltr_v1_test/traces/
```

手动检查与评测：

```bash
python3 check_results.py --split dev --submission \
  --run-dir output/my_ltr_dev
python3 evaluate.py --split dev \
  --run-dir output/my_ltr_dev
```

主要指标为 GoldHit@10，同时输出 Hit@1、Hit@5、EvidenceRecall@10 和辅助指标 AnswerEM。失败、超时、弃答和空结果均保留在分母中。

运行协议的主要限制：

- 每题最多 600 秒；
- 模型自主工具交互最多 32 次，单次观测最多 12000 字符；
- 最多 10 篇不重复有序文档；
- 最多 5 段引用，每段 20—1200 Unicode 字符；
- 状态包括 `ok`、`no_answer`、`timeout`、`error`、`budget_exceeded`。

完整字段定义见 `SPEC.md`。

## 开发检查

```bash
bash -n run.sh
python3 -m unittest discover -s tests -v
```

运行课程提供的三题离线示例：

```bash
bash run_demo.sh
```

## 实验结果摘要

### Pairwise LTR

| 检索方案 | Dev Hit@1 | Dev Hit@5 | Dev Hit@10 | Dev EvidenceRecall@10 |
|---|---:|---:|---:|---:|
| 加权 RRF | 14% | 24% | 32% | 21.4738% |
| Pairwise LTR full | 12% | 30% | 38% | 22.4738% |

### Qwen2.5-1.5B 后训练

| 指标 | 基础模型 | LoRA v1 |
|---|---:|---:|
| GoldHit@10 | 38% | 38% |
| EvidenceRecall@10 | 22.4738% | 22.4738% |
| AnswerEM | 6% | 14% |
| 作答完成率 | 50% | 92% |
| 输入 Token | 514842 | 422730 |
| 输出 Token | 2986 | 982 |

以上为固定配置下的 dev 实验结果。AnswerEM 是归一化精确匹配指标，不等同于语义正确率。

## 文档

- `SPEC.md`：运行协议与结果字段；
- `docs/EXPERIMENTS.md`：检索基线、权重搜索、候选池诊断与 LTR 实验；
- `docs/POSTTRAINING.md`：教师轨迹、SFT 数据、LoRA 训练和训练前后对照；
- `DATA_MANIFEST.json`：数据版本元信息；
- `DATA_USE.md`：数据来源与使用说明；
- `licenses/`：相关许可文本。
