# IR 2026 现代信息检索大作业

本项目基于课程 `IR2026-BCP-200-v1` 数据完成复杂问题检索、证据问答、Pairwise Learning-to-Rank（LTR）文档重排，以及基于 train-only 教师轨迹的小模型 LoRA 后训练。运行协议为 `ir2026.retrieval.v2`。

最终测试集采用 **BM25＋全文 TF-IDF 混合召回、冻结 Pairwise LTR 重排和阿里百炼 `qwen3.5-flash` 证据问答**。SiliconFlow `Qwen/Qwen3.5-4B`＋RRF 是保留的基线方案，不是最终测试方案。Qwen2.5-1.5B LoRA 用于第二项加分实验的训练前后受控比较，也不是最终测试集所用模型。

## 1. 提交材料与目录

最终提交包包含源代码、配置、实验脚本、文档、LoRA 适配器、五组运行结果和实验报告。目录树如下；`<项目根目录>` 指解压后的项目目录。

```text
<项目根目录>/
├── run.py                         通用批量运行器
├── run_qwen_hybrid.py             Qwen＋混合检索运行入口
├── run_full.py                    统一 Python 入口：运行、汇总、检查和评测
├── run.sh                         统一 Shell 入口：完整运行、续跑和仅检查
├── summarize_run.py               汇总状态、耗时与 Token
├── check_results.py               官方结果检查
├── evaluate.py                    train/dev 评测
├── build_index.py                 构建 BM25 片段索引
├── build_hybrid_index.py          构建全文 TF-IDF/可选 LSA 索引
├── requirements.txt               检索与问答依赖
├── requirements-posttraining.txt  本地后训练与推理依赖
├── SPEC.md                        提交格式与运行协议
├── DATA_MANIFEST.json             课程数据版本元信息
├── DATA_USE.md                    数据来源与许可
├── tests/                         单元测试与命令行集成测试
│
├── agent/
│   ├── solution.py                检索、重排、证据与问答主流程
│   ├── retrieval.py               BM25 查询与排名
│   ├── hybrid.py                  全文 TF-IDF/LSA 与加权 RRF
│   ├── rerank.py                  Pairwise LTR 离线/在线共享打分
│   ├── evidence.py                原文片段与连续引用选取
│   ├── answer.py                  模型请求、解析与本地输出归一化
│   └── local_model.py             本地基础模型与 PEFT 适配器推理
│
├── configs/
│   ├── qwen_hybrid_v1.json        SiliconFlow RRF 基线
│   ├── qwen_bailian_ltr_v1.json   最终百炼＋LTR 预设
│   ├── pairwise_ltr_v1_model.json 冻结的 LTR 模型权重
│   ├── lora_v1.json               LoRA 训练配置
│   ├── qwen25_base_ltr_v1.json    本地基础模型 dev 对照
│   └── qwen25_lora_v1.json        本地基础模型＋LoRA dev 对照
│
├── experiments/
│   ├── build_rerank_features.py   构造无标签候选特征
│   ├── train_pairwise_ltr.py      train-only Pairwise LTR 训练与消融
│   ├── build_sft_data.py          从 train 教师轨迹构造 SFT 数据
│   ├── train_lora.py              本地 LoRA 训练
│   ├── compare_posttraining.py    训练前后结果比较
│   ├── sft_teacher_v1_stats.json  SFT 数据统计
│   ├── lora_v1_training_record.json
│   └── sft_dev_comparison_v1.json
│
├── adapters/
│   └── qwen25_lora_v1/
│       ├── adapter_config.json
│       └── adapter_model.safetensors
│
├── docs/
│   ├── EXPERIMENTS.md             历史实验、候选池诊断与 LTR 复现
│   └── POSTTRAINING.md            后训练数据、训练与 dev 对照
│
├── output/
│   ├── qwen_bailian_ltr_v1_test/  冻结的最终 test 结果
│   │   ├── results.jsonl          50 题
│   │   ├── questions.jsonl
│   │   ├── run_info.json
│   │   ├── run_summary.json
│   │   └── traces/                50 份逐题日志
│   ├── qwen_bailian_ltr_v1_dev/   百炼＋LTR dev 50 题及评测
│   ├── qwen25_base_ltr_v1_dev/    后训练前 dev 50 题及评测
│   ├── qwen25_lora_v1_dev/        后训练后 dev 50 题及评测
│   └── qwen_bailian_ltr_v1_train_teacher/
│                                  train 教师轨迹 100 题及评测
│
└── 现代信息检索大作业报告_何智邻_黄钰乔_程启哲_丁一凡_杨偲哲_吴亚晨.pdf
```

Git 仓库用于保存代码、配置、文档、小型实验统计和 LoRA 适配器；最终提交包在此基础上增加上述 `output/` 运行记录和报告 PDF。历史实验目录没有全部放入提交包，历史结果汇总见 `docs/EXPERIMENTS.md`。

## 2. 不随包提交的外部文件

以下内容需要复现时由课程包或本地环境提供，不应重复打包：

```text
corpus/                         课程原始语料
datas/                          课程问题与 train/dev 标签
index/                          可重建的本地索引
models/                         本地基础模型
.env                            个人 API 配置
output/sft_teacher_v1/          含大量原文片段的可重建 SFT 数据
```

运行官方检查前，先将课程提供的 `corpus/` 和 `datas/` 放到项目根目录。`DATA_MANIFEST.json` 用于核对数据版本，`DATA_USE.md` 说明数据来源与许可。测试标签由教师保管，提交包不包含测试标签，也不应计算或编造 test 指标。

## 3. 环境、测试与索引

检索与问答流程使用 Python 3.12+。在项目根目录执行：

```bash
python3 -m pip install -r requirements.txt
python3 verify_data.py --full
python3 -m unittest discover -s tests -v
python3 build_index.py
python3 build_hybrid_index.py
```

索引写入：

```text
index/passages.sqlite3
index/hybrid.npz
```

索引只读取本地语料，不读取问题标签；语料指纹一致时可以复用，语料变化后应重建。课程的三题离线示例可另行运行：

```bash
bash run_demo.sh
```

本地后训练还需要安装额外依赖：

```bash
python3 -m pip install -r requirements-posttraining.txt
```

训练记录所用环境为 `torch 2.6.0+cu118`、`transformers 4.49.0`、`peft 0.14.0` 和 `accelerate 1.3.0`；CUDA wheel 应根据本机驱动选择，不必在与原实验不同的机器上强行安装同一 wheel。

## 4. API 配置与安全

最终百炼方案需要 `IR2026_API_KEY` 和与服务地域相符的 OpenAI 兼容地址。北京地域示例：

```bash
read -rsp "IR2026_API_KEY: " IR2026_API_KEY; echo
export IR2026_API_KEY
export IR2026_API_BASE="https://dashscope.aliyuncs.com/compatible-mode/v1"
```

也可以按照 `.env.example` 在未纳入版本管理的 `.env` 中配置。不要在终端、日志、截图或提交包中展示真实密钥。SiliconFlow RRF 基线使用单独的 `SILICONFLOW_API_KEY`。

全量 API 运行可能产生实际费用，应由使用者有意启动。已有冻结结果时只执行检查，不必重新调用模型。

## 5. 检查已提交结果

以下命令只检查现有文件，不重新运行模型：

```bash
# 最终 test：通过统一入口仅检查，不调用模型
bash run.sh --split test \
  --output output/qwen_bailian_ltr_v1_test --check-only

# 百炼＋LTR dev
python3 check_results.py --split dev --submission \
  --run-dir output/qwen_bailian_ltr_v1_dev
python3 evaluate.py --split dev \
  --run-dir output/qwen_bailian_ltr_v1_dev

# 后训练前后的两组 dev
python3 check_results.py --split dev --submission \
  --run-dir output/qwen25_base_ltr_v1_dev
python3 check_results.py --split dev --submission \
  --run-dir output/qwen25_lora_v1_dev
```

`run_summary.json` 汇总状态、耗时和 Token 完整性。任一题 Token 不完整时总量为 `null`，不会误写为 0。test 只进行提交检查和用量汇总，不运行本地 `evaluate.py`。

最终 test 共 50 题，26 题 `ok`、24 题 `no_answer`，无 `error`、`timeout` 或 `budget_exceeded`；输入 553772 Token、输出 2342 Token，50 题用量完整。逐题耗时合计 591.1426 秒，最大单题耗时 17.6193 秒。该结果已经冻结，不根据 test 输出或反馈继续调参。

## 6. 复现最终检索与问答方案

`run.sh` 是统一 Shell 入口，内部调用 `run_full.py`，依次执行批量运行、`summarize_run.py`、官方提交检查；train/dev 还会自动执行 `evaluate.py`。默认使用最终百炼＋LTR 预设运行 dev 50 题，默认输出到 `output/run_sh_dev/`。

输出目录必须不存在或为空，因此复现时请使用新目录，不要覆盖提交包中的冻结结果。

```bash
# 最简完整运行：最终百炼＋LTR dev，输出 output/run_sh_dev
bash run.sh

# SiliconFlow RRF 基线
bash run.sh --split dev \
  --preset configs/qwen_hybrid_v1.json \
  --output output/repro_rrf_dev

# 最终百炼＋Pairwise LTR dev，显式指定输出目录
bash run.sh --split dev \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/repro_qwen_bailian_ltr_v1_dev

# 需要重新生成 test 时，使用新的输出目录
bash run.sh --split test \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/repro_qwen_bailian_ltr_v1_test

# 恢复同一配置的未完成运行
bash run.sh --split dev \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/repro_qwen_bailian_ltr_v1_dev --resume
```

也可以直接使用等效的 Python 入口 `python3 run_full.py --split ... --preset ... --output ...`。`run.sh --help` 查看全部参数；`PYTHON=python3.12 bash run.sh` 可指定解释器。

恢复同一配置的未完成运行时添加 `--resume`。程序会核对问题与配置，跳过无接口错误的已作答和正常弃答记录，重跑失败及未完成题。HTTP 429 最多重试两次；HTTP 401/402/403 会保留错误并停止本轮，避免将账户故障静默记为正常弃答。

主要配置：

- 三组最多 8 个关键词的 OR 查询进行 SQLite FTS5 片段 BM25 召回；
- 全文 TF-IDF 使用 unigram＋bigram、次线性词频和 L2 归一化；
- BM25=0.5、TF-IDF=1.0、LSA=0，RRF 常数为 30；
- 每路最多 100 篇候选，重排后最终返回最多 10 篇不重复文档；
- 最终问答模型为 `qwen3.5-flash`，通过 DashScope 兼容接口调用；
- 正式 LSA 权重为 0，因此最终方案不包含神经语义向量检索。

## 7. 加分项一：train-only Pairwise LTR

候选池诊断表明，dev 上 BM25 与 TF-IDF 前 100 候选并集覆盖 40/50 题的金标文档，而原 RRF 前 10 仅命中 16/50；24 题属于“已召回但未进入前 10”，因此优先改进重排而不是盲目扩展召回。

LTR 只使用 train 100 题的同查询金标/非金标候选对，采用对称特征差样本、无截距 Logistic Regression 和按查询划分的五折交叉验证。冻结配置为 `C=0.001`、11 个特征、随机种子 2026，模型位于 `configs/pairwise_ltr_v1_model.json`。

| 检索方案 | Dev Hit@1 | Dev Hit@5 | Dev Hit@10 | Dev EvidenceRecall@10 |
|---|---:|---:|---:|---:|
| 原加权 RRF | 14% | 24% | 32% | 21.4738% |
| Pairwise LTR full | 12% | 30% | 38% | 22.4738% |

相对原 RRF，逐题结果为 4 胜、1 负、45 平；Hit@1 的回退一并保留，不声称单次 50 题结果具有统计显著性。模型训练与选择未使用 dev/test 标签，dev 仅用于冻结后的评测。

离线训练、候选池构造、消融和复现命令见 `docs/EXPERIMENTS.md`。在线运行直接使用：

```bash
bash run.sh --split dev \
  --preset configs/qwen_bailian_ltr_v1.json \
  --output output/repro_qwen_bailian_ltr_v1_dev
```

## 8. 加分项二：Qwen2.5-1.5B LoRA 后训练

教师轨迹只来自 train 100 题上的 `qwen3.5-flash`＋冻结 LTR 流水线。数据筛选只读取 train 标签：保留 32 条正确作答和 42 条合理弃答，排除 20 条错误答案及 6 条模糊弃答，最终得到 74 条 SFT 样本。问题和检索片段是输入，唯一监督目标是下一步答案 JSON，工具返回不作为生成目标。

基础模型为 `Qwen/Qwen2.5-1.5B-Instruct`。LoRA 配置为 r=8、alpha=16、dropout=0.05，目标模块包括 Q/K/V/O 与 MLP gate/up/down；可训练参数 9,232,384，约占 0.5945%。已训练适配器位于 `adapters/qwen25_lora_v1/`，权重 SHA256 记录在 `experiments/lora_v1_training_record.json`。

同一基础模型、同一冻结检索流程的 dev 对照如下：

| 指标 | 基础模型 | LoRA v1 |
|---|---:|---:|
| GoldHit@1 / @5 / @10 | 12% / 30% / 38% | 12% / 30% / 38% |
| EvidenceRecall@10 | 22.4738% | 22.4738% |
| AnswerEM | 6% | 14% |
| 作答完成率 | 50% | 92% |
| `ok / no_answer` | 25 / 25 | 46 / 4 |
| 输入 Token | 514842 | 422730 |
| 输出 Token | 2986 | 982 |
| focused fallback | 20 | 1 |

检索指标不变是控制变量成立的预期结果；AnswerEM 只是归一化严格匹配的辅助指标，不等同于语义正确率。dev 只用于训练前后评测，test 未参与教师采集、数据筛选、训练或选参。

### 本地基础模型

本地配置默认从以下路径加载基础模型，该目录不随包提交：

```text
models/Qwen2.5-1.5B-Instruct
```

已提交适配器可以直接配合该基础模型使用。若只复查训练前后结果，无需重新训练；直接检查已有两组 dev 目录即可。

### 重新构造数据与训练

以下命令会生成新文件，复现前应确认输出目录不存在或为空：

```bash
# 由已提交的 train 教师轨迹重新构造 SFT 数据
python3 experiments/build_sft_data.py \
  --run-dir output/qwen_bailian_ltr_v1_train_teacher \
  --output-dir output/sft_teacher_v1

# 本地 LoRA 训练；输出位置由 configs/lora_v1.json 决定
CUDA_VISIBLE_DEVICES=0 python3 experiments/train_lora.py \
  --config configs/lora_v1.json
```

训练生成的新适配器不要覆盖提交包中的冻结适配器。需要使用新适配器评测时，应复制预设并修改其适配器路径。

### 重新比较训练前后表现

```bash
CUDA_VISIBLE_DEVICES=0 bash run.sh --split dev \
  --preset configs/qwen25_base_ltr_v1.json \
  --output output/repro_qwen25_base_ltr_v1_dev

CUDA_VISIBLE_DEVICES=0 bash run.sh --split dev \
  --preset configs/qwen25_lora_v1.json \
  --output output/repro_qwen25_lora_v1_dev

python3 experiments/compare_posttraining.py \
  --baseline output/repro_qwen25_base_ltr_v1_dev \
  --proposed output/repro_qwen25_lora_v1_dev \
  --output output/repro_sft_dev_comparison.json
```

完整数据边界、训练记录和结果分析见 `docs/POSTTRAINING.md`。

## 9. 结果格式与预算

每题在 `results.jsonl` 中保留原始查询 ID，并在 `traces/` 中保存实际检索、重排、证据和模型事件。

- 每题最多 600 秒；
- 模型自主工具交互最多 32 次，单次观测最多 12000 字符；
- 最多 10 篇不重复有序文档；
- 最多 5 段引用，每段 20—1200 Unicode 字符，必须逐字来自原文；
- 合法状态为 `ok`、`no_answer`、`timeout`、`error`、`budget_exceeded`；
- 失败、超时、弃答和空结果均保留在分母中，不得静默漏题。

主指标为 GoldHit@10，同时报告 Hit@1、Hit@5 和 EvidenceRecall@10；AnswerEM 仅作辅助。固定程序控制的检索和文档读取不记为模型自主工具调用，真实模型工具交互不得通过修改事件类型规避预算。

## 10. 报告与历史实验

- 最终实验报告：根目录 `现代信息检索大作业报告_何智邻_黄钰乔_程启哲_丁一凡_杨偲哲_吴亚晨.pdf`；
- 检索基线、候选池诊断、LTR 训练与消融：`docs/EXPERIMENTS.md`；
- 后训练数据、训练配置和训练前后对照：`docs/POSTTRAINING.md`；
- 数据版本与许可：`DATA_MANIFEST.json`、`DATA_USE.md` 和 `licenses/`；
- 提交格式与运行协议：`SPEC.md`。

历史文档中提到的部分 `output/` 路径用于说明实验来源，不表示这些历史目录全部随最终提交包附带。最终包实际附带的运行结果以第 1 节目录树为准。
