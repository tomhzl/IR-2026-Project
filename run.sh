#!/usr/bin/env bash
# 统一运行入口：完整实验、断点续跑，以及已有结果的官方提交检查。
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON:-python3}"
SPLIT="dev"
PRESET="configs/qwen_bailian_ltr_v1.json"
OUTPUT=""
RESUME=0
CHECK_ONLY=0

usage() {
  cat <<'EOF'
用法：
  bash run.sh [选项]

完整运行（默认）：最终百炼＋Pairwise LTR 的 dev 50 题，随后汇总、检查并评测。
  bash run.sh
  bash run.sh --split train --output output/my_train
  bash run.sh --split dev  --output output/my_dev
  bash run.sh --split test --output output/my_test

断点续跑（输出目录必须与首次运行一致）：
  bash run.sh --split dev --output output/my_dev --resume

仅检查已经保存的结果，不调用模型、不重新评测：
  bash run.sh --split test --output output/qwen_bailian_ltr_v1_test --check-only

选项：
  --split train|dev|test  数据划分，默认 dev
  --preset PATH          预设，默认 configs/qwen_bailian_ltr_v1.json
  --output PATH          输出目录；完整运行时默认 output/run_sh_<split>
  --resume               按相同配置断点续跑
  --check-only           只运行官方 check_results.py，必须同时指定 --output
  -h, --help             显示帮助

说明：
  1. 完整运行前，课程 corpus/ 和 datas/ 必须位于项目根目录，并安装依赖、构建索引。
  2. 远程模型运行还需要相应 API 环境变量，可能产生实际费用。
  3. 输出目录必须不存在或为空；复现实验请使用新目录，不要覆盖冻结结果。
  4. test 标签由教师保管，完整 test 流程只做提交检查，不做本地评分。
  5. 可用 PYTHON 指定 Python 解释器，例如 PYTHON=python3.12 bash run.sh。
EOF
}

fail() {
  printf '错误：%s\n' "$1" >&2
  printf '使用 bash run.sh --help 查看用法。\n' >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --split)
      [[ $# -ge 2 ]] || fail "--split 缺少参数"
      SPLIT="$2"
      shift 2
      ;;
    --preset)
      [[ $# -ge 2 ]] || fail "--preset 缺少参数"
      PRESET="$2"
      shift 2
      ;;
    --output)
      [[ $# -ge 2 ]] || fail "--output 缺少参数"
      OUTPUT="$2"
      shift 2
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      fail "未知参数：$1"
      ;;
  esac
done

case "$SPLIT" in
  train|dev|test) ;;
  *) fail "--split 只能是 train、dev 或 test" ;;
esac

command -v "$PYTHON_BIN" >/dev/null 2>&1 || fail "找不到 Python 解释器：$PYTHON_BIN"

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  [[ "$RESUME" -eq 0 ]] || fail "--check-only 不能与 --resume 同时使用"
  [[ -n "$OUTPUT" ]] || fail "--check-only 必须同时指定已有结果的 --output"
  [[ -d "$OUTPUT" ]] || fail "结果目录不存在：$OUTPUT"
  exec "$PYTHON_BIN" check_results.py \
    --split "$SPLIT" --submission --run-dir "$OUTPUT"
fi

[[ -f "$PRESET" ]] || fail "预设文件不存在：$PRESET"
if [[ -z "$OUTPUT" ]]; then
  OUTPUT="output/run_sh_${SPLIT}"
fi

COMMAND=(
  "$PYTHON_BIN" run_full.py
  --split "$SPLIT"
  --preset "$PRESET"
  --output "$OUTPUT"
)
if [[ "$RESUME" -eq 1 ]]; then
  COMMAND+=(--resume)
fi

printf '统一入口：split=%s，preset=%s，output=%s\n' "$SPLIT" "$PRESET" "$OUTPUT"
exec "${COMMAND[@]}"
