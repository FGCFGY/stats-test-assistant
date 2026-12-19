#!/usr/bin/env bash
set -euo pipefail

# 部署冒烟测试：只做只读检查，不跑统计计算
# 用法：bash deploy/smoke_test.sh [http://127.0.0.1:8000]

BASE="${1:-http://127.0.0.1:8000}"

echo "[1/4] 健康检查"
curl -fsS "${BASE}/api/health"
echo

echo "[2/4] 示例数据清单"
curl -fsS "${BASE}/api/datasets"
echo

echo "[3/4] 首页"
curl -fsS "${BASE}/" | grep -q "统计慢镜头"
echo "  首页包含品牌名。"

echo "[4/4] 前端静态资源"
ASSET="$(curl -fsS "${BASE}/" | grep -oE '/assets/index-[^"]+\.js' | head -n 1)"
if [ -z "${ASSET}" ]; then
  echo "[ERROR] 没有找到前端 JS 资源；请确认 web/dist 已构建。"
  exit 1
fi
curl -fsS -o /dev/null "${BASE}${ASSET}"
echo "  静态资源可访问：${ASSET}"

echo "[OK] 冒烟测试通过。"
echo "接下来请人工跑一遍：示例数据 → 比较 → 两组均值差异 → 开始计算 → 结果页。"
