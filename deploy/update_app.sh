#!/usr/bin/env bash
set -euo pipefail

# 更新部署：拉代码 → 装依赖 → 构建前端 → 重启服务
# 用法：sudo bash deploy/update_app.sh

APP_DIR="${APP_DIR:-/opt/stats-agent}"
CONDA_DIR="${CONDA_DIR:-/opt/miniforge3}"
SERVICE_NAME="${SERVICE_NAME:-stats-agent}"
PIP_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
NPM_REGISTRY="https://registry.npmmirror.com"

if [ "$(id -u)" -ne 0 ]; then
  echo "[ERROR] 请用 root 运行：sudo bash deploy/update_app.sh"
  exit 1
fi

PYTHON_BIN="${CONDA_DIR}/envs/${SERVICE_NAME}/bin/python"

KEY_FILE="/etc/stats-agent.env"

echo "[1/5] 拉取代码"
git -C "${APP_DIR}" pull --ff-only

echo "[2/5] 安装依赖"
"${PYTHON_BIN}" -m pip install -i "${PIP_INDEX}" -r "${APP_DIR}/deploy/requirements.deploy.txt"

echo "[3/5] 运行测试"
KEY_VALUE="$(grep -E '^DEEPSEEK_API_KEY=' "${KEY_FILE}" | head -n 1 | cut -d= -f2- | tr -d '\r' || true)"
cd "${APP_DIR}"
sudo -u statsagent env DEEPSEEK_API_KEY="${KEY_VALUE}" \
  "${PYTHON_BIN}" -m unittest discover -s tests

echo "[4/5] 构建前端"
cd "${APP_DIR}/web"
npm ci --registry="${NPM_REGISTRY}"
npm run build

echo "[5/5] 重启服务"
chown -R statsagent:statsagent "${APP_DIR}/output" || true
systemctl restart "${SERVICE_NAME}"
sleep 2
curl -fsS "http://127.0.0.1:8000/api/health"
echo
echo "[OK] 更新完成。"
