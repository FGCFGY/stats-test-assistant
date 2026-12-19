#!/usr/bin/env bash
set -euo pipefail

# 统计慢镜头 · 国内轻量云一键安装脚本
# 适用：Ubuntu 22.04 / 24.04，全新服务器，root 运行
# 用法：
#   sudo bash deploy/setup_server.sh
# 可选环境变量：
#   REPO_URL=... APP_DIR=... PYTHON_VERSION=3.14 NODE_VERSION=v22.24.0

REPO_URL="${REPO_URL:-https://github.com/FGCFGY/stats-test-assistant.git}"
APP_DIR="${APP_DIR:-/opt/stats-agent}"
ENV_FILE="${ENV_FILE:-/etc/stats-agent.env}"
PYTHON_VERSION="${PYTHON_VERSION:-3.14}"
NODE_VERSION="${NODE_VERSION:-v22.24.0}"
CONDA_DIR="${CONDA_DIR:-/opt/miniforge3}"
SERVICE_NAME="${SERVICE_NAME:-stats-agent}"
RUN_USER="${RUN_USER:-statsagent}"
PIP_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
NPM_REGISTRY="https://registry.npmmirror.com"
CONDA_CHANNEL="https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge"

if [ "$(id -u)" -ne 0 ]; then
  echo "[ERROR] 请用 root 运行：sudo bash deploy/setup_server.sh"
  exit 1
fi

if [ ! -f /etc/os-release ]; then
  echo "[ERROR] 无法识别系统；请使用 Ubuntu 22.04 / 24.04。"
  exit 1
fi
. /etc/os-release
if [ "${ID:-}" != "ubuntu" ]; then
  echo "[ERROR] 当前系统是 ${ID:-unknown}；脚本只支持 Ubuntu 22.04 / 24.04。"
  exit 1
fi

echo "[1/9] 安装系统依赖"
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y --no-install-recommends \
  ca-certificates curl wget git nginx xz-utils bzip2 libgomp1 sudo

echo "[2/9] 安装 Miniforge 与 Python ${PYTHON_VERSION}"
if [ ! -x "${CONDA_DIR}/bin/conda" ]; then
  wget -q -O /tmp/miniforge.sh \
    "https://mirrors.tuna.tsinghua.edu.cn/github-release/conda-forge/miniforge/LatestRelease/Miniforge3-Linux-x86_64.sh"
  bash /tmp/miniforge.sh -b -p "${CONDA_DIR}"
fi

PYTHON_BIN="${CONDA_DIR}/envs/${SERVICE_NAME}/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
  created=0
  for ver in "${PYTHON_VERSION}" 3.13 3.12; do
    echo "  尝试创建 Python ${ver} 环境…"
    if "${CONDA_DIR}/bin/conda" create -y -n "${SERVICE_NAME}" -c "${CONDA_CHANNEL}" "python=${ver}" pip; then
      created=1
      break
    fi
  done
  if [ "${created}" -ne 1 ]; then
    echo "[ERROR] conda 环境创建失败；请检查网络，或手动安装 Python 3.12+。"
    exit 1
  fi
fi

echo "[3/9] 安装 Node.js ${NODE_VERSION}"
if ! command -v node >/dev/null 2>&1 || [ "$(node -v)" != "${NODE_VERSION}" ]; then
  wget -q -O /tmp/node.tar.xz \
    "https://npmmirror.com/mirrors/node/${NODE_VERSION}/node-${NODE_VERSION}-linux-x64.tar.xz"
  tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1
fi
export PATH="/usr/local/bin:${PATH}"

echo "[4/9] 获取代码"
if [ -d "${APP_DIR}/.git" ]; then
  git -C "${APP_DIR}" pull --ff-only
elif [ -e "${APP_DIR}" ]; then
  echo "[ERROR] ${APP_DIR} 已存在但不是 git 仓库；请换一个 APP_DIR，或先手动处理。"
  exit 1
else
  git clone --depth 1 "${REPO_URL}" "${APP_DIR}"
fi

echo "[5/9] 安装 Python 依赖"
"${PYTHON_BIN}" -m pip install --upgrade pip -i "${PIP_INDEX}"
if ! "${PYTHON_BIN}" -m pip install -i "${PIP_INDEX}" -r "${APP_DIR}/deploy/requirements.deploy.txt"; then
  echo "[WARN] 锁定版本安装失败，回退到 requirements.txt + requirements-api.txt"
  "${PYTHON_BIN}" -m pip install -i "${PIP_INDEX}" \
    -r "${APP_DIR}/requirements.txt" -r "${APP_DIR}/requirements-api.txt"
fi

echo "[6/9] 构建前端"
cd "${APP_DIR}/web"
if ! npm ci --registry="${NPM_REGISTRY}"; then
  echo "[WARN] npm ci 失败，回退到 npm install"
  npm install --registry="${NPM_REGISTRY}"
fi
npm run build
cd "${APP_DIR}"

echo "[7/9] 创建运行用户与目录"
if ! id -u "${RUN_USER}" >/dev/null 2>&1; then
  useradd --create-home --shell /bin/bash "${RUN_USER}"
fi
mkdir -p "${APP_DIR}/output"
chown -R "${RUN_USER}:${RUN_USER}" "${APP_DIR}"

echo "[8/9] 配置 Key 并运行测试"
if [ ! -f "${ENV_FILE}" ]; then
  echo "请输入 DEEPSEEK_API_KEY（输入不回显，只写入 ${ENV_FILE}）："
  read -rsp "DEEPSEEK_API_KEY: " DEEPSEEK_API_KEY
  echo
  if [ -z "${DEEPSEEK_API_KEY}" ]; then
    echo "[ERROR] Key 不能为空；核心流程需要模型配置。"
    exit 1
  fi
  umask 077
  printf 'DEEPSEEK_API_KEY=%s\n' "${DEEPSEEK_API_KEY}" > "${ENV_FILE}"
fi
chmod 600 "${ENV_FILE}"
chown root:root "${ENV_FILE}"

KEY_VALUE="$(grep -E '^DEEPSEEK_API_KEY=' "${ENV_FILE}" | head -n 1 | cut -d= -f2- | tr -d '\r' || true)"
if [ -z "${KEY_VALUE}" ]; then
  echo "[ERROR] ${ENV_FILE} 里没有有效的 DEEPSEEK_API_KEY。"
  exit 1
fi
echo "  运行 378 个后端测试…"
cd "${APP_DIR}"
sudo -u "${RUN_USER}" env DEEPSEEK_API_KEY="${KEY_VALUE}" \
  "${PYTHON_BIN}" -m unittest discover -s tests
echo "  测试通过。"

echo "[9/9] 安装 systemd 与 Nginx"
sed -e "s#__APP_DIR__#${APP_DIR}#g" -e "s#__PYTHON_BIN__#${PYTHON_BIN}#g" \
  "${APP_DIR}/deploy/stats-agent.service" > "/etc/systemd/system/${SERVICE_NAME}.service"
systemctl daemon-reload
systemctl enable "${SERVICE_NAME}"
systemctl restart "${SERVICE_NAME}"

install -m 644 "${APP_DIR}/deploy/nginx_stats_agent.conf" "/etc/nginx/sites-available/${SERVICE_NAME}"
ln -sf "/etc/nginx/sites-available/${SERVICE_NAME}" "/etc/nginx/sites-enabled/${SERVICE_NAME}"
if [ -e /etc/nginx/sites-enabled/default ]; then
  mv /etc/nginx/sites-enabled/default /etc/nginx/default.disabled.site
fi
nginx -t
systemctl reload nginx

for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:8000/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
curl -fsS "http://127.0.0.1:8000/api/health"
echo

PUBLIC_IP="$(curl -fsS --max-time 5 https://ifconfig.me 2>/dev/null || true)"
echo "[OK] 部署完成。"
if [ -n "${PUBLIC_IP}" ]; then
  echo "公开地址：http://${PUBLIC_IP}/ 或 http://${PUBLIC_IP}:8080/"
else
  echo "公开地址：http://<服务器公网IP>/ 或 http://<服务器公网IP>:8080/"
fi
echo "服务状态：systemctl status ${SERVICE_NAME}"
echo "服务日志：journalctl -u ${SERVICE_NAME} -f"
