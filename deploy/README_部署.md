# 国内轻量云部署说明（统计慢镜头）

> 目标：拿到一个公网可访问、评审期稳定的体验地址。
> 路线：国内轻量云 + Ubuntu 24.04 + Nginx + systemd + Miniforge Python 3.14。
> 不使用 Docker，避免国内服务器拉取 Docker Hub 镜像失败。

---

## 1. 买什么

推荐配置：

| 项目 | 建议 |
| --- | --- |
| 厂商 | 阿里云 / 腾讯云 / 华为云轻量应用服务器 |
| 配置 | 2 核 4G（最低 2 核 2G，但 20MB CSV 可能吃紧） |
| 系统 | **Ubuntu 24.04 LTS**（不要选 CentOS / Alibaba Cloud Linux） |
| 磁盘 | 40GB 起 |
| 带宽 | 3Mbps 起 |
| 公网 | 必须分配公网 IP |
| 域名 | 不需要；先用 `http://公网IP` |

购买后，在云控制台的安全组 / 防火墙放行：

- `22/tcp`（SSH）
- `80/tcp`（HTTP）
- `8080/tcp`（80 被云厂商拦截时的备用端口）

> 国内服务器绑域名通常需要 ICP 备案。比赛只要求公开可访问，**先用公网 IP + 端口**，不要为备案拖时间。

---

## 2. 部署前确认

- [ ] 服务器是 Ubuntu 22.04 / 24.04。
- [ ] 安全组已放行 22、80、8080。
- [ ] 你有一个可用的 `DEEPSEEK_API_KEY`（没有 Key 时 prepare 阶段会直接报错）。
- [ ] 仓库是公开的：<https://github.com/FGCFGY/stats-test-assistant>。
- [ ] 不要把 `config.local.json` 上传到服务器；服务器只用环境变量。
- [ ] 不要把服务器密码 / 私钥发给我；所有命令你自己在 SSH 里执行。

---

## 3. 部署步骤

SSH 登录服务器：

```bash
ssh root@<服务器公网IP>
```

拉取仓库（只是为了拿到部署脚本）：

```bash
apt-get update
apt-get install -y git
git clone --depth 1 https://github.com/FGCFGY/stats-test-assistant.git /root/stats-test-assistant
cd /root/stats-test-assistant
```

执行一键安装脚本：

```bash
sudo bash deploy/setup_server.sh
```

脚本会依次做：

1. 安装 Nginx、git、curl、libgomp1 等系统依赖；
2. 从清华镜像安装 Miniforge，创建 Python 3.14 环境（失败自动退 3.13 / 3.12）；
3. 从 npmmirror 安装 Node.js 22；
4. 克隆代码到 `/opt/stats-agent`；
5. 用清华 PyPI 安装锁定版本依赖（失败回退到 `requirements.txt + requirements-api.txt`）；
6. 构建前端 `web/dist`；
7. 创建 `statsagent` 用户与 `output/`；
8. 提示输入 `DEEPSEEK_API_KEY`，写入 `/etc/stats-agent.env`（权限 600），并跑 378 个后端测试；
9. 安装 systemd 服务与 Nginx 反代，启动并做健康检查。

看到 `[OK] 部署完成` 后，打开：

- `http://<服务器公网IP>/`
- 如果 80 被拦截：`http://<服务器公网IP>:8080/`

---

## 4. 上线验收

按顺序手工跑一遍：

- [ ] 首页能打开，品牌「统计慢镜头」正常显示。
- [ ] 点「使用教学演示数据」，能载入示例数据。
- [ ] 比较 → 两组均值差异 → 选变量 → 开始计算 → 结果页完整。
- [ ] 关系卡、比例卡、质量卡各跑一次。
- [ ] 历史记录能打开，能看到分组。
- [ ] 手机 4G 流量下能打开同一个地址。
- [ ] 无痕窗口能打开，确认不是仅自己可见。

自动冒烟（可选）：

```bash
bash /opt/stats-agent/deploy/smoke_test.sh http://127.0.0.1:8000
```

---

## 5. 更新代码

本地改完并推送后，在服务器执行：

```bash
sudo bash /opt/stats-agent/deploy/update_app.sh
```

它会：`git pull --ff-only` → 装依赖 → 重建前端 → 重启服务 → 健康检查。

> 更新不会删除 `output/` 里的历史记录与证据包。

---

## 6. 常用命令

```bash
# 服务状态
systemctl status stats-agent

# 实时日志
journalctl -u stats-agent -f

# 最近 100 行日志
journalctl -u stats-agent -n 100 --no-pager

# Nginx 配置检查 / 重载
nginx -t
systemctl reload nginx

# 手动重启
systemctl restart stats-agent

# 检查 Python / Node
/opt/miniforge3/envs/stats-agent/bin/python --version
node -v
```

---

## 7. 限流与成本

Nginx 已配置：

- 重计算接口（开始计算 / 面板 / AI 解读）：每 IP 约 20 次/分钟，突发 5；
- 普通 API（含 `/api/jobs` 轮询）：每 IP 600 次/分钟，突发 120；
- 上传上限 25MB（后端自身 20MB 校验）。

如果看到 `429`：等几秒再试，或减少连续计算次数。

**Key 成本**：公网无登录墙，任何人拿到链接都能调用模型。务必：

- 在 DeepSeek 后台设置消费上限 / 余额提醒；
- 不要把 Key 写进仓库、截图或视频；
- 如果 Key 泄露，立即在后台轮换，并更新 `/etc/stats-agent.env` 后重启服务。

---

## 8. 数据与持久化

- 上传文件、历史记录、证据包都在 `/opt/stats-agent/output/`，服务重启 / 服务器重启不会丢。
- 重装系统或删除 `/opt/stats-agent` 会丢；比赛版本不做备份。
- 会话与进度在内存里，服务重启后当前分析会失效，需要重新上传/开始。
- **只开 1 个 uvicorn worker**；不要改成多 worker，否则会话会串。

---

## 9. 常见问题

### 502 Bad Gateway

后端没起来：

```bash
systemctl status stats-agent
journalctl -u stats-agent -n 100 --no-pager
```

常见原因：依赖没装完、前端没构建、Key 文件格式错误。

### 页面空白 / 静态资源 404

```bash
cd /opt/stats-agent/web
npm ci --registry=https://registry.npmmirror.com
npm run build
systemctl restart stats-agent
```

### 提示「未配置模型 API Key」

```bash
cat /etc/stats-agent.env
systemctl restart stats-agent
```

确认文件里是 `DEEPSEEK_API_KEY=...`，不要有引号、空格或 CRLF。

### 80 端口访问不了

1. 云控制台安全组是否放行 80 / 8080；
2. 试用 `http://公网IP:8080/`；
3. 某些国内厂商对 80 有额外限制，8080 通常可用。

### 测试失败

安装脚本会在启动前跑 378 个测试；失败会停下。把 `journalctl` 或终端里的失败用例发我，不要跳过测试强行上线。

### 想换 Python 版本

脚本默认 3.14，失败自动退 3.13 / 3.12。也可以手动：

```bash
PYTHON_VERSION=3.12 sudo bash deploy/setup_server.sh
```

### 想上 HTTPS / 域名

比赛不强制。若之后要加：

1. 买域名并解析到服务器；
2. 国内服务器需要 ICP 备案；
3. Nginx 增加 443 + Certbot 证书。

当前先用 HTTP IP，避免备案拖时间。

---

## 10. 文件说明

| 文件 | 用途 |
| --- | --- |
| `deploy/setup_server.sh` | 一键安装（系统依赖、Python、Node、代码、依赖、前端、systemd、Nginx） |
| `deploy/update_app.sh` | 拉代码、装依赖、重建前端、重启 |
| `deploy/nginx_stats_agent.conf` | Nginx 反代与限流 |
| `deploy/stats-agent.service` | systemd 服务模板 |
| `deploy/requirements.deploy.txt` | 部署锁定依赖 |
| `deploy/smoke_test.sh` | 只读冒烟测试 |
