# gemini-gate

极简、超低内存占用（目标常驻物理内存 **RSS < 10MB**）的 Rust Google Gemini 多 Key 轮询反向代理网关，专为 1GB 免费层 GCP VPS 与 **TauriTavern / SillyTavern** 客户端直连打造。

## 核心特性

- **极致低耗单文件二进制**：Rust + `axum` + `tokio`（`current_thread` 单线程异步运行时）+ `reqwest`（`rustls-tls`，无 OpenSSL 依赖），静态编译为 `x86_64-unknown-linux-musl` 无外部动态库依赖。
- **原生 Gemini 零拷贝流式透传**：`/v1beta/*`（含 `:generateContent`、`:streamGenerateContent?alt=sse`、`:countTokens`、`GET /v1beta/models`）完全不反序列化请求体 JSON，直接透传 `safetySettings` 与超长酒馆上下文（最大支持 64MB 请求体，600s 超时），SSE 逐块零缓冲吐出。
- **轻量 OpenAI 兼容层**：内置 `/v1/models` 与 `/v1/chat/completions`（含流式 SSE、`reasoning_content` 思考内容、`usage` 统计与自动 `BLOCK_NONE`/`OFF` 安全阈值）。
- **多 Key 轮询与 429/5xx 无感秒切**：
  - Round-Robin 跳过冷却/禁用 Key。
  - `429` 默认冷却 60s；10 分钟内连续 3 次 `429` 自动判定为当日额度耗尽并冷却 1 小时；`500/502/503/504` 冷却 30s。
  - 单次客户端请求内自动遍历可用 Key 重试，一旦上游返回 `200 OK` 开始流式吐出则不再重试。
- **内嵌极简 Web 控制台 (`/admin`)**：纯原生 HTML/CSS/JS 单页（< 15KB）编译进二进制，实时查看 `VmRSS` 内存、Key 成功/失败计数与冷却倒计时，支持在线增删 Key（`tmp + rename` 原子写入 `config.json`）、一键解冷与连通性测试。

## 快速开始

1. 复制示例配置并填入你的 Token、管理密码与 Google AI Studio API Keys：
   ```bash
   cp config.example.json config.json
   ```
2. 启动服务：
   ```bash
   ./gemini-gate --config ./config.json
   ```
3. 访问管理后台：`http://<你的VPS_IP>:8000/admin`

## TauriTavern / SillyTavern 接入方式

- **Google AI Studio 原生模式（推荐，零拷贝透传）**：
  - Reverse Proxy / Base URL：`http://<你的VPS_IP>:8000/v1beta`（或 `http://<你的VPS_IP>:8000`）
  - API Key：填写 `config.json` 中的 `proxy_token`
- **OpenAI 兼容模式**：
  - Base URL：`http://<你的VPS_IP>:8000/v1`
  - API Key：填写 `config.json` 中的 `proxy_token`

## systemd 一键部署（1GB GCP VPS，免编译）

直接在 VPS 上从 GitHub Releases 下载编译好的静态单文件二进制（仅 2.7MB，无需安装 Rust 或 Docker）：

```bash
mkdir -p gemini-gate && cd gemini-gate
curl -LO https://github.com/augustlies/gemini-gate/releases/latest/download/gemini-gate
curl -LO https://github.com/augustlies/gemini-gate/releases/latest/download/config.example.json
mkdir -p deploy
curl -Lo deploy/gemini-gate.service https://github.com/augustlies/gemini-gate/releases/latest/download/gemini-gate.service
curl -Lo deploy/install-systemd.sh https://github.com/augustlies/gemini-gate/releases/latest/download/install-systemd.sh
chmod +x gemini-gate deploy/install-systemd.sh

cp config.example.json config.json
nano config.json   # 填入 proxy_token、admin_password 与你的 Gemini Keys
sudo ./deploy/install-systemd.sh ./gemini-gate ./config.json
```

查看运行状态与内存占用：
```bash
sudo systemctl status gemini-gate
```

## 本地 curl 验证命令

```bash
# 1. 健康检查
curl -s http://127.0.0.1:8000/health

# 2. 原生 Gemini 模型列表验证（支持 x-goog-api-key / Authorization: Bearer / ?key=）
curl -s -H "x-goog-api-key: change-me-to-a-strong-client-token" \
  http://127.0.0.1:8000/v1beta/models

# 3. 原生 Gemini SSE 流式生成验证
curl -N -X POST \
  -H "Content-Type: application/json" \
  -H "x-goog-api-key: change-me-to-a-strong-client-token" \
  -d '{"contents":[{"parts":[{"text":"你好，请用一句话介绍你自己"}]}]}' \
  "http://127.0.0.1:8000/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"

# 4. OpenAI 兼容接口验证
curl -N -X POST \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer change-me-to-a-strong-client-token" \
  -d '{"model":"gemini-2.5-flash","stream":true,"messages":[{"role":"user","content":"Say hi"}]}' \
  http://127.0.0.1:8000/v1/chat/completions
```

## 从源码静态编译 (`x86_64-unknown-linux-musl`)

```bash
rustup target add x86_64-unknown-linux-musl
sudo apt-get install -y musl-tools
CC_x86_64_unknown_linux_musl=musl-gcc cargo build --release --target x86_64-unknown-linux-musl
```
