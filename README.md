# AI 围棋棋手（Kata-Go Player）

一个可持续自主学习的 **19 路标准围棋 AI 对弈平台**。强手档接入 **KataGo 职业级引擎**，配合策略网络、目数评估网络、对杀守卫与职业棋谱学习，追求每一步都高效、像职业棋手一样思考。

> 在线介绍页与入口：[项目主页（GitHub Pages）](index.html) · [进入对弈](game.html)

## ✨ 功能特性

- **KataGo 职业引擎**：强手档使用 KataGo `b10c128` 网络、200 visits 搜索（线上实测开局约 8s/手），失败时自动回退到内置价值搜索。
- **对杀守卫**：修复 KataGo 小网络在贴身多气对杀中"该提/该救却脱先占大场"的问题；能提就提、能救就救，救不活的棋尊重弃子判断。
- **打劫规则**：严格实现简单劫禁手——禁止立即回提，棋盘高亮劫禁点；人类落子与 AI 落子统一走劫校验。
- **形势判断 / 智能数目 / 手动数棋**：随时查看双方目数与领先落后、棋盘标出判定地盘；终局可手动标记死子精确数子（中国规则，白贴 7.5 目，让子局贴 0.5 目），判错可反复调整重数。
- **AI 复盘**：逐手点评（好棋/正着/一般/缓手/失着），点击任意一手回看。
- **持续学习**：导入 SGF 棋谱（职业/业余）、自我对弈、训练策略与目数网络。
- **让子局**：支持 2～9 子让子。

## 🏗️ 技术架构

| 层 | 技术 |
|---|---|
| 前端 | 单文件 HTML/CSS/JS，Canvas 棋盘，玻璃拟态深色 UI |
| 后端 | Flask + PyTorch（CPU） |
| 强引擎 | KataGo v1.18.1（Linux/Windows 跨平台桥接） |
| 接口 | `/move`、`/score`、`/status`、`/train`、`/selfplay`、`/learn` |

主要模块：

| 文件 | 职责 |
|---|---|
| `server.py` | 统一 API 服务与选点调度 |
| `engine.py` | 落子、提子、劫规则（`play_ko`） |
| `katago_bridge.py` | KataGo GTP 桥接（跨平台，`genmove` 逐手） |
| `fight_guard.py` | 对杀守卫 |
| `scoring.py` | 中国规则数子 / 势力估算（支持手动死子） |
| `quality.py` | 废着 / 填眼 / 单官过滤 |
| `global_sense.py` | 大局观与死活判断 |
| `search.py` | 迭代加深深算 |
| `tactics.py` | 对杀 / 急所 / 征子 |
| `train_fast.py` / `train_value.py` | 策略与价值网络训练 |

## 📊 棋力验证

确定性自对弈（中国规则数子，双方各执黑白）：

| 验证项 | 结果 | 结论 |
|---|---|---|
| KataGo 引擎 vs 旧强手 | 3 胜 1 负（75%） | 棋力显著提升 |
| 对杀守卫 vs 无守卫 | 3 胜 1 负（75%） | 未削弱棋力，略占优 |

## 🚀 运行

### 方式一：直接对弈（推荐）

打开 `game.html`，默认连接已上线的公共后端，无需自建服务。

### 方式二：本地自建后端

```bash
git clone <your-repo-url>.git
cd ai-go-player
pip install -r requirements.txt
python server.py --port 8765
```

默认监听 `3000`（可用 `PORT` 环境变量或 `--port` 参数修改）。然后用文本编辑器打开 `game.html`，把顶部的 `MODEL_SERVER` 改成 `http://127.0.0.1:8765`（与你实际启动的端口一致）。

### 可选：启用 KataGo 强引擎

KataGo 引擎与网络模型体积较大（约 55MB），未随仓库分发。运行 `scripts/download_katago.sh`（Linux/macOS）按脚本下载引擎与 `b10c128` 网络到 `katago/` 目录。未放置引擎时，服务自动回退到内置价值搜索，仍可正常对弈。

## 📁 目录结构

```
.
├── index.html          # 介绍报告主页（GitHub Pages 入口）
├── game.html           # 对弈界面
├── server.py           # 后端服务
├── *.py                # 引擎 / 守卫 / 数子 / 训练等模块
├── model/              # 预训练权重（策略 / 目数 / 价值网络）
├── scripts/            # KataGo 下载脚本
└── requirements.txt
```

## ⚖️ 许可证

[MIT](LICENSE)
