<div align="center">
  <p>
    <img src="docs/assets/images/xlive-logo-readme.png" alt="X-Live Logo" width="300">
  </p>
  <p>
    <b>X-Live：让实时语音 Agent 边对话、边行动</b><br>
    自然交流、快速委派任务，并始终自然对话。
  </p>
  <p>
    <a href="README.md">English</a> &nbsp;|&nbsp; <b>简体中文</b>
  </p>
  <p>
    <a href="https://hengtaowu.github.io/xlive/"><img src="https://img.shields.io/badge/🌐-Project%20Page-4C78D0" alt="Project Page"></a>
    <a href="https://arxiv.org/abs/2612.14829"><img src="https://img.shields.io/badge/-arXiv-B31B1B?logo=arxiv&logoColor=white&labelColor=555555" alt="arXiv"></a>
    <a href="https://huggingface.co/HengtaoWu/X-Live-Base"><img src="https://img.shields.io/badge/%F0%9F%A4%97-X--Live%20Base-FFD21E" alt="X-Live Base on Hugging Face"></a>
    <a href="https://www.modelscope.cn/models/HengtaoWu/X-Live-Base"><img src="https://img.shields.io/static/v1?label=%E2%80%8B&message=X-Live%20Base&color=624AFF&logo=alibabacloud&logoColor=white" alt="X-Live Base on ModelScope"></a>
    <a href="https://huggingface.co/HengtaoWu/X-Live-Dual"><img src="https://img.shields.io/badge/%F0%9F%A4%97-X--Live%20Dual-FFD21E" alt="X-Live Dual on Hugging Face"></a>
    <a href="https://www.modelscope.cn/models/HengtaoWu/X-Live-Dual"><img src="https://img.shields.io/static/v1?label=%E2%80%8B&message=X-Live%20Dual&color=624AFF&logo=alibabacloud&logoColor=white" alt="X-Live Dual on ModelScope"></a>
    <a href="https://huggingface.co/datasets/HengtaoWu/AsyncVoiceBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97-AsyncVoiceBench-FFD21E" alt="AsyncVoiceBench on Hugging Face"></a>
    <a href="#install"><img src="https://img.shields.io/badge/📦-Quick%20Start-5D82C7" alt="Quick Start"></a>
  </p>
</div>

<a id="overview"></a>

## ✨ 项目简介

**X-Live System** 是我们基于 X-Talk 构建的实时语音对话系统，面向异步 AI Agent。
它将流式语音级联、对话前端模型与异步 Agent 运行时结合在一起，使后台任务执行
期间对话仍可自然延续。

我们还基于 Qwen3-30B-A3B-Instruct-2507 经 SFT 与 RL
训练了前端模型 **X-Live Base**，在维持自然对话的同时，通过原生工具调用委派和管理后台任务。
用户可以在 Agent 工作期间继续对话、补充要求、查询进度或取消任务，结果经运行时校验后由模型自然地表达。
进一步的，我们在X-Live Base的基础上训练了**X-Live Dual**，它可以并行解码自然语言与结构化工具调用并且更加精准地派发任务，
从而达到在处理更复杂的任务的同时更加自然的交流。

本仓库推理默认是X-Live Dual Configuration，codex作为后端的。


## 🚀 动态

- **2026.12.10** 论文正式上线 [arXiv](https://arxiv.org/abs/2612.14829)。
- **2026.11.22** X-Live Base 的 SFT 数据集公开。[HuggingFace](https://huggingface.co/datasets/HengtaoWu/X-Live-SFT) | [ModelScope](https://www.modelscope.cn/datasets/HengtaoWu/X-Live-SFT)
- **2026.11.20** X-Live Base、X-Live Dual、推理框架及 AsyncVoiceBench 正式开源。

## 🎬 介绍视频

<div align="center">
  <video src="https://github.com/user-attachments/assets/384a0b6b-b056-468b-8021-4d4796c687ab" controls preload="metadata" width="100%"></video>
</div>

## 🧠 Model 与 System 设计

### X-Live Dual（双分支前端模型）

**X-Live Dual** 在共享冻结主干（Layers 1–44）的基础上引入轻量级 **Action Gate** 与 **Action Embedding**，并在顶层（Layers 45–48）拆分为 **Dialogue Branch** 与 **Tool Branch** 两个并行解码分支：对话分支即时生成自然语言回复并流式送入 TTS，工具分支仅在需要任务操作时按需激活并并发输出结构化工具调用，从而避免说话与行动互相干扰，实现更自然的对话与更可控的工具调用。

<p align="center">
  <img src="docs/assets/figures/xlive-dual-model.png" alt="X-Live Dual 模型架构" width="480">
</p>
<p align="center">
  <sub>X-Live Dual 的动作门控双分支架构。</sub>
</p>

### X-Live System（全双工异步系统）

**X-Live System** 将流式语音组件（ASR、Semantic VAD、TTS）、双分支前端模型、异步任务运行时与后端无关的任务 Agent 协同在一起，支持在后台长任务并发执行期间持续自然对话，并随时完成任务委派（Delegate）、修改（Update）、查询（Inspect）与取消（Cancel）。

<p align="center">
  <img src="docs/assets/figures/xlive-architecture.png" alt="X-Live 系统架构与连续交互时间线" width="780">
</p>
<p align="center">
  <sub>X-Live System 整体架构（上）与连续交互时间线（下）。</sub>
</p>



## 🔥 演示

<table>
  <tr>
    <td width="50%" align="center">
      <b>旅行规划（英文）</b>
      <video src="https://github.com/user-attachments/assets/eaeb23cb-bf33-49f3-92c9-2e70ded998de" controls preload="metadata" width="100%"></video>
      <br>
    </td>
    <td width="50%" align="center">
      <b>旅行规划（中文）</b>
      <video src="https://github.com/user-attachments/assets/b4a2fca8-497a-4b74-af57-6e74fc6e32b1" controls preload="metadata" width="100%"></video>
      <br>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>教学场景</b>
      <video src="https://github.com/user-attachments/assets/ea556eed-1cc2-470f-8da6-490d1dd967f8" controls preload="metadata" width="100%"></video>
      <br>
    </td>
    <td width="50%" align="center">
      <b>多任务场景</b>
      <video src="https://github.com/user-attachments/assets/d8277fc7-e728-4f37-b730-0cabfcc8a741" controls preload="metadata" width="100%"></video>
      <br>
    </td>
  </tr>
</table>

<a id="install"></a>

## 🛠️ 快速开始

### 硬件与系统

我们的参考部署使用一台配备 **6 × NVIDIA RTX 4090** 的 Linux 服务器。
X-Live-Dual 使用 4 张 GPU，Qwen3-ASR 与 Smart Turn 共用 1 张 GPU，
Breeze TTS 2 使用 1 张 GPU。

### 配置环境

X-Live 使用官方 Codex CLI。请先安装，再运行配置脚本：

```bash
npm install -g @openai/codex
```
也可以指定已有的 Codex 可执行文件：

```bash
export XLIVE_CODEX_BIN=/path/to/codex
```

```bash
git clone https://github.com/HengtaoWu/xlive.git
cd xlive
bash setup.sh
```

配置脚本会在 `.venvs/` 下创建五套 Conda 环境，配置浏览器应用并检查 Codex CLI。固定默认值、GPU 分配及修改位置见[部署配置说明](scripts/README.md)。

### 模型下载

```bash
bash scripts/download_models.sh
# 或者使用 ModelScope
bash scripts/download_models.sh modelscope
```

### 启动

```bash
bash start.sh
```

统一启动器会依次启动 Qwen3-ASR、Breeze TTS 2、Smart Turn、X-Live Dual 推理、实时运行时与网页界面。所有服务就绪后，在浏览器中访问：

```text
http://127.0.0.1:8000
```

使用 Smart Turn 作为语义 VAD：Silero VAD 负责快速的声音活动检测，
Smart Turn 判断候选停顿是否结束当前话轮。

针对 X-Live Dual 的特殊架构，我们还实现了 [vLLM 补丁](src/xlive_vllm/) 来实现高效推理。

本仓库仅提供 X-Live Dual 推理。发布的 Dual checkpoint 已包含完整的
X-Live Base 骨干模型及全部 Dual 专属组件。

## 🧩 自定义级联组件

X-Live 采用 Xtalk 框架的级联结构：每个环节都是独立适配器，可以单独替换而不影响其他环节。

| 环节 | 默认实现 | 替换位置 |
| --- | --- | --- |
| 语音识别 | Qwen3-ASR | `src/xlive/speech/asr/`、`QWEN_ASR_URL` |
| 话轮检测 | Smart Turn | `src/xlive/speech/turn_detector/`、`SMART_TURN_URL` |
| 语音合成 | Breeze TTS 2 | `src/xlive/speech/tts/`、`BREEZE_TTS_URL` |

如果替换服务沿用相同的流式协议，在 `start.sh` 中修改服务地址；使用外部服务时，也需调整对应本地服务的启动步骤，详见[部署配置说明](scripts/README.md)。否则按照
`src/xlive/speech/contracts.py` 中的 `StreamingASRAdapter` / `TurnStateAdapter`
接口实现新适配器，并在 `src/xlive/application.py` 中接入。前端模型只需提供 OpenAI 兼容接口。

## 📊 AsyncVoiceBench

**AsyncVoiceBench (AVB)** 用于评测实时语音 Agent 在后台任务并行执行、修改、失败或取消过程中维持自然对话的能力。数据集包含 **100 个英文场景**（**5 Easy / 46 Medium / 49 Hard**）、**456 段**真实 16 kHz 用户录音，覆盖 **29 种**异步交互模板与 **199 次**生命周期操作（`delegate`、`update`、`inspect`、`cancel`、`retry`），涵盖乱序与说话中结果到达、执行中约束修改、选择性取消以及失败重试等场景。

- **评测框架与指标说明**：[benchmark/README.md](benchmark/README.md)（任务沙盒、通用双工语音接入接口与 7 项程序化／LLM 指标）
- **交互式示例展示**：[Project Page — AsyncVoiceBench](https://hengtaowu.github.io/xlive/#asyncvoicebench)
- **数据集（Hugging Face）**：[HengtaoWu/AsyncVoiceBench](https://huggingface.co/datasets/HengtaoWu/AsyncVoiceBench)

```python
from datasets import load_dataset

ds = load_dataset("HengtaoWu/AsyncVoiceBench")
```

## 🔖 引用

```bibtex
@misc{wu2026xlive,
  title         = {X-Live: Concurrent Speaking and Acting in Real-Time Voice Agents},
  author        = {Hengtao Wu and Zhanxun Liu and Ningkai Wu and Yifan Duan and Xie Chen},
  year          = {2026},
  eprint        = {2612.14829},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2612.14829}
}
```

## 📄 许可证

X-Live 源代码基于 [Apache License 2.0](LICENSE) 发布。仓库中引入的第三方源码和模型产物不自动包含在该许可范围内，具体归属与许可信息请参阅对应目录中的许可证文件。

## 🙏 致谢

X-Live 的实现离不开以下开源项目：

- [X-Talk](https://github.com/xcc-zach/xtalk)
- [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507)
- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- [Smart Turn](https://github.com/pipecat-ai/smart-turn)
- [Breeze TTS 2](https://github.com/breezeblue-ai/breeze-tts)
- [vLLM](https://github.com/vllm-project/vllm)

感谢这些项目的作者与贡献者。所引用的源码、模型权重与相关产物仍分别遵循其原始许可条款。
