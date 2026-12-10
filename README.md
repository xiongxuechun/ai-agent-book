<div align="center">

<img src="site/assets/cover.png" alt="An Illustrated Guide to AI Agents" width="200" />

# 图解 AI Agent (`ai-agent-book`)

**《An Illustrated Guide to AI Agents》中英双语交互精读站 & 精校中文 Markdown 全书**

*基于大语言模型、工具协议与上下文工程构建 AI Agent 的底层原理与代码实践*

<p>
  <a href="https://xiongxuechun.github.io/ai-agent-book/"><img src="https://img.shields.io/badge/在线阅读-中英双语交互精读站-0969da?style=flat-square" alt="在线双语精读站" /></a>
  <a href="./chapters/README.md"><img src="https://img.shields.io/badge/GitHub直读-12章精校Markdown-1f883d?style=flat-square" alt="精校 Markdown 全书" /></a>
  <a href="./chapters/README.md"><img src="https://img.shields.io/badge/高清原图-329幅架构图解-8250df?style=flat-square" alt="329 幅架构图解" /></a>
  <a href="https://xiongxuechun.github.io/ai-agent-book/#05-tool-use"><img src="https://img.shields.io/badge/配套实战-16个Notebook与TinyAgent-bf8700?style=flat-square" alt="16 个实战 Notebook" /></a>
  <a href="./glossary.md"><img src="https://img.shields.io/badge/术语规范-工程师专业术语表-57606a?style=flat-square" alt="核心术语表" /></a>
</p>

<h3>
  <a href="https://xiongxuechun.github.io/ai-agent-book/">进入在线双语精读站 ↗</a>
  &nbsp;·&nbsp;
  <a href="./chapters/01-introduction.md">从第 1 章开始读 Markdown</a>
  &nbsp;·&nbsp;
  <a href="./chapters/README.md">全书章节索引</a>
  &nbsp;·&nbsp;
  <a href="./glossary.md">核心术语速查表</a>
</h3>

</div>

---

## 项目简介

本项目是对 Maarten Grootendorst 与 Jay Alammar（《图解大模型》*Hands-On Large Language Models* 作者组合）新作 ***An Illustrated Guide to AI Agents*** 的深度中文精校与工程化重排版本。

全书围绕 **329 幅高密度原创架构图解** 与 **从零手写的 `TinyAgent` 模块化代码库**，系统拆解现代 AI Agent 的每一个核心环节：从自回归 LLM 与推理型大模型（GRPO、测试时计算扩展），到四层记忆体系与上下文工程（Context Engineering）、工具调用与 MCP / Skills 协议、ReAct 规划与反思机制、轨迹级评估体系（LLM-as-a-Judge、`pass@k` / `pass^k`），再到多 Agent 编排（A2A 协议）、多模态理解与代码 Agent（SWE-bench、Computer Use）。

<div align="center">
  <img src="site/assets/companion/overview.png" alt="AI Agent 核心架构与全书章节代码映射" width="760" />
  <br />
  <sub><b>全书架构主线</b>：围绕推理大模型（大脑），逐章构建记忆（Ch4）、工具与协议（Ch5）、规划与反思（Ch6）等核心模块</sub>
</div>

---

## 两种阅读体验

本项目同时提供 **在线交互式双语网页精读站** 与 **GitHub 原生精校 Markdown** 两种阅读方式，共享同一套精校语料与全部 329 幅高清原图：

<table>
  <tr>
    <td width="50%" align="center">
      <a href="https://xiongxuechun.github.io/ai-agent-book/">
        <img src="site/assets/companion/preview_reader_bilingual.png" alt="中英并排对照阅读模式" />
      </a>
      <br />
      <b>交互式双语精读站（4 种语言模式 + 全书检索）</b>
      <br />
      <sub>支持「中文 / 上下双语 / 左右对照 / EN」一键无刷新切换、329 幅图解灯箱放大、按章图谱索引与 <code>⌘K</code> 全文即时检索</sub>
    </td>
    <td width="50%" align="center">
      <a href="https://xiongxuechun.github.io/ai-agent-book/#05-tool-use">
        <img src="site/assets/companion/preview_reader_workbench.png" alt="配套源码与 Notebook 工作台" />
      </a>
      <br />
      <b>宽屏工程级代码工作台（16 个实战 Notebook）</b>
      <br />
      <sub>内嵌全书 <code>TinyAgent</code> 源码与实验 Notebook，支持完整语法高亮、深色终端 / 素纸 / 暗夜主题切换、宽屏版心（1260px）与一键跳转 Colab</sub>
    </td>
  </tr>
</table>

---

## 全书章节导航（在线双语 + Markdown 双通道）

点击 **「在线精读」** 直接跳转交互式阅读站对应章节（可随时切换中英双语对照）；点击 **「Markdown」** 直接在 GitHub 阅读含完整内嵌原图的精校中文版。

### 前言与第一部分：解构 AI Agent（*The Anatomy of an AI Agent*）

| 章节 | 核心技术要点 | 在线双语精读 | GitHub Markdown | 图解与实战代码 |
| :--- | :--- | :---: | :---: | :--- |
| **前言** | 阅读路线、代码运行环境与核心设计理念 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#00-preface) | [Markdown](./chapters/00-preface.md) | — |
| **第 1 章：引言** | Agent 经典定义、能动性（Agency）与自主性光谱、Harness 运行外壳、上下文工程初探 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#01-introduction) | [Markdown](./chapters/01-introduction.md) | 27 图 · `ch1.py` · `chapter01.ipynb` |
| **第 2 章：大语言模型** | Token 切分、自回归解码、Transformer 注意力（GQA/MLA）、SFT 与 RLHF/DPO/GRPO 后训练、本地与云端接入 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#02-large-language-models) | [Markdown](./chapters/02-large-language-models.md) | 45 图 · `ch2.py` · `chapter02.ipynb` |
| **第 3 章：推理型大语言模型** | 训练时与测试时计算扩展、CoT 思维链、验证器（ORM / PRM）、DeepSeek-R1-Zero 与 RLVR 强化学习涌现推理 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#03-reasoning-llms) | [Markdown](./chapters/03-reasoning-llms.md) | 50 图 · `chapter03.ipynb` |
| **第 4 章：记忆与上下文工程** | 工作/程序性/情景/语义四类记忆、短期滑窗与摘要压缩、向量检索与知识图谱长期记忆、Context Rot 与上下文压缩 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#04-memory) | [Markdown](./chapters/04-memory.md) | 34 图 · `ch4.py` · 3 个实战 Notebook |
| **第 5 章：工具使用、工具学习与协议** | JSON Schema 函数调用、原生工具微调（Toolformer / Gorilla）、**MCP 协议架构**、**Agent Skills 渐进式披露** | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#05-tool-use) | [Markdown](./chapters/05-tool-use.md) | 34 图 · `ch5*.py` · 4 个实战 Notebook |
| **第 6 章：规划与反思** | 任务拆解、思维树（ToT）、**ReAct 推理行动闭环**、Reflexion 语言反馈反思、原生推理+工具微调与 TTRL | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#06-planning-and-reflection) | [Markdown](./chapters/06-planning-and-reflection.md) | 26 图 · `ch6.py` · 2 个实战 Notebook |
| **第 7 章：评估 Agent** | 轨迹级评估（Trajectory Eval）、确定性指标、**LLM-as-a-Judge** 偏差消解、`pass@k` 与 `pass^k` 可靠性度量、BFCL / GAIA | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#07-evaluating-agents) | [Markdown](./chapters/07-evaluating-agents.md) | 12 图 · `ch7.py` · `chapter07.ipynb` |

### 第二部分：专用 Agent（*Specialized Agents*）与结语

| 章节 | 核心技术要点 | 在线双语精读 | GitHub Markdown | 图解与实战代码 |
| :--- | :--- | :---: | :---: | :--- |
| **第 8 章：多 Agent 系统** | 主从监督、顺序/路由/辩论编排模式、CAMEL 角色扮演、**A2A 协议与 Agent Card**、**MCP + A2A 协同栈** | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#08-multi-agent-systems) | [Markdown](./chapters/08-multi-agent-systems.md) | 22 图 · `chapter08.ipynb` |
| **第 9 章：多模态理解** | ViT 视觉编码器、CLIP 对比对齐、多模态投影层（LLaVA / Qwen-VL）、多模态思维链（MCoT）与 GUI 视觉感知 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#09-multi-modal-understanding) | [Markdown](./chapters/09-multi-modal-understanding.md) | 50 图 · `ch9.py` · `chapter09.ipynb` |
| **第 10 章：代码 Agent 与代码大模型** | FIM 中间填充、AST 语法树解析、沙箱代码解释器、**Computer Use**、**SWE-bench** 与 Agentless、终端 CLI Agent 实战 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#10-code-agents-and-code-llms) | [Markdown](./chapters/10-code-agents-and-code-llms.md) | 20 图 · `ch10.py` · `chapter10.ipynb` |
| **后记** | 技术演进回顾与未来展望 | [在线精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#11-afterword) | [Markdown](./chapters/11-afterword.md) | — |

---

## 核心架构图解巡礼

全书共包含 **329 幅** 由浅入深的技术架构与数据流图解，以下为各核心章节的代表性图解节选：

<table>
  <tr>
    <td width="50%" align="center">
      <a href="./chapters/04-memory.md">
        <img src="site/assets/agai_0404.png" alt="Agent 的四类记忆机制" />
      </a>
      <br />
      <b>第 4 章 · 四层记忆体系与上下文工程</b>
      <br />
      <sub>工作记忆、程序性记忆、情景记忆与语义记忆在推理链路中的读写协同</sub>
    </td>
    <td width="50%" align="center">
      <a href="./chapters/05-tool-use.md">
        <img src="site/assets/agai_0529.png" alt="MCP 协议三大核心组件" />
      </a>
      <br />
      <b>第 5 章 · MCP（模型上下文协议）统一架构</b>
      <br />
      <sub>通过 MCP Host / Client / Server 将 N×M 定制工具对接收敛为标准化接口</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="./chapters/06-planning-and-reflection.md">
        <img src="site/assets/agai_0611.png" alt="ReAct 推理与行动融合循环" />
      </a>
      <br />
      <b>第 6 章 · ReAct（Reason + Act）闭环</b>
      <br />
      <sub>交织生成推理轨迹（Thought）、工具动作（Action）与环境观察（Observation）</sub>
    </td>
    <td width="50%" align="center">
      <a href="./chapters/08-multi-agent-systems.md">
        <img src="site/assets/agai_0810.png" alt="MCP 与 A2A 协议协同栈" />
      </a>
      <br />
      <b>第 8 章 · MCP + A2A 跨基础设施多 Agent 协同</b>
      <br />
      <sub>纵向用 MCP 挂载工具与数据源，横向用 A2A 协议连接异构远程 Agent</sub>
    </td>
  </tr>
</table>

---

## 从零构建 `TinyAgent`：代码演进主线

不同于只调现成重型框架的黑盒教程，本书配套代码从第 1 章仅几十行的最小骨架出发，逐章将大语言模型、轨迹记录、长短期记忆、函数调用、MCP 客户端/服务端、Skills 渐进加载、ReAct 循环以及多模态和终端 CLI 交互装配进同一个轻量级框架 **`TinyAgent`**：

<div align="center">
  <img src="site/assets/companion/tinyagents.png" alt="TinyAgent 模块化演进总览" width="760" />
</div>

所有章节均在阅读器底部工作台与各章 Markdown 末尾附有完整中文注释源码及一键运行的 **Google Colab** 链接。

---

## 中文精校与术语规范

面向中文 AI / 系统工程师读者的实际阅读习惯，本项目完成了全书深度审校与术语统一（详见 **[`glossary.md`](./glossary.md)**）：

1. **符合中文工程师母语语序**：彻底消除机翻腔与欧化长定语从句，按中文技术写作习惯重构逻辑主干与主动语态。
2. **尊重工程界真实语料，不强行生造词**：
   - 对国内工程社区直接沿用英文、强译反而造成理解割裂的术语（如 **`Harness`**、**`Agentic`**、**`LLM-as-a-Judge`**、**`Computer Use`**、**`Agentless`**、**`Scaling Laws`**），保留英文原词并在首次出现时附简明释义；
   - 对已有成熟共识的核心术语严格全书统一（如 `Context Engineering` **上下文工程**、`Context Compaction` **上下文压缩**、`Agency` **能动性**、`LoRA` **低秩适配**、`PRM / ORM` **过程/结果监督奖励模型**）；
   - 高频技术缩写（`DPO`、`GRPO`、`RLVR`、`MCP`、`A2A`、`CoT`、`ReAct` 等）遵循“每章首次出现给出中文全称 + 缩写，后文直接用缩写”的工程惯例。
3. **剔除出版营销冗余**：清理了原书与 Notebook 头部重复的购书推销、商业平台广告与无关套话，只保留纯粹的技术干货。

---

## 仓库目录结构与本地运行

```text
ai-agent-book/
├── chapters/                           # 全书 12 章精校中文 Markdown（直接可在 GitHub 图文混排阅读）
│   ├── README.md                       # Markdown 章节总目录
│   ├── 00-preface.md                   # 前言
│   ├── 01-introduction.md              # 第 1 章：引言
│   ├── ...                             # 第 2～9 章
│   ├── 10-code-agents-and-code-llms.md # 第 10 章：代码 Agent 与代码大模型
│   └── 11-afterword.md                 # 后记
├── site/                               # 交互式双语精读站（纯静态、零构建依赖）
│   ├── index.html                      # 阅读器主页面
│   ├── style.css                       # 工程文档级排版与深浅主题样式
│   ├── app.js                          # 双语切换、全文检索、灯箱与 Python 语法高亮引擎
│   ├── data/book_data.js               # 全书双语结构化 AST 与 16 个配套 Notebook 数据
│   └── assets/                         # 329 幅高清原图与配套图解资源（chapters/ 与 site/ 共用）
├── glossary.md                         # AI Agent 核心专业术语与缩写参考表
└── .github/workflows/deploy-pages.yml  # GitHub Pages 自动部署工作流
```

### 本地启动交互式阅读站

`site/` 为零构建依赖的纯静态站点，克隆仓库后用任意静态服务器即可在本地秒开阅读：

```bash
git clone https://github.com/xiongxuechun/ai-agent-book.git
cd ai-agent-book
python3 -m http.server 8000 --directory site
```

随后在浏览器打开 `http://localhost:8000` 即可使用全部双语对照、搜索与代码工作台功能。

---

## 致谢与参考

- **原书信息**：*An Illustrated Guide to AI Agents: Concepts and Code for Building Agents with LLMs, Tools, and Memory*，作者 **Maarten Grootendorst** & **Jay Alammar**（O'Reilly Media 出版）。
- **原书官方配套代码库**：[HandsOnLLM/An-Illustrated-Guide-To-AI-Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)（MIT License）。
- 本项目仅供个人技术学习与学术交流参考，如认为本书对你有帮助，请支持购买原版正版图书。
