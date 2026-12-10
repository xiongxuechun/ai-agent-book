# 图解 AI Agent · 交互式双语精读站

*An Illustrated Guide to AI Agents*（Maarten Grootendorst & Jay Alammar 著）中文精校与中英双语交互式网页阅读站。

- **在线阅读地址**：[https://xiongxuechun.github.io/illustrated-guide-to-ai-agents-zh/](https://xiongxuechun.github.io/illustrated-guide-to-ai-agents-zh/)

## 功能特性

- **四种阅读模式**：纯中文精校、上下双语、左右并排对照、纯英文原文，一键无刷新切换并自动记忆章节锚点。
- **全书 329 幅高清架构图解**：支持灯箱放大查看与按章图解索引面板。
- **配套实战源码工作台**：内嵌全书 16 个实战 Notebook 与 `TinyAgent` / `MCP` / `Skills` 源码，具备完整 Python 语法高亮、行号、自动换行切换、一键复制与 Colab 直达链接。
- **专业术语与缩写速查**：内置面向工程师读者的 AI Agent 核心术语表与 `Cmd/Ctrl + K` 全书即时检索。
- **多主题与宽屏排版**：支持纯白 / 素纸 / 暗夜三种页面主题、深色终端 / 跟随主题代码配色，以及标准（`1020px`）/ 宽屏（`1260px`）版心切换。

## 目录结构

```text
.
├── .github/workflows/deploy-pages.yml  # GitHub Pages 自动部署工作流
├── site/                               # 纯静态交互式阅读站（零构建依赖）
│   ├── index.html                      # 阅读器主入口
│   ├── style.css                       # 工程文档级样式系统
│   ├── app.js                          # 阅读器交互、检索与代码高亮引擎
│   ├── data/book_data.js               # 全书双语结构化数据与配套 Notebook
│   └── assets/                         # 329 幅高清原图与配套资源
└── glossary.md                         # AI Agent 核心专业术语与缩写参考表
```

## 本地预览

`site/` 为纯静态站点，无需安装任何前端构建依赖：

```bash
python3 -m http.server 8000 --directory site
```

随后在浏览器访问 `http://localhost:8000` 即可阅读。

## GitHub Pages 在线部署

仓库已内置 [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml)：

1. 进入 GitHub 仓库 **Settings -> Pages**；
2. 在 **Build and deployment -> Source** 中选择 **GitHub Actions**；
3. 推送到 `main` 分支后将自动触发部署，生成在线阅读地址。

## 致谢与说明

- 原书作者：Maarten Grootendorst & Jay Alammar
- 原书配套代码仓库：[HandsOnLLM/An-Illustrated-Guide-To-AI-Agents](https://github.com/HandsOnLLM/An-Illustrated-Guide-To-AI-Agents)
