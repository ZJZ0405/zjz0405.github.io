---
title: "awesome-skills 使用说明：一个仓库带走所有 agent 技能"
published: 2026-10-26
updated: 2026-11-30
description: "从打包、校验到离线安装：把同一套 agent 技能接进 Claude Code、Codex、Cursor、DSH 等工具，并用离线 payload 配好远程 Linux 的 bash 环境。"
tags: [Agent Skills, 工具链, 离线安装, Bash, 终端, GitHub Actions]
category: Tools
draft: false
---

[awesome-skills](https://github.com/ZJZ0405/awesome-skills) 是一个可离线分发的 agent 技能集合，外加一个纯 POSIX shell 的安装器。它要解决的不是“再写一个 skill”，而是**技能装在哪、换机器怎么带走**。

Claude Code 读 `~/.claude/skills`，Cursor 读 `~/.cursor/skills`，Codex、DSH 和另外十几个工具共享 `~/.agents/skills`。同一个技能想在每个工具里都能用，就得在每个目录各放一份。awesome-skills 的做法是先把技能装进共享 hub，再按各工具目录建软链或复制；`--tool auto` 会扫描本机，把认得出的 agent 一次接上。

技能安装器本身不联网，也不需要 Node、Python 或 npm。打包好的 tar.gz 拷进内网机器就能装。

从 v0.6 系列起，仓库还多了一个**可选的 bash 环境安装器**：`awesome-skills bash` 会给远程 Linux 的 bash 配上 starship、fzf、zoxide、bash-completion，需要时再加 ble.sh。它和技能安装分开，支持 `--offline` 读取 release 包内置的 x86_64/aarch64 payload，服务器不联网也能装。

## 30 秒上手

### 直接下载预构建包

下面的按钮始终指向最新 tag 的 release 资产，不需要 clone，也不需要打包。

<!-- awesome-skills:download:start -->
<div class="awesome-download">
<div class="download-info">
<div class="download-eyebrow">Latest release</div>
<div class="download-title">v0.8.0 预构建包</div>
<div class="download-meta">97.3 MB · 2026-11-30 · 无需 clone / 打包</div>
<a class="download-release-link no-styling" href="https://github.com/ZJZ0405/awesome-skills/releases/tag/v0.8.0" target="_blank" rel="noopener">release notes ↗</a> · <a class="download-release-link no-styling" href="https://github.com/ZJZ0405/awesome-skills/releases" target="_blank" rel="noopener">所有版本</a>
</div>
<div class="download-actions">
  <a class="download-btn no-styling" href="https://github.com/ZJZ0405/awesome-skills/releases/download/v0.8.0/awesome-skills-0.8.0.tar.gz" title="下载 awesome-skills-0.8.0.tar.gz"><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><path d="M12 3v12"/><path d="m7 10 5 5 5-5"/><path d="M5 21h14"/></svg>下载 .tar.gz</a>
  <a class="download-btn secondary no-styling" href="https://github.com/ZJZ0405/awesome-skills/releases/download/v0.8.0/awesome-skills-0.8.0.tar.gz.sha256" title="下载 awesome-skills-0.8.0.tar.gz.sha256">SHA-256</a>
  <a class="download-btn secondary no-styling" href="https://github.com/ZJZ0405/awesome-skills/releases/download/v0.8.0/awesome-skills-0.8.0.zip" title="下载 awesome-skills-0.8.0.zip">.zip</a>
</div>
</div>
<!-- awesome-skills:download:end -->

> v0.8 起，预构建包还包含 x86_64/aarch64 的 bash、rtk 和 worktrunk payload，以及完整的 who-ate-my-flops 源码，所以体积约 93 MB；只安装技能时不受影响。GitHub 下载慢或打不开时，直接用下面的「自己打包」流程。

### 校验、解压、安装

```sh
shasum -a 256 -c awesome-skills-*.tar.gz.sha256   # Linux 用 sha256sum -c
tar xzf awesome-skills-*.tar.gz
cd awesome-skills-*/
./install.sh --tool auto
```

这里用通配符匹配刚下载的版本；如果目录里有多个版本，换成具体文件名。装完**重开 agent 会话**，很多工具只在启动时扫描 skills 目录。

### 或者：自己打包

```sh
git clone https://github.com/ZJZ0405/awesome-skills.git
cd awesome-skills
./scripts/pack.sh
ls dist/
# awesome-skills-<version>.tar.gz
# awesome-skills-<version>.tar.gz.sha256
```

`pack.sh` 会排除 `.git`、`dist/`、`__pycache__` 和本机安装目录；加 `--zip` 可以额外生成 zip。版本号取自仓库根目录的 `VERSION`，所以文件名会随版本变。把这两个文件拷到离线机器后，执行的仍是上面的校验、解压、安装命令。

如果还想把 bash 离线 payload 一起打包，先在联网机器生成：

```sh
sh scripts/fetch-bash-offline.sh --all
./scripts/pack.sh
```

> 已经 clone 了仓库的话，也可以直接运行 `./install.sh --tool auto`，安装过程同样不联网。

## 可选：bash 环境（支持离线）

<div class="awesome-download">
<div class="download-info">
<div class="download-eyebrow">Optional · Bash environment</div>
<div class="download-title">starship + fzf + zoxide + bash-completion</div>
<div class="download-meta">VS Code 安全组合 · --with-ble 加语法高亮/自动建议 · 支持 --offline</div>
</div>
<div class="download-actions">
<a class="download-btn no-styling" href="https://github.com/ZJZ0405/awesome-skills/tree/main/shell/bash" target="_blank" rel="noopener">使用说明 ↗</a>
</div>
</div>

这是和技能安装分开的可选命令：默认给远程 Linux 的 bash 配置
**bash-completion + fzf + zoxide + starship**，对 VS Code 的 shell integration
最安全；加 `--with-ble` 才会安装 ble.sh（语法高亮、自动建议，最接近 zsh）。

### 这些工具分别做什么

它没有换掉 bash，而是给原生 bash 补了几块能力：

| 工具 | 解决什么问题 | 常用操作 |
| :--- | :--- | :--- |
| **bash-completion** | 命令、选项、参数、分支名的 Tab 补全 | `git checkout <Tab>`、`ssh <Tab>`、`systemctl <Tab>` |
| **fzf** | 模糊查找器，可以筛历史、文件或任意 stdin | `Ctrl-R` 搜历史、`Ctrl-T` 插入文件路径、`Alt-C` 跳目录、`git branch \| fzf` |
| **zoxide** | 记住常去的目录，按频率和最近使用跳转 | `z api`、`z src util`、`zi`（用 fzf 交互选择） |
| **starship** | 只负责提示符：目录、git 分支/脏状态、语言版本、命令耗时、退出码 | 打开终端自动显示；改 `~/.config/starship.toml` |
| **ble.sh** | 增强 bash 的行编辑器：语法高亮、历史自动建议、补全菜单、vi 模式 | `--with-ble` 开启；高级配置放 `~/.blerc` |

几个容易混淆的点：

- **bash-completion 是 Tab 补全，fzf 是模糊搜索**。前者确定、按前缀；后者交互、
  可以只输入片段。常用组合是 Tab 补全命令，`Ctrl-R` 用 fzf 找历史。
- **zoxide 只记目录**，不搜文件。它和 fzf 配合时，`zi` 会弹出目录选择器。
- **starship 只画提示符**，不做补全、不执行命令；换个 shell 也还是同一份配置。
- **ble.sh 接管的是 bash 的行编辑**，所以它能做语法高亮和自动建议，但也更容易
  和 VS Code 的 shell integration 抢钩子。默认不开，需要时再 `--with-ble`。

一个日常组合大概是这样：

```sh
z api                  # 跳到最近常去的 api 目录
Ctrl-R                 # 输入 pytest，模糊搜索历史命令
Ctrl-T                 # 在当前命令里插入文件路径
git checkout <Tab>     # 补全本地分支
```

提示符会同时显示当前分支、是否有未提交修改、Python/Node 版本和上一条命令耗时。
加了 `--with-ble` 后，输入命令时还会出现灰色历史建议，以及更明显的补全菜单。

### 离线安装

当前的 release 包（v0.6.1 起）已经包含 x86_64 和 aarch64 的离线 payload。
解压后直接：

```sh
./bin/awesome-skills bash --offline --with-ble
```

`--offline` 会先校验 `shell/bash/offline/<arch>/manifest.tsv` 里每个文件的
SHA-256，再把 starship、fzf、zoxide、bash-completion 和可选的 ble.sh 复制到
`~/.local`。整个过程不需要包管理器、curl、git 或 make，也不需要 sudo。

v0.6.1 起，payload 还包含 fzf 的 shell 集成文件，并在 `.bashrc` 里设置
`_ble_contrib_fzf_base`，避免旧版 ble.sh 报：

```text
ble/contrib/integration: failed to find "fzf" base directory
```

服务器只有 USB 或内网共享时，也可以指定外部目录：

```sh
./bin/awesome-skills bash --offline=/media/usb/bash-offline/x86_64
```

### 在线安装

联网机器上不需要 payload：

```sh
./bin/awesome-skills bash                 # 默认组合
./bin/awesome-skills bash --with-ble      # 加 ble.sh
./bin/awesome-skills bash --config-only   # 只写配置，不装工具
./bin/awesome-skills bash --status
./bin/awesome-skills bash --uninstall
```

它只会在 `~/.bashrc` 末尾追加一段带标记的配置，修改前备份；已有的
`~/.config/starship.toml` 不会被覆盖；不会改登录 shell，也不会动
`~/.agents/.awesome-skills/manifest.tsv` 里的技能清单。

## 可选：rtk / worktrunk / OpenResearch / who-ate-my-flops

`extras/` 把四个独立工具/源码包也收进了同一个仓库。它们不通过 `skills/` 安装器，
由 `awesome-skills extras` 单独管理；也可以在装技能时用 `--with-extras` 顺带装。

| 工具 | 版本 | 做什么 | 安装后可选初始化 |
| :--- | :--- | :--- | :--- |
| [`rtk`](https://github.com/rtk-ai/rtk) | 1.2.1 | 把 git、测试、日志输出压缩成省 token 的形式 | `rtk init --global` |
| [`worktrunk`](https://github.com/max-sixty/worktrunk) | 0.83.0 | git worktree 管理，`wt switch` 切换目录 | `wt config shell install` |
| [`OpenResearch`](https://github.com/alphaXiv/OpenResearch) | 源码 | 研究 harness / workspace 的完整源码 | 按上游 pnpm + cargo 流程构建 |
| [`who-ate-my-flops`](https://github.com/OpenPerfAgent/who-ate-my-flops) | 0.1.0 | PyTorch 性能诊断/优化插件，完整源码 | Claude Code / Codex 插件市场 |

```sh
./bin/awesome-skills extras list
./bin/awesome-skills extras install rtk,worktrunk
./bin/awesome-skills extras install openresearch          # 只复制源码
./bin/awesome-skills extras install openresearch --build  # pnpm + cargo 构建
./bin/awesome-skills extras install who-ate-my-flops      # 完整插件源码

# 装技能时顺带装
./install.sh --tool auto --with-extras rtk,worktrunk

./bin/awesome-skills extras status
./bin/awesome-skills extras uninstall rtk,worktrunk
```

rtk/worktrunk 的二进制来自 `extras/manifest.tsv`，预构建包已经带了
x86_64/aarch64 payload，安装时逐个校验 SHA-256，不需要网络。OpenResearch 默认
只把 `vendor/OpenResearch` 的完整源码复制到
`~/.local/share/awesome-skills/openresearch`，不构建、不联网；`--build` 才会运行
上游的 `pnpm install && pnpm build` 和 `cargo build --release`，需要对应工具链，
并且可能访问依赖源。

who-ate-my-flops 默认复制完整插件到
`~/.local/share/awesome-skills/who-ate-my-flops`，然后按它自己的插件市场流程安装：

```text
# Claude Code
/plugin marketplace add ~/.local/share/awesome-skills/who-ate-my-flops
/plugin install who-ate-my-flops@openperfagent

# Codex
codex plugin marketplace add ~/.local/share/awesome-skills/who-ate-my-flops
codex plugin add who-ate-my-flops@openperfagent
```

`rtk init --global`、`wt config shell install`、插件市场安装这类会改
agent/shell 配置的步骤，安装器不会自动执行，需要你确认后再跑。

## 常用命令

| 想做的事 | 命令 |
| :--- | :--- |
| 装到探测到的工具 | `./install.sh --tool auto` |
| 只装指定工具 | `./install.sh --tool claude-code,cursor,codex` |
| 铺满所有工具目录 | `./install.sh --tool all` |
| 只装一个技能 | `./install.sh --skill handoff` |
| 装进某个项目 | `./install.sh --project ~/code/my-app` |
| 不建软链，复制文件 | `./install.sh --copy` |
| 先看计划不落盘 | `./install.sh --dry-run` |
| 覆盖非本工具安装的路径 | `./install.sh --force` |
| 看仓库 / 已装清单 | `./bin/awesome-skills list [--available\|--installed]` |
| 看工具别名与路径 | `./bin/awesome-skills tools [--detected]` |
| 自检 | `./bin/awesome-skills doctor` |
| 卸载 | `./bin/awesome-skills uninstall --tool cursor` / `--all` |
| 配好 bash 交互环境 | `./bin/awesome-skills bash` |
| 离线装 bash 环境 | `./bin/awesome-skills bash --offline --with-ble` |
| 查看 / 卸载 bash 配置 | `./bin/awesome-skills bash --status` / `--uninstall` |
| 装 rtk / worktrunk | `./bin/awesome-skills extras install rtk,worktrunk` |
| 装技能时顺带装 extras | `./install.sh --tool auto --with-extras rtk,worktrunk` |
| 暂存 / 构建 OpenResearch | `./bin/awesome-skills extras install openresearch [--build]` |
| 暂存 who-ate-my-flops | `./bin/awesome-skills extras install who-ate-my-flops` |

`--force` 不是静默覆盖：旧内容会先移到备份目录。`uninstall` 也只删清单里记录过的路径。

## 技能装到哪里

全局安装的落点是：

```text
~/.agents/skills/<name>       # 共享 hub
~/.claude/skills/<name>       # 软链到 hub
~/.agents/.awesome-skills/
└── manifest.tsv              # 安装清单
```

项目安装（`--project`）把 hub 换成 `<project>/.agents/skills`，镜像放进 `<project>/.claude/skills` 等目录，不影响全局。

几个环境变量会改变落点：

| 变量 | 作用 |
| :--- | :--- |
| `AWESOME_SKILLS_HOME` | 覆盖全局 hub，默认 `~/.agents/skills` |
| `CLAUDE_CONFIG_DIR` | Claude Code 镜像改到 `$CLAUDE_CONFIG_DIR/skills` |
| `XDG_CONFIG_HOME` | crush / goose / opencode 的配置基目录 |
| `CODEX_HOME` | 只影响 Codex 的探测路径，技能仍在共享 hub |

变量的解析发生在**安装时**。改完变量后旧位置的链接不会自己搬走，先 `uninstall --all` 再重装更干净。Windows 的 MSYS / MinGW / Cygwin 环境会自动退化成复制模式。

完整路径表在仓库的 `docs/tools.md`，或者直接跑 `./bin/awesome-skills tools`。

## 仓库里有什么

每个技能就是一个目录，安装器只复制这个目录：

```text
skills/<name>/
├── SKILL.md      # 必需
├── references/   # 可选：细节
└── scripts/      # 可选：脚本
```

覆盖画图、论文阅读、实验分析、前端、MCP、测试和交接这些方向。下面的清单直接取上游 `catalog.json`，描述保留英文原文，方便和仓库里的 `SKILL.md` 对照。

<!-- awesome-skills:catalog:start -->
> 数据源：[awesome-skills](https://github.com/ZJZ0405/awesome-skills) [`v0.8.0`](https://github.com/ZJZ0405/awesome-skills/releases/tag/v0.8.0) · 最近提交 [`351ed82`](https://github.com/ZJZ0405/awesome-skills/commit/351ed8233fbf90f42c63a8b2c8f34fa8a6d4eac4)（2026-11-30）
>
> **17** 个技能 · **80** 个工具别名 · 原创 2 个（`handoff`、`shell-review`），其余 15 个收录自上游。
>
> 本段由 `pnpm sync:skills` 自动生成，请勿手改。

| 技能 | 用途 | 许可证 |
| :--- | :--- | :--- |
| [`archify`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/archify) | Create validated architecture, workflow, sequence, data-flow, lifecycle/state, ERD… | Apache-2.0 |
| [`deep-explain`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/deep-explain) | Explain a mathematical concept or theorem in exhaustive reader-friendly detail, with… | MIT |
| [`formula-derivation`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/formula-derivation) | Structures and derives research formulas when the user wants to 推导公式, build a theory… | MIT |
| [`frontend-design`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/frontend-design) | Guidance for distinctive, intentional visual design when building new UI or reshaping… | Apache-2.0 |
| [`handoff`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/handoff) | Write a compact, source-linked handoff note so another session, agent, or machine can… | MIT |
| [`html-ppt`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/html-ppt) | HTML PPT Studio — author professional static HTML presentations in many styles… | MIT |
| [`lean-formalize`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/lean-formalize) | Develop and verify a mathematical proof in Lean, continue an incomplete Lean project… | MIT |
| [`mcp-builder`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/mcp-builder) | Guide for creating high-quality MCP (Model Context Protocol) servers that enable LLMs… | Apache-2.0 |
| [`nature-reader`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/nature-reader) | Create source-grounded Chinese-English paper readers with aligned text, figures… | Apache-2.0 |
| [`nature-shared`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/nature-shared) | Internal shared-reference support package for installed Nature Skills, including… | Apache-2.0 |
| [`results-analysis`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/results-analysis) | This skill should be used when the user asks to "analyze experimental results", "run… | MIT |
| [`results-report`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/results-report) | This skill should be used when the user asks to "write an experiment report"… | MIT |
| [`shell-review`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/shell-review) | Review shell scripts for destructive commands, quoting and portability bugs, and… | MIT |
| [`skill-creator`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/skill-creator) | Create new skills, modify and improve existing skills, and measure skill performance.… | Apache-2.0 |
| [`statistical-analysis`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/statistical-analysis) | Guided statistical analysis for research data - test selection, assumption checking… | MIT |
| [`status-report`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/status-report) | Generate a status report with KPIs, risks, and action items. Use when writing a weekly… | Apache-2.0 |
| [`webapp-testing`](https://github.com/ZJZ0405/awesome-skills/tree/main/skills/webapp-testing) | Toolkit for interacting with and testing local web applications using Playwright.… | Apache-2.0 |
<!-- awesome-skills:catalog:end -->

## 加自己的技能

从模板起手：

```sh
mkdir -p skills/my-skill
cp templates/skill/SKILL.md skills/my-skill/SKILL.md
$EDITOR skills/my-skill/SKILL.md

python3 scripts/validate.py      # frontmatter、链接、目录约定
python3 scripts/catalog.py       # 重新生成 README 表格、catalog.json、docs/tools.md
sh tests/test-install.sh         # 安装器回归测试
./install.sh --tool claude-code --skill my-skill
```

收录现成目录：

```sh
python3 scripts/import.py ~/Downloads/some-skill
python3 scripts/import.py ./vendor/some-skill --name my-skill
```

`import.py` 会保留原 `LICENSE`、把来源写进 `sources.json`，并拒绝覆盖同名技能（除非 `--force`）。命名要求很硬：只允许小写字母、数字和单个连字符，`name` 必须与目录名一致，`description` 最多 1024 字符。`SKILL.md` 建议控制在 500 行以内，细节拆到 `references/`。

## 维护者：同步上游

第三方技能不手工复制，而是走白名单 + lock：

```sh
python3 scripts/sync_upstreams.py --dry-run          # 看计划
python3 scripts/sync_upstreams.py --upstream anthropic
python3 scripts/sync_upstreams.py --check            # 上游是否已前进
python3 scripts/sync_upstreams.py --prune            # 清理上游已删除的技能
```

`upstreams.json` 是唯一需要手写的白名单；`upstreams.lock.json` 记录 commit 和每个 vendored 文件的 SHA-256，必须提交。vendored 技能视为只读，要改就复制成新名字并移出 `include`；只改一行行为时可以放 `patches/<skill>/` 下的 unified diff，同步时会先打补丁再算哈希。

仓库的 GitHub Actions 每周一开一个 `chore/sync-skills` PR，**不会自动合并**。

## 安全边界

技能本质上是**给 agent 的指令**，带 `scripts/` 的技能还可能执行命令。所以：

- 安装前至少读一遍 `skills/<name>/SKILL.md`，确认没有意外的网络访问或删除操作；
- 陌生环境先跑 `./install.sh --tool auto --dry-run`，看它准备往哪写；
- 用 `--force` 前想清楚备份在哪；
- 卸载用 `uninstall`，不要手工 `rm -rf` 一堆 skills 目录。

技能安装路径没有网络代码，这一点比“安装时顺手拉个最新版”更适合内网。bash 环境是独立可选命令：在线模式会访问软件源和 GitHub；`--offline` 只读本地 payload，`--config-only` 完全不联网。extras 里的 rtk/worktrunk 从本地校验过的 payload 安装；只有 OpenResearch 的 `--build` 会运行 pnpm/cargo，可能访问依赖源。

## 这份说明怎么保持更新

这一页里最容易过期的不是命令，而是**技能数量、版本、清单和下载链接**。所以正文手写，只把易变事实放进两组以 `awesome-skills:catalog` / `awesome-skills:download` 命名的 HTML 注释标记之间；脚本只替换这两段，不碰其他文字。

博客仓库里的 `scripts/sync-awesome-skills.mjs` 会拉取上游的 `VERSION`、`catalog.json`、`sources.json` 和 `lib/agents.tsv`，同时请求 GitHub Releases 的 latest，重写技能表和下载按钮，并顺带更新 frontmatter 的 `updated`。上游 README 的技能表本来就是 `scripts/catalog.py` 的产物，所以这里不解析 README 散文，只读同一批机器可读文件。本地手动同步：

```sh
pnpm sync:skills          # 重写标记块
pnpm sync:skills:check    # 只检查；过期时退出码 1
```

Releases API 临时失败时会保留旧按钮，只更新技能表，不会把下载卡片清空。

GitHub Actions 每天北京时间 09:17 跑一次，只有生成内容变化才提交；提交之后显式触发一次 Pages 部署。原因很实际：`GITHUB_TOKEN` 推的 commit 不会触发其他 workflow，不补这一步，仓库更新了但网站不会重建。

刻意没有在 Astro 构建期请求 GitHub API：静态站构建要保持离线、可复现，而且 raw / API 在国内并不稳定。生成结果落盘进 Markdown，构建只读本地文件；抓取失败时同步任务报错，站点照常发布旧版本。
