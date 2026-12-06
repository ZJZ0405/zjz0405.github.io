---
title: "MiniMax-M4 技术报告：算力约束下的模型智能扩展（中英对照）"
published: 2026-12-06T23:00:00+08:00
description: "MiniMax-M4 技术报告全文段落级中英对照：2.74T 原生多模态 MoE、MSA2 稀疏注意力、MFlashKV、28 个领域专家 RL、MOPD 与 Forge 后训练基础设施。"
tags: [MiniMax, MoE, MSA2, MFlashKV, RL, MOPD, 技术报告]
category: LLM Engine
bilingual: true
image: "/images/papers/minimax-m4/figures/fig-01.png"
draft: false
---

> **原文标题**：MiniMax-M4: Scaling Model Intelligence Under Compute Constraints  
> **中文标题**：MiniMax-M4：算力约束下的模型智能扩展  
> **原文作者**：MiniMax  
> **原文来源**：MiniMax-M4 Technical Report，MiniMax，2026-12-03，共 78 页（本地文件 `MiniMax_M4_Technical_Report.pdf`）  
> **官方研究页**：[MiniMax-AI/Research](https://github.com/MiniMax-AI/Research)（报告内引用）  
> **版权声明**：原文 © 2026 MiniMax，保留所有权利。本页为非官方中英对照译本，仅供学习与研究；原文权利归 MiniMax 所有。  
> **说明**：本文为段落级中英对照阅读稿；公式按原文位置裁剪，图表保留原文并配中文图注；参考文献保留英文原文。  
> **阅读模式**：页面顶部可切换「中英对照 / 中文 / English」。中英对照模式下，灰色块为英文原文，下方为中文译文。  

## 阅读提示

这是一份面向系统与模型协同设计的技术报告，核心线索有三条：

1. **算力效率**：在异构算力池上同时优化训练与推理效率，把执行推到硬件功耗墙。
2. **显存瓶颈**：用 MSA2 + MFlashKV 把 KV 缓存下沉到 SSD，绕开 HBM 容量限制。
3. **RL 扩展**：先用 28 个领域专家横向扩展，再用多教师同策略蒸馏（MOPD）收敛为单一模型。

阅读时可重点关注第 2、3、6 章：第 2 章讲架构，第 3 章讲训练/推理基础设施，第 6 章讲后训练与 RL 扩展。

## 摘要（Abstract）

<div class="bilingual-pair" id="S001">
<div class="bilingual-meta"><span class="bilingual-source">p.1 · S001</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We present MiniMax-M4, an open-weight, natively multimodal Mixture-of-Experts (MoE) model with 2.74T total parameters, 66B active parameters per token, and a 1M-token context window. To continue scaling model intelligence, we maximize compute efficiency through deep model–system codesign while expanding our usable compute capacity across a broader range of accelerators. Through hardware-aware model design, we push training and inference workloads to the hardware power wall, achieving high compute utilization. To mitigate HBM capacity constraints across diverse hardware, we introduce MiniMax Sparse Attention 2 (MSA2) alongside MFlashKV, enabling runtime KV caches to be offloaded directly to SSDs without compromising latency. Building on these foundations, we adopt a scale-out-then-scale-in strategy to scale the compute devoted to reinforcement learning (RL): we scale out across multiple clusters, collaborating with domain experts to train specialized models in parallel, and then scale in by consolidating their capabilities into a single unified model via multi-teacher on-policy distillation (MOPD). Evaluations show that M4 advances the intelligence frontier of open-weight models, demonstrating competitive performance on long-horizon coding and agentic tasks. At the same time, it delivers high inference efficiency—on the Ascend 950DT accelerator, M4 achieves higher throughput and lower latency than many smaller open-weight models running on GB300.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们提出 MiniMax-M4，这是一个开放权重的原生多模态混合专家（MoE）模型，总参数 2.74T，每 token 激活参数 66B，上下文窗口达 1M token。为了持续扩展模型智能，我们通过深度的模型—系统协同设计最大化算力效率，同时把可用算力扩展到更广泛的加速器上。借助硬件感知的模型设计，我们把训练与推理负载推到硬件功耗墙，实现高算力利用率。为缓解不同硬件上的 HBM 容量约束，我们提出 MiniMax 稀疏注意力 2（MSA2）与 MFlashKV，使运行时 KV 缓存可以直接下沉到 SSD，同时不牺牲延迟。在此基础上，我们采用“先横向扩展、再纵向收敛”（scale-out-then-scale-in）的策略来扩展强化学习（RL）算力：先在多个集群上横向铺开，与领域专家合作并行训练专用模型；再通过多教师同策略蒸馏（MOPD）将其能力收敛到单一统一模型中。评估表明，M4 推进了开放权重模型的智能前沿，在长程编程与智能体任务上展现出竞争力；同时具备很高的推理效率——在昇腾 950DT 加速器上，M4 的吞吐高于、延迟低于许多运行在 GB300 上的更小规模开放权重模型。

</div>
</div>
<figure class="paper-figure" id="F001">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 1：MiniMax-M4 智能体性能与服务效率总览</span><span class="paper-figure-source">p.1 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-01.png" alt="图 1" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 1 | Overview of MiniMax-M4 agentic performance and serving efficiency. (a) M4 sets a new open-weight state of the art across six core agentic benchmarks, closely approaching frontier proprietary models and surpassing them in certain domains. (b) Our architecture enables the 2.7T M4 on Huawei Ascend 950DT to match smaller peer models on NVIDIA's flagship GPUs. With 0.50× GB300's HBM capacity/bandwidth and 0.13× its FP4 peak computation (inset), M4 reaches 1,589 tps/chip at 100 tps/user, matching GB300 peers and beating all GB200 baselines.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 1：MiniMax-M4 智能体性能与服务效率总览。(a) M4 在六项核心智能体基准上刷新开放权重模型的 SOTA，逼近前沿闭源模型，并在部分领域实现超越。(b) 我们的架构使运行在华为昇腾 950DT 上的 2.7T M4 能够与运行在 NVIDIA 旗舰 GPU 上的更小规模同级模型相匹敌。在 HBM 容量/带宽仅为 GB300 的 0.50 倍、FP4 峰值算力仅为 0.13 倍（插图）的情况下，M4 仍达到每芯片 1,589 tps、每用户 100 tps，与 GB300 同级模型相当，并优于所有 GB200 基线。</p>
</div>
</figure>


<div class="bilingual-pair" id="S002">
<div class="bilingual-meta"><span class="bilingual-source">p.1 · S002</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

1Please send correspondence to model@minimax.io. 2NVIDIA GB200/GB300 data are sourced from SemiAnalysis InferenceX.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

1通讯请联系 model@minimax.io。2NVIDIA GB200/GB300 数据来自 SemiAnalysis InferenceX。

</div>
</div>
<div class="bilingual-pair" id="S003">
<div class="bilingual-meta"><span class="bilingual-source">p.1 · S003</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

© 2026 MiniMax. All rights reserved

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

© 2026 MiniMax。保留所有权利。

## 1. Introduction（引言）

</div>
</div>
<div class="bilingual-pair" id="S004">
<div class="bilingual-meta"><span class="bilingual-source">p.3 · S004</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Recent advances in large language models (LLMs) have ushered in an era of long-horizon agents (Anthropic, 2026b; OpenAI, 2026b). Driving this progress, scaling both model size and compute across pre-training, mid-training, and post-training continues to accelerate (OpenAI, 2026c), raising the ceiling of intelligence ever higher. Scaling both model size and reinforcement learning (RL) remains critical for pushing generalization and peak performance in specialized domains to their limits. However, this poses a new challenge for compute scale. Moreover, inference accounts for a growing share of compute throughout model development, making inference efficiency a central priority. Together, these realities motivate a dual objective: pushing the boundaries of open intelligence while maximizing the intelligence gained per unit of compute across both training and inference.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

大语言模型（LLM）的近期进展开启了长程智能体时代（Anthropic, 2026b; OpenAI, 2026b）。推动这一进展的，是模型规模与算力在预训练、中训练和后训练阶段的持续扩展（OpenAI, 2026c），它不断提升智能的上限。同时扩展模型规模与强化学习（RL）仍然是推动泛化能力、把特定领域的峰值性能推向极限的关键。然而，这也给算力规模带来了新的挑战。此外，推理在整个模型开发过程中所占的算力份额不断上升，使推理效率成为核心优先级。这些现实共同指向一个双重目标：既要拓展开放智能的边界，又要最大化训练与推理两端每单位算力所换来的智能。

</div>
</div>
<div class="bilingual-pair" id="S005">
<div class="bilingual-meta"><span class="bilingual-source">p.3 · S005</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To this end, we seek to alleviate compute bottlenecks across heterogeneous compute pools, harnessing diverse accelerators to speed up model development and support production-scale deployment. Accordingly, when designing large-parameter models, we need to simultaneously preserve high training and inference efficiency across a broad range of hardware configurations. However, many accelerators have limited HBM capacity. Meanwhile, in long-horizon agent workloads, each active request accumulates a progressively larger KV cache as its trajectory grows, reducing the number of requests that fit in HBM and limiting request concurrency. Larger models exacerbate this problem: their weights consume more HBM, leaving even less memory for active requests and further constraining serving throughput. This bottleneck impedes not only online serving, but also rollouts during model development.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为此，我们希望在异构算力池中缓解算力瓶颈，利用多种加速器加速模型开发并支撑生产级部署。相应地，在设计大参数模型时，我们必须在广泛的硬件配置上同时保持高训练效率与高推理效率。然而，许多加速器的 HBM 容量有限。与此同时，在长程智能体负载中，每个活跃请求都会随着轨迹增长而累积越来越大的 KV 缓存，减少能够装入 HBM 的请求数量，限制请求并发度。更大的模型会加剧这一问题：模型权重占用更多 HBM，留给活跃请求的显存更少，进一步约束服务吞吐。这一瓶颈不仅阻碍在线服务，也阻碍模型开发过程中的 rollout。

</div>
</div>
<div class="bilingual-pair" id="S006">
<div class="bilingual-meta"><span class="bilingual-source">p.3 · S006</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To overcome this challenge, we introduce MiniMax-M4, developed through a co-design effort that jointly optimizes model quality, inference latency, deployment cost, and hardware utilization during training. Specifically, to mitigate the HBM bottleneck across diverse hardware configurations, we design MiniMax Sparse Attention 2 (MSA2) alongside MFlashKV, enabling runtime KV caches to be offloaded directly to SSDs without compromising latency. To further alleviate compute bottlenecks, we adopt a highly sparse, long-context-efficient architecture that accounts for module-level operator efficiency across diverse workloads and precision settings. Alongside this architecture, we build a complete training and inference stack that drives most execution scenarios to the accelerator power wall, enabling us to fully utilize available compute.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为克服这一挑战，我们提出 MiniMax-M4。它通过协同设计，同时优化模型质量、推理延迟、部署成本和训练期间的硬件利用率。具体而言，为缓解不同硬件配置上的 HBM 瓶颈，我们设计了 MiniMax 稀疏注意力 2（MSA2）与 MFlashKV，使运行时 KV 缓存可以直接卸载到 SSD 而不牺牲延迟。为进一步缓解算力瓶颈，我们采用高度稀疏、长上下文高效的架构，并在多种负载与精度设置下考虑模块级算子效率。与该架构配套，我们构建了完整的训练与推理栈，使大多数执行场景都能逼近加速器功耗墙，从而充分利用可用算力。

</div>
</div>
<div class="bilingual-pair" id="S007">
<div class="bilingual-meta"><span class="bilingual-source">p.3 · S007</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We pre-train M4 on a large-scale multimodal corpus, applying sparse attention from scratch at a 24K sequence length. Mid-training then proceeds in three stages: the first two stages extend the context window to 192K and then to 1M tokens while introducing curated agentic trajectories at scale to smoothly bridge pre-training and post-training distributions, and the third stage performs supervised fine-tuning (SFT) on a trajectory-dominated mixture to cold-start the policy. For post-training, we adopt a scale-out-then-scale-in strategy: we first train 28 domain-specialized RL experts in parallel across multiple clusters, followed by multi-teacher on-policy distillation (MOPD) (Ma et al., 2026) to consolidate them into a single model. In terms of compute allocation, mid-training and RL amount to 20% and 21% of the pre-training compute budget, respectively. Training remained stable throughout, with no loss spikes, and the model continued to gain capabilities across all stages—most notably during RL—without clear signs of saturation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们在大规模多模态语料上预训练 M4，从零开始、以 24K 序列长度应用稀疏注意力。随后中训练分三个阶段进行：前两个阶段把上下文窗口依次扩展到 192K 和 1M token，同时大规模引入精选的智能体轨迹，以平滑衔接预训练与后训练的分布；第三阶段在以轨迹为主的混合数据上进行监督微调（SFT），对策略进行冷启动。后训练采用“先横向扩展、再纵向收敛”的策略：首先在多个集群上并行训练 28 个领域专用的 RL 专家，然后通过多教师同策略蒸馏（MOPD）（Ma et al., 2026）将其整合为单一模型。在算力分配上，中训练与 RL 分别占预训练算力预算的 20% 和 21%。整个训练过程保持稳定，没有出现 loss 尖峰；模型在所有阶段都持续获得能力提升——尤其是在 RL 阶段——且没有明显的饱和迹象。

</div>
</div>
<div class="bilingual-pair" id="S008">
<div class="bilingual-meta"><span class="bilingual-source">p.3 · S008</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

So far, M4 has delivered broad advances in coding and agentic capabilities:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

迄今为止，M4 在编程与智能体能力上取得了广泛进展：

</div>
</div>
<div class="bilingual-pair" id="S009">
<div class="bilingual-meta"><span class="bilingual-source">p.3 · S009</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Agentic Coding.** M4 delivers functionally correct and maintainable solutions, from everyday issue resolution to end-to-end application development, with strong performance on FrontierCode-AA 2.0, ProgramBench, and Vibe Code Bench. Its capabilities also extend to design, as demonstrated on Code Arena (WebDev Overall) and Design Arena (HTML). Beyond web interfaces and SVG, M4 uses code as a unified interface to produce complex artifacts across 3D modeling, game development, and video generation.
- **Research & Systems Engineering.** M4 combines deep reasoning, strategic planning, and long-horizon execution to tackle complex research and systems engineering tasks. Its performance on Posttrain Bench v1.2, Terminal Bench Science, and RSI-Infra Bench complements broader improvements across data processing, model training, kernel optimization, and challenging terminal-based workflows.
- **General Agent Capabilities.** M4 demonstrates strong performance on Agent Arena and OS-World v2.1, with improved adaptability and tool-use accuracy in complex agent environments. It delivers higher-quality outputs across knowledge-work tasks and reliably executes long-horizon desktop workflows across multiple applications, combining GUI interaction with tool use.
- **Finance & Business.** M4 applies its agentic capabilities to specialized financial and business workflows, with strong performance on Finance Agent v2, Frontier Finance, and Banker Tool Bench, as well as Tax Agent Bench and YC-Bench.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **智能体编程（Agentic Coding）。** M4 能给出功能正确且易于维护的解决方案，覆盖从日常 issue 修复到端到端应用开发，在 FrontierCode-AA 2.0、ProgramBench 和 Vibe Code Bench 上表现强劲。其能力也延伸到设计领域，在 Code Arena（WebDev Overall）和 Design Arena（HTML）上得到验证。除网页界面与 SVG 外，M4 还把代码作为统一接口，生成跨越 3D 建模、游戏开发和视频生成的复杂产物。
- **研究与系统工程（Research & Systems Engineering）。** M4 结合深度推理、战略规划与长程执行，处理复杂的研究与系统工程任务。它在 Posttrain Bench v1.2、Terminal Bench Science 和 RSI-Infra Bench 上的成绩，与它在数据处理、模型训练、内核优化和复杂终端工作流上的整体提升相辅相成。
- **通用智能体能力（General Agent Capabilities）。** M4 在 Agent Arena 和 OS-World v2.1 上表现强劲，在复杂智能体环境中具备更好的适应性与工具调用准确率。它在知识工作任务中输出更高质量的结果，并能跨多个应用可靠执行长程桌面工作流，把 GUI 交互与工具使用结合起来。
- **金融与商业（Finance & Business）。** M4 将其智能体能力应用于专门的金融与商业工作流，在 Finance Agent v2、Frontier Finance、Banker Tool Bench，以及 Tax Agent Bench 和 YC-Bench 上表现强劲。

</div>
</div>
<div class="bilingual-pair" id="S010">
<div class="bilingual-meta"><span class="bilingual-source">p.4 · S010</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

As shown in Figure 2, through the co-design of systems, model architectures, data, and algorithms, we can efficiently leverage a diverse set of accelerators for model development, while continuing to push the RL scaling frontier and hence the model intelligence.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

如图 2 所示，通过系统、模型架构、数据与算法的协同设计，我们能够高效利用多样化的加速器进行模型开发，同时持续推动 RL 扩展前沿，进而提升模型智能。

</div>
</div>
<figure class="paper-figure" id="F002">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 2：MiniMax-M4 后训练与 RL 扩展总览</span><span class="paper-figure-source">p.4 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-02.png" alt="图 2" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 2 | Overview of MiniMax-M4 post-training and RL scaling. Left: Built upon model–system–hardware co-design, post-training scales out 28 domain-specialized RL experts across multiple domains and scales in via multi-teacher on-policy distillation (MOPD) into a single model with frontier coding and agency at low latency and high throughput. Right: Scaling up RL compute from small-to-large-scale regimes yields non-saturating gains on the Composite Benchmark Index, with ongoing training (dashed arrow and shaded band) projecting continued scaling into the unexplored compute regime.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 2：MiniMax-M4 后训练与 RL 扩展总览。左：基于模型—系统—硬件协同设计，后训练先在多个领域横向扩展出 28 个领域专用 RL 专家，再通过多教师同策略蒸馏（MOPD）收敛为单一模型，兼具前沿编程与智能体能力，并保持低延迟、高吞吐。右：把 RL 算力从小规模扩展到大规模，在综合基准指数上带来非饱和增益；正在进行中的训练（虚线箭头与阴影带）预示继续扩展至尚未探索的算力区间。</p>
</div>
</figure>


## 2. Architecture（架构）

<div class="bilingual-pair" id="S011">
<div class="bilingual-meta"><span class="bilingual-source">p.4 · S011</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

M4 employs MSA2 (Lai et al., 2026b) across all attention layers (Figure 3). MSA2 retains the two-branch paradigm of MSA (Lai et al., 2026a), where a lightweight Index Branch scores the causal context at block granularity to select a sparse subset of key-value blocks, and a Main Branch computes exact softmax attention over the selected tokens. To overcome the KV-cache capacity, kernel arithmetic intensity, and long-context indexing bottlenecks of MSA, MSA2 introduces four architectural advances: (1) shared-KV Multi-Query Attention (MQA) (Shazeer, 2019) with rotary-free values, (2) fine-grained block-sparse attention, (3) a compressed multi-head indexer, and (4) indexer lookahead. We formulate MSA2 below and defer the roofline analyses and system co-design to Section 3.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

M4 在所有注意力层中使用 MSA2（Lai et al., 2026b）（图 3）。MSA2 保留了 MSA 的双分支范式（Lai et al., 2026a）：轻量的索引分支以块为粒度对因果上下文打分，选出一个稀疏的 KV 块子集；主分支则在被选中的 token 上计算精确的 softmax 注意力。为克服 MSA 在 KV 缓存容量、内核算术强度和长上下文索引方面的瓶颈，MSA2 引入了四项架构改进：(1) 采用不含旋转位置编码值向量的共享 KV 多查询注意力（MQA）（Shazeer, 2019）；(2) 细粒度块稀疏注意力；(3) 压缩多头索引器；(4) 索引器前瞻。下面给出 MSA2 的形式化描述，roofline 分析与系统协同设计留到第 3 节。

</div>
</div>
<figure class="paper-figure" id="F003">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 3：M4 架构总览</span><span class="paper-figure-source">p.5 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-03.png" alt="图 3" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 3 | Overview of M4 architecture. Text embeddings and MiniMax ViT features are processed by stacked MSA2 and MoE layers. For n≥2, the Main Branch performs sparse attention on x_n, while the lookahead Index Branch uses x'_{n−2}, compresses index keys by 4×, and selects top-k attention blocks. The MoE router combines shared and routed experts, routing each text token to its selected experts and applying block-wise expert-choice routing to visual tokens.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 3：M4 架构总览。文本嵌入与 MiniMax ViT 特征经过堆叠的 MSA2 与 MoE 层处理。对于 n≥2，主分支对 x_n 执行稀疏注意力，而前瞻索引分支使用 x'_{n−2}，把索引键压缩 4×，并选择 top-k 注意力块。MoE 路由器结合共享专家与路由专家，把每个文本 token 路由到其选中的专家，并对视觉 token 应用块级专家选择路由。</p>
</div>
</figure>


### 2.1. MiniMax Sparse Attention 2 (MSA2)（MiniMax 稀疏注意力 2）

<div class="bilingual-pair" id="S012">
<div class="bilingual-meta"><span class="bilingual-source">p.5 · S012</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Shared-KV MQA and Rotary-Free Values. The Main Branch of MSA2 adopts MQA with $H_q=128$ query heads sharing a single key-value head ($H_{kv}=1$), where each token caches one shared vector $\mathbf{c}_j\in\mathbb{R}^{d_h}$ of dimension $d_h=256$ per layer for both key and value. Concentrating 128 query heads onto a single shared vector reduces the per-token KV footprint by 4× relative to MSA while raising kernel arithmetic intensity by over an order of magnitude, amortizing softmax overhead, and reducing global gradient-accumulation traffic in the backward pass (Section 3.1). Rotary Position Embedding (RoPE) (Su et al., 2023) is applied to $d_R=64$ dimensions of each head, partitioning $\mathbf{c}_j$ into rotary and non-rotary subspaces $\mathbf{c}^R_j\in\mathbb{R}^{d_R}$ and $\mathbf{c}^N_j\in\mathbb{R}^{d_h-d_R}$:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**共享 KV 的 MQA 与无旋转值向量。** MSA2 的主分支采用 MQA：$H_q=128$ 个查询头共享单个键值头（$H_{kv}=1$）。每个 token 在每层只缓存一个共享向量 $\mathbf{c}_j\in\mathbb{R}^{d_h}$（$d_h=256$），同时用作键和值。把 128 个查询头集中到单个共享向量上，使每 token 的 KV 占用相对 MSA 降低 4 倍，同时把内核算术强度提升一个数量级以上，摊薄 softmax 开销，并减少反向传播中的全局梯度累积通信量（第 3.1 节）。RoPE（Su et al., 2023）被施加到每个头的 $d_R=64$ 个维度上，把 $\mathbf{c}_j$ 划分为旋转子空间与非旋转子空间 $\mathbf{c}^R_j\in\mathbb{R}^{d_R}$ 与 $\mathbf{c}^N_j\in\mathbb{R}^{d_h-d_R}$：

</div>
</div>
<div class="paper-equation" id="E001">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (1)</span><span class="paper-equation-source">p.5</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-001.png" alt="Equation (1)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S013">
<div class="bilingual-meta"><span class="bilingual-source">p.5 · S013</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $\mathbf{R}_j$ denotes the rotary transformation at position $j$. If the value instead reused the full rotated vector $\mathbf{k}_j$, the attention output would inherit absolute positional information; DeepSeek-V4 (DeepSeek-AI, 2026a) cancels this term via VO-RoPE (Su, 2025) by inversely rotating the output rotary subspace. Such cancellation holds only in exact arithmetic: when intermediate representations are stored in BF16 or FP8 between the two rotations, outlier channels within a rotary pair cause irreversible rounding errors, particularly on self-attended positions ($j=i$) where trailing-token value gradients suffer severe relative error. Restricting $\mathbf{v}_j$ to the 192 non-rotary dimensions avoids any inverse rotation while retaining the full 256-dimensional key without increasing the shared-KV footprint.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $\mathbf{R}_j$ 表示位置 $j$ 处的旋转变换。如果值向量改为复用完整的旋转向量 $\mathbf{k}_j$，注意力输出就会继承绝对位置信息；DeepSeek-V4（DeepSeek-AI, 2026a）通过 VO-RoPE（Su, 2025）对输出旋转子空间做逆旋转来抵消这一项。这种抵消只在精确算术下成立：当两次旋转之间的中间表示以 BF16 或 FP8 存储时，旋转对内的离群通道会造成不可逆的舍入误差，在自注意力位置（$j=i$）上尤其严重——此处尾 token 的值梯度会出现很大的相对误差。把 $\mathbf{v}_j$ 限制在 192 个非旋转维度上，既避免了任何逆旋转，又保留了完整的 256 维键，且不增加共享 KV 占用。

</div>
</div>
<div class="bilingual-pair" id="S014">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S014</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Fine-Grained Block-Sparse Attention. The causal context is partitioned into contiguous blocks $\mathcal{B}_b$ of $B_k$ tokens. For each query token $i$, the Index Branch selects a set $\mathcal{A}_i$ of $k$ blocks shared across all $H_q$ query heads, and the Main Branch computes exact softmax attention over the selected tokens:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**细粒度块稀疏注意力。** 因果上下文被划分为连续的块 $\mathcal{B}_b$，每块包含 $B_k$ 个 token。对每个查询 token $i$，索引分支在所有 $H_q$ 个查询头之间共享地选出一个含 $k$ 个块的集合 $\mathcal{A}_i$；主分支在选中 token 上计算精确的 softmax 注意力：

</div>
</div>
<div class="paper-equation" id="E002">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (2)</span><span class="paper-equation-source">p.6</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-002.png" alt="Equation (2)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S015">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S015</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $\mathbf{q}_{h,i}\in\mathbb{R}^{d_h}$ is the $h$-th query head after per-head normalization and partial RoPE, and the $H_q$ head outputs are concatenated and projected back to the hidden size. Whereas MSA relied on large blocks ($B_k=128$, $k=16$) to sustain kernel arithmetic intensity (Lai et al., 2026a), shared-KV MQA achieves high compute density across the query-head dimension independently of the block size. This decoupling allows MSA2 to set $B_k=16$ and $k=128$, retaining the 2,048-token attention budget at an 8× finer selection granularity to capture dispersed relevant tokens more precisely. Conversely, compared with token-level selection ($B_k=1$), retaining a 16-token block avoids severe indexing and I/O fragmentation: it substantially shrinks the candidate pool and index bit-width for long-context top-$k$ selection, while ensuring contiguous memory segments that align with hardware transfer granularities across both HBM and offloaded SSD storage (Sections 3.1 and 3.3).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $\mathbf{q}_{h,i}\in\mathbb{R}^{d_h}$ 是经过逐头归一化与部分 RoPE 后的第 $h$ 个查询头；$H_q$ 个头的输出拼接后投影回隐藏维度。MSA 依赖大块（$B_k=128$、$k=16$）来维持内核算术强度（Lai et al., 2026a），而共享 KV 的 MQA 在查询头维度上独立于块大小即可获得高计算密度。这种解耦使 MSA2 能够取 $B_k=16$、$k=128$，在保持 2048 token 注意力预算的同时，把选择粒度细化 8 倍，从而更精确地捕获分散的相关 token。反过来，与 token 级选择（$B_k=1$）相比，保留 16 token 的块又避免了严重的索引与 I/O 碎片化：它大幅缩小了长上下文 top-$k$ 选择的候选池和索引位宽，同时保证连续内存段与 HBM、卸载 SSD 存储的硬件传输粒度对齐（第 3.1、3.3 节）。

</div>
</div>
<div class="bilingual-pair" id="S016">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S016</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Compressed Multi-Head Indexer. Because all 128 query heads share one block selection $\mathcal{A}_i$, the Index Branch uses $H_I=16$ index query heads alongside a single index key head of dimension $d_I=128$ to capture diverse retrieval patterns across heads. Given the indexer input $\mathbf{x}^I$ (specified in Equation 6), index queries and keys are projected as

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**压缩多头索引器。** 由于全部 128 个查询头共享同一个块选择 $\mathcal{A}_i$，索引分支使用 $H_I=16$ 个索引查询头，并配以单个维度为 $d_I=128$ 的索引键头，以捕获不同头之间的多样检索模式。给定索引器输入 $\mathbf{x}^I$（见式 6），索引查询和键的投影为

</div>
</div>
<div class="paper-equation" id="E003">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (3)</span><span class="paper-equation-source">p.6</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-003.png" alt="Equation (3)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S017">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S017</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

with RoPE applied to $d_R=64$ of the $d_I$ dimensions. Since full-context indexing still grows quadratically in computation, MSA2 applies key-sequence compression (DeepSeek-AI, 2026a; Qiu et al., 2026), pooling each window $\mathcal{W}$ of four consecutive index keys within a document into one representative key via a learned per-layer query $\hat{\mathbf{q}}\in\mathbb{R}^{d_I}$:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 RoPE 施加到 $d_I$ 个维度中的 $d_R=64$ 个维度。由于全上下文索引的计算量仍按二次增长，MSA2 采用键序列压缩（DeepSeek-AI, 2026a; Qiu et al., 2026）：在一个文档内，每四个连续索引键组成的窗口 $\mathcal{W}$ 通过一个逐层可学习查询 $\hat{\mathbf{q}}\in\mathbb{R}^{d_I}$ 汇成一个代表键：

</div>
</div>
<div class="paper-equation" id="E004">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (4)</span><span class="paper-equation-source">p.6</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-004.png" alt="Equation (4)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S018">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S018</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

which reduces both indexer computation and key-cache storage by 4× (leaving four compressed keys per 16-token block) while the Main Branch attends to uncompressed keys and values. Each candidate block $b$ is then scored by the maximum scaled dot product over index heads and compressed windows, and the top-$k$ blocks are selected:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这把索引器计算和键缓存存储都降低 4 倍（每 16 token 块留下 4 个压缩键），而主分支仍对未压缩的键和值做注意力。随后，每个候选块 $b$ 由索引头与压缩窗口上的最大缩放点积打分，并选出 top-$k$ 块：

</div>
</div>
<div class="paper-equation" id="E005">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (5)</span><span class="paper-equation-source">p.6</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-005.png" alt="Equation (5)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S019">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S019</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where the first block of the sequence and the local blocks of the query are always included in $\mathcal{A}_i$. Inference scoring thus relies solely on matrix multiplications and max reductions without exponential evaluations. During training, the Index Branch is detached from the backbone and optimized with a KL loss that aligns each index head with the averaged attention distribution of its group of $H_q/H_I=8$ query heads over the selected tokens.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中序列的第一块和查询所在的局部块始终包含在 $\mathcal{A}_i$ 中。因此推理打分只依赖矩阵乘法和最大值归约，不需要指数运算。训练时，索引分支从主干分离，并用 KL 损失优化，使每个索引头对齐其所属 $H_q/H_I=8$ 个查询头在选中 token 上的平均注意力分布。

</div>
</div>
<div class="bilingual-pair" id="S020">
<div class="bilingual-meta"><span class="bilingual-source">p.7 · S020</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Indexer Lookahead. To move index scoring and offloaded KV-block transfers off the decoding critical path, MSA2 computes the block selection for layer $n$ at layer $n-m$, with a lookahead distance of $m=2$. For layers $n\ge m$, the Index Branch takes the residual stream $\mathbf{x}'_{n-m}$ of layer $n-m$ after its attention block and before its MoE block:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**索引器前瞻。** 为了把索引打分和 KV 块卸载传输移出解码关键路径，MSA2 在层 $n$ 于层 $n-m$ 处计算块选择，前瞻距离 $m=2$。对于 $n\ge m$ 的层，索引分支取层 $n-m$ 在注意力块之后、MoE 块之前的残差流 $\mathbf{x}'_{n-m}$：

</div>
</div>
<div class="paper-equation" id="E006">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (6)</span><span class="paper-equation-source">p.7</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-006.png" alt="Equation (6)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S021">
<div class="bilingual-meta"><span class="bilingual-source">p.7 · S021</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $\mathrm{RMSNorm}_n$ is the attention-input normalization of layer $n$. Layer $n$ retains its own indexer parameters ($\mathbf{W}_{IQ}$, $\mathbf{W}_{IK}$, normalizations, and $\hat{\mathbf{q}}$) and still feeds $\mathbf{x}_n$ to the Main Branch, while the first $m$ layers ($n<m$) use their own attention inputs without lookahead. Tapping the pre-MoE state $\mathbf{x}'_{n-2}$ provides a scheduling window of two MoE blocks and one attention block to overlap indexer computation with expert-parallel communication and asynchronously prefetch selected KV blocks from host memory or SSDs (Figure 11).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $\mathrm{RMSNorm}_n$ 是层 $n$ 的注意力输入归一化。层 $n$ 仍保留自己的索引器参数（$\mathbf{W}_{IQ}$、$\mathbf{W}_{IK}$、归一化和 $\hat{\mathbf{q}}$），并且仍把 $\mathbf{x}_n$ 送入主分支；前 $m$ 层（$n<m$）使用自己的注意力输入，不做前瞻。取用 MoE 前状态 $\mathbf{x}'_{n-2}$ 提供了两个 MoE 块加一个注意力块的调度窗口，使索引器计算能与专家并行通信重叠，并异步预取选中 KV 块（从主机内存或 SSD）（图 11）。

### 2.2. Multimodal Architecture（多模态架构）

</div>
</div>
<div class="bilingual-pair" id="S022">
<div class="bilingual-meta"><span class="bilingual-source">p.7 · S022</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

M4 is a native multimodal model jointly trained on text, images, and videos from the outset of pretraining. Its visual pathway processes images and videos within a unified spatiotemporal framework. It supports dynamic input resolutions, uses a Vision Transformer (ViT) with cross-frame attention and 3D rotary position embeddings, and compresses visual tokens along both spatial and temporal dimensions. The resulting continuous visual embeddings are interleaved with text embeddings in a single input sequence and processed by a shared backbone (Figure 4).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

M4 是一个原生多模态模型，从预训练伊始就在文本、图像和视频上联合训练。其视觉通路在统一的时空框架内处理图像与视频：支持动态输入分辨率，使用带跨帧注意力和三维旋转位置嵌入的视觉 Transformer（ViT），并沿空间与时间两个维度压缩视觉 token。得到的连续视觉嵌入与文本嵌入交错在单一输入序列中，由共享主干处理（图 4）。

</div>
</div>
<figure class="paper-figure" id="F004">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 4：M4 的视觉通路</span><span class="paper-figure-source">p.7 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-04.png" alt="图 4" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 4 | Vision pathway of M4. Images and video frames are resized to multiples of 28 pixels, grouped into 2×14×14 spatio-temporal patches, encoded by a 32-layer ViT with 3D RoPE, projected and merged 2 × 2 into language-model tokens, and interleaved with text.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 4：M4 的视觉通路。图像与视频帧被缩放到 28 像素的倍数，分组成 2×14×14 时空 patch，由带 3D RoPE 的 32 层 ViT 编码，投影并以 2×2 合并为语言模型 token，再与文本交错。</p>
</div>
</figure>


<div class="bilingual-pair" id="S023">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S023</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Dynamic-Resolution Input. We support dynamic-resolution inputs for images and videos. During training, each image or sampled video frame is resized to approximately preserve its aspect ratio, subject to a data-source-specific maximum pixel budget. The resized height and width are aligned to multiples of 28 pixels, corresponding to the 14 × 14 patch size and the 2 × 2 spatial merge window.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**动态分辨率输入。** 我们支持图像和视频的动态分辨率输入。训练时，每张图像或每个采样视频帧都会在数据源特定的最大像素预算下，按近似保持宽高比的方式缩放。缩放后的高和宽对齐到 28 像素的倍数，对应 $14\times14$ 的 patch 大小和 $2\times2$ 的空间合并窗口。

</div>
</div>
<div class="bilingual-pair" id="S024">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S024</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Vision Encoder. Our MiniMax ViT follows the backbone dimensions of ViT-H (Dosovitskiy et al., 2021) and contains approximately 631M parameters. Its Transformer blocks use GELU feed-forward layers, with pre-LayerNorm and residual connections around both the attention and feed-forward sublayers. The linear projections in both sublayers include biases. The encoder uses neither absolute positional embeddings nor a class token. Self-attention is bidirectional within each visual segment. Each image forms one segment, while videos are partitioned into segments containing at most $F_{\max}=4$ compressed frames, corresponding to at most 8 sampled input frames. A video segment also does not cross boundaries with text or images. All patches within a segment attend jointly across spatial locations and temporal groups, enabling cross-frame interactions while preventing attention across segment boundaries. For frames sharing a resized resolution of $H\times W$, each segment contains at most $F_{\max}(H/14)(W/14)$ encoder patches. Segments are packed with explicit boundaries and processed using variable-length attention, allowing different resolutions and frame counts within the same batch.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**视觉编码器。** 我们的 MiniMax ViT 沿用 ViT-H（Dosovitskiy et al., 2021）的主干维度，参数约 631M。其 Transformer 块使用 GELU 前馈层，采用前置 LayerNorm，并在注意力与 Feed-Forward 两个子层周围都有残差连接；两个子层的线性投影都带偏置。编码器不使用绝对位置嵌入，也不使用类别 token。每个视觉片段内部的自注意力是双向的。每张图像构成一个片段；视频则被划分为至多包含 $F_{\max}=4$ 个压缩帧（对应至多 8 个采样输入帧）的片段。视频片段也不会跨越文本或图像边界。片段内的所有 patch 在空间位置与时间组上联合注意力，从而支持跨帧交互，同时阻止跨片段边界的注意力。对于共享缩放分辨率 $H\times W$ 的帧，每个片段至多包含 $F_{\max}(H/14)(W/14)$ 个编码器 patch。片段以显式边界打包，并用变长注意力处理，从而在同一 batch 内容纳不同分辨率和帧数。

</div>
</div>
<div class="bilingual-pair" id="S025">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S025</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

3D Rotary Position Embedding. Each encoder patch is assigned a coordinate $(t,h,w)$, where $h$ and $w$ denote its spatial indices on the 14-pixel patch grid, and $t$ denotes the index of its compressed frame within the visual segment. Static images use $t=0$, while video segments use consecutive temporal indices starting from zero. We apply RoPE to queries and keys along the temporal, height, and width axes. Within each 80-dimensional attention head, 26 rotary dimensions are allocated to each axis, while the remaining 2 dimensions are left unchanged. Each axis uses the frequencies

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**三维旋转位置嵌入。** 每个编码器 patch 被赋予坐标 $(t,h,w)$，其中 $h$、$w$ 是其在 14 像素 patch 网格上的空间索引，$t$ 是其压缩帧在视觉片段内的索引。静态图像取 $t=0$，视频片段则从零开始使用连续时间索引。我们沿时间、高度和宽度三个轴对查询和键施加 RoPE。在每个 80 维注意力头中，每个轴分配 26 个旋转维度，剩余 2 维保持不变。每个轴使用如下频率：

</div>
</div>
<div class="paper-equation" id="E007">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (7)</span><span class="paper-equation-source">p.8</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-007.png" alt="Equation (7)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S026">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S026</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

with rotation angles $t\theta_j$, $h\theta_j$, and $w\theta_j$ for the corresponding coordinate axes. This formulation makes the positional contribution to query–key interactions depend on relative temporal and spatial offsets. Computing rotations directly from grid coordinates supports variable resolutions and aspect ratios without interpolating learned positional embeddings. Temporal indices restart at each segment boundary, while cross-segment ordering is preserved through the placement of visual embeddings in the language-model input sequence.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对应的旋转角分别为 $t\theta_j$、$h\theta_j$、$w\theta_j$。这种形式使查询—键交互中的位置贡献取决于相对时间与空间偏移。直接从网格坐标计算旋转，无需插值学习到的位置嵌入，即可支持可变分辨率与宽高比。时间索引在每个片段边界重新开始，而跨片段顺序通过视觉嵌入在语言模型输入序列中的放置位置来保持。

</div>
</div>
<div class="bilingual-pair" id="S027">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S027</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Spatio-Temporal Token Compression. Temporal compression takes place at the encoder input. Within each video segment, we group consecutive sampled frames into pairs, repeating the final frame if the frame count is odd. For a static image, we form a pair from two copies of the image. At each spatial patch location, we flatten the RGB values in the 2 × 14 × 14 spatiotemporal volume and apply a bias-free linear projection. This projection is equivalent to a 3D convolution with kernel size and stride 2 × 14 × 14. The encoder represents each frame pair as a single grid of patch embeddings, which we call a compressed frame. Spatial compression takes place at the encoder output. Patches are serialized in $(t,h_{\text{blk}},w_{\text{blk}},h_m,w_m)$ order, where $(h_m,w_m)$ indexes a position within a 2 × 2 merge window. The four outputs for each window are therefore consecutive. A GELU MLP projects each encoder output $\mathbf{h}_i$ to the language-model width. We concatenate the four projected vectors and fuse them with a second GELU MLP, giving

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**时空 token 压缩。** 时间压缩发生在编码器输入端。在每个视频片段内，我们把连续采样帧两两分组；若帧数为奇数，则重复最后一帧。对静态图像，则用图像的两份副本组成一对。在每个空间 patch 位置，我们把 $2\times14\times14$ 时空体积中的 RGB 值展平，并施加无偏置线性投影。该投影等价于核大小和步长均为 $2\times14\times14$ 的三维卷积。编码器把每对帧表示成单张 patch 嵌入网格，称为压缩帧。空间压缩发生在编码器输出端。Patch 按 $(t,h_{\text{blk}},w_{\text{blk}},h_m,w_m)$ 顺序序列化，其中 $(h_m,w_m)$ 索引 $2\times2$ 合并窗口内的位置，因此每个窗口的四个输出是连续的。一个 GELU MLP 把每个编码器输出 $\mathbf{h}_i$ 投影到语言模型宽度；我们拼接四个投影向量，再用第二个 GELU MLP 融合，得到：

</div>
</div>
<div class="paper-equation" id="E008">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (8)</span><span class="paper-equation-source">p.8</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-008.png" alt="Equation (8)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S028">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S028</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Each fused embedding corresponds to a 28 × 28 input region in an image or the same region across two video frames. Relative to one token per 14 × 14 patch per input frame, this gives a 4× reduction for images and an 8× reduction for full video frame pairs. In the decoder sequence, the fused embeddings fill the visual placeholder positions in order. Image boundary special tokens delimit the visual token sequence of each image or compressed video frame. We omit textual video timestamps during pretraining. The decoder applies its standard 1D RoPE across the full sequence, including visual segments and intervening text.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

每个融合嵌入对应图像中的 $28\times28$ 输入区域，或视频两帧中的同一区域。相对于每个输入帧每 $14\times14$ patch 一个 token，这使图像压缩 4 倍、完整视频帧对压缩 8 倍。在解码器序列中，融合嵌入按顺序填入视觉占位符位置。图像边界特殊 token 用来界定每张图像或每个压缩视频帧的视觉 token 序列。预训练时我们省略文本形式的视频时间戳。解码器在完整序列（包括视觉片段和中间文本）上施加标准的 1D RoPE。

### 2.3. Muon Optimizer（Muon 优化器）

</div>
</div>
<div class="bilingual-pair" id="S029">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S029</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We use Muon (Jordan et al., 2024) throughout training, adapting its update scaling, parameter selection, and matrix orthogonalization to our training setup. These adaptations ensure stable updates across the model's heterogeneous parameter groups and yield stronger downstream performance.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们在整个训练过程中使用 Muon（Jordan et al., 2024），并针对训练设置调整其更新缩放、参数选择和矩阵正交化。这些调整确保更新在模型异构参数组之间保持稳定，并带来更强的下游性能。

</div>
</div>
<div class="bilingual-pair" id="S030">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S030</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Update Scaling and Attention Stability. We scale the orthogonalized update for each $m\times n$ matrix by $0.2/\sqrt{\max(m,n)}$ (Liu et al., 2025). This targets the update root-mean-square (RMS) magnitude of approximately 0.2 observed for our AdamW (Loshchilov and Hutter, 2019) parameters, facilitating hyperparameter tuning. We combine Muon with per-head QK-Norm (Henry et al., 2020) to normalize query and key magnitudes.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**更新缩放与注意力稳定性。** 我们对每个 $m\times n$ 矩阵的正交化更新乘以 $0.2/\sqrt{\max(m,n)}$（Liu et al., 2025）。这使更新的均方根（RMS）幅度接近我们 AdamW（Loshchilov and Hutter, 2019）参数上观察到的约 0.2，便于超参数调优。我们还将 Muon 与逐头 QK-Norm（Henry et al., 2020）结合，以归一化查询和键的幅度。

</div>
</div>
<div class="bilingual-pair" id="S031">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S031</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Parameter Selection. Muon updates all two-dimensional matrix parameters except embeddings, the language-model heads, and ViT parameters. These exceptions and non-matrix parameters use AdamW. We initialize M4's vision encoder with a ViT pretrained using AdamW. During pretraining, we retain AdamW for the ViT, as switching to Muon degrades downstream performance.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**参数选择。** Muon 更新所有二维矩阵参数，但嵌入、语言模型头和 ViT 参数除外；这些例外以及非矩阵参数使用 AdamW。我们用 AdamW 预训练的 ViT 初始化 M4 的视觉编码器。预训练期间，ViT 继续使用 AdamW，因为切换到 Muon 会降低下游性能。

</div>
</div>
<div class="bilingual-pair" id="S032">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S032</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Semantic Matrix Boundaries. We separate the QKV projections by head, MLP fc1 into gate and up projections, MTP embedding-hidden fusion projection into embedding projection and hidden projection, and the MSA2 index-query projection by head. Each block is orthogonalized and rescaled using its own dimensions before being reassembled.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**语义矩阵边界。** 我们按头拆分 QKV 投影，把 MLP 的 fc1 拆成 gate 与 up 投影，把 MTP 的嵌入—隐藏融合投影拆成嵌入投影与隐藏投影，并把 MSA2 的索引查询投影按头拆分。每个块先用自己的维度做正交化和缩放，再重新组装。

</div>
</div>
<div class="bilingual-pair" id="S033">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S033</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Small singular values. Even with 10 Polar Express iterations (Amsel et al., 2026) under TF32, the update RMS in a few early and late layers remains substantially below 0.2. Their momentum matrices contain very small normalized singular values that the iteration does not bring sufficiently close to 1. We develop a 10-step Newton-Schulz schedule (Table 3 in Appendix C) that amplifies these smaller singular values while retaining comparable accuracy near 1. Figure 5 compares this schedule with Polar Express and the hybrid schedule used in DeepSeek-V4 (DeepSeek-AI, 2026a). The new schedule maps normalized singular values as small as $10^{-5}$ close to 1 and brings the observed update RMS of all Muon parameters close to 0.2.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**小奇异值。** 即便在 TF32 下使用 10 次 Polar Express 迭代（Amsel et al., 2026），少数早期和晚期层的更新 RMS 仍明显低于 0.2。它们的动量矩阵包含非常小的归一化奇异值，迭代无法把它们充分拉近 1。我们设计了一个 10 步 Newton–Schulz 调度（附录 C 表 3），在保持接近 1 的精度同时放大小奇异值。图 5 将该调度与 Polar Express 以及 DeepSeek-V4（DeepSeek-AI, 2026a）使用的混合调度进行比较。新调度把小至 $10^{-5}$ 的归一化奇异值映射到接近 1，并使所有 Muon 参数观察到的更新 RMS 接近 0.2。

</div>
</div>
<figure class="paper-figure" id="F005">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 5：左：M4 的调度把小至 10^-5 的奇异值映射到接近 1</span><span class="paper-figure-source">p.10 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-05.png" alt="图 5" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 5 | Left: the M4 schedule maps singular values as small as 10−5 close to 1. Right: precision around one is similar for all three schedules under TF32.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 5：左：M4 的调度把小至 10^-5 的奇异值映射到接近 1。右：在 TF32 下，三种调度在 1 附近的精度相近。</p>
</div>
</figure>


### 2.4. Additional Architectural Details（其他架构细节）

#### 2.4.1 模态分离的 MoE 负载均衡

<div class="bilingual-pair" id="S034">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S034</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Text Routing and Stateful Load Balancing. For text tokens, M4 uses per-expert routing biases to balance expert loads (Wang et al., 2024). Let $s_{i,e}=\sigma(\ell_{i,e})$ denote the bias-free affinity of token $i$ for expert $e$. The router selects $k$ experts according to the bias-adjusted scores $s_{i,e}+b_e$, while the routing weights are computed by renormalizing the bias-free scores over the selected experts:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**文本路由与有状态负载均衡。** 对于文本 token，M4 使用逐专家路由偏置来平衡专家负载（Wang et al., 2024）。设 $s_{i,e}=\sigma(\ell_{i,e})$ 为 token $i$ 对专家 $e$ 的无偏置亲和度。路由器按偏置调整后的分数 $s_{i,e}+b_e$ 选择 $k$ 个专家，而路由权重则通过在选中专家上重新归一化无偏置分数得到：

</div>
</div>
<div class="paper-equation" id="E009">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (9)</span><span class="paper-equation-source">p.10</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-009.png" alt="Equation (9)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S035">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S035</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We further regulate the update magnitude of $b_e$ using a bounded signed imbalance counter. If the imbalance persists in the same direction across consecutive steps, the counter increases and the update step grows up to a preset cap. When the direction reverses, we apply a corrective update and reset the counter.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们进一步用有界带符号不平衡计数器来调节 $b_e$ 的更新幅度。如果不平衡在连续步骤中保持同一方向，计数器递增，更新步长最多增长到预设上限。当方向反转时，我们施加纠正性更新并重置计数器。

</div>
</div>
<div class="bilingual-pair" id="S036">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S036</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Block-Wise Expert Choice for Vision. The similarity among visual tokens can cause them to share routing destinations and concentrate on a small subset of experts, creating expert hotspots, especially during long-context training. We address this issue through block-wise expert-choice routing, which bounds each expert's visual load while avoiding causal leakage. A visual block $\mathcal{B}$ is defined as a maximal contiguous span of visual tokens. Within each block, every expert independently selects the $c_B$ tokens with the highest bias-free affinity scores. The selected scores are normalized over experts for each token:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**面向视觉的块级专家选择。** 视觉 token 之间的相似性可能导致它们共享路由目的地并集中在少数专家上，形成专家热点，在长上下文训练中尤其明显。我们通过块级专家选择路由来解决这个问题：它限制每个专家的视觉负载，同时避免因果泄漏。视觉块 $\mathcal{B}$ 定义为视觉 token 的最大连续跨度。在每个块内，每个专家独立选择无偏置亲和度分数最高的 $c_B$ 个 token。被选中的分数按专家维度对每个 token 归一化：

</div>
</div>
<div class="paper-equation" id="E010">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (10)</span><span class="paper-equation-source">p.10</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-010.png" alt="Equation (10)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S037">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S037</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Gates for unselected token–expert pairs are zero. To prevent visual token distributions from perturbing the text routing state, only text tokens contribute to the expert load statistics that drive the bias update $b_e$ and the auxiliary load-balancing loss.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

未被选中的 token–专家对的 gate 为零。为防止视觉 token 分布扰动文本路由状态，只有文本 token 参与驱动偏置更新 $b_e$ 和辅助负载均衡损失的专家负载统计。

#### 2.4.2 量化感知训练

</div>
</div>
<div class="bilingual-pair" id="S038">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S038</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We apply quantization-aware training (QAT) starting from the 1M-token mid-training stage and continuing through SFT and RL. Training forward passes, RL rollouts, and inference deployment share the same quantization scheme, allowing the model to adapt to low-precision computation throughout these stages. Linear transformations in routed MoE experts use block-scaled FP4 quantization. We use one-dimensional (1D) block-wise quantization without randomized Hadamard transforms. Supported non-routed-expert linears in the FP8 scope include attention projections and shared-expert linears. For FP4 linears, per-token scaling and FP4 packing are fused to avoid intermediate memory traffic. Linear layers execute BF16 backward GEMMs using dequantized forward operands. This keeps backward computation consistent with the quantized forward pass. Sparse attention uses FP8 E4M3 qkv without block scaling. Both indexer queries and keys undergo block-scaled FP4 quantization. Their dequantized representations are used for BF16 score computation, exposing sparse selection to index quantization error during training. For the value gradient, backward reconstructs the probability operand $P$ from recomputed scores, log-sum-exp, and replayed scaling statistics, reproducing forward scaling and FP8 rounding. We use a forward–backward precision-matching idea similar to that in Attn-QAT (Zhang et al., 2026a).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们从 1M token 中训练阶段开始应用量化感知训练（QAT），并持续到 SFT 和 RL。训练前向、RL rollout 和推理部署共享同一量化方案，使模型在这些阶段中适应低精度计算。路由 MoE 专家中的线性变换使用块缩放 FP4 量化。我们使用不带随机 Hadamard 变换的一维（1D）块级量化。FP8 范围内的非路由专家线性层包括注意力投影和共享专家线性层。对于 FP4 线性层，逐 token 缩放与 FP4 打包被融合，以避免中间内存流量。线性层使用反量化的前向操作数执行 BF16 反向 GEMM，从而保持反向计算与量化前向一致。稀疏注意力使用不带块缩放的 FP8 E4M3 qkv。索引器查询和键都经过块缩放 FP4 量化，其反量化表示用于 BF16 分数计算，使稀疏选择在训练期间暴露于索引量化误差。对于值梯度，反向过程根据重算的分数、log-sum-exp 和重放的缩放统计重建概率操作数 $P$，复现前向缩放与 FP8 舍入。我们采用了类似 Attn-QAT（Zhang et al., 2026a）的前向—反向精度匹配思路。

#### 2.4.3 草稿模型

</div>
</div>
<div class="bilingual-pair" id="S039">
<div class="bilingual-meta"><span class="bilingual-source">p.11 · S039</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We equip M4 with a single multi-token prediction (MTP) module that is trained from scratch jointly with the main model, following the MTP design of our MiniMax-M2 series (Chen et al., 2026), to speed up the convergence of the main model. We then replace the MTP module with a five-layer dense DSpark draft model (Cheng et al., 2026), which is trained jointly with the main model from the 1M-token long-context training stage through all post-training stages. Following DeepSeek-V4.1-Flash (DeepSeek-AI, 2026b), the gradients of the DSpark loss are not backpropagated into the main model, so that the draft model is optimized independently and cannot perturb the representations learned by the main model.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们为 M4 配备单个多 token 预测（MTP）模块，参照 MiniMax-M2 系列的 MTP 设计（Chen et al., 2026），从零开始与主模型联合训练，以加速主模型收敛。随后，我们把 MTP 模块替换为五层稠密 DSpark 草稿模型（Cheng et al., 2026），从 1M token 长上下文训练阶段起，贯穿所有后训练阶段与主模型联合训练。参照 DeepSeek-V4.1-Flash（DeepSeek-AI, 2026b），DSpark 损失的梯度不回传到主模型，因此草稿模型独立优化，不会扰动主模型学到的表示。

#### 2.4.4 位置编码

</div>
</div>
<div class="bilingual-pair" id="S040">
<div class="bilingual-meta"><span class="bilingual-source">p.11 · S040</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

All text and visual tokens use unified 1D positions in the language-model backbone, with RoPE (Su et al., 2023) applied to a subset of channels in each head while leaving the remaining channels position-free. For long-context extension, we rescale rotary frequencies using YaRN (Peng et al., 2024). We omit YaRN's attention temperature scaling because the number of tokens selected by MSA2 does not grow with sequence length. In addition, the Main Branch and the Index Branch share the same rescaled frequencies.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

所有文本和视觉 token 在语言模型主干中使用统一的 1D 位置，RoPE（Su et al., 2023）施加到每个头的部分通道上，其余通道不带位置信息。对于长上下文扩展，我们使用 YaRN（Peng et al., 2024）重新缩放旋转频率。我们省略了 YaRN 的注意力温度缩放，因为 MSA2 选中的 token 数不随序列长度增长。此外，主分支与索引分支共享相同的重缩放频率。

## 3. General Infrastructures（通用基础设施）

### 3.1. System Design for MSA2（MSA2 的系统设计）

</div>
</div>
<div class="bilingual-pair" id="S041">
<div class="bilingual-meta"><span class="bilingual-source">p.11 · S041</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Selecting fewer tokens does not necessarily make sparse attention faster. Sparsity reduces useful attention computation, but execution time still depends on memory traffic and matrix computation efficiency. Limited KV reuse lowers arithmetic intensity, while underutilized MMA tiles and additional computation from padding or masking can diminish the benefits of sparsity. MSA2 is designed to align with GPU hardware characteristics, accounting for data reuse, MMA shapes, and the relative costs of MMA and special-function unit (SFU) operations. We examine four design choices in order: the Q/KV head ratio, head dimension, shared-KV representation, and KV block size.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

选中更少的 token 并不必然让稀疏注意力更快。稀疏性减少了有用的注意力计算，但执行时间仍取决于内存流量和矩阵计算效率。KV 复用不足会降低算术强度，而 MMA tile 利用率不足、padding 或 masking 带来的额外计算，也会侵蚀稀疏性带来的收益。MSA2 的设计目标是贴合 GPU 硬件特性，综合考虑数据复用、MMA 形状，以及 MMA 与特殊功能单元（SFU）操作的相对成本。我们依次考察四个设计选择：Q/KV 头比、头维度、共享 KV 表示和 KV 块大小。

</div>
</div>
<div class="bilingual-pair" id="S042">
<div class="bilingual-meta"><span class="bilingual-source">p.11 · S042</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Q/KV head ratio. In MSA2, query heads sharing a KV head at the same position also share the selected KV blocks. Packing these query heads along the row dimension of the score matrix allows them to reuse the same KV data. With too few query heads per KV head, this dimension may require padding to meet MMA shape requirements. Increasing the Q/KV head ratio therefore boosts both KV reuse and MMA tile utilization. Let $N$ denote the sequence length, $H_q$ and $H_{kv}$ the numbers of query and KV heads, and $G=H_q/H_{kv}$ the Q/KV head ratio. Each query position selects $k$ KV blocks per KV head, with $B_k$ tokens per block.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**Q/KV 头比。** 在 MSA2 中，同一位置共享一个 KV 头的查询头也共享被选中的 KV 块。把这些查询头沿 score 矩阵的行维度打包，可以让它们复用同一份 KV 数据。如果每个 KV 头对应的查询头太少，该维度可能需要 padding 才能满足 MMA 形状要求。因此，提高 Q/KV 头比既能增强 KV 复用，也能提升 MMA tile 利用率。设序列长度为 $N$，查询头数和 KV 头数分别为 $H_q$ 与 $H_{kv}$，Q/KV 头比为 $G=H_q/H_{kv}$。每个查询位置为每个 KV 头选择 $k$ 个 KV 块，每块包含 $B_k$ 个 token。

</div>
</div>
<div class="bilingual-pair" id="S043">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S043</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Let $d_k$ and $d_v$ denote the query/key and value dimensions. Counting each multiply-accumulate as two FLOPs, the two forward matrix multiplications require

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

设查询/键维度为 $d_k$，值维度为 $d_v$。把每次乘加计为两次 FLOP，前向的两个矩阵乘法需要

</div>
</div>
<div class="paper-equation" id="E011">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (11)</span><span class="paper-equation-source">p.12</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-011.png" alt="Equation (11)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S044">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S044</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Assuming one read per query vector, one write per output vector, and reuse of selected KV data across query heads sharing the same KV head, the memory traffic is

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

假设每个查询向量读一次、每个输出向量写一次，并且共享同一 KV 头的查询头之间复用选中的 KV 数据，则内存流量为

</div>
</div>
<div class="paper-equation" id="E012">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (12)</span><span class="paper-equation-source">p.12</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-012.png" alt="Equation (12)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S045">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S045</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $s_Q$, $s_O$, and $s_{KV}$ are the bytes per query vector, output vector, and selected KV token, respectively; $s_{KV}$ accounts for the shared KV representation. When selected KV reads dominate, $F_{MMA}/IO \approx 2G(d_k+d_v)/s_{KV}$. At fixed dimensions and precision, increasing $G$ raises the amount of matrix computation supported by each KV read. To increase KV reuse and meet the MMA shape requirements for efficient matrix unit execution, MSA2 uses $G=128$.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $s_Q$、$s_O$ 和 $s_{KV}$ 分别是每个查询向量、输出向量和选中 KV token 的字节数；$s_{KV}$ 体现了共享 KV 表示。当选中 KV 的读取占主导时，$F_{MMA}/IO \approx 2G(d_k+d_v)/s_{KV}$。在维度和精度固定时，增大 $G$ 会提高每次 KV 读取所支撑的矩阵计算量。为增强 KV 复用并满足高效矩阵单元执行的 MMA 形状要求，MSA2 取 $G=128$。

</div>
</div>
<div class="bilingual-pair" id="S046">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S046</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Head dimension. Matrix unit throughput has grown faster than the throughput of non-matrix operations such as exponential evaluation, shifting attention bottlenecks toward softmax (Zadouri et al., 2026). Lower-precision MMA further cuts matrix-compute latency without a matching increase in SFU exponential throughput, which can limit the end-to-end speedup of low-precision inference. Across all query positions and heads, the number of score exponentials and the matrix FLOPs per exponential are

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**头维度。** 矩阵单元吞吐的增长快于指数求值等非矩阵操作的吞吐，使注意力瓶颈逐渐转向 softmax（Zadouri et al., 2026）。更低精度的 MMA 进一步缩短矩阵计算延迟，但 SFU 的指数吞吐并未同步提升，这可能限制低精度推理的端到端加速。在所有查询位置和头上，score 指数运算的数量以及每个指数对应的矩阵 FLOP 为

</div>
</div>
<div class="paper-equation" id="E013">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (13)</span><span class="paper-equation-source">p.12</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-013.png" alt="Equation (13)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S047">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S047</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

A larger head dimension increases matrix work per score without increasing $N_{exp}$. At the same time, the head dimension must fit within the on-chip resource budgets of training and inference. In particular, the backward pass holds operands, intermediate results, and gradient accumulators concurrently on chip; enlarging the head dimension expands these buffers and can force smaller compute tiles, reducing data reuse, MMA throughput, and overall training efficiency. MSA2 adopts a head dimension of 256 to balance MMA work against exponential evaluation, preserve large backward tiles, and support efficient shared-KV reuse during inference.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

更大的头维度会增加每个 score 的矩阵计算量，却不增加 $N_{exp}$。与此同时，头维度必须落在训练和推理的片上资源预算之内。特别是反向传播会同时在片上保存操作数、中间结果和梯度累加器；增大大头维度会扩大这些缓冲区，可能迫使计算 tile 变小，降低数据复用、MMA 吞吐和整体训练效率。MSA2 采用 256 的头维度，在 MMA 计算与指数求值之间取得平衡，保留较大的反向 tile，并支持推理时高效的共享 KV 复用。

</div>
</div>
<div class="bilingual-pair" id="S048">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S048</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Shared KV. The backward traversal order determines which data can be reused on chip and which gradients require cross-workgroup reduction. With Q-outer/KV-inner traversal, each workgroup processes the query heads sharing a KV head at one query position, reuses $Q$ and $dO$ across the selected KV blocks, and accumulates $dQ$ on chip, whereas contributions from different queries to the same KV positions require global accumulation. With KV-outer/Q-inner traversal, tasks are assigned by logical KV block: $K$, $V$, and their gradients are reused and reduced locally within each block, while contributions from different blocks to the same $dQ$ require global accumulation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**共享 KV。** 反向遍历顺序决定了哪些数据可以在片上复用、哪些梯度需要跨工作组归约。采用 Q 外层 / KV 内层遍历时，每个工作组处理同一查询位置上共享一个 KV 头的查询头，在选中的 KV 块之间复用 $Q$ 与 $dO$，并在片上累加 $dQ$；而不同查询对同一 KV 位置的贡献则需要全局累加。采用 KV 外层 / Q 内层遍历时，任务按逻辑 KV 块分配：$K$、$V$ 及其梯度在块内复用并局部归约；而不同块对同一 $dQ$ 的贡献需要全局累加。

</div>
</div>
<div class="bilingual-pair" id="S049">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S049</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Let $T=kB_k$ denote the number of selected KV tokens. Under Q-outer/KV-inner traversal, $Q$ and $dO$ are reused, $dQ$ is accumulated on chip and written once, and $dK$ and $dV$ are accumulated through global atomics:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

设 $T=kB_k$ 为选中的 KV token 数。在 Q 外层 / KV 内层遍历下，$Q$ 与 $dO$ 被复用，$dQ$ 在片上累加并只写一次，$dK$ 与 $dV$ 通过全局原子操作累加：

</div>
</div>
<div class="paper-equation" id="E014">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (14)</span><span class="paper-equation-source">p.13</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-014.png" alt="Equation (14)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S050">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S050</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Under KV-outer/Q-inner traversal with one logical KV block per task, $K$, $V$, and their gradients are reused and reduced locally, while queries and output gradients are reloaded for each selected block and $dQ$ is accumulated globally across blocks:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 KV 外层 / Q 内层遍历下，每个任务对应一个逻辑 KV 块，$K$、$V$ 及其梯度在局部复用并归约；而查询和输出梯度对每个选中块都要重新加载，$dQ$ 则跨块全局累加：

</div>
</div>
<div class="paper-equation" id="E015">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (15)</span><span class="paper-equation-source">p.13</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-015.png" alt="Equation (15)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S051">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S051</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

At fixed $G$ and selected-token budget $T$, the Q-outer traffic above is independent of the logical block size $B_k$, whereas the repeated $Q$, $dO$ reads and atomic $dQ$ updates in KV-outer traversal scale as $1/B_k$. The ratio of inner-loop operand reads is

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 $G$ 和选中 token 预算 $T$ 固定时，上述 Q 外层遍历的流量与逻辑块大小 $B_k$ 无关；而 KV 外层遍历中重复的 $Q$、$dO$ 读取和原子 $dQ$ 更新按 $1/B_k$ 增长。内层操作数读取之比为

</div>
</div>
<div class="paper-equation" id="E016">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (16)</span><span class="paper-equation-source">p.13</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-016.png" alt="Equation (16)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S052">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S052</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Q-outer traversal therefore lowers repeated memory traffic under our large Q/KV head ratio and small logical block size. It also enables a sparse gather to pack multiple logical blocks into a larger compute tile, whereas tying each compute tile to a single small KV block constrains the MMA shape and limits matrix-unit throughput.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，在我们较大的 Q/KV 头比较小的逻辑块大小下，Q 外层遍历降低了重复内存流量。它还允许通过稀疏 gather 把多个逻辑块打包进更大的计算 tile；相反，若把每个计算 tile 绑定到单个小 KV 块，就会约束 MMA 形状并限制矩阵单元吞吐。

</div>
</div>
<div class="bilingual-pair" id="S053">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S053</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

These advantages come at the cost of global KV-gradient accumulation. Because different query tiles can contribute gradients to the same KV positions, updates must be performed atomically, consuming atomic throughput and introducing contention under concurrent writes to the same locations. In Equation 14, the logical read–modify–write traffic for FP32 $dK$, $dV$ atomics is four times the inner-loop $K$, $V$ read traffic.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这些优势的代价是全局 KV 梯度累加。由于不同查询 tile 可能对同一 KV 位置贡献梯度，更新必须以原子操作执行，这会消耗原子吞吐，并在并发写同一位置时引入竞争。在式 14 中，FP32 $dK$、$dV$ 原子操作对应的逻辑读—改—写流量是内层 $K$、$V$ 读取流量的四倍。

</div>
</div>
<div class="paper-equation" id="E017">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (17)</span><span class="paper-equation-source">p.14</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-017.png" alt="Equation (17)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S054">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S054</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

cutting atomic traffic to a fraction $d_k/(d_k+d_v)$ of the separate-KV baseline. Shared KV thus lowers global atomic-accumulation overhead while preserving the data reuse and flexible compute tiling of Q-outer traversal.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这把原子流量降到独立 KV 基线的 $d_k/(d_k+d_v)$。因此，共享 KV 在保留 Q 外层遍历的数据复用与灵活计算 tile 的同时，降低了全局原子累加开销。

</div>
</div>
<div class="bilingual-pair" id="S055">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S055</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

KV block size. Decoupling logical selection blocks from compute tiles lets both forward and backward use fine-grained selection while retaining larger matrix tiles. At a fixed context length and selected-token budget, smaller KV blocks increase both the candidate count and the number of blocks TopK must select. MSA2 adopts 16-token blocks to balance selection granularity against TopK overhead. Although index-key compression shrinks the index cache and indexer GEMM work, TopK still operates over blocks of the original sequence and thus sees an unchanged candidate count. In addition, with a block size of 16 and a head dimension of 256, each block of the 8-bit KV cache aligns exactly with a single 4 KiB SSD page, eliminating read amplification.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**KV 块大小。** 把逻辑选择块与计算 tile 解耦，使前向和反向都能使用细粒度选择，同时保留较大的矩阵 tile。在上下文长度和选中 token 预算固定时，更小的 KV 块会增加候选数量以及 TopK 需要选择的块数。MSA2 采用 16 token 的块，在选择粒度与 TopK 开销之间取得平衡。虽然索引键压缩缩小了索引缓存和索引器 GEMM 的工作量，但 TopK 仍在原序列的块上操作，因此候选数量不变。此外，在块大小为 16、头维度为 256 时，8 位 KV 缓存的每个块恰好对齐单个 4 KiB SSD 页，从而消除读放大。

</div>
</div>
<div class="bilingual-pair" id="S056">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S056</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To accelerate TopK computation, MSA2 uses FP16 selection scores. At a 1M-token context length, 16-token blocks yield 65,536 candidates, whose block IDs fit in 16 bits. We further pack each score's order-preserving 16-bit encoding together with its block ID into a single 32-bit key, enabling native 32-bit comparisons and subgroup-level reductions to process scores and IDs jointly.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为加速 TopK 计算，MSA2 使用 FP16 选择分数。在 1M token 上下文下，16 token 块产生 65,536 个候选，其块 ID 刚好可以用 16 位表示。我们进一步把每个分数的保序 16 位编码与其块 ID 打包进单个 32 位键，从而用原生 32 位比较和子组级归约同时处理分数与 ID。

</div>
</div>
<div class="bilingual-pair" id="S057">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S057</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Finally, we compare the achieved throughput (TFLOP/s) of the sparse attention kernels for QSA (Qiu et al., 2026), GLM DSA (GLM-5 Team et al., 2026), DeepSeek-V4-Pro CSA (DeepSeek-AI, 2026a), MSA (Lai et al., 2026a), and MSA2 (Figure 6). Timings cover only the attention kernels (excluding indexer computation and TopK selection), with each method retaining its native head configuration. Throughput is computed from useful attention FLOPs, including attention-probability recomputation in the backward pass. Relative to MSA, MSA2 delivers 3.98× the throughput in BF16 forward, 1.54× in BF16 backward, 4.48× in FP8 prefill, and 8.00× in FP8 decode. Across all four workloads, MSA2 achieves the highest throughput among the tested implementations and configurations.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

最后，我们比较 QSA（Qiu et al., 2026）、GLM DSA（GLM-5 Team et al., 2026）、DeepSeek-V4-Pro CSA（DeepSeek-AI, 2026a）、MSA（Lai et al., 2026a）与 MSA2 的稀疏注意力内核实测吞吐（TFLOP/s）（图 6）。计时只覆盖注意力内核（不含索引器计算与 TopK 选择），各方法保留其原生头配置。吞吐按有用的注意力 FLOP 计算，包括反向传播中的注意力概率重算。相对 MSA，MSA2 在 BF16 前向、BF16 反向、FP8 prefill 和 FP8 decode 下分别达到 3.98×、1.54×、4.48× 和 8.00× 的吞吐。在全部四种负载中，MSA2 在被测实现与配置中吞吐最高。

</div>
</div>
<figure class="paper-figure" id="F006">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 6：QSA、GLM DSA、DeepSeek-V4-Pro 压缩稀疏注意力（CSA）、MSA 与 MSA2 的相对稀疏注意力内核 TFLOP/s（MSA = 1×）</span><span class="paper-figure-source">p.12 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-06.png" alt="图 6" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 6 | Relative sparse attention kernel TFLOP/s for QSA, GLM DSA, DeepSeek-V4-Pro Compressed Sparse Attention (CSA), MSA, and MSA2 (MSA = 1×). Left: BF16 training. Right: FP8 prefill and decode.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 6：QSA、GLM DSA、DeepSeek-V4-Pro 压缩稀疏注意力（CSA）、MSA 与 MSA2 的相对稀疏注意力内核 TFLOP/s（MSA = 1×）。左：BF16 训练。右：FP8 prefill 与 decode。</p>
</div>
</figure>


### 3.2. Training Infrastructure（训练基础设施）

<div class="bilingual-pair" id="S058">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S058</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We optimize our training infrastructure for scalability, enabling reliable scaling across model size, cluster size, and context length. In large-scale training, any imbalance in execution time is amplified by synchronization overhead. Below, we present our load-balancing strategies for the MoE, vision-encoder, and attention components to sustain high Model FLOPs Utilization (MFU), together with an agent-driven fault-tolerance architecture that ensures training stability and maintains a high Effective Training Time Ratio (ETTR) (Kokolis et al., 2025).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们针对可扩展性优化训练基础设施，使其能够在模型规模、集群规模和上下文长度上可靠扩展。在大规模训练中，执行时间的任何不均衡都会被同步开销放大。下面介绍我们针对 MoE、视觉编码器和注意力组件的负载均衡策略，以维持较高的模型 FLOP 利用率（MFU）；同时介绍一个智能体驱动的容错架构，用于保障训练稳定性并维持较高的有效训练时间占比（ETTR）（Kokolis et al., 2025）。

</div>
</div>
<div class="bilingual-pair" id="S059">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S059</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Figure 7 provides an overview of our training scheduler. We decouple ViT execution from the LLM backbone (Kimi Team et al., 2026; Meituan LongCat Team, 2025). The ViT is replicated across all ranks, and its forward pass processes all visual inputs in the global batch before the LLM forward–backward schedule begins. Once the LLM schedule completes, we recompute the ViT activations and execute the ViT backward pass. ViT computation overlaps with the LLM's parameter all-gather and gradient-reduction operations. The LLM backbone uses an interleaved combined-1F1B pipeline schedule together with expert parallelism (EP) and context parallelism (CP). To reduce activation memory, we employ selective recomputation (Chen et al., 2016; Korthikanti et al., 2023) rather than activation offloading, as host–device transfers would compete with RDMA-based MoE token dispatch and combine for shared interconnect and memory bandwidth. We further lower peak memory by releasing MoE activations, FC1 outputs, EP communication buffers, and permutation gradients immediately after their last use. We bound host submission lookahead relative to pipeline receive dependencies during the cooldown phase to prevent pending allocations from accumulating.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

图 7 给出了训练调度器的总览。我们把 ViT 的执行与 LLM 主干解耦（Kimi Team et al., 2026; Meituan LongCat Team, 2025）。ViT 在所有 rank 上复制，其前向在 LLM 前向—反向调度开始前处理全局 batch 中的所有视觉输入。LLM 调度完成后，我们重算 ViT 激活并执行 ViT 反向。ViT 计算与 LLM 的参数 all-gather 和梯度归约操作重叠。LLM 主干采用交错式 combined-1F1B 流水调度，并结合专家并行（EP）与上下文并行（CP）。为降低激活内存，我们使用选择性重计算（Chen et al., 2016; Korthikanti et al., 2023）而非激活卸载，因为主机—设备传输会与基于 RDMA 的 MoE token dispatch/combine 争夺互联和内存带宽。我们还通过在最后一次使用后立即释放 MoE 激活、FC1 输出、EP 通信缓冲区和置换梯度来进一步降低峰值内存。在 cooldown 阶段，我们限制主机提交的前瞻量相对于流水接收依赖的提前程度，防止待处理分配不断累积。

</div>
</div>
<figure class="paper-figure" id="F007">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 7：训练调度器总览</span><span class="paper-figure-source">p.15 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-07.png" alt="图 7" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 7 | Overview of our training scheduler. (a) Interleaved combined-1F1B pipeline schedule for one training step with PP = 4, VPP = 2, and 8 micro-batches, where numbers denote micro-batch IDs. (b) Detailed view of the boxed forward-and-backward (F&amp;B) segment, illustrating the UltraEP replica operations and computation–communication overlap.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 7：训练调度器总览。(a) 一个训练步的交错式 combined-1F1B 流水调度，PP=4、VPP=2、8 个微批；数字表示微批 ID。(b) 方框内前向—反向（F&amp;B）片段的细节，展示 UltraEP 副本操作与计算—通信重叠。</p>
</div>
</figure>


#### 3.2.1 实时冗余专家

<div class="bilingual-pair" id="S060">
<div class="bilingual-meta"><span class="bilingual-source">p.15 · S060</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We adopt UltraEP (Wei et al., 2026), which replicates hot experts and reroutes tokens for every micro-batch and layer based on the exact post-gating load. Its original design keeps replication on the critical path: dispatch waits for replica weights, and compute kernels must reduce replica gradients before the next MoE layer begins. Both constraints conflict with interleaved combined-1F1B overlap, so we redesign the replica data path to support asynchronous weight synchronization and compute-light gradient reduction. The redesign remains compatible with DeepEP (Zhao et al., 2025) by obtaining its communicator from the framework, while eliminating the memory imbalance on ranks hosting hot experts.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们采用 UltraEP（Wei et al., 2026）：它根据门控后的精确负载，为每个微批和每一层复制热点专家并重路由 token。其原始设计把复制放在关键路径上：dispatch 需要等待副本权重，计算内核必须在下一次 MoE 层开始前归约副本梯度。这两个约束都与交错式 combined-1F1B 重叠冲突，因此我们重新设计了副本数据通路，以支持异步权重同步和轻计算梯度归约。新设计通过从框架获取 DeepEP（Zhao et al., 2025）的 communicator 保持兼容，同时消除了承载热点专家的 rank 上的内存不均衡。

</div>
</div>
<div class="bilingual-pair" id="S061">
<div class="bilingual-meta"><span class="bilingual-source">p.16 · S061</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Asynchronous weight synchronization. Replica weights are needed only by the expert GEMM, not by dispatch. We therefore send them during the paired attention forward and wait for them only before the expert GEMM. Because dispatch no longer serves as an implicit barrier, a per-peer release/acquire protocol confirms that all incoming transfers have completed.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**异步权重同步。** 副本权重只有专家 GEMM 需要，dispatch 并不需要。因此我们在配对的注意力前向期间发送权重，只在专家 GEMM 之前等待。由于 dispatch 不再是隐式屏障，我们使用逐 peer 的 release/acquire 协议确认所有传入传输均已完成。

</div>
</div>
<div class="bilingual-pair" id="S062">
<div class="bilingual-meta"><span class="bilingual-source">p.16 · S062</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Compute-light gradient reduction. Replica gradients must be reduced into the master's buffer while compute-intensive attention backward is running. We batch these chunked transfers through the GPU's DMA copy engines and pipeline them with a local reduction driven by an asynchronous bulk-copy unit, which leaves most of the compute capacity to the overlapped attention backward. This reduction starts only after the expert's weight gradients are complete, including under delayed weight-gradient computation (Qi et al., 2024). We also remove the cross-rank wait before replicas clear their buffers, which was the main source of long-tail delays.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**轻计算梯度归约。** 副本梯度必须在计算密集的注意力反向运行期间归约到主副本缓冲区。我们把这些分块传输通过 GPU 的 DMA 拷贝引擎批量提交，并与由异步批量拷贝单元驱动的本地归约流水化，从而把大部分计算能力留给重叠的注意力反向。该归约只在专家权重梯度完成后才开始，包括权重梯度计算被延迟的情况（Qi et al., 2024）。我们还去掉了副本清空缓冲区之前的跨 rank 等待，这一等待是长尾延迟的主要来源。

#### 3.2.2 视觉编码器的自适应负载均衡

</div>
</div>
<div class="bilingual-pair" id="S063">
<div class="bilingual-meta"><span class="bilingual-source">p.16 · S063</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Even with ViT decoupled from the LLM backbone, ViT load imbalance can still hurt end-to-end efficiency. We therefore cascade three independently toggleable tiers from coarse to fine, each resolving residual imbalance from the tier above (Figure 8).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

即使 ViT 已与 LLM 主干解耦，ViT 负载不均衡仍会损害端到端效率。因此，我们从粗到细级联三个可独立开关的层级，每一层都解决上一层残留的不均衡（图 8）。

</div>
</div>
<figure class="paper-figure" id="F008">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 8：视觉编码器的三级负载均衡，以一个样本贯穿全部层级为例：DP 级样本重分配、图像级 LPT 放置，以及针对尾部输入的 token 级 ViT-CP</span><span class="paper-figure-source">p.16 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-08.png" alt="图 8" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 8 | Three-tier load balancing for the vision encoder, following one example through all tiers: DP-level sample reassignment, image-level LPT placement, and token-level ViT-CP for tail inputs. Each tier starts from the result of the previous one. Dashed lines mark the average load per rank. One bar per rank; each block is one input, labeled by its sample.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 8：视觉编码器的三级负载均衡，以一个样本贯穿全部层级为例：DP 级样本重分配、图像级 LPT 放置，以及针对尾部输入的 token 级 ViT-CP。每一级都从上一级的结果开始。虚线标记每 rank 的平均负载。每个 rank 一根柱，每个块是一个输入，并按样本标注。</p>
</div>
</figure>


<div class="bilingual-pair" id="S064">
<div class="bilingual-meta"><span class="bilingual-source">p.16 · S064</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

DP-level balancing. Instead of binding samples to DP ranks by global batch position, we pre-assign samples to DP replicas and ranks by estimated ViT cost before loading, exchanging only per-sample metadata. Optional step-rotating, cross-node tie-breaking prevents large inputs from repeatedly landing on rank 0 or node 0.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**DP 级均衡。** 我们不再按全局 batch 位置把样本绑定到 DP rank，而是在加载前根据估计的 ViT 成本把样本预分配给 DP 副本和 rank，只交换逐样本元数据。可选的按步轮转、跨节点打破平局机制，可避免大输入反复落在 rank 0 或 node 0 上。

</div>
</div>
<div class="bilingual-pair" id="S065">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S065</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Image-level balancing. When resolutions and video lengths vary widely, whole samples remain too coarse. We migrate individual images from overloaded to underloaded ranks using min-heap longest-processing-time-first (LPT) scheduling (Graham, 1969), with a cost model quadratic in patch count to reflect attention compute.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**图像级均衡。** 当分辨率和视频长度差异很大时，以整个样本为单位仍过于粗糙。我们使用最小堆最长处理时间优先（LPT）调度（Graham, 1969），把单张图像从过载 rank 迁移到欠载 rank；成本模型与 patch 数呈二次关系，以反映注意力计算量。

</div>
</div>
<div class="bilingual-pair" id="S066">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S066</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Token-level balancing. Because a single high-resolution image or long video can still dominate, we avoid the always-on overhead of static context-parallel splitting by using virtual CP groups that evaluate token load and tail severity each iteration and activate ViT-CP only when needed. Active groups shard only the transformer blocks along tokens and scale replicated weight gradients by the active CP degree.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**Token 级均衡。** 由于单张高分辨率图像或长视频仍可能主导负载，我们避免静态上下文并行切分带来的常开开销，改用虚拟 CP 组：每个迭代评估 token 负载和尾部严重程度，只在需要时启用 ViT-CP。启用的组仅沿 token 维度切分 Transformer 块，并按活跃 CP 度缩放复制的权重梯度。

#### 3.2.3 基于 MSA2 的负载均衡长上下文训练

</div>
</div>
<div class="bilingual-pair" id="S067">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S067</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Context-Parallel framework for sparse attention. We use CP in both pre-training and post-training. Building on MagiAttention (Tao and Huang, 2025), we design MagiSparse, a CP framework tailored to the indexer–sparse–KL attention pattern (Lai et al., 2026b). It achieves balanced CP computation without padding tokens and fully overlaps communication with computation through volume reduction and topology-aware collectives with low compute-unit overhead.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**面向稀疏注意力的上下文并行框架。** 我们在预训练和后训练中都使用 CP。基于 MagiAttention（Tao and Huang, 2025），我们设计了 MagiSparse——一个面向“索引器—稀疏—KL”注意力模式的 CP 框架（Lai et al., 2026b）。它无需 padding token 即可实现 CP 计算均衡，并通过通信量归约（volume reduction）与低计算单元开销的拓扑感知集合通信，把通信与计算完全重叠。

</div>
</div>
<figure class="paper-figure" id="F009">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 9：MSA2 前向与反向传播中的计算—通信重叠</span><span class="paper-figure-source">p.17 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-09.png" alt="图 9" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 9 | Communication–computation overlap within MSA2 in the forward and backward passes.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 9：MSA2 前向与反向传播中的计算—通信重叠。</p>
</div>
</figure>


<div class="bilingual-pair" id="S068">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S068</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Figure 9 illustrates the basic computation–communication schedule. Each of the two MSA2 branches—the Index Branch and the Main Branch—contains computation stages that do not depend on remote history, which we use to overlap communication. In the forward pass, the index-$K$ exchange runs in parallel with main-branch projections, and the main-$KV$ exchange runs in parallel with indexer scoring and block selection. Once both complete, the Main Branch immediately executes sparse attention. The backward pass likewise exploits this cross-branch dependency structure, overlapping history exchanges and gradient reductions of one branch with the backward computation of the other.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

图 9 展示了基本的计算—通信调度。MSA2 的两个分支——索引分支和主分支——都包含不依赖远端历史的计算阶段，我们利用这些阶段重叠通信。前向时，索引 $K$ 的交换与主分支投影并行，主 $KV$ 的交换与索引器打分和块选择并行。两者完成后，主分支立即执行稀疏注意力。反向同样利用这种跨分支依赖结构，把一个分支的历史交换和梯度归约与另一个分支的反向计算重叠。

</div>
</div>
<div class="bilingual-pair" id="S069">
<div class="bilingual-meta"><span class="bilingual-source">p.18 · S069</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

KL backward prefetch. With core-attention recomputation enabled, we extend communication overlap to interleaved combined-1F1B pipeline scheduling under inter-node MoE load imbalance and EP communication bottlenecks (Figure 10). Because the indexer KL backward pass depends only on forward tensors and saved statistics, it can execute before downstream attention gradients become available. Without prefetching, attention recomputation and KL-gradient computation wait on the MoE dispatch-backward dependency, leaving limited overlap for KV communication. Prefetching moves these operations ahead of the MoE dependency: it overlaps $K/KV$ exchanges with the MLP forward pass, and overlaps attention recomputation and KL backward with MoE dispatch-backward communication. The main attention backward pass then reuses the prefetched results, while $dK$ and $dKV$ reductions overlap with the remaining backward computation to reduce communication-induced stalls.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**KL 反向预取。** 在启用核心注意力重计算后，我们把通信重叠扩展到节点间 MoE 负载不均衡和 EP 通信瓶颈下的交错式 combined-1F1B 流水调度（图 10）。由于索引器 KL 反向只依赖前向张量和保存的统计量，它可以在下游注意力梯度可用之前执行。若不预取，注意力重算和 KL 梯度计算要等待 MoE dispatch 反向依赖，留给 KV 通信的重叠空间有限。预取把这些操作提前到 MoE 依赖之前：让 $K/KV$ 交换与 MLP 前向重叠，让注意力重算与 KL 反向跟 MoE dispatch 反向通信重叠。随后主注意力反向复用预取结果，$dK$ 与 $dKV$ 归约与剩余反向计算重叠，从而减少通信导致的停顿。

</div>
</div>
<figure class="paper-figure" id="F010">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 10：KL 反向预取使 1F1B 调度中的计算—通信重叠成为可能；时间为示意，虚线框标记暴露的等待</span><span class="paper-figure-source">p.18 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-10.png" alt="图 10" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 10 | KL backward prefetch enables computation–communication overlap in 1F1B scheduling; timings are schematic, and dashed boxes mark exposed waits.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 10：KL 反向预取使 1F1B 调度中的计算—通信重叠成为可能；时间为示意，虚线框标记暴露的等待。</p>
</div>
</figure>


#### 3.2.4 训练稳定性

<div class="bilingual-pair" id="S070">
<div class="bilingual-meta"><span class="bilingual-source">p.18 · S070</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Failures are routine rather than exceptional (Grattafiori et al., 2024; Kokolis et al., 2025; Salpekar et al., 2026; Wan et al., 2025b): expert-parallel and collective-communication timeouts, hardware ECC errors, and numerical NaNs, some caused by silent data corruption (Lei et al., 2026; Ma et al., 2025), all interrupt the job and force a restart. Each interruption wastes cluster time, and the total waste depends on how often failures occur and how long each one takes to resolve. We break down the time lost per failure as

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

故障是常态而非例外（Grattafiori et al., 2024; Kokolis et al., 2025; Salpekar et al., 2026; Wan et al., 2025b）：专家并行与集合通信超时、硬件 ECC 错误、数值 NaN（部分由静默数据损坏引起）（Lei et al., 2026; Ma et al., 2025）都会中断任务并强制重启。每次中断都浪费集群时间，总浪费取决于故障发生频率和每次故障的解决时长。我们把每次故障损失的时间分解为

</div>
</div>
<div class="paper-equation" id="E018">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (18)</span><span class="paper-equation-source">p.18</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-018.png" alt="Equation (18)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S071">
<div class="bilingual-meta"><span class="bilingual-source">p.18 · S071</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $T_{\mathrm{detect}}$ is the time to notice the failure, $T_{\mathrm{diagnose}}$ the time to find its root cause, $T_{\mathrm{restart}}$ the time to bring the job back up, and $T_{\mathrm{reload}}$ the time to reload the last checkpoint and recover the progress lost since it was saved. Agent-driven root-cause analysis reduces $T_{\mathrm{detect}}$ and $T_{\mathrm{diagnose}}$, and removes recurring faults at their source. Fast recovery reduces $T_{\mathrm{restart}}$ and $T_{\mathrm{reload}}$.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $T_{\mathrm{detect}}$ 是发现故障的时间，$T_{\mathrm{diagnose}}$ 是定位根因的时间，$T_{\mathrm{restart}}$ 是恢复任务运行的时间，$T_{\mathrm{reload}}$ 是重载最近 checkpoint 并恢复自保存以来丢失进度的时间。智能体驱动的根因分析降低 $T_{\mathrm{detect}}$ 和 $T_{\mathrm{diagnose}}$，并从源头消除复发性故障；快速恢复则降低 $T_{\mathrm{restart}}$ 和 $T_{\mathrm{reload}}$。

</div>
</div>
<div class="bilingual-pair" id="S072">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S072</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Agent-Driven Root-Cause Analysis. Preventing recurring failures requires detecting faults and eliminating their root causes. Following prior production systems (Grattafiori et al., 2024; Jiang et al., 2024; Wan et al., 2025b), we build full-stack visibility through a three-layer telemetry infrastructure:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**智能体驱动的根因分析。** 要防止故障复发，必须检测故障并消除其根因。参考此前的生产系统（Grattafiori et al., 2024; Jiang et al., 2024; Wan et al., 2025b），我们通过三层遥测基础设施构建全栈可观测性：

</div>
</div>
<div class="bilingual-pair" id="S073">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S073</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Hardware layer.** Performs hardware fault inspection, network diagnostics, and high-precision node monitoring to catch degraded GPUs, links, and nodes, including fail-slow anomalies (Wu et al., 2025; Xiong et al., 2024).
- **Middleware layer.** Deploys collective-communication and expert-parallel inspectors, pyspy (Frederickson, 2026), a GPU kernel debugger, and the PyTorch Flight Recorder (PyTorch, 2026) to capture transient execution and hang states that persist after job exit (Deng et al., 2025; Gu et al., 2026).
- **Application layer.** Integrates structured logging and periodic, fine-grained GPU event profiling into the training framework, timing every pipeline operation on every rank under a globally aligned clock (Jiang et al., 2024; Zhou et al., 2026).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **硬件层。** 执行硬件故障检查、网络诊断和高精度节点监控，以捕获性能退化的 GPU、链路和节点，包括 fail-slow 异常（Wu et al., 2025; Xiong et al., 2024）。
- **中间件层。** 部署集合通信与专家并行检查器、pyspy（Frederickson, 2026）、GPU 内核调试器，以及 PyTorch Flight Recorder（PyTorch, 2026），以捕获任务退出后仍然残留的瞬时执行状态和挂起状态（Deng et al., 2025; Gu et al., 2026）。
- **应用层。** 把结构化日志和周期性细粒度 GPU 事件剖析集成到训练框架中，在全局对齐时钟下对每个 rank 上的每个流水操作计时（Jiang et al., 2024; Zhou et al., 2026）。

</div>
</div>
<div class="bilingual-pair" id="S074">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S074</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Because manually correlating this heterogeneous telemetry does not scale, we pair an LLM agent —encoding expert diagnostic workflows as reusable skills—with specialized analysis tools to autonomously query metrics, inspect logs, and cross-check evidence across layers.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

由于人工关联这些异构遥测数据无法扩展，我们把一个 LLM 智能体——将专家诊断流程编码为可复用技能——与专门的分析工具配对，自主查询指标、检查日志，并跨层交叉验证证据。

</div>
</div>
<div class="bilingual-pair" id="S075">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S075</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

A central tool is MGraph (Ao et al., 2026), our all-rank dependency-graph execution analyzer. In synchronous training, one degraded GPU stalls dependent peers, making waiting ranks victims rather than root causes (Wu et al., 2025; Yao et al., 2025). MGraph maps runtime latencies onto an all-rank execution dependency graph, sharing graph templates across structurally identical ranks for fast full-cluster analysis. Using critical-path analysis and what-if replay (Lin et al., 2025)—resetting suspect operation latencies to healthy baselines to estimate recoverable step time—MGraph isolates root-cause operations and ranks while also supporting step-level profiling and optimization. Pairing the LLM agent's cross-layer reasoning with MGraph's precise execution modeling makes root-cause analysis fast and largely automated.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

一个核心工具是 MGraph（Ao et al., 2026），这是我们全 rank 的依赖图执行分析器。在同步训练中，一块性能退化的 GPU 会拖住依赖它的 peer，使等待中的 rank 成为受害者而非根因（Wu et al., 2025; Yao et al., 2025）。MGraph 把运行时延迟映射到全 rank 执行依赖图上，并在结构相同的 rank 之间共享图模板，从而快速完成全集群分析。借助关键路径分析和 what-if 重放（Lin et al., 2025）——把可疑操作的延迟重置为健康基线，以估计可恢复的步时间——MGraph 能定位根因操作和 rank，同时支持步级剖析与优化。LLM 智能体的跨层推理与 MGraph 的精确执行建模相结合，使根因分析快速且基本自动化。

</div>
</div>
<div class="bilingual-pair" id="S076">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S076</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Minimizing Failure-Recovery Overhead. After resolving the root cause, recovery incurs job startup overhead ($T_{\mathrm{restart}}$) plus checkpoint reload and lost progress ($T_{\mathrm{reload}}$). To shrink these costs, we prebuild C++ extensions into the container image, load compiled Triton (Tillet et al., 2019) kernels and autotuning results from a shared cache, fetch dataset indices once per node, and prefetch checkpoints into the page cache during initialization. Finally, a startup warm-up pass initializes collective communication and JIT kernels so one-time setup latency does not slow down the first iterations.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**最小化故障恢复开销。** 解决根因后，恢复会产生任务启动开销（$T_{\mathrm{restart}}$）以及 checkpoint 重载与进度丢失（$T_{\mathrm{reload}}$）。为压缩这些成本，我们预先把 C++ 扩展构建进容器镜像，从共享缓存加载编译好的 Triton（Tillet et al., 2019）内核和自动调优结果，每节点只取一次数据集索引，并在初始化期间把 checkpoint 预取到页缓存。最后，一次启动预热初始化集合通信和 JIT 内核，使一次性设置延迟不会拖慢最初的迭代。

</div>
</div>
<div class="bilingual-pair" id="S077">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S077</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Because lost progress per failure is bounded by the checkpoint interval, we move checkpointing off the training critical path via asynchronous saving (Mohan et al., 2021; Wan et al., 2025a). Training stalls only while parameters and optimizer states are copied into pinned /dev/shm buffers; the trainer then passes buffer references to a background worker, avoiding costly inter-process GPU memory sharing under expandable allocator segments. These buffers also serve as a node-local, in-memory checkpoint tier (Wang et al., 2023) flushed asynchronously to persistent storage. Combined with cached metadata, skipped redundant validation, and iterative state-dict traversal, this supports much more frequent checkpointing and reduces progress lost per failure.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

由于每次故障丢失的进度受 checkpoint 间隔限制，我们通过异步保存把 checkpoint 移出训练关键路径（Mohan et al., 2021; Wan et al., 2025a）。训练只在参数和优化器状态拷贝到固定的 /dev/shm 缓冲区时停顿；随后 trainer 把缓冲区引用传给后台 worker，从而避免可扩展分配器段下昂贵的进程间 GPU 内存共享。这些缓冲区同时充当节点本地的内存 checkpoint 层（Wang et al., 2023），并异步刷写到持久化存储。配合元数据缓存、跳过冗余校验和迭代式 state-dict 遍历，这支持更频繁的 checkpoint，并减少每次故障丢失的进度。

### 3.3. Inference Framework（推理框架）

</div>
</div>
<div class="bilingual-pair" id="S078">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S078</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Through the hardware-aware design of its MSA2 and MoE modules, M4 supports efficient deployment across diverse hardware platforms and can leverage DRAM or SSDs for runtime KV storage. In this section, we first present kernel- and execution-level optimizations, illustrated by our implementations on the Zhenwu M890 and Ascend 950DT supernodes. We then introduce MFlashKV, which alleviates HBM capacity constraints in long-context serving via SSD-backed KV storage while overlapping data fetching with model computation. Next, we describe attention–FFN disaggregation (AFD), which boosts concurrent decoding throughput on non-supernode devices by coordinating attention and expert batching, and power-aware tuning, which mitigates frequency throttling on downstream kernels under sustained high utilization. Finally, we present Fast MegaEngine for ultra-low-latency decoding.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

借助 MSA2 与 MoE 模块的硬件感知设计，M4 支持在多种硬件平台上高效部署，并可利用 DRAM 或 SSD 作为运行时 KV 存储。本节首先介绍内核级与执行级优化，并以我们在振武 M890 和昇腾 950DT 超节点上的实现为例；随后介绍 MFlashKV：它通过 SSD 后备的 KV 存储缓解长上下文服务中的 HBM 容量约束，同时把数据取回与模型计算重叠；接着介绍注意力—FFN 解耦（AFD），它通过协调注意力与专家批处理来提升非超节点设备上的并发解码吞吐，以及功耗感知调优，用于缓解持续高利用率下下游内核的降频；最后介绍用于超低延迟解码的 Fast MegaEngine。

#### 3.3.1 国产超节点上的内核与部署优化

</div>
</div>
<div class="bilingual-pair" id="S079">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S079</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

At the kernel and execution level, inference efficiency depends on both operator cost and the work exposed on the critical path. Using our deployments on the Zhenwu M890 and Ascend 950DT supernodes—where inter-device communication is extremely fast and compute and memory bandwidth are tightly balanced—we illustrate three complementary optimizations targeting sparse-attention computation, indexer scheduling, and tensor-parallel memory traffic. Together, these optimizations reduce redundant computation, overlap index selection with main-branch execution, and eliminate intermediate memory transfers, improving both kernel efficiency and end-to-end inference latency.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在内核与执行层面，推理效率既取决于算子成本，也取决于暴露在关键路径上的工作量。以我们在振武 M890 与昇腾 950DT 超节点上的部署为例——这些设备的跨设备通信极快，计算与内存带宽也高度均衡——我们展示三项互补优化，分别针对稀疏注意力计算、索引器调度和张量并行内存流量。三项优化共同减少冗余计算、把索引选择与主分支执行重叠，并消除中间内存传输，从而同时提升内核效率与端到端推理延迟。

</div>
</div>
<div class="bilingual-pair" id="S080">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S080</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Speculative online softmax for MSA2 sparse attention. This optimization exploits an empirical property of the indexer: tokens receiving high indexer scores largely coincide with those receiving high scores in main attention. Moreover, because TopK emits selected KV blocks in descending order of indexer score, the blocks visited first during sparse traversal almost always contain the true maximum, so the running maximum of the softmax rarely changes after the first block. Online softmax is in fact invariant to the choice of this reference value—as long as the numerator and denominator share the same reference $m$, the result is independent of whether $m$ is the true maximum. Exploiting this property, our kernel speculatively accumulates unnormalized weights $P=\exp(S-m)$ (where $S$ denotes the main-attention logits) under the assumption that $m$ requires no further updates, thereby eliminating per-block max reductions and output rescaling, the latter being particularly costly in long-sequence, many-block sparse regimes. The kernel falls back to the full online softmax update only when this assumption is violated. This fallback preserves numerical accuracy while accelerating the MSA2 kernel by roughly 10%.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**面向 MSA2 稀疏注意力的推测式在线 softmax。** 该优化利用了索引器的一个经验性质：获得高索引分数的 token，在很大程度上与主注意力中获得高分的 token 重合。此外，由于 TopK 按索引分数降序输出选中的 KV 块，稀疏遍历中最先访问的块几乎总包含真实最大值，因此 softmax 的运行最大值在第一个块之后很少变化。事实上，在线 softmax 对参考值的选择是不变的——只要分子和分母共享同一个参考 $m$，结果就与 $m$ 是否为真实最大值无关。利用这一性质，我们的内核在“$m$ 无需再更新”的假设下，推测式地累加未归一化权重 $P=\exp(S-m)$（$S$ 为主注意力 logits），从而消除逐块最大值归约和输出重缩放；后者在长序列、多块的稀疏场景中尤其昂贵。只有当该假设被违反时，内核才回退到完整的在线 softmax 更新。该回退在保持数值精度的同时，使 MSA2 内核加速约 10%。

</div>
</div>
<div class="bilingual-pair" id="S081">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S081</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Standalone placement of the 2-layer lookahead indexer. M4 employs a 2-layer lookahead indexer originally designed to overlap indexer computation with communication. On domestic supernodes, however, inter-device communication is already so fast that such overlap yields limited benefit, leaving the indexer as a serialized step on the main model's critical path. We therefore decouple the indexer from the main model and place it on a separate group of devices, using a device allocation ratio that allows indexer computation to proceed independently and in parallel with the main model's forward path. This layout reduces end-to-end inference latency by about 10%, with less than a 2% reduction in throughput.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**两层前瞻索引器的独立部署。** M4 采用两层前瞻索引器，其初衷是让索引器计算与通信重叠。然而在国产超节点上，跨设备通信已经快到这种重叠收益有限，索引器反而成为主模型关键路径上的串行步骤。因此，我们把索引器从主模型解耦，放到单独一组设备上，通过设备分配比例让索引器计算能够独立进行，并与主模型前向路径并行。该布局把端到端推理延迟降低约 10%，吞吐下降不到 2%。

</div>
</div>
<div class="bilingual-pair" id="S082">
<div class="bilingual-meta"><span class="bilingual-source">p.21 · S082</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Fusing computation and communication in TP GEMMs. In small-batch decoding, both the QK and O GEMMs are memory-bound because weight shards dominate memory traffic while the token count is small. We shard the QK GEMM along its output dimension and the O GEMM along its input dimension. Unlike a standard tensor-parallel (TP) setup, each device initially belongs to a different data-parallel (DP) group and therefore holds a different set of input tokens, requiring an additional token layout transformation and input quantization. We overlap this preprocessing with inter-device communication and launch the GEMM only once all input data is in place and the TP group has synchronized. To avoid repeated HBM traffic for intermediate results and the overhead of separate kernel launches, we fuse post-GEMM RMSNorm, RoPE, FP8 quantization, and KV-cache writes directly into the QK GEMM. Because the columns of a single 256-dimensional head are distributed across ranks and tiles, the kernel must wait until all tiles have been written before reading the peer-written columns to apply per-head RMSNorm. Similarly, we fuse the O GEMM with the subsequent reduce-scatter, eliminating the round trip in which each device's partial sums are first written to HBM and then read back by a standalone reduction kernel. Overall, this optimization reduces end-to-end latency by approximately 8%.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**在 TP GEMM 中融合计算与通信。** 在小 batch 解码中，QK 与 O GEMM 都受内存约束，因为权重分片主导内存流量，而 token 数很少。我们沿输出维度切分 QK GEMM，沿输入维度切分 O GEMM。与标准张量并行（TP）设置不同，每台设备最初属于不同的数据并行（DP）组，因而持有不同的输入 token 集合，需要额外的 token 布局变换和输入量化。我们把这一预处理与跨设备通信重叠，并且只在所有输入数据就位、TP 组同步后启动 GEMM。为避免中间结果反复进出 HBM 以及独立内核启动的开销，我们把 GEMM 后的 RMSNorm、RoPE、FP8 量化和 KV 缓存写入直接融合进 QK GEMM。由于单个 256 维头的列分布在多个 rank 和 tile 上，内核必须等所有 tile 写完，才能读取 peer 写入的列来做逐头 RMSNorm。类似地，我们把 O GEMM 与随后的 reduce-scatter 融合，消除“各设备部分和先写入 HBM、再由独立归约内核读回”的往返。总体而言，该优化把端到端延迟降低约 8%。

#### 3.3.2 用 MFlashKV 扩展长上下文服务

</div>
</div>
<div class="bilingual-pair" id="S083">
<div class="bilingual-meta"><span class="bilingual-source">p.21 · S083</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Beyond kernel efficiency, long-context concurrency depends on the capacity available for retained KV state. Even with M4's compact KV representation, multi-turn sessions must preserve complete histories for changing sparse selections. MFlashKV extends this capacity through model–storage codesign. In its SSD-backed configuration, complete histories reside on local or remote SSDs, while HBM holds active sessions' compressed indices, pinned sink and local blocks, and cached historical KV. This organization retains frequently accessed state close to computation while allowing cold histories to grow beyond HBM capacity.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

除内核效率外，长上下文并发还取决于可用于保留 KV 状态的容量。即便 M4 的 KV 表示已经紧凑，多轮会话仍必须为不断变化的稀疏选择保留完整历史。MFlashKV 通过模型—存储协同设计扩展这一容量。在其 SSD 后备配置中，完整历史存放在本地或远程 SSD 上，而 HBM 保存活跃会话的压缩索引、固定的 sink 块与局部块，以及缓存的历史 KV。这种组织方式把频繁访问的状态留在计算附近，同时允许冷历史增长到超出 HBM 容量。

</div>
</div>
<figure class="paper-figure" id="F011">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 11：MFlashKV 执行时间线</span><span class="paper-figure-source">p.21 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-11.png" alt="图 11" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 11 | MFlashKV execution timeline. The lookahead indexer selects blocks for layer n during layer n−2. Separate I/O submission and completion kernels overlap asynchronous SSD reads with intervening computation, making selected KV available before attention consumes it. No I/O polling kernel remains resident while reads are in flight.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 11：MFlashKV 执行时间线。前瞻索引器在层 n−2 期间为层 n 选择块。独立的 I/O 提交与完成内核把异步 SSD 读取与中间计算重叠，使选中的 KV 在注意力消费之前就绪。读取在途期间没有常驻的 I/O 轮询内核。</p>
</div>
</figure>


<div class="bilingual-pair" id="S084">
<div class="bilingual-meta"><span class="bilingual-source">p.21 · S084</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Cache planning and early fetching. Figure 11 illustrates the overlap between model execution, index selection, and SSD reads. MFlashKV uses the actual block selections produced by MSA2's lookahead (Equation 6) to plan reads before target-layer attention. Within each request and layer, the planner deduplicates selections across query positions, resolves cache hits, and reserves HBM slots for distinct missing historical blocks. Prefill selections warm the decode cache to reduce initial miss traffic. The compressed index remains in HBM, while the page-aligned KV layout (Section 3.1) provides a common 4 KiB unit for reads and cache allocation. Reserved slots remain protected through attention's last use. Attention starts only after all selected blocks are ready, so late reads cause waiting without changing the model's selection.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**缓存规划与提前取数。** 图 11 展示了模型执行、索引选择与 SSD 读取之间的重叠。MFlashKV 使用 MSA2 前瞻（式 6）产生的实际块选择，在目标层注意力之前规划读取。对每个请求和每一层，规划器跨查询位置去重选择、解析缓存命中，并为缺失的不同历史块预留 HBM 槽位。prefill 阶段的选择会预热 decode 缓存，以减少初始 miss 流量。压缩索引保留在 HBM 中，而页对齐的 KV 布局（第 3.1 节）为读取和缓存分配提供统一的 4 KiB 单位。预留槽位会一直受到保护，直到注意力最后一次使用。只有所有选中块就绪后注意力才开始，因此迟到的读取只会造成等待，而不会改变模型的选择。

</div>
</div>
<div class="bilingual-pair" id="S085">
<div class="bilingual-meta"><span class="bilingual-source">p.22 · S085</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

GPU-driven asynchronous I/O. Our GPU-driven I/O engine batches accesses to local and remote SSDs without per-I/O CPU processing at either endpoint. A submission kernel issues the planned reads and returns, allowing model computation to proceed without a continuously resident I/O polling kernel. Before the consuming attention executes, a separate completion kernel validates completions and establishes data visibility in the reserved HBM slots. This separation uses the lookahead window to overlap storage access with preceding computation while limiting interference with model execution. MFlashKV thereby expands long-context storage capacity and confines transfers to the selected working set. Our companion paper, MFlashKV, further details the cache management policies, local and remote I/O protocols, and evaluation of the integrated serving system.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**GPU 驱动的异步 I/O。** 我们的 GPU 驱动 I/O 引擎批量访问本地和远程 SSD，两端都不需要逐 I/O 的 CPU 处理。提交内核发出计划好的读取后立即返回，使模型计算无需常驻的 I/O 轮询内核即可继续。在消费侧注意力执行之前，独立的完成内核校验完成状态，并在预留的 HBM 槽位中建立数据可见性。这种分离利用前瞻窗口把存储访问与前面的计算重叠，同时限制对模型执行的干扰。MFlashKV 由此扩展了长上下文存储容量，并把传输限制在选中的工作集内。配套论文 MFlashKV 进一步详述了缓存管理策略、本地与远程 I/O 协议，以及集成服务系统的评估。

#### 3.3.3 面向解码的注意力—FFN 解耦

</div>
</div>
<div class="bilingual-pair" id="S086">
<div class="bilingual-meta"><span class="bilingual-source">p.22 · S086</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For concurrent decoding, we improve aggregate throughput on non-supernode devices by batching tokens across requests. Colocation of attention and MoE couples their batch sizes and parallel configurations, despite their different efficient operating points. Attention–FFN disaggregation (AFD) separates them into GPU pools connected by micro-batch pipelining, allowing small attention microbatches to feed larger expert batches. Earlier designs assume memory-bound full attention with KV traffic growing linearly with context length, using heterogeneous GPUs (Zhu et al., 2025) or relaxed MoE sparsity without speculative decoding (StepFun Team, 2025).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于并发解码，我们通过跨请求批处理 token 来提升非超节点设备上的聚合吞吐。注意力与 MoE 共置会把二者的 batch 大小和并行配置耦合在一起，尽管它们的高效工作点并不相同。注意力—FFN 解耦（AFD）把它们拆成由微批流水连接的 GPU 池，使小的注意力微批可以喂给更大的专家批。早期设计假设注意力是内存受限的完整注意力、KV 流量随上下文长度线性增长，并使用异构 GPU（Zhu et al., 2025），或放宽 MoE 稀疏性且不做投机解码（StepFun Team, 2025）。

</div>
</div>
<div class="bilingual-pair" id="S087">
<div class="bilingual-meta"><span class="bilingual-source">p.22 · S087</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Architectural Asymmetry in Saturation. Each routed expert has hidden dimension $h=7168$ and intermediate dimension $f=5120$ (Section 4.2). Block-scaled FP4 quantization uses $\beta_4$ per element, including scaling metadata. A SwiGLU routed expert processing $n_e$ tokens performs $6hfn_e$ FLOPs against $3\beta_4hf$ weight bytes. With gate/up projection, SwiGLU, and FP4 output quantization fused in FC1, followed by FC2 with BF16 output, the modeled activation traffic is $c=\beta_4h+2\beta_4f+2h$ bytes per token: one FP4 FC1 input read, one FP4 intermediate write/read, and one BF16 FC2 output write. The resulting arithmetic intensity is

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**饱和过程中的架构不对称性。** 每个路由专家的隐藏维度 $h=7168$，中间维度 $f=5120$（第 4.2 节）。块缩放 FP4 量化的每个元素占 $\beta_4$ 字节，包含缩放元数据。一个处理 $n_e$ 个 token 的 SwiGLU 路由专家执行 $6hfn_e$ 次 FLOP，对应 $3\beta_4hf$ 字节的权重读取。FC1 中融合 gate/up 投影、SwiGLU 与 FP4 输出量化，随后 FC2 输出 BF16，按模型估算的激活流量为每 token $c=\beta_4h+2\beta_4f+2h$ 字节：一次 FP4 FC1 输入读、一次 FP4 中间结果写/读、一次 BF16 FC2 输出写。由此得到的算术强度为

</div>
</div>
<div class="paper-equation" id="E019">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (19)</span><span class="paper-equation-source">p.22</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-019.png" alt="Equation (19)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S088">
<div class="bilingual-meta"><span class="bilingual-source">p.22 · S088</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $I_{\max}=6hf/c$ is the asymptotic arithmetic intensity and $n_{1/2}=3\beta_4hf/c$ tokens is the half-saturation scale. For $n_e\ll n_{1/2}$, expert weight traffic dominates, so the FFN can process substantially more tokens with only a modest increase in latency.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $I_{\max}=6hf/c$ 是渐近算术强度，$n_{1/2}=3\beta_4hf/c$ 个 token 是半饱和规模。当 $n_e\ll n_{1/2}$ 时，专家权重流量占主导，因此 FFN 只需小幅增加延迟就能处理多得多的 token。

</div>
</div>
<div class="bilingual-pair" id="S089">
<div class="bilingual-meta"><span class="bilingual-source">p.22 · S089</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Under colocated decoding with expert-parallel width $D$, each data-parallel attention rank serves $B_{co}$ concurrent requests. Top-$K$ routing activates $K=4$ experts per token out of $E=384$ routed experts, giving mean expert load $n_e^{co}=sKD B_{co}/E$ under balanced routing. Increasing expert load toward the compute-bound regime therefore admits three approaches. Increasing $B_{co}$ enlarges each attention rank's batch, but is constrained by latency SLOs. Increasing $D$ aggregates tokens from more ranks, but also increases inter-node communication fan-out; particularly at large batches, dispatch and combine can become bottlenecks and reduce throughput. AFD instead aggregates tokens from multiple attention ranks into a fixed-width FFN group, allowing the FFN to process larger batches without increasing the attention-side batch or widening the expert group.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在专家并行宽度为 $D$ 的共置解码下，每个数据并行注意力 rank 服务 $B_{co}$ 个并发请求。Top-$K$ 路由在 $E=384$ 个路由专家中为每个 token 激活 $K=4$ 个专家；在均衡路由下，平均专家负载为 $n_e^{co}=sKD B_{co}/E$。因此，要把专家负载提高到计算受限区间，有三条路径。增大 $B_{co}$ 会扩大每个注意力 rank 的 batch，但受延迟 SLO 约束。增大 $D$ 可以聚合更多 rank 的 token，但也会增加节点间通信扇出；尤其在大 batch 下，dispatch 与 combine 可能成为瓶颈并降低吞吐。AFD 则把多个注意力 rank 的 token 聚合到固定宽度的 FFN 组中，使 FFN 能处理更大的 batch，同时不增加注意力侧 batch，也不加宽专家组。

</div>
</div>
<div class="bilingual-pair" id="S090">
<div class="bilingual-meta"><span class="bilingual-source">p.22 · S090</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Specifically, let $b$ be the micro-batch request count per attention rank, $R_A$ the number of attention ranks, and $g$ the number of EP16 FFN groups, containing $R_F=16g$ FFN ranks in total. Balanced aggregation gives

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

具体而言，设每个注意力 rank 的微批请求数为 $b$，注意力 rank 数为 $R_A$，EP16 FFN 组数为 $g$，FFN rank 总数为 $R_F=16g$。均衡聚合给出

</div>
</div>
<div class="paper-equation" id="E020">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (20)</span><span class="paper-equation-source">p.23</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-020.png" alt="Equation (20)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S091">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S091</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $n_e^{AFD}$ is the mean token count per expert in an aggregated micro-batch. Attention microbatches can thus remain near their efficient saturation range while aggregation improves FFN utilization with only a modest latency increase. Useful aggregation is ultimately bounded by combine throughput before the FFN reaches compute saturation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $n_e^{AFD}$ 是聚合微批中每个专家的平均 token 数。这样，注意力微批可以保持在高效饱和区间附近，而聚合只带来小幅延迟增加，就提升了 FFN 利用率。有用的聚合最终受 combine 吞吐限制，而不是 FFN 达到计算饱和。

</div>
</div>
<div class="bilingual-pair" id="S092">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S092</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Co-Design with Model and Runtime. With sufficient micro-batches in flight and full stage overlap, steady-state throughput is determined by the slowest of attention, FFN computation, and communication, with respective stage times $T_A$, $T_F$, and $T_C$ and a pipeline interval governed by $\max(T_A,T_F,T_C)$. GPU-direct dispatch and combine, however, contend with local kernels for compute units and HBM bandwidth. Four co-designed optimizations translate improved expert utilization into net throughput gains:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**与模型和运行时的协同设计。** 在飞行中的微批足够多、各阶段完全重叠时，稳态吞吐由注意力、FFN 计算和通信三者中最慢的一环决定，对应阶段时间分别为 $T_A$、$T_F$ 和 $T_C$，流水间隔由 $\max(T_A,T_F,T_C)$ 决定。然而 GPU 直连的 dispatch 与 combine 会与本地内核争夺计算单元和 HBM 带宽。四项协同设计优化把专家利用率的提升转化为净吞吐收益：

</div>
</div>
<div class="bilingual-pair" id="S093">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S093</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Cross-micro-batch shared-expert fusion.** Unlike pure-routed MoEs, M4 runs a local shared expert on each attention rank. Its output is not consumed until the routed dispatch–FFN–combine path completes, before the next layer's attention. This permits shared-expert inputs from multiple micro-batches to be fused into a single GEMM, amortizing weight reads and reducing per-micro-batch execution cost.
- **Small-batch MSA2 kernels and INT8 combine.** The attention pool executes MSA2 kernels tuned for small batches near compute saturation, while INT8 quantization halves combine traffic relative to 16-bit transfers, reducing attention and communication latency.
- **Two-level balancing.** Coarse provisioning matches attention and FFN processing capacities. Runtime tuning adjusts micro-batch count and size within the FFN's flat memory-bound latency regime to maximize throughput without exposing communication overhead.
- **EP16 FFN groups.** We choose the FFN group width to balance layer latency against attention-side batching efficiency. EP8 doubles the FFN weight-read time relative to EP16, increasing per-layer latency and limiting decoding TPS. Across the relevant EP configurations, combine becomes the bottleneck before the FFN reaches its compute roofline, limiting the useful token count per expert. Figure 12 illustrates this constraint: EP32 provides no larger useful per-expert token batch than EP16, while approximately halving the FFN–combine crossover time. To benefit from the shorter FFN stage time $T_F$, attention time $T_A$ must also decrease; otherwise attention becomes the pipeline bottleneck. Reducing $T_A$ requires smaller per-rank attention micro-batches in this operating regime, which pushes attention below its efficient saturation range and reduces GPU utilization and end-to-end throughput. EP16 therefore keeps FFN layer latency low while retaining sufficiently large attention micro-batches for efficient execution.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **跨微批共享专家融合。** 与纯路由 MoE 不同，M4 在每个注意力 rank 上运行一个本地共享专家。它的输出要等到路由 dispatch—FFN—combine 路径完成、进入下一层注意力之前才被消费。因此，来自多个微批的共享专家输入可以融合进单个 GEMM，摊薄权重读取并降低每个微批的执行成本。
- **小 batch MSA2 内核与 INT8 combine。** 注意力池执行针对小 batch、接近计算饱和调优的 MSA2 内核；INT8 量化把 combine 流量相对 16 位传输减半，降低注意力与通信延迟。
- **两级均衡。** 粗粒度资源配给使注意力与 FFN 的处理能力相匹配；运行时调优在 FFN 平坦的内存受限延迟区间内调整微批数量和大小，以在不暴露通信开销的情况下最大化吞吐。
- **EP16 FFN 组。** 我们选择 FFN 组宽度，以平衡层延迟与注意力侧批处理效率。相对 EP16，EP8 使 FFN 权重读取时间翻倍，增加每层延迟并限制解码 TPS。在相关 EP 配置中，combine 会在 FFN 达到计算 roofline 之前成为瓶颈，从而限制每个专家的有用 token 数。图 12 展示了这一约束：EP32 相比 EP16 并不能提供更大的每专家有用 token 批，却把 FFN—combine 交叉时间大约减半。要利用更短的 FFN 阶段时间 $T_F$，注意力时间 $T_A$ 也必须下降；否则注意力会成为流水瓶颈。而在该工作区间降低 $T_A$ 需要更小的每 rank 注意力微批，这会把注意力推到高效饱和区间以下，降低 GPU 利用率和端到端吞吐。因此 EP16 在保持 FFN 层延迟较低的同时，保留了足够大的注意力微批以高效执行。

</div>
</div>
<figure class="paper-figure" id="F012">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 12：不同 EP 宽度下的相对 FFN 与 INT8 combine 成本</span><span class="paper-figure-source">p.24 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-12.png" alt="图 12" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 12 | Relative FFN and INT8 combine costs across EP widths. (a) Increasing EP width reduces the FFN–combine crossover load and stage time. (b) Expressing load per expert and dividing stage time by the local expert count reveal a common communication-limited crossover, before the FFN reaches its compute roofline. Wider EP thus shortens the stage time without increasing the useful per-expert token limit. Axes are normalized within each panel; absolute token counts and latency scales are omitted. Curves are analytical estimates using the fused activation-traffic accounting in Equation 19, rather than measurements.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 12：不同 EP 宽度下的相对 FFN 与 INT8 combine 成本。(a) 增大 EP 宽度会降低 FFN—combine 交叉负载与阶段时间。(b) 以每专家负载表示，并用本地专家数除阶段时间，可揭示一个共同的通信受限交叉点，此时 FFN 尚未达到计算 roofline。因此更宽的 EP 缩短阶段时间，但不提高每专家有用 token 上限。各面板内坐标轴已归一化；省略绝对 token 数与延迟尺度。曲线是使用式 19 融合激活流量核算的分析估计，而非实测。</p>
</div>
</figure>


#### 3.3.4 功耗感知的内核与流水优化

<div class="bilingual-pair" id="S094">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S094</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

By eliminating memory stalls and pipeline bubbles, the designs in Sections 3.1 and 3.3.3 keep accelerators continuously busy, so sustained prefill runs reach the device power limit before they reach the compute roofline. Under this power wall, isolated operator latencies cease to predict end-to-end latency additively, which motivates a shift from isolated latency tuning to power-aware programming across the inference workflow.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

通过消除内存停顿和流水气泡，第 3.1 与 3.3.3 节的设计让加速器持续忙碌，因此持续 prefill 会在达到计算 roofline 之前先触及设备功耗上限。在功耗墙之下，孤立算子的延迟不再能加性地预测端到端延迟，这促使我们从孤立延迟调优转向覆盖整个推理工作流的功耗感知编程。

</div>
</div>
<div class="bilingual-pair" id="S095">
<div class="bilingual-meta"><span class="bilingual-source">p.24 · S095</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

From Throttling Observations to Cross-Operator Coupling. During sustained prefill, compute-intensive QKV and output projections run at a constrained frequency from the first layer, whereas medium-intensity kernels, MSA2 attention and MoE grouped GEMMs, begin near the nominal boost frequency and slow down progressively over subsequent layers. Microbenchmarks attribute this behavior to two interacting timescales of hardware power management: a fast protection mechanism that limits frequency under high instantaneous power demand and a slower adaptive control mechanism that adjusts operating frequency based on accumulated power consumption over multiple observation windows. Because the resulting frequency state is shared across processing resources, power-hungry projections leave a reduced frequency state that penalizes subsequent attention and MoE kernels. Multi-layer prefill ablations isolate this coupling. Replacing the projections with duration-matched placeholders—sustained tensor computation and memory activity maintained below the effective power constraint—accelerates the unchanged downstream operators by approximately 10% through higher operating frequencies, exceeding what bypassing the projections altogether achieves. Shaping a kernel's power can thus benefit its successors more than removing its work. Its pipeline cost includes a power externality through the frequency state inherited by subsequent kernels.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**从降频观察到跨算子耦合。** 在持续 prefill 中，计算密集的 QKV 与输出投影从第一层起就以受限频率运行；而中等强度的内核——MSA2 注意力与 MoE 分组 GEMM——起始于接近标称加速频率，并在后续层中逐步变慢。微基准测试把这一行为归因于硬件功耗管理的两个相互作用时间尺度：一个快速保护机制在瞬时功耗需求高时限制频率；一个较慢的自适应控制机制根据多个观察窗口内累积的功耗调整工作频率。由于产生的频率状态在处理资源之间共享，高功耗投影留下的低频状态会惩罚后续注意力与 MoE 内核。多层 prefill 消融实验隔离出了这种耦合：把投影替换为时长匹配的占位计算——把持续张量计算和内存活动维持在有效功耗约束以下——可通过更高的工作频率把未改变的下游算子加速约 10%，其效果甚至超过完全绕过投影。因此，塑造内核的功耗画像，可能比直接移除其工作更有利于后继内核；其流水成本包含一种功耗外部性，通过后继内核继承的频率状态体现出来。

</div>
</div>
<div class="bilingual-pair" id="S096">
<div class="bilingual-meta"><span class="bilingual-source">p.24 · S096</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Power-Aware Programming across the Inference Workflow. Treating frequency as a shared pipeline state reshapes how we write, schedule, and benchmark inference kernels:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**覆盖推理工作流的功耗感知编程。** 把频率视为共享的流水状态，会改变我们编写、调度和评测推理内核的方式：

</div>
</div>
<div class="bilingual-pair" id="S097">
<div class="bilingual-meta"><span class="bilingual-source">p.24 · S097</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Accepting hardware throttling rather than dodging it.** Dynamic power scales approximately as $P_{dyn}\propto f_{clk}^{\kappa}$, where $f_{clk}$ is operating frequency and $\kappa>2$ is the effective exponent over the voltage–frequency range considered. For frequency-scaling workloads, energy per operation therefore scales as $E_{op}\propto P_{dyn}/f_{clk}\propto f_{clk}^{\kappa-1}$: allowing hardware-managed frequency reduction provides an efficient means of reducing power demand. Empirically, it also preserves throughput more effectively than explicit resource restrictions. Limiting active compute resources or serializing the pipeline can eliminate operation at the power limit, but increases the constrained kernels' own latency by approximately 60–150%; idle bubbles sacrifice more computational throughput than subsequent stages can recover. In our measurements, these alternatives yield strict performance regressions.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **接受硬件降频，而不是回避它。** 动态功耗大致按 $P_{dyn}\propto f_{clk}^{\kappa}$ 缩放，其中 $f_{clk}$ 是工作频率，$\kappa>2$ 是所考虑电压—频率范围内的有效指数。对频率缩放型负载，每次操作的能耗因此按 $E_{op}\propto P_{dyn}/f_{clk}\propto f_{clk}^{\kappa-1}$ 缩放：允许硬件管理频率下降，是降低功耗需求的高效手段。经验上，它也比显式的资源限制更能保住吞吐。限制活跃计算资源或串行化流水可以消除功耗上限处的运行，但会使受约束内核自身的延迟增加约 60–150%；空闲气泡牺牲的计算吞吐超过后续阶段能够挽回的部分。在我们的测量中，这些替代方案都造成严格的性能回退。

</div>
</div>
<div class="bilingual-pair" id="S098">
<div class="bilingual-meta"><span class="bilingual-source">p.25 · S098</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Energy-centric kernel tuning for spillover gains.** Rather than chasing isolated speed on frequency-insensitive, power-constrained projections, we minimize their $E_{op}$ at fixed arithmetic workload via tile ordering, data-layout transformations, and cooperative data reuse to reduce off-chip memory traffic and cache accesses. Lowering memory traffic and energy consumption in the attention output projection frees power budget that the hardware power-management mechanism can translate into higher operating frequencies for subsequent MSA2 and MoE kernels, reducing multi-layer prefill latency by nearly 6%, with over half of the improvement coming from faster downstream operators.
- **Pipeline-level power budgeting and evaluation.** In multi-stream compute–communication overlap (Section 3.3.3), whenever communication lies on the critical path, deliberately reducing the concurrent compute stream's resource utilization lowers its power demand and preserves operating-frequency headroom for critical-path execution. Correspondingly, candidate kernels are evaluated at full-stage or end-to-end scope rather than in isolation, interleaved in ABBA order to mitigate thermal and frequency-history drift, and profiled against measured operating frequencies: a locally neutral or slightly slower kernel is adopted whenever the downstream frequency recovery it enables outweighs its local cost.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **以能耗为中心的内核调优，换取溢出收益。** 我们不再在频率不敏感且受功耗约束的投影上追求孤立的速度，而是在固定算术工作量下，通过 tile 排序、数据布局变换和协作式数据复用降低其 $E_{op}$，以减少片外内存流量和缓存访问。降低注意力输出投影的内存流量与能耗，会释放功耗预算，硬件功耗管理机制可将其转化为后续 MSA2 与 MoE 内核更高的运行频率，使多层 prefill 延迟降低近 6%，其中一半以上的改善来自下游算子的提速。
- **流水级功耗预算与评估。** 在多流计算—通信重叠中（第 3.3.3 节），只要通信位于关键路径上，就刻意降低并发计算流的资源利用率，以压低其功耗需求，为关键路径执行保留频率余量。相应地，候选内核应放在全阶段或端到端范围内评估，而不是孤立评估；以 ABBA 顺序交错运行以缓解热漂移和频率历史漂移，并结合实测工作频率进行剖析：只要某个内核带来的下游频率恢复收益超过其本地成本，即使它本地表现中性甚至略慢，也应采用。

#### 3.3.5 面向小 batch 解码的 Fast MegaEngine

</div>
</div>
<div class="bilingual-pair" id="S099">
<div class="bilingual-meta"><span class="bilingual-source">p.25 · S099</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The preceding discussion focuses on maximizing aggregate throughput through request batching. Interactive and agentic serving also requires high per-request token generation rates at small batch sizes, where weight traffic and fixed execution overheads have limited amortization across requests. We address this regime through persistent megakernels and GPU specialization.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

前面的讨论侧重于通过请求批处理最大化聚合吞吐。交互式与智能体服务还需要在小 batch 下实现高单请求 token 生成速率；此时权重流量和固定执行开销难以在请求之间摊薄。我们通过持久化大内核与 GPU 专门化来应对这一区间。

</div>
</div>
<div class="bilingual-pair" id="S100">
<div class="bilingual-meta"><span class="bilingual-source">p.25 · S100</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Our implementation uses eight-way tensor parallelism to partition the weight traffic, executes the decoding step as one chain of persistent kernels to reduce launch and synchronization overheads, and dedicates one of the eight GPUs to the indexer so that block selection runs one layer ahead of the attention it serves.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们的实现使用八路张量并行来分摊权重流量，把解码步执行成一条持久化内核链以减少启动与同步开销，并把八块 GPU 中的一块专门分配给索引器，使块选择比其所服务的注意力提前一层运行。

</div>
</div>
<div class="bilingual-pair" id="S101">
<div class="bilingual-meta"><span class="bilingual-source">p.25 · S101</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Persistent Megakernels. In the implementation described here, each layer executes as two persistent kernels per GPU, an attention-side and an MoE-side kernel, each a grid of one workgroup per compute unit (Figure 13). Workgroups take fixed roles per phase and split into consumer thread groups that drive the matrix unit MMAs and producer thread groups that stream weight pages and KV rows through the asynchronous bulk-copy engine into a barrier ring and carry the cross-rank records. Tensor parallelism is folded into the kernels: the all-reduce of the output projection and of the MoE output is a reduce-scatter and an all-gather over the slice that each rank owns, carried out by pushing 16-byte epoch-tagged records straight into the destination rank's arena, a buffer mapped into the address space of every GPU; the receiving workgroup polls only the tags it needs and reads data and tag in one single-copy-atomic load. No kernel uses a grid barrier or a collective library, and no step synchronizes with the host. The 136 kernels of a 68-layer step (137 on the indexer rank) form one chain of early dependent kernel launches: a kernel's consumer threads wait for the predecessor grid just before they trigger the successor rather than at kernel entry, so the workgroups that finish early hand their compute units to the next kernel while the predecessor drains, and the next layer's normalization workgroups rebuild their input from the owners' all-gather records without waiting for the predecessor grid. The step replays as two captured execution graphs with no host work between them.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**持久化大内核。** 在这里描述的实现中，每层在每个 GPU 上执行成两个持久化内核：一个注意力侧内核和一个 MoE 侧内核；每个内核都是一个计算单元一个工作组的网格（图 13）。工作组在每个阶段承担固定角色，并拆分为消费线程组与生产线程组：前者驱动矩阵单元 MMA，后者通过异步批量拷贝引擎把权重页和 KV 行流入屏障环，并承载跨 rank 记录。张量并行被折进内核：输出投影和 MoE 输出的 all-reduce 被实现为各 rank 所拥有分片上的 reduce-scatter 与 all-gather，通过把 16 字节的 epoch 标签记录直接推入目标 rank 的 arena（映射到每块 GPU 地址空间的缓冲区）完成；接收工作组只轮询自己需要的标签，并在一次单拷贝原子加载中同时读取数据和标签。没有内核使用网格屏障或集合通信库，也没有步骤与主机同步。68 层一步的 136 个内核（索引器 rank 上为 137 个）构成一条早期依赖内核启动链：内核的消费线程在触发后继内核之前才等待前驱网格，而不是在内核入口等待；因此先完成的工作组会在前驱排空时把计算单元交给下一个内核，下一层的归一化工作组无需等待前驱网格，就能从所有者的 all-gather 记录重建输入。该步骤作为两张捕获的执行图重放，其间没有任何主机工作。

</div>
</div>
<div class="bilingual-pair" id="S102">
<div class="bilingual-meta"><span class="bilingual-source">p.25 · S102</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Dedicated Indexer Rank. The 2-layer indexer lookahead provides the dependency slack needed to overlap index selection and KV loading. In the ultra-low-latency configuration, we exploit this lookahead by running the Index Branch on a dedicated GPU ahead of the Main Branch. Rank0 holds the index projections and the compressed index cache of all 68 layers and serves the index heads alone; other ranks share the 128 query heads of the Main Branch. The Index Branch of layer $n+1$ takes $\mathbf{x}'_{n-1}$, which is final once the MoE kernel of layer $n-1$ has formed it, so rank0 computes the index of layer $n+1$ inside the kernels of layer $n$ (Figure 13): its attention-side kernel normalizes $\mathbf{x}'_{n-1}$ from a three-slot residual ring, projects, quantizes and appends the index keys.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**专用索引器 rank。** 两层索引器前瞻提供了重叠索引选择与 KV 加载所需的依赖余量。在超低延迟配置中，我们利用这一前瞻，把索引分支放在一块专用 GPU 上，跑在主分支之前。Rank0 持有全部 68 层的索引投影和压缩索引缓存，单独服务索引头；其他 rank 共享主分支的 128 个查询头。层 $n+1$ 的索引分支取 $\mathbf{x}'_{n-1}$，该值在层 $n-1$ 的 MoE 内核形成后即最终确定，因此 rank0 在层 $n$ 的内核内部计算层 $n+1$ 的索引（图 13）：其注意力侧内核从三槽残差环中归一化 $\mathbf{x}'_{n-1}$，再投影、量化并追加索引键。

</div>
</div>
<div class="bilingual-pair" id="S103">
<div class="bilingual-meta"><span class="bilingual-source">p.26 · S103</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The exact top-128 selection runs on MoE workgroups that have no routed-expert work, and the block IDs are pushed as records into the attention ranks' arenas of layer $n+1$. When their attention kernel of layer $n+1$ starts, its producer thread groups find the block IDs already published and, once the predecessor MoE has drained, prefetch exactly the 2,048 recalled tokens while the consumers normalize and project. The first two layers select blocks from their own inputs on the critical path. From layer 2 on, context-dependent index selection largely overlaps with Main Branch attention.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

精确的 top-128 选择在没有路由专家工作的 MoE 工作组上运行，块 ID 作为记录被推入层 $n+1$ 的注意力 rank arena。当层 $n+1$ 的注意力内核启动时，其生产线程组发现块 ID 已经发布；一旦前驱 MoE 排空，就精确预取 2,048 个被召回的 token，同时消费线程执行归一化与投影。前两层在关键路径上从自己的输入中选择块；从第 2 层开始，依赖上下文的索引选择基本与主分支注意力重叠。

</div>
</div>
<figure class="paper-figure" id="F013">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 13：持久化内核链的解码时间线，以单请求解码（B=1）为例</span><span class="paper-figure-source">p.26 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-13.png" alt="图 13" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 13 | Decoding timeline of the persistent kernel chain, illustrated for single-request decoding (B=1). From layer 2 on, each layer is two persistent kernels per GPU (outlined), chained by early kernel launch; hand-offs across GPUs are epoch-tagged records pushed into peer-mapped GPU memory (within a GPU also release/acquire counters and per-token stamps), and the tensor-parallel all-reduces (hatched boxes marked AR) run inside the kernels. Rank0 serves the Index Branch: in the kernels of layer n it scores and selects the blocks of layer n+1 from x'_{n−1} and pushes the block IDs to other ranks, whose attention kernel of layer n+1 prefetches exactly the selected KV blocks while its consumers normalize and project.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 13：持久化内核链的解码时间线，以单请求解码（B=1）为例。从第 2 层起，每层在每个 GPU 上由两个持久化内核组成（外框），通过早期内核启动串联；跨 GPU 交接是推入 peer 映射 GPU 内存的 epoch 标签记录（GPU 内还有 release/acquire 计数器与逐 token 时间戳），张量并行 all-reduce（标有 AR 的斜线框）在内核内部运行。Rank0 服务索引分支：在层 n 的内核中，它从 x'_{n−1} 为层 n+1 打分并选择块，把块 ID 推送给其他 rank；这些 rank 的层 n+1 注意力内核在消费者归一化与投影时，精确预取选中的 KV 块。</p>
</div>
</figure>


## 4. Pre-Training（预训练）

### 4.1. Data Construction（数据构建）

<div class="bilingual-pair" id="S104">
<div class="bilingual-meta"><span class="bilingual-source">p.26 · S104</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Our pre-training corpus spans web documents, books, scholarly literature, PDFs, code, video, and domain-specific visual data. We enhance all text-data pipelines with image-aware processing, including heuristic image filtering, image deduplication, image–text relevance assessment, and model-based image–text quality scoring. To further strengthen the model's visual understanding, we construct large-scale, task- and domain-specific visual datasets covering alt-text generation, image captioning, visual grounding, OCR, video understanding, GUI interaction, and visual coding. By jointly training on these unified text, code, and interleaved visual–text sequences from the outset of pretraining, the corpus establishes a strong native multimodal foundation for subsequent long-context mid-training and agentic post-training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们的预训练语料覆盖网页文档、书籍、学术文献、PDF、代码、视频以及领域特定的视觉数据。我们为所有文本数据管线增加了图像感知处理，包括启发式图像过滤、图像去重、图文相关性评估，以及基于模型的图文质量打分。为进一步增强模型的视觉理解能力，我们构建了大规模、面向任务与领域的视觉数据集，覆盖 alt-text 生成、图像描述、视觉定位、OCR、视频理解、GUI 交互和视觉编程。由于从预训练伊始就在这些统一的文本、代码与交错图文序列上联合训练，该语料为后续的长上下文中训练和智能体后训练奠定了坚实的原生多模态基础。

### 4.2. Training Setups（训练设置）

</div>
</div>
<div class="bilingual-pair" id="S105">
<div class="bilingual-meta"><span class="bilingual-source">p.27 · S105</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Model Architecture. M4 has a hidden size of 7,168 and comprises 68 layers, of which the first four are dense layers. All attention layers adopt MSA2, with the first two layers omitting indexer lookahead. Each attention layer uses 128 query heads and a single KV head with a head dimension of 256; in the Main Branch, the block size is 16 and 2,048 tokens are retrieved per query. The Index Branch uses 16 query heads and a single key head with a head dimension of 128. Each MoE layer comprises 384 routed experts with top-4 routing alongside one shared expert, where each expert has an FFN intermediate size of 5,120.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**模型架构。** M4 的隐藏维度为 7,168，共 68 层，其中前四层是稠密层。所有注意力层都采用 MSA2，前两层省略索引器前瞻。每个注意力层使用 128 个查询头和单个 KV 头，头维度为 256；主分支的块大小为 16，每个查询召回 2,048 个 token。索引分支使用 16 个查询头和单个键头，头维度为 128。每个 MoE 层包含 384 个路由专家，采用 top-4 路由，并配有一个共享专家；每个专家的 FFN 中间维度为 5,120。

</div>
</div>
<div class="bilingual-pair" id="S106">
<div class="bilingual-meta"><span class="bilingual-source">p.27 · S106</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Training Strategy. We use zero-centered RMSNorm and apply weight decay to the QK-Norm parameters. Optimization follows a Warmup–Stable–Decay (WSD) (Hu et al., 2024) learning-rate schedule with a peak learning rate of $2\times10^{-5}$ and a weight decay of 0.1. For the visual branch, the ViT is first pre-trained on in-house image–text data following the CoCa framework (Yu et al., 2022), jointly optimizing image–text contrastive and autoregressive captioning objectives while progressively increasing input resolution. The encoder is subsequently integrated into a VLM for further multimodal training, during which its absolute positional embeddings are replaced with 3D RoPE. For M4, we transfer only the vision encoder weights from this VLM checkpoint and initialize the multimodal projector from scratch; both the vision encoder and projector are then trained jointly with the LLM, with the ViT learning rate set to one-tenth of the LLM learning rate. The pre-training context length is 24K tokens.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**训练策略。** 我们使用零中心 RMSNorm，并对 QK-Norm 参数施加权重衰减。优化采用 Warmup–Stable–Decay（WSD）（Hu et al., 2024）学习率调度，峰值学习率为 $2\times10^{-5}$，权重衰减为 0.1。对于视觉分支，ViT 首先按照 CoCa 框架（Yu et al., 2022）在内部图文数据上预训练，联合优化图文对比与自回归描述目标，同时逐步提高输入分辨率。随后，编码器被集成到 VLM 中进行进一步多模态训练，其间其绝对位置嵌入被替换为 3D RoPE。对于 M4，我们只从该 VLM checkpoint 迁移视觉编码器权重，多模态投影器则从零初始化；随后视觉编码器与投影器同 LLM 联合训练，ViT 学习率设为 LLM 学习率的十分之一。预训练上下文长度为 24K token。

## 5. Mid-Training（中训练）

### 5.1. Data Construction（数据构建）

</div>
</div>
<div class="bilingual-pair" id="S107">
<div class="bilingual-meta"><span class="bilingual-source">p.27 · S107</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In addition to natural corpora from pre-training, agentic trajectory data is introduced during mid-training and spans the domains targeted by downstream agentic tasks. Before entering the mixture, all trajectories pass through a processing pipeline consisting of filtering, deduplication and decontamination, refinement, and diversity control. Specifically, we filter out sensitive or toxic content, and low-quality samples; apply exact and fuzzy deduplication to remove identical and near-duplicate trajectories; and decontaminate the data against evaluation benchmarks to prevent test-set leakage. Rather than discarding every imperfect sample, we refine trajectories at both the trajectory and turn levels—rewriting low-quality segments or masking flawed turns out of the training loss. Finally, we monitor and rebalance data composition across domains, agent harnesses, and query distributions. We construct high-quality trajectory data around four complementary objectives: long-context understanding, broad coverage of capabilities and environments, sufficient depth on frontier-level tasks, and robust generalization across deployment settings.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

除了预训练阶段的自然语料，中训练阶段还引入了智能体轨迹数据，覆盖下游智能体任务所针对的领域。在进入混合数据之前，所有轨迹都要经过一条处理管线：过滤、去重与去污染、精炼、多样性控制。具体而言，我们过滤掉敏感或有毒内容以及低质量样本；做精确去重和模糊去重，移除完全相同和近重复的轨迹；并针对评测基准做去污染，防止测试集泄漏。我们不会丢弃所有不完美样本，而是在轨迹级和轮次级同时精炼——重写低质量片段，或把有缺陷的轮次从训练损失中屏蔽。最后，我们监控并重新平衡跨领域、智能体框架和查询分布的数据构成。我们围绕四个互补目标构建高质量轨迹数据：长上下文理解、能力与环境的广泛覆盖、前沿任务上的足够深度，以及跨部署设置的稳健泛化。

</div>
</div>
<div class="bilingual-pair" id="S108">
<div class="bilingual-meta"><span class="bilingual-source">p.27 · S108</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Long-Context Understanding. To strengthen long-context understanding, we construct data around atomic capabilities, including information retrieval, information aggregation, and reasoning over long inputs. Building on these, we use an iterative agentic loop pipeline to construct complex tasks for scenarios such as multi-document understanding and multi-step reasoning. Through these tasks, the model learns to combine these capabilities to solve complex long-context problems.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**长上下文理解。** 为增强长上下文理解，我们围绕原子能力构建数据，包括信息检索、信息聚合和长输入推理。在此基础上，我们使用迭代式智能体循环管线，为多文档理解、多步推理等场景构建复杂任务。通过这些任务，模型学会组合这些能力来解决复杂的长上下文问题。

</div>
</div>
<div class="bilingual-pair" id="S109">
<div class="bilingual-meta"><span class="bilingual-source">p.27 · S109</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Broad Capability and Environment Coverage. The trajectory data covers both foundational capabilities and downstream agentic tasks. For foundational capabilities, we curate diverse data spanning instruction following, multimodal perception, general reasoning, and safety alignment. For downstream agentic tasks, we construct executable environments parameterized along three axes (task, file system, and operating system) and collect trajectories within them. Together, these sources cover six core verticals: Coding, Cowork, Computer-Use Agents (CUA), Design, Recursive Self-Improvement (RSI), and Cyber.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**能力与环境的广泛覆盖。** 轨迹数据既覆盖基础能力，也覆盖下游智能体任务。对于基础能力，我们精选了涵盖指令遵循、多模态感知、通用推理和安全对齐的多样数据。对于下游智能体任务，我们构建了沿三个维度（任务、文件系统和操作系统）参数化的可执行环境，并在其中采集轨迹。这些来源共同覆盖六大核心方向：编程（Coding）、协作办公（Cowork）、计算机使用智能体（CUA）、设计、递归自我改进（RSI）和网络安全（Cyber）。

</div>
</div>
<div class="bilingual-pair" id="S110">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S110</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Frontier-Level Depth and Long-Horizon Planning. Beyond broad coverage, we specifically target complex tasks that require sustained planning over hundreds of interaction turns. In close collaboration with leading domain experts, we co-design high-fidelity working environments and curate expert-grade trajectories, so that both the environment dynamics and the task complexity reflect real-world frontier challenges. Training on these trajectories equips the model with meaningful exploration priors for tackling difficult problems during post-training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**前沿级深度与长程规划。** 除广泛覆盖外，我们还专门针对需要在数百个交互轮次中持续规划的复杂任务。我们与各领域顶尖专家紧密合作，共同设计高保真工作环境，并整理专家级轨迹，使环境动态与任务复杂度都能反映真实世界的前沿挑战。在这些轨迹上训练，使模型具备有意义的探索先验，以应对后训练中的难题。

</div>
</div>
<div class="bilingual-pair" id="S111">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S111</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Generalization Across Harnesses and Reasoning Effort Levels. To remain robust across deployment settings, the model is trained on dozens of external agent harnesses, including Claude Code (Anthropic, 2026a), Codex (OpenAI, 2026a), OpenCode (OpenCode, 2026), Pi (Zechner, 2026), and WorkBuddy (Tencent, 2026), which expose it to a wide range of interfaces and tool-use protocols. In parallel, we perform targeted optimization for our native harness, MiniMax Code, to deliver a strong end-to-end experience. We further train the model to operate at five explicit reasoning effort levels: low, medium, high, xhigh, and max.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**跨框架与推理强度的泛化。** 为在不同部署设置下保持稳健，模型在数十种外部智能体框架上训练，包括 Claude Code（Anthropic, 2026a）、Codex（OpenAI, 2026a）、OpenCode（OpenCode, 2026）、Pi（Zechner, 2026）和 WorkBuddy（Tencent, 2026），从而接触广泛的接口与工具使用协议。同时，我们针对原生框架 MiniMax Code 做定向优化，以提供出色的端到端体验。我们进一步训练模型在五个显式推理强度级别上工作：low、medium、high、xhigh 和 max。

### 5.2. Training Recipe（训练配方）

</div>
</div>
<div class="bilingual-pair" id="S112">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S112</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Mid-training proceeds in three consecutive stages, each initialized from the final checkpoint of the previous one. The context window is extended with YaRN (see Section 2.4.4). In every stage, the YaRN scale factor is set relative to the original 24K pre-training length rather than compounded from the previous stage, and the optimizer state is re-initialized at the start of the stage. The target context length grows from 24K in pre-training to 192K in Stage 1 and 1M in Stage 2, and the length distribution of the data mixture is adjusted accordingly. In each stage, we tune the sampling ratio of each length bucket so that samples in the newly unlocked length range contribute sufficient training tokens, while shorter samples remain in the mixture.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

中训练连续进行三个阶段，每个阶段都从上一阶段的最终 checkpoint 初始化。上下文窗口使用 YaRN 扩展（见第 2.4.4 节）。在每个阶段，YaRN 缩放因子都相对于原始 24K 预训练长度设置，而不是在上一阶段基础上累乘；优化器状态在阶段开始时重新初始化。目标上下文长度从预训练的 24K 增长到第 1 阶段的 192K、第 2 阶段的 1M，数据混合的长度分布也相应调整。每个阶段中，我们调整各长度桶的采样比例，使新解锁长度区间内的样本贡献足够的训练 token，同时让较短样本继续留在混合数据中。

</div>
</div>
<div class="bilingual-pair" id="S113">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S113</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Stage 1: Long-Context and Agentic Foundation. Starting from the final pre-training checkpoint, Stage 1 extends the context window to 192K tokens and introduces trajectory data at scale, with the learning rate warmed up and then decayed linearly. The mixture keeps natural data heavily represented for two reasons: long natural documents provide the long-range dependencies that context extension relies on, and replaying pre-training data limits forgetting of general capabilities as the mixture shifts toward agentic data.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**第 1 阶段：长上下文与智能体基础。** 第 1 阶段从预训练最终 checkpoint 出发，把上下文窗口扩展到 192K token，并大规模引入轨迹数据；学习率先 warmup，再线性衰减。混合数据中自然数据仍占较大比重，原因有二：长自然文档提供上下文扩展所依赖的长程依赖关系；回放预训练数据可以限制混合数据转向智能体数据时对通用能力的遗忘。

</div>
</div>
<div class="bilingual-pair" id="S114">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S114</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Stage 2: Million-Token Extension. Stage 2 further extends the context window to 1M tokens, holding the learning rate constant at the final value of Stage 1. It keeps the same balance between natural and trajectory data as Stage 1, while the length distribution is re-tuned for the 1M target. By the end of this stage, the model is expected to handle million-token contexts and to have learned the structure of agentic interactions, so that Stage 3 can concentrate on trajectory quality and coverage rather than on teaching the format from scratch.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**第 2 阶段：百万 token 扩展。** 第 2 阶段进一步把上下文窗口扩展到 1M token，学习率保持在第 1 阶段的最终值。自然数据与轨迹数据的平衡与第 1 阶段相同，但长度分布针对 1M 目标重新调整。到本阶段结束时，模型应能处理百万 token 上下文，并已学会智能体交互的结构，从而让第 3 阶段可以专注于轨迹质量与覆盖，而不必从零教授格式。

</div>
</div>
<div class="bilingual-pair" id="S115">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S115</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Stage 3: Supervised Fine-Tuning. Stage 3 performs SFT (Ouyang et al., 2022) on the trajectory-dominated SFT data in our ChatML format, keeping the same YaRN configuration as Stage 2 and using a short learning rate warmup followed by cosine decay. This stage yields a robust and versatile starting point for large-scale post-training (DeepSeek-AI, 2025b; Kimi Team et al., 2025b; Yang et al., 2025).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**第 3 阶段：监督微调。** 第 3 阶段在我们 ChatML 格式、以轨迹为主的 SFT 数据上执行监督微调（Ouyang et al., 2022），保持与第 2 阶段相同的 YaRN 配置，并使用短 warmup 后接余弦衰减。该阶段为大规模后训练（DeepSeek-AI, 2025b; Kimi Team et al., 2025b; Yang et al., 2025）提供了一个稳健且通用的起点。

## 6. Post-Training（后训练）

</div>
</div>
<div class="bilingual-pair" id="S116">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S116</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Post-training for M4 is engineered around RL scaling: reliably and predictably turning post-training compute into frontier agentic intelligence on a 2.74T-parameter model. Sustaining RL gains at this scale depends on co-designing three tightly coupled pillars across data, algorithms, and infrastructure: comprehensive automated RL task synthesis (MSynth), a two-stage training paradigm combining domain-specialized RL with multi-teacher on-policy distillation (MOPD), and robust, high-efficiency infrastructure (Forge). We organize these pillars across four subsections:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

M4 的后训练围绕 RL 扩展进行工程化设计：在一个 2.74T 参数模型上，把后训练算力可靠、可预测地转化为前沿智能体能力。在这一规模上维持 RL 收益，需要跨数据、算法和基础设施协同设计三个紧密耦合的支柱：全面的自动化 RL 任务合成（MSynth）；把领域专用 RL 与多教师同策略蒸馏（MOPD）相结合的两阶段训练范式；以及稳健、高效的基础设施（Forge）。我们分四个小节来组织这些支柱：

</div>
</div>
<div class="bilingual-pair" id="S117">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S117</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **MSynth: Scalable, Standardized, and Comprehensive RL Task Synthesis (Section 6.1).** Sustained RL scaling hinges on a large, comprehensive, and high-quality supply of training tasks. To this end, we build MSynth, a fully automated task synthesis system spanning all target domains. MSynth centers on a standard pipeline that mines diverse real-world scenarios into large-scale, standardized Harbor-format (Harbor Framework Team, 2026) RL tasks, followed by an automated downstream refinement loop (Mill) that iteratively reduces task and verifier false positives and false negatives while closing reward-hacking loopholes. Complementing this broad backbone, MSynth integrates three targeted pipelines: synthesizing tasks for underperforming categories, extracting failure patterns from de-identified online trajectories to construct new task seeds, and reconstructing real failure scenarios directly from opt-in internal workspace snapshots, each passed through Mill for the same automated verification and refinement. Because every pipeline executes end to end without manual bottlenecks, MSynth scales verifiable RL data continuously alongside training compute.
- **Domain-Specialized Reinforcement Learning (Section 6.2).** To push capability ceilings across diverse agentic scenarios without cross-domain interference, we first train 28 domain-specialized RL experts in parallel (DeepSeek-AI, 2025b; GLM-5 Team et al., 2026; Kimi Team et al., 2025a; MiniMax, 2025). Running long-horizon RL across 28 specialized tracks on a 3T-class model poses major challenges in training stability, token efficiency, and training efficiency. We introduce targeted algorithmic optimizations to overcome these bottlenecks, achieving smooth, non-saturating capability gains with markedly stronger token efficiency across individual specialist domains.
- **Multi-Teacher On-Policy Distillation (Section 6.3).** To unify these specialists into a single general-purpose model, we next consolidate their capabilities via multi-teacher on-policy distillation (MOPD) (DeepSeek-AI, 2025c; LLM-Core Xiaomi, 2026; Ma et al., 2026). Merging 28 domain experts on a 3T-class model introduces severe challenges in cross-domain generalization, optimization stability, and distillation efficiency. Our algorithmic optimizations consolidate all 28 experts into one generalizable model that matches or slightly exceeds individual specialist ceilings at a fraction of standard distillation compute.
- **Forge: Robust and High-Efficiency Post-Training Infrastructure (Section 6.4).** Executing million-token, multi-turn rollouts alongside 28 specialized experts on a 2.74T model far exceeds conventional synchronous RL loops. Built for stability, efficiency, and flexibility, Forge unifies predictive rollout scheduling, in-place prefill/decode hot-switching, and Fast MegaEngine long-tail decoding with bidirectional rollout-training co-optimization (Tree-MSA, rollout-driven EPLB, DSpark with RAR, and a shared Vision Encoder). A unified memory-plane Checkpoint Service further powers delta-based expert hot-switching and fine-grained online fault tolerance, while its integrated agent execution layer (AFlow) onboards arbitrary external harnesses and sandboxes without modification, sustaining high cluster utilization across diverse accelerators.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **MSynth：可扩展、标准化、全面的 RL 任务合成（第 6.1 节）。** 持续的 RL 扩展依赖于大规模、全面、高质量的训练任务供给。为此，我们构建了 MSynth——一个覆盖所有目标领域的全自动任务合成系统。MSynth 以标准流水线为核心，把多样化的真实世界场景挖掘成大规模、标准化的 Harbor 格式（Harbor Framework Team, 2026）RL 任务；随后由自动化下游精炼循环（Mill）迭代降低任务与验证器的假阳性和假阴性，同时封堵奖励作弊漏洞。作为这一广泛骨干的补充，MSynth 集成了三条定向流水线：为表现不佳的类别合成任务；从去标识化的在线轨迹中提取失败模式以构造新任务种子；直接从用户主动选择的内部工作区快照重建真实失败场景。每条流水线都经过 Mill 做相同的自动验证与精炼。由于所有流水线都端到端执行、没有人工瓶颈，MSynth 能与训练算力同步持续扩展可验证 RL 数据。
- **领域专用强化学习（第 6.2 节）。** 为在多样化的智能体场景中提升能力上限且避免跨领域干扰，我们首先并行训练 28 个领域专用 RL 专家（DeepSeek-AI, 2025b; GLM-5 Team et al., 2026; Kimi Team et al., 2025a; MiniMax, 2025）。在 3T 级模型上跨 28 条专用轨道运行长程 RL，会在训练稳定性、token 效率和训练效率上带来重大挑战。我们引入针对性的算法优化来克服这些瓶颈，在各个专家领域实现平滑、非饱和的能力提升，并显著增强 token 效率。
- **多教师同策略蒸馏（第 6.3 节）。** 为把这些专家统一成单一通用模型，我们随后通过多教师同策略蒸馏（MOPD）（DeepSeek-AI, 2025c; LLM-Core Xiaomi, 2026; Ma et al., 2026）整合其能力。在 3T 级模型上合并 28 个领域专家，会在跨领域泛化、优化稳定性和蒸馏效率方面带来严峻挑战。我们的算法优化把全部 28 个专家整合成一个可泛化模型，以标准蒸馏算力的一小部分达到或略超单个专家的能力上限。
- **Forge：稳健、高效的后训练基础设施（第 6.4 节）。** 在 2.74T 模型上执行百万 token、多轮 rollout，并与 28 个专家并行，远远超出传统同步 RL 循环的能力。Forge 以稳定性、效率和灵活性为目标，统一了预测式 rollout 调度、原地 prefill/decode 热切换、Fast MegaEngine 长尾解码，以及双向 rollout—训练协同优化（Tree-MSA、rollout 驱动的 EPLB、带 RAR 的 DSpark 和共享视觉编码器）。统一内存平面的 Checkpoint Service 进一步支撑基于增量的专家热切换和细粒度在线容错；其集成的智能体执行层（AFlow）可以零修改接入任意外部框架与沙箱，在多样化的加速器上维持高集群利用率。

</div>
</div>
<div class="bilingual-pair" id="S118">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S118</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Built for Continuous RL Scaling. Together, MSynth, our two-stage domain-specialized RL and MOPD paradigm, and Forge are built for continuous RL scaling, and M4 represents only the beginning of this trajectory. Across all 28 expert tracks and MOPD consolidation, M4's post-training RL consumed only 21% of the pre-training compute budget, yet performance across core agentic benchmarks continues to climb steadily without clear signs of saturation. Crucially, these three pillars jointly remove the structural bottlenecks that typically stall RL scaling: MSynth continuously expands high-quality verifiable tasks while converting real-world failures into targeted training fuel; domain-specialized RL pushes specialist frontiers across diverse domains while MOPD consolidates them with near-zero capability loss, supporting expansion from 28 to hundreds of expert tracks as well as multi-cycle RL-and-distillation iterations; and Forge sustains robust, high-efficiency RL execution across heterogeneous accelerator pools. As illustrated in Figure 2, with all three pillars working in concert, investing additional RL compute can continue to drive healthy, non-saturating intelligence gains well into the unexplored compute regime.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**为持续 RL 扩展而构建。** MSynth、我们的两阶段“领域专用 RL + MOPD”范式以及 Forge 共同为持续 RL 扩展而构建，M4 只是这条轨迹的起点。在全部 28 条专家轨道和 MOPD 整合中，M4 的后训练 RL 只消耗了预训练算力预算的 21%，但核心智能体基准上的性能仍在稳步上升，没有明显的饱和迹象。关键在于，这三根支柱共同移除了通常会拖住 RL 扩展的结构性瓶颈：MSynth 持续扩展高质量可验证任务，同时把真实世界失败转化为有针对性的训练燃料；领域专用 RL 在各领域推进专家前沿，而 MOPD 以近乎零的能力损失将其整合，支持从 28 条扩展到数百条专家轨道，也支持多轮 RL—蒸馏迭代；Forge 则在异构算力池上维持稳健、高效的 RL 执行。如图 2 所示，当三根支柱协同工作时，持续投入额外 RL 算力可以继续带来健康、非饱和的智能增益，一直延伸到尚未探索的算力区间。

### 6.1. MSynth：可扩展、标准化、全面的 RL 任务合成

#### 6.1.1 系统总览

</div>
</div>
<div class="bilingual-pair" id="S119">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S119</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Sustained RL scaling requires a continuous, high-throughput supply of verifiable tasks that cover broad real-world competence while actively targeting frontier capability gaps. To achieve this without manual bottlenecks, we build MSynth, a fully automated, end-to-end RL task synthesis system spanning all target agentic domains. Across every domain, MSynth represents tasks in a standardized Harbor format (Harbor Framework Team, 2026) formalized as a self-contained (Query, World, Verifier) triplet: the Query states the user objective in natural, solution-agnostic terms; the World provides an isolated, reproducible execution environment (such as a container image, workspace snapshot, virtual desktop, or multi-service network) containing all accessible files, tools, and states; and the Verifier grades the final state or deliverable via executable assertions, test suites, or fine-grained rubrics while remaining strictly hidden from the policy during rollout.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

持续的 RL 扩展需要持续、高吞吐地供给可验证任务；这些任务既要覆盖广泛的真实世界能力，又要主动瞄准前沿能力缺口。为在没有人工瓶颈的情况下实现这一点，我们构建了 MSynth——一个覆盖所有目标智能体领域的全自动、端到端 RL 任务合成系统。在每个领域中，MSynth 都用标准化的 Harbor 格式（Harbor Framework Team, 2026）表示任务，形式化为自包含的（Query, World, Verifier）三元组：Query 用自然语言、与解法无关地陈述用户目标；World 提供隔离、可复现的执行环境（如容器镜像、工作区快照、虚拟桌面或多服务网络），包含所有可访问的文件、工具和状态；Verifier 通过可执行断言、测试套件或细粒度评分规则对最终状态或交付物打分，并在 rollout 期间对策略严格隐藏。

</div>
</div>
<div class="bilingual-pair" id="S120">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S120</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

As depicted in Figure 14, MSynth is organized into three tightly coupled architectural components:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

如图 14 所示，MSynth 由三个紧密耦合的架构组件组成：

</div>
</div>
<div class="bilingual-pair" id="S121">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S121</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

1. **Standard Pipeline (Broad Backbone):** Continuously mines diverse real-world scenarios and provisions executable sandboxes to generate large-scale, standardized Harbor-format candidate tasks.
2. **Three Targeted Pipelines (Gap-Driven Complement):** Close the data–model feedback loop by generating targeted Harbor candidates from three complementary sources: (i) synthesizing tasks for underperforming capability categories, (ii) extracting recurring failure patterns from de-identified online trajectories to construct new task seeds, and (iii) reconstructing real failure scenarios directly from opt-in internal workspace snapshots.
3. **Mill (Unified Automated Refinement Loop):** Every candidate task, whether produced by the standard pipeline or any of the three targeted pipelines, passes through Mill for uniform verification and iterative refinement. Driven by an automated, context-isolated Author → Solver → Reviewer loop, Mill iteratively narrows the task–verifier gap while systematically reducing both false negatives (legitimate solutions rejected due to ambiguous specifications, flaky environments, or overly brittle assertions) and false positives (incorrect or shortcut solutions accepted due to weak tests, reward leakage, or reward-hacking loopholes) before promoting tasks into the RL training pool.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

1. **标准流水线（广泛骨干）：** 持续挖掘多样化的真实世界场景，并配置可执行沙箱，生成大规模、标准化的 Harbor 格式候选任务。
2. **三条定向流水线（缺口驱动的补充）：** 通过三个互补来源生成有针对性的 Harbor 候选任务，闭合数据—模型反馈回路：(i) 为表现不佳的能力类别合成任务；(ii) 从去标识化的在线轨迹中提取复发性失败模式，构造新的任务种子；(iii) 直接从用户主动选择的内部工作区快照重建真实失败场景。
3. **Mill（统一自动精炼循环）：** 无论候选任务来自标准流水线还是三条定向流水线中的任意一条，都必须经过 Mill 进行统一验证和迭代精炼。Mill 由自动化、上下文隔离的 Author → Solver → Reviewer 循环驱动，在把任务提升进 RL 训练池之前，迭代缩小任务与验证器之间的差距，系统性减少假阴性（因规格歧义、环境不稳定或断言过脆而被拒绝的合法解）和假阳性（因测试薄弱、奖励泄漏或奖励作弊漏洞而被接受的错误解或捷径解）。

</div>
</div>
<div class="bilingual-pair" id="S122">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S122</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Because upstream sourcing, targeted seed generation, Harbor packaging, and Mill refinement all run end to end without manual bottlenecks, MSynth scales verifiable RL training data continuously alongside training compute.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

由于上游场景采集、定向种子生成、Harbor 打包和 Mill 精炼都端到端运行、没有人工瓶颈，MSynth 能与训练算力同步持续扩展可验证 RL 训练数据。

</div>
</div>
<figure class="paper-figure" id="F014">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 14：MSynth RL 任务合成系统总览</span><span class="paper-figure-source">p.31 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-14.png" alt="图 14" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 14 | Overview of the MSynth RL task synthesis system. Left (Coverage): Four agentic domains (Coding, Cowork, Computer Use, and Cybersecurity) are standardized in Harbor format as (Query, World, Verifier) triplets. Center (Synthesize): A broad Standard Pipeline mines real-world scenarios, while three Targeted Pipelines synthesize tasks from weak categories, de-identified online failure patterns, and opt-in internal workspace snapshots. Right (Refine): All candidates pass through Mill, a context-isolated Author → Solver → Reviewer loop that reduces false negatives (FN) and false positives (FP) before promotion to the RL training pool. A continuous feedback loop routes newly observed failure signals back into the targeted pipelines.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 14：MSynth RL 任务合成系统总览。左（覆盖）：四个智能体领域（编程、协作办公、计算机使用、网络安全）以 Harbor 格式标准化为（Query, World, Verifier）三元组。中（合成）：广泛的标准流水线挖掘真实世界场景，三条定向流水线则从弱类别、去标识化在线失败模式和用户主动选择的内部工作区快照合成任务。右（精炼）：所有候选任务都经过 Mill——一个上下文隔离的 Author → Solver → Reviewer 循环，在提升进 RL 训练池之前降低假阴性（FN）与假阳性（FP）。一个持续反馈回路把新观察到的失败信号送回定向流水线。</p>
</div>
</figure>


#### 6.1.2 多领域覆盖

<div class="bilingual-pair" id="S123">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S123</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

All target domains in our post-training suite follow this same MSynth pipeline, sharing the standardized Harbor interface and Mill refinement loop while adapting their execution worlds and verification signals to domain-specific needs. In Coding, tasks are built from real-world repositories, pull requests, and coding-agent failure trajectories and graded by deterministic test suites (detailed in Section 6.1.3). In Cowork, agents complete professional workflows across file systems, runtimes, and office applications, verified via executable state assertions for objective checks and fine-grained rubrics for open-ended deliverables. In Computer Use, environments span interactive full-stack websites across diverse verticals alongside Linux, macOS, and Windows virtual desktops hosting a wide range of professional applications, supporting both GUI and hybrid actions with user-simulator clarification. In Cybersecurity, MSynth provisions multi-language containers covering CLI tools, web services, microservices, databases, and Active Directory networks to train end-to-end workflows (including code auditing, reverse engineering, cryptanalysis, and threat hunting) with expert-grounded executable verifiers (Bhatt et al., 2023; Zhang et al., 2025).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们后训练套件中的所有目标领域都遵循同一条 MSynth 流水线，共享标准化 Harbor 接口和 Mill 精炼循环，同时按领域需求调整执行世界与验证信号。在编程领域，任务由真实仓库、pull request 和编程智能体失败轨迹构建，并由确定性测试套件打分（详见第 6.1.3 节）。在协作办公领域，智能体要跨文件系统、运行时和办公应用完成专业工作流，通过可执行状态断言做客观检查，并用细粒度评分规则评估开放式交付物。在计算机使用领域，环境既包括各垂直行业的交互式全栈网站，也包括托管大量专业应用的 Linux、macOS 和 Windows 虚拟桌面，支持 GUI 与混合操作，并由用户模拟器进行澄清。在网络安全领域，MSynth 配置多语言容器，覆盖 CLI 工具、Web 服务、微服务、数据库和 Active Directory 网络，用于训练端到端工作流（包括代码审计、逆向工程、密码分析和威胁狩猎），并配有专家支撑的可执行验证器（Bhatt et al., 2023; Zhang et al., 2025）。

</div>
</div>
<figure class="paper-figure" id="F015">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 15：Mill 精炼循环的详细工作流</span><span class="paper-figure-source">p.32 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-15.png" alt="图 15" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 15 | Detailed workflow of the Mill refinement loop. Mill holds the problem statement (instruction.md) and base image (environment/) fixed while refining the verifier (tests/) and proof artifacts (traps/, alternatives/) across four automated stages. (1) Requirement-Driven Authoring builds a blind alternative before aligning tests and crafting single-requirement traps. (2) Mechanical Validation runs an agent-free gate checking reference reproducibility, no-op failure, trap rejection (false positives, FP ↓), and alternative acceptance (false negatives, FN ↓), triggering in-attempt repair on mismatch. (3) Blind Rollout Review audits verifier-blind Solver rollouts with an isolated Reviewer to grade each trial as correct, FN, or FP. (4) State-Controlled Iteration routes bounded attempts into clean, usable, disputed, or unsolvable outcomes to promote verified tasks or discard unrecoverable ones.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 15：Mill 精炼循环的详细工作流。Mill 在四个自动化阶段中固定问题陈述（instruction.md）与基础镜像（environment/），同时精炼验证器（tests/）和证明产物（traps/、alternatives/）。(1) 需求驱动编写：在对齐测试并构造单需求陷阱之前，先构建一个盲替代解。(2) 机械验证：运行无智能体参与的门，检查参考解可复现、no-op 失败、陷阱被拒绝（假阳性 FP ↓）和替代解被接受（假阴性 FN ↓），不匹配时触发本次尝试内修复。(3) 盲 rollout 审查：由隔离的 Reviewer 审计验证器盲的 Solver rollout，把每次试验判为正确、FN 或 FP。(4) 状态控制迭代：在有限尝试内把结果路由为 clean、usable、disputed 或 unsolvable，以提升已验证任务或丢弃不可恢复任务。</p>
</div>
</figure>


#### 6.1.3 案例研究：通过 MSynth 自动合成编程任务

<div class="bilingual-pair" id="S124">
<div class="bilingual-meta"><span class="bilingual-source">p.32 · S124</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To illustrate how each module in Figure 14 operates in practice, we walk through the Coding instantiation of MSynth across the standard pipeline, the three targeted pipelines, and the shared Mill refinement loop.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为说明图 14 中各模块在实际中如何运作，我们以编程领域为例，依次走一遍标准流水线、三条定向流水线以及共享的 Mill 精炼循环。

</div>
</div>
<div class="bilingual-pair" id="S125">
<div class="bilingual-meta"><span class="bilingual-source">p.32 · S125</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Standard Pipeline: Large-Scale Repository Mining and Harbor Packaging. Backed by a curated multi-language GitHub repository and pull-request lake, the standard pipeline turns real-world PRs into executable Harbor candidates through four stages: curation, environment and signal verification, specification synthesis, and anti-hack packaging (Pan et al., 2024; Yang et al., 2024). It first filters active repositories and merged PRs with balanced sampling, builds per-repository base images using randomized workspace paths (preventing overfitting to fixed directory layouts), and splits each PR cleanly at the file level into a reference code patch and a candidate test patch. On each pre-fix commit, an environment agent provisions dependencies and test-parsing scripts; repeated multi-sandbox runs then filter out flaky tests and unstable setups while classifying deterministic fail-to-pass (F2P), newly added missing-to-pass (M2P), and pass-to-pass (P2P) transitions with PR-relevance checks. Next, a specification agent aligns issue descriptions with verified test coverage to write solution-agnostic, leak-free problem statements, followed by semantic-preserving multilingual and stylistic augmentation. Each instance is finally packaged into Harbor format with pre-rollout Git history sanitization and isolated dual-container grading to guard test paths against tampering. While this upstream pipeline scales runnable environments and passing oracles reliably, residual specification–verifier gaps and subtle reward-hacking surfaces remain for Mill to resolve.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**标准流水线：大规模仓库挖掘与 Harbor 打包。** 标准流水线以一个精选的多语言 GitHub 仓库与 pull request 湖为支撑，通过四个阶段把真实 PR 转成可执行的 Harbor 候选任务：筛选、环境与信号验证、规格合成、防作弊打包（Pan et al., 2024; Yang et al., 2024）。它首先用均衡采样筛选活跃仓库和已合并 PR，使用随机化工作区路径为每个仓库构建基础镜像（防止对固定目录布局过拟合），并在文件级把每个 PR 干净地拆分为参考代码补丁和候选测试补丁。对于每个修复前提交，环境智能体配置依赖与测试解析脚本；随后重复的多沙箱运行会过滤掉 flaky 测试和不稳定设置，并在 PR 相关性检查下把确定性转换分类为 fail-to-pass（F2P）、新增 missing-to-pass（M2P）和 pass-to-pass（P2P）。接着，规格智能体把 issue 描述与已验证的测试覆盖对齐，写出与解法无关、无泄漏的问题陈述，随后做保持语义的多语言与风格增强。最后，每个实例被打包成 Harbor 格式，并做 rollout 前的 Git 历史清洗和隔离双容器评分，防止测试路径被篡改。虽然这条上游流水线能可靠地扩展可运行环境和通过判据，但残留的规格—验证器差距和微妙的奖励作弊面仍需 Mill 解决。

</div>
</div>
<div class="bilingual-pair" id="S126">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S126</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Targeted Pipelines: Three Feedback-Driven Synthesis Channels. Complementing uniform repository mining, MSynth runs three parallel targeted pipelines (Figure 14, lower left), each outputting standardized Harbor candidates for Mill.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**定向流水线：三条反馈驱动的合成通道。** 作为统一仓库挖掘的补充，MSynth 并行运行三条定向流水线（图 14 左下），每条都向 Mill 输出标准化的 Harbor 候选任务。

</div>
</div>
<div class="bilingual-pair" id="S127">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S127</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Weak-Category Synthesis closes systematic gaps across specific coding task types and technical domains (such as multi-file refactoring, performance optimization, codebase migration, or underrepresented language ecosystems) that are sparsely covered under natural PR frequencies. The pipeline first profiles policy performance by task taxonomy and ecosystem to pinpoint underperforming categories, then queries the curated repository and PR data lake specifically for codebases and historical changes matching those profiles. Reusing the same automated environment provisioning, deterministic F2P/M2P/P2P signal extraction, solution-agnostic query synthesis, and anti-hack Harbor packaging as the standard pipeline, it concentrates synthesis throughput on challenging, under-covered workflows before forwarding candidates to Mill.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**弱类别合成**针对自然 PR 频率下覆盖稀疏的特定编程任务类型和技术领域（如多文件重构、性能优化、代码库迁移或代表性不足的语言生态），系统性地填补缺口。该流水线先按任务分类和生态剖析策略表现，定位表现不佳的类别；再针对性地查询精选仓库与 PR 数据湖，寻找匹配这些画像的代码库和历史变更。它复用标准流水线的自动环境配置、确定性 F2P/M2P/P2P 信号提取、与解法无关的查询合成和防作弊 Harbor 打包，把合成吞吐集中在困难、覆盖不足的工作流上，然后把候选任务交给 Mill。

</div>
</div>
<div class="bilingual-pair" id="S128">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S128</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Online Failure-Pattern Mining converts recurring errors from de-identified external deployments into verifiable tasks despite the absence of container snapshots (as external usage runs inside diverse third-party harnesses). The pipeline first abstracts recurring failures into textual pattern seeds summarizing the trigger context and expected behavior, then samples pre-built lake repositories passing an active repo-fit check that verifies concrete code triggers and publicly grounded constraints. An authoring agent constructs a complete Harbor task on each fitting repository (with script or rubric verifiers, alternative solutions, and a trap reproducing the mistake), followed by mechanical validation and target-model trigger calibration: tasks where repeated policy rollouts do not reproduce the mistake are discarded directly rather than made artificially harder, and surviving candidates pass a pattern-alignment review before entering Mill.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**在线失败模式挖掘**把去标识化外部部署中的复发性错误转成可验证任务，即使拿不到容器快照（因为外部使用运行在多样的第三方框架中）。该流水线先把复发性失败抽象为文本模式种子，概括触发上下文和预期行为；再采样预构建的湖中仓库，并通过活跃仓库适配检查来验证具体代码触发和公开可验证的约束。作者智能体在每个适配仓库上构造完整 Harbor 任务（包含脚本或评分规则验证器、替代解，以及复现该错误的陷阱），随后做机械验证和目标模型触发校准：如果重复的策略 rollout 无法复现该错误，任务会被直接丢弃，而不是人为加难；存活的候选任务再通过模式对齐审查，然后进入 Mill。

</div>
</div>
<div class="bilingual-pair" id="S129">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S129</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Workspace Snapshot Replay, in contrast to trajectory-only online data, leverages opt-in internal coding feedback where the initial workspace snapshot is available under compliance safeguards. Rather than abstracting a failure pattern and transferring it onto a different public repository, this pipeline filters and annotates raw trajectories to isolate genuine coding failures, directly restores the captured workspace snapshot as the initial Harbor container image (sanitizing sensitive or solution-leaking artifacts), and synthesizes a solution-agnostic specification together with executable behavioral and regression verifiers anchored in the restored environment. This preserves complex local dependency trees, build configurations, and workspace states that cannot be faithfully recreated from trajectory logs alone.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**工作区快照重放**与仅用轨迹的在线数据不同，它利用用户主动选择、并在合规保障下提供的内部编程反馈，其中包含初始工作区快照。该流水线不把失败模式抽象后迁移到另一个公开仓库，而是过滤并标注原始轨迹以隔离真实编程失败，直接把捕获的工作区快照还原为初始 Harbor 容器镜像（清洗敏感或泄漏解法的人工产物），并合成与解法无关的规格，以及锚定在还原环境中的可执行行为与回归验证器。这样能保留仅凭轨迹日志无法忠实重建的复杂本地依赖树、构建配置和工作区状态。

</div>
</div>
<div class="bilingual-pair" id="S130">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S130</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Empirically, training exclusively on narrow targeted batches risks distribution shift and regression on broad coding competence; we therefore co-train Mill-verified targeted tasks with the broad standard-pipeline pool so targeted fixes reinforce overall generalization.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

经验表明，只在小范围定向批次上训练会带来分布偏移和广泛编程能力的回退；因此，我们把经 Mill 验证的定向任务与广泛的标准流水线任务池联合训练，使定向修补强化整体泛化。

</div>
</div>
<div class="bilingual-pair" id="S131">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S131</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Mill: Unified Automated Verification and Refinement. All Harbor candidates from the standard and targeted pipelines converge into Mill (Figure 14, right; detailed in Figure 15), whose core objective is to narrow the task–verifier gap, reduce both false negatives and false positives, and eliminate reward-hacking loopholes before RL training. To preserve task authenticity while achieving this goal, Mill holds upstream problem statements and base container images fixed, permitting edits to the verifier and proof deliveries (alternatives and traps) alongside guarded adjustments to execution hooks or reference patches only when they contradict the specification.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**Mill：统一自动验证与精炼。** 来自标准流水线和定向流水线的所有 Harbor 候选任务都汇入 Mill（图 14 右侧，图 15 详述）；其核心目标是在 RL 训练前缩小任务—验证器差距、同时减少假阴性与假阳性，并消除奖励作弊漏洞。为在达成目标的同时保持任务真实性，Mill 固定上游问题陈述和基础容器镜像，只允许修改验证器和证明交付物（替代解与陷阱），并且只有在执行钩子或参考补丁与规格矛盾时才做受控调整。

</div>
</div>
<div class="bilingual-pair" id="S132">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S132</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Refinement proceeds through four automated stages with strict context isolation across the Author, Solver, and Reviewer agents: requirement-driven authoring, mechanical validation, blind rollout review, and state-controlled iteration. In each attempt, the Author first inspects only the problem statement and base repository to decompose explicit and implied requirements and implement an independent alternative solution, before opening the original tests and reference patch to refine behavioral checks, restore untouched baseline regression tests, and build single-requirement traps. Every revision must pass an agent-free Mechanical Gate verifying repeated reference passes, no-op failure, complete trap rejection (suppressing false positives), and alternative acceptance (suppressing false negatives), with any mismatch triggering an in-attempt repair turn back to the Author. Validated candidates then undergo multiple independent, verifier-blind Solver rollouts, audited by a Reviewer that sees only the task as executed (with no access to traps, alternatives, or author reports) and replays candidate patches against a structured defect and shortcut taxonomy (spanning unsolvable specs, leakage, broken or flaky verifiers, over- or under-constrained checks, and history or test tampering) to grade each trial as correct, false negative, or false positive. Finally, a rule-based Controller classifies each attempt over a bounded number of rounds as clean (delivered immediately), usable (checkpointed as a fallback while retrying for clean), disputed (sent to a fresh Author sandbox with review findings, misgraded trials, and earlier attempts), or unsolvable (rejected); candidates that remain unsolvable or disputed after the final attempt are discarded unless a usable fallback exists, and persistently unsolved tasks are filtered out before entering the RL training pool.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

精炼经过四个自动化阶段，并在 Author、Solver 和 Reviewer 智能体之间严格隔离上下文：需求驱动的编写、机械验证、盲 rollout 审查、状态控制迭代。每次尝试中，Author 先只查看问题陈述和基础仓库，分解显式与隐式需求并实现一个独立的替代解；然后才打开原始测试和参考补丁，细化行为检查、恢复未改动的基线回归测试，并构造单需求陷阱。每次修订都必须通过一个无智能体参与的机械门：验证参考解重复通过、no-op 失败、陷阱被完整拒绝（抑制假阳性）、替代解被接受（抑制假阴性）；任何不匹配都会触发本次尝试内回到 Author 的修复轮。通过验证的候选任务随后进行多次独立的、验证器盲的 Solver rollout，并由只看到执行后任务的 Reviewer 审计（无法访问陷阱、替代解或作者报告）；Reviewer 按结构化缺陷与捷径分类法重放候选补丁（覆盖不可解规格、泄漏、损坏或 flaky 验证器、约束过强或过弱的检查、历史或测试篡改），把每次试验判为正确、假阴性或假阳性。最后，基于规则的 Controller 在有限轮数内把每次尝试分类为 clean（立即交付）、usable（作为回退 checkpoint，同时继续尝试 clean）、disputed（带着审查发现、误判试验和早前尝试，送入新的 Author 沙箱）或 unsolvable（拒绝）；最终仍为 unsolvable 或 disputed 的候选任务，除非存在可用的回退版本，否则会被丢弃；持续无法解决的任务在进入 RL 训练池前被过滤掉。

</div>
</div>
<div class="paper-table" id="T001">
<div class="paper-table-head"><span class="paper-table-title">表 1：我们的领域专用专家组合总览，共 28 个专家，覆盖 7+ 个领域</span><span class="paper-table-source">p.35 · 表注</span></div>
<div class="paper-media paper-media-wide"><img src="/images/papers/minimax-m4/tables/table-01.png" alt="表 1" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Table 1 | Overview of our domain-specialized expert portfolio, comprising 28 specialized experts across 7+ domains.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>表 1：我们的领域专用专家组合总览，共 28 个专家，覆盖 7+ 个领域。</p>
</div>
</div>


### 6.2. Domain-Specialized Reinforcement Learning（领域专用强化学习）

#### 6.2.1 专家组合总览

<div class="bilingual-pair" id="S133">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S133</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Rather than optimizing a single policy over a highly heterogeneous mixture of tasks, we distribute RL training across a broad portfolio of domain-specialized experts (DeepSeek-AI, 2025c; LLM-Core Xiaomi, 2026; Ma et al., 2026). Training distinct task distributions in parallel prevents cross-domain interference across trajectories with vastly different horizons, interaction protocols, and reward structures, while enabling independent tracks to run concurrently across diverse accelerator clusters. Within each broad domain, experts are further partitioned by task family, environment, agent harness, and reward design, preserving focused optimization signals tailored to each workload.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们不是让单一策略在高度异构的任务混合上优化，而是把 RL 训练分散到一个广泛的领域专用专家组合中（DeepSeek-AI, 2025c; LLM-Core Xiaomi, 2026; Ma et al., 2026）。并行训练不同的任务分布，可以避免在时长、交互协议和奖励结构差异巨大的轨迹之间发生跨领域干扰，同时让各条独立轨道在不同加速器集群上并发运行。在每个大领域内部，专家又按任务族、环境、智能体框架和奖励设计进一步划分，从而为每种负载保留聚焦的优化信号。

</div>
</div>
<div class="bilingual-pair" id="S134">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S134</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

As summarized in Table 1, M4's RL stage comprises 28 expert training tracks spanning 7+ domains. The majority of the portfolio targets complex agentic and technical verticals, led by Coding and Terminal Use and Agent, alongside dedicated tracks for Computer Use, Design and Artifacts, and Cybersecurity. These are complemented by scientific and professional domains covering Science, Finance, and other specialized areas such as legal, consulting, and circuit engineering. Because each track trains independently from the shared SFT cold-start checkpoint, the portfolio scales straightforwardly as new domains or specialized sub-tasks are introduced, with all resulting specialist policies subsequently consolidated into a single unified model in the Scale-In MOPD stage.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

如表 1 所示，M4 的 RL 阶段包含 28 条专家训练轨道，覆盖 7 个以上领域。组合中的大部分面向复杂的智能体与技术垂直领域，以编程、终端使用与智能体（Coding and Terminal Use and Agent）为首，另有计算机使用、设计与人工产物、网络安全等专门轨道。它们与科学、金融以及法律、咨询、电路工程等专业领域互为补充。由于每条轨道都从共享的 SFT 冷启动 checkpoint 独立训练，当引入新领域或专门子任务时，组合可以直接扩展；随后在 Scale-In MOPD 阶段，所有专家策略被整合进单一统一模型。

#### 6.2.2 基础训练配方

</div>
</div>
<div class="bilingual-pair" id="S135">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S135</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

RL Objective and Low-Precision Training. We use Clipped Importance Sampling Policy Optimization (CISPO) (MiniMax, 2025) as the base algorithm for domain-specialized reinforcement learning. Given a group of trajectories $\{y_i\}_{i=1}^{G}$ sampled from the rollout policy $\pi_{roll}$, CISPO optimizes

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**RL 目标与低精度训练。** 我们使用裁剪重要性采样策略优化（CISPO）（MiniMax, 2025）作为领域专用强化学习的基础算法。给定从 rollout 策略 $\pi_{roll}$ 采样的一组轨迹 $\{y_i\}_{i=1}^{G}$，CISPO 优化

</div>
</div>
<div class="paper-equation" id="E021">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (21)</span><span class="paper-equation-source">p.34</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-021.png" alt="Equation (21)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E022">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (22)</span><span class="paper-equation-source">p.34</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-022.png" alt="Equation (22)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S136">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S136</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Here, $A_{i,t}$ denotes the advantage estimate, $c$ bounds the importance-sampling weight, and $\mathrm{sg}[\cdot]$ denotes stop-gradient. The normalization by the total number of tokens weights all tokens equally across trajectories of different lengths. The clipped importance weights rescale token-level policy gradients without being differentiated through, preventing tokens with large policy mismatch from dominating the update. For brevity, we omit the trajectory index $i$ when discussing a single trajectory. In practice, to align with online inference deployment and accelerate training, we perform RL training in FP4 precision.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $A_{i,t}$ 是优势估计，$c$ 限制重要性采样权重，$\mathrm{sg}[\cdot]$ 表示停止梯度。按总 token 数归一化，使不同长度轨迹中的所有 token 获得相同权重。裁剪后的重要性权重会重新缩放 token 级策略梯度，但不对其求导，从而防止策略失配较大的 token 主导更新。为简洁起见，讨论单条轨迹时我们省略轨迹索引 $i$。在实践中，为与在线推理部署对齐并加速训练，我们以 FP4 精度进行 RL 训练。

</div>
</div>
<div class="bilingual-pair" id="S137">
<div class="bilingual-meta"><span class="bilingual-source">p.35 · S137</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Optimization and Training Stability. We adopt the Muon optimizer (Jordan et al., 2024; Liu et al., 2025), under which Muon updates the two-dimensional backbone weight matrices while AdamW (Loshchilov and Hutter, 2019) updates the remaining parameters, including token embeddings, normalization layers, and the LM head. We note that the AdamW stability constant $\varepsilon$ plays an important role in damping low-magnitude gradient components during on-policy training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**优化与训练稳定性。** 我们采用 Muon 优化器（Jordan et al., 2024; Liu et al., 2025）：Muon 更新二维主干权重矩阵，AdamW（Loshchilov and Hutter, 2019）更新其余参数，包括 token 嵌入、归一化层和 LM head。我们注意到，AdamW 的稳定常数 $\varepsilon$ 在同策略训练期间对抑制小幅值梯度分量起重要作用。

</div>
</div>
<div class="paper-equation" id="E023">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (23)</span><span class="paper-equation-source">p.35</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-023.png" alt="Equation (23)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S138">
<div class="bilingual-meta"><span class="bilingual-source">p.35 · S138</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $\mathbb{1}[\cdot]$ denotes the indicator function. For the sampled token ($k=y_t$), this gradient contains a direct learning signal. For unsampled tokens ($k\neq y_t$), however, it reduces to $A_t\pi_\theta(k\mid x,y_{<t})h_t$, a softmax residual whose magnitude scales with $\pi_\theta(k\mid x,y_{<t})$. Such residuals are individually negligible for low-probability tokens but occur across a large fraction of the vocabulary and may accumulate into substantial parameter drift.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $\mathbb{1}[\cdot]$ 是指示函数。对于被采样的 token（$k=y_t$），该梯度包含直接的学习信号。但对于未被采样的 token（$k\neq y_t$），它退化为 $A_t\pi_\theta(k\mid x,y_{<t})h_t$，即一个 softmax 残差，其幅度随 $\pi_\theta(k\mid x,y_{<t})$ 缩放。对低概率 token 而言，这些残差单个可以忽略，但它们会出现在词表的很大一部分上，并可能累积成显著的参数漂移。

</div>
</div>
<div class="bilingual-pair" id="S139">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S139</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Let $\bar{g}_k^{(s)}$ denote the aggregate of $g_{t,k}$ over all valid tokens in the batch at optimizer step $s$. The corresponding AdamW update is

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

设 $\bar{g}_k^{(s)}$ 表示优化器第 $s$ 步时，$g_{t,k}$ 在当前 batch 所有有效 token 上的聚合。对应的 AdamW 更新为

</div>
</div>
<div class="paper-equation" id="E024">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (24)</span><span class="paper-equation-source">p.36</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-024.png" alt="Equation (24)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S140">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S140</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $\hat{m}_k^{(s)}$ and $\hat{v}_k^{(s)}$ are the bias-corrected first- and second-moment estimates of $\bar{g}_k^{(s)}$, all operations are element-wise, and decoupled weight decay is omitted. When $\sqrt{\hat{v}_k^{(s)}}\ll\varepsilon$, the denominator is dominated by $\varepsilon$, which suppresses the adaptive amplification of small gradients; conversely, when $\sqrt{\hat{v}_k^{(s)}}\gg\varepsilon$, the standard adaptive scaling is preserved. An excessively small $\varepsilon$ therefore normalizes even tiny softmax residuals in the LM head into non-negligible updates. We instead choose $\varepsilon$ above the residual-gradient scale but below that of informative gradients. In this regime, $\varepsilon$ selectively damps low-magnitude residual updates, reducing drift in the LM head, embeddings, and normalization parameters while preserving meaningful policy updates.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $\hat{m}_k^{(s)}$ 和 $\hat{v}_k^{(s)}$ 是 $\bar{g}_k^{(s)}$ 的偏差校正一阶矩与二阶矩估计，所有操作都是逐元素的，且省略了解耦权重衰减。当 $\sqrt{\hat{v}_k^{(s)}}\ll\varepsilon$ 时，分母由 $\varepsilon$ 主导，从而抑制小梯度的自适应放大；反之，当 $\sqrt{\hat{v}_k^{(s)}}\gg\varepsilon$ 时，标准自适应缩放得以保留。因此，过小的 $\varepsilon$ 会把 LM head 中极小的 softmax 残差也归一化成不可忽略的更新。我们反过来选择 $\varepsilon$：高于残差梯度尺度，但低于有信息量梯度的尺度。在这一区间，$\varepsilon$ 会选择性地抑制小幅值残差更新，减少 LM head、嵌入和归一化参数中的漂移，同时保留有意义的策略更新。

</div>
</div>
<div class="bilingual-pair" id="S141">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S141</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In FP4 RL, small updates to the FP32 master weights (Micikevicius et al., 2017) may be lost during quantization and fail to propagate to the low-precision model parameters used for rollouts, resulting in limited early-stage improvement and slower convergence. We find that initializing the master weights from high-precision SFT master weights, or using stochastic rounding (Gupta et al., 2015) when synchronizing to FP4 parameters, can improve update sensitivity and accelerate convergence. These strategies are enabled independently for each domain based on empirical results.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 FP4 RL 中，对 FP32 主权重的小幅更新可能在量化时丢失，无法传播到 rollout 所用的低精度模型参数，导致早期提升有限、收敛变慢。我们发现，用高精度 SFT 主权重初始化主权重，或在同步到 FP4 参数时使用随机舍入（Gupta et al., 2015），可以提升更新敏感度并加速收敛。这些策略根据经验结果在各领域独立启用。

#### 6.2.3 推理强度控制

</div>
</div>
<div class="bilingual-pair" id="S142">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S142</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Joint Reasoning and Turn Penalties. We jointly train the model at multiple reasoning-effort levels to provide explicit control over the performance-cost trade-off. Following DeepSeek-V4.1-Flash (DeepSeek-AI, 2026b), we represent the requested effort by a scalar $b$ and sample

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**联合推理与轮次惩罚。** 我们在多个推理强度级别上联合训练模型，以显式控制性能—成本权衡。参照 DeepSeek-V4.1-Flash（DeepSeek-AI, 2026b），我们用标量 $b$ 表示请求的推理强度，并采样

</div>
</div>
<div class="paper-equation" id="E025">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (25)</span><span class="paper-equation-source">p.36</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-025.png" alt="Equation (25)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E026">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (26)</span><span class="paper-equation-source">p.36</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-026.png" alt="Equation (26)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S143">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S143</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Here, $k_0$ controls the overall efficiency pressure, $b_{\min}$ is the lowest training effort, $\Delta b$ is the average spacing between training effort levels, and $\lambda$ controls how rapidly the penalty decays.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $k_0$ 控制整体效率压力，$b_{\min}$ 是最低训练强度，$\Delta b$ 是训练强度级别之间的平均间距，$\lambda$ 控制惩罚衰减速度。

</div>
</div>
<div class="bilingual-pair" id="S144">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S144</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We find that controlling reasoning length alone can produce an undesirable form of efficiency. The model may shorten its initial reasoning but compensate through repeated tool calls and revisions.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们发现，仅控制推理长度会产生一种不理想的“效率”：模型可能缩短初始推理，却通过反复工具调用和修订来补偿。

</div>
</div>
<div class="paper-equation" id="E027">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (27)</span><span class="paper-equation-source">p.36</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-027.png" alt="Equation (27)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S145">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S145</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $L_{norm}$ and $N_{norm}$ are reference scales, $\gamma$ controls the relative strength of the turn penalty, and $C_{\max}$ caps the total deduction. Jointly penalizing reasoning tokens and interaction turns encourages the model to perform more complete reasoning and implementation within each interaction, rather than merely terminating individual turns earlier.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $L_{norm}$ 与 $N_{norm}$ 是参考尺度，$\gamma$ 控制轮次惩罚的相对强度，$C_{\max}$ 限制总扣减。同时惩罚推理 token 与交互轮次，会鼓励模型在每次交互中完成更充分的推理与实现，而不是仅仅更早地结束单个轮次。

</div>
</div>
<div class="bilingual-pair" id="S146">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S146</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Group-Relative Length and Turn Costs. Agent trajectories often exhibit heavy-tailed length distributions. Under an absolute penalty, long trajectories may all reach the penalty cap and receive nearly identical penalties, eliminating the learning signal needed to compress the upper tail. This can reduce the average trajectory length while leaving extremely long trajectories unchanged or even longer. We therefore apply efficiency penalties relative to a lower quantile within each subgroup $\mathcal{G}_{x,b}$:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**组相对长度与轮次成本。** 智能体轨迹往往呈重尾长度分布。在绝对惩罚下，长轨迹可能全部触及惩罚上限并获得几乎相同的惩罚，从而消除压缩上尾所需的学习信号。这可能降低平均轨迹长度，却让极长轨迹保持不变甚至更长。因此，我们在每个子组 $\mathcal{G}_{x,b}$ 内相对于较低分位数施加效率惩罚：

</div>
</div>
<div class="paper-equation" id="E028">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (28)</span><span class="paper-equation-source">p.37</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-028.png" alt="Equation (28)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S147">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S147</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $Q_\rho(\cdot)$ denotes the empirical $\rho$-quantile. We replace the absolute penalty in Equation 27 with

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $Q_\rho(\cdot)$ 表示经验 $\rho$ 分位数。我们把式 27 中的绝对惩罚替换为

</div>
</div>
<div class="paper-equation" id="E029">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (29)</span><span class="paper-equation-source">p.37</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-029.png" alt="Equation (29)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S148">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S148</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $[z]_+ = \max(z,0)$. Subtracting the group-relative baseline delays saturation and restores meaningful penalty differences among trajectories in the upper tail.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $[z]_+ = \max(z,0)$。减去组相对基线可以延迟饱和，并恢复上尾轨迹之间有意义的惩罚差异。

</div>
</div>
<div class="paper-equation" id="E030">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (30)</span><span class="paper-equation-source">p.37</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-030.png" alt="Equation (30)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S149">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S149</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We constrain $C_{\max}$ to remain below the reward margin between positive and negative samples. In the binary-reward setting, since $-C_{\max}\le r_{b,j}^{eff}\le 0$, choosing $C_{\max}<1$ guarantees

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们约束 $C_{\max}$ 低于正负样本之间的奖励间隔。在二值奖励设置中，由于 $-C_{\max}\le r_{b,j}^{eff}\le 0$，选择 $C_{\max}<1$ 即可保证

</div>
</div>
<div class="paper-equation" id="E031">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (31)</span><span class="paper-equation-source">p.37</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-031.png" alt="Equation (31)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S150">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S150</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The efficiency penalty can therefore reorder samples within the positive or negative class while preserving the ordering between successful and unsuccessful trajectories.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，效率惩罚可以在正类或负类内部重新排序样本，同时保持成功轨迹与失败轨迹之间的顺序。

</div>
</div>
<div class="bilingual-pair" id="S151">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S151</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Training Effects. Figure 16 compares the length penalty alone with the joint length and turn penalty. Both runs start from the same checkpoint. Length penalization mainly shortens individual turns while leaving the number of interactions nearly unchanged, so the model still accumulates length by making more tool calls and revisions. Adding the turn penalty changes this behavior. The training reward rises further, interaction turns fall sharply, and the tokens allocated to each remaining turn increase. The final trajectory is nevertheless about 20% shorter in total tokens. The same shift appears at evaluation time. On DeepSWE v1.1 (Huang et al., 2026) with both mini-SWE-agent (Yang et al., 2024) and OpenCode (OpenCode, 2026), the joint-penalty frontier lies above and to the left of the length-only frontier: every effort level obtains a higher pass rate at roughly 80% of the output length. The efficiency gain therefore comes from fewer, more complete interactions, rather than from simply terminating each turn earlier.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**训练效果。** 图 16 比较了仅长度惩罚与联合长度+轮次惩罚。两次运行从同一 checkpoint 开始。长度惩罚主要缩短单个轮次，交互次数几乎不变，因此模型仍会通过更多工具调用和修订来累积长度。加入轮次惩罚后，行为发生变化：训练奖励进一步上升，交互轮次急剧下降，而分配给每个剩余轮次的 token 增多。最终轨迹的总 token 数仍缩短约 20%。评估时也出现同样变化。在 DeepSWE v1.1（Huang et al., 2026）上，无论使用 mini-SWE-agent（Yang et al., 2024）还是 OpenCode（OpenCode, 2026），联合惩罚的前沿都位于仅长度惩罚前沿的上方偏左：每个推理强度级别都以约 80% 的输出长度获得更高通过率。因此，效率提升来自更少但更完整的交互，而不是简单地把每个轮次更早截断。

#### 6.2.4 跨框架与跨领域训练

</div>
</div>
<div class="bilingual-pair" id="S152">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S152</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Multi-Harness Training. We collect and jointly train on rollouts from multiple agent harnesses. Different harnesses may expose distinct tool schemas, prompting conventions, control loops, and context-compaction policies. For instance, mixing coding trajectories from different command-line agents reduces dependence on any single interaction protocol and improves robustness across harnesses.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**多框架训练。** 我们收集多个智能体框架的 rollout 并联合训练。不同框架可能暴露不同的工具 schema、提示约定、控制循环和上下文压缩策略。例如，混合来自不同命令行智能体的编程轨迹，可以降低对单一交互协议的依赖，并提升跨框架稳健性。

</div>
</div>
<figure class="paper-figure" id="F016">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 16：联合推理与轮次惩罚改善了性能—效率权衡</span><span class="paper-figure-source">p.38 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-16.png" alt="图 16" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 16 | Joint reasoning and turn penalties improve the performance–efficiency trade-off. (a)–(d) are five-effort training means from a shared checkpoint. Relative to the length penalty alone, the joint penalty reaches a higher training reward (a), sharply reduces the number of interaction turns (b), and finishes with about 20% fewer total response tokens (c), while increasing the number of tokens produced in each turn (d). (e) and (f) show the corresponding DeepSWE v1.1 Pareto frontiers on mini-SWE-agent and OpenCode. At every effort level, the joint penalty attains a higher pass rate with about 20% fewer output tokens.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 16：联合推理与轮次惩罚改善了性能—效率权衡。(a)–(d) 是同一 checkpoint 上五个推理强度级别的训练均值。相对仅长度惩罚，联合惩罚获得更高训练奖励 (a)，大幅减少交互轮次 (b)，最终总响应 token 减少约 20% (c)，同时增加每轮产生的 token 数 (d)。(e) 和 (f) 展示 mini-SWE-agent 与 OpenCode 上对应的 DeepSWE v1.1 Pareto 前沿。在每个推理强度级别，联合惩罚都以约少 20% 的输出 token 获得更高通过率。</p>
</div>
</figure>


<div class="bilingual-pair" id="S153">
<div class="bilingual-meta"><span class="bilingual-source">p.38 · S153</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Domain-Specific Outcome Rewards. We define outcome rewards using the verifiable success criteria of each domain. For instance, coding tasks are evaluated by test results, cowork tasks by executable checks and structured rubrics, and computer-use tasks by the final environment state. For kernel and performance tasks, speedup is rewarded only after correctness is verified, while cybersecurity tasks are scored by whether the specified objective is achieved.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**领域特定的结果奖励。** 我们使用每个领域可验证的成功标准来定义结果奖励。例如，编程任务按测试结果评估，协作办公任务按可执行检查与结构化评分规则评估，计算机使用任务按最终环境状态评估。对于内核与性能任务，只有在正确性验证通过后才奖励加速；网络安全任务则按是否达成指定目标计分。

</div>
</div>
<div class="bilingual-pair" id="S154">
<div class="bilingual-meta"><span class="bilingual-source">p.38 · S154</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Behavioral Penalties and Context Management. We complement sparse outcome rewards with rule-based penalties for undesirable interaction patterns. For instance, invalid tool calls, repeated actions, and unnecessarily broad filesystem searches may be penalized at the completion or trajectory level. Context handling is also domain-specific: long-horizon coding uses trajectory filtering and horizon mixing, whereas computer-use rollouts prioritize recent screenshots and other task-relevant visual states. In addition, for ultra-long-horizon tasks that do not require stateful sandboxes and admit intermediate scoring, we roll out and train on partial trajectory segments while saving intermediate states to the prompt pool so rollouts can be resumed in subsequent iterations.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**行为惩罚与上下文管理。** 我们用基于规则的惩罚来补充稀疏的结果奖励，针对不理想的交互模式。例如，无效工具调用、重复动作和不必要的宽泛文件系统搜索，可以在完成级或轨迹级受到惩罚。上下文处理也因领域而异：长程编程使用轨迹过滤和时长混合，而计算机使用 rollout 优先保留最近截图及其他任务相关视觉状态。此外，对于不需要有状态沙箱、且允许中间评分的超长程任务，我们在部分轨迹段上 rollout 和训练，同时把中间状态保存到 prompt 池，以便在后续迭代中恢复 rollout。

#### 6.2.5 跨领域扩展 RL

</div>
</div>
<div class="bilingual-pair" id="S155">
<div class="bilingual-meta"><span class="bilingual-source">p.38 · S155</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We apply the RL recipe described above to tasks generated by our construction pipelines, training specialized experts across coding, cowork, computer use, design, cybersecurity, and other domains. As shown in Figure 17, performance improves consistently on representative frontier benchmarks, including DeepSWE v1.1 (Huang et al., 2026), ProgramBench (Yang et al., 2026), AutomationBench (Shepard and Salimans, 2026), and OSWorld V2.1 (Xie et al., 2024; Yuan et al., 2026). During training, we periodically refine the task mixture and adapt the optimization strategy, for example by introducing domain-specific length and turn penalties. These adjustments produce high-performing experts while controlling their output-token costs.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们把上述 RL 配方应用于构建流水线生成的任务，在编程、协作办公、计算机使用、设计、网络安全等领域训练专用专家。如图 17 所示，在代表性前沿基准上性能持续提升，包括 DeepSWE v1.1（Huang et al., 2026）、ProgramBench（Yang et al., 2026）、AutomationBench（Shepard and Salimans, 2026）和 OSWorld V2.1（Xie et al., 2024; Yuan et al., 2026）。训练期间，我们定期精炼任务混合并调整优化策略，例如引入领域特定的长度与轮次惩罚。这些调整为构建高性能专家的同时控制了输出 token 成本。

</div>
</div>
<figure class="paper-figure" id="F017">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 17：跨领域的 RL 训练</span><span class="paper-figure-source">p.39 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-17.png" alt="图 17" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 17 | RL training across domains. Solid lines show the benchmark score, while dashed lines show output length as a function of cumulative RL steps. The disconnected colored segments represent successive training stages separated by changes in the task mixture or training strategy. Early-stage training focuses on scaling performance without penalizing output length or the number of turns. Length and turn penalties are introduced in the middle and later stages to curb further growth in output length, or reduce it, while performance continues to improve.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 17：跨领域的 RL 训练。实线显示基准分数，虚线显示输出长度随累计 RL 步的变化。间断的彩色段表示由任务混合或训练策略变化分隔的连续训练阶段。早期训练专注于提升性能，不惩罚输出长度或轮次；中后期引入长度与轮次惩罚，以遏制或降低输出长度继续增长，同时性能继续提升。</p>
</div>
</figure>


### 6.3. Multi-Teacher On-Policy Distillation（多教师同策略蒸馏）

<div class="bilingual-pair" id="S156">
<div class="bilingual-meta"><span class="bilingual-source">p.39 · S156</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

After training a portfolio of domain-specialized experts, we use multi-teacher on-policy distillation (MOPD) (Agarwal et al., 2024; LLM-Core Xiaomi, 2026; Ma et al., 2026) to consolidate their capabilities into a single model. In MOPD, the student generates trajectories on-policy, while the corresponding domain expert serves as a teacher by scoring the same sampled actions under the same interaction context. Using this log-probability gap as a dense token-level signal allows MOPD to run directly on Forge (Section 6.4) and rapidly integrate expert models trained with distinct RL recipes. At low training cost, the consolidated model matches expert performance and even surpasses individual experts in several domains, serving as a stronger base for the next iteration.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

训练完一组领域专用专家后，我们使用多教师同策略蒸馏（MOPD）（Agarwal et al., 2024; LLM-Core Xiaomi, 2026; Ma et al., 2026）把它们的整合为单一模型。在 MOPD 中，学生策略同策略地生成轨迹，而对应的领域专家作为教师，在相同交互上下文中对相同的采样动作打分。把这一对数概率差作为稠密的 token 级信号，使 MOPD 能直接运行在 Forge 上（第 6.4 节），并快速整合用不同 RL 配方训练出的专家模型。以较低的训练成本，整合后的模型即可达到专家水平，并在若干领域超过单个专家，成为下一轮迭代更强的基座。

</div>
</div>
<div class="bilingual-pair" id="S157">
<div class="bilingual-meta"><span class="bilingual-source">p.39 · S157</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Scaling this procedure to a large and heterogeneous expert portfolio presents three practical challenges. First, domains and reasoning-effort levels differ substantially in learning difficulty, trajectory length, and token consumption, requiring explicit expert routing and careful control of the training mixture. Second, long-horizon trajectories are expensive to generate, score, and optimize, while their most informative supervision may occur at different stages of interaction. Third, simultaneous supervision from multiple experts can produce unstable optimization dynamics, including oscillations in the expert–student log-probability gap.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

把这一过程扩展到大规模、异构的专家组合，会带来三个实际挑战。第一，不同领域和推理强度级别在学习难度、轨迹长度和 token 消耗上差异很大，需要显式的专家路由并谨慎控制训练混合。第二，长程轨迹的生成、打分和优化都很昂贵，而其中信息量最大的监督可能出现在交互的不同阶段。第三，多个专家同时监督可能产生不稳定的优化动态，包括专家—学生对数概率差的振荡。

</div>
</div>
<div class="bilingual-pair" id="S158">
<div class="bilingual-meta"><span class="bilingual-source">p.40 · S158</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We first introduce the base MOPD recipe in Section 6.3.1. Section 6.3.2 describes how we route examples to specialized experts and balance their training contributions. Section 6.3.3 presents the techniques used to stabilize MOPD training, while Section 6.3.4 introduces staged horizon expansion for efficient long-context consolidation. Finally, Section 6.3.5 summarizes the adaptive workflow that coordinates these components throughout training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

第 6.3.1 节先介绍基础的 MOPD 配方；第 6.3.2 节说明如何把样本路由到专用专家并平衡其训练贡献；第 6.3.3 节介绍稳定 MOPD 训练的技术；第 6.3.4 节介绍用于高效长上下文整合的分阶段视野扩展；第 6.3.5 节总结在整个训练过程中协调这些组件的自适应工作流。

#### 6.3.1 基础 MOPD 配方

</div>
</div>
<div class="bilingual-pair" id="S159">
<div class="bilingual-meta"><span class="bilingual-source">p.40 · S159</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The token-level distillation advantage is obtained by clipping this gap:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

token 级蒸馏优势通过裁剪这一差距得到：

</div>
</div>
<div class="paper-equation" id="E032">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (32)</span><span class="paper-equation-source">p.40</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-032.png" alt="Equation (32)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E033">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (33)</span><span class="paper-equation-source">p.40</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-033.png" alt="Equation (33)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S160">
<div class="bilingual-meta"><span class="bilingual-source">p.40 · S160</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $c_A^->0$ and $c_A^+>0$ are fixed hyperparameters controlling the lower and upper clipping bounds, respectively. Clipping prevents a small number of tokens with unusually large expert–student discrepancies from dominating the update. Apart from this clipping operation, the log-probability gap is used without normalization or centering.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $c_A^->0$ 与 $c_A^+>0$ 是控制下、上裁剪边界的固定超参数。裁剪可以防止少数专家—学生差异异常大的 token 主导更新。除这一裁剪操作外，对数概率差直接使用，不做归一化或中心化。

</div>
</div>
<div class="bilingual-pair" id="S161">
<div class="bilingual-meta"><span class="bilingual-source">p.40 · S161</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The base recipe does not require the expert to generate trajectories, produce full-vocabulary logits, or combine the distillation signal with an outcome-based task advantage. We optimize the clipped token-level advantage using CISPO (MiniMax, 2025):

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

基础配方不要求专家生成轨迹、产生全词表 logits，也不要求把蒸馏信号与基于结果的任务优势相结合。我们使用 CISPO（MiniMax, 2025）优化裁剪后的 token 级优势：

</div>
</div>
<div class="paper-equation" id="E034">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (34)</span><span class="paper-equation-source">p.40</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-034.png" alt="Equation (34)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S162">
<div class="bilingual-meta"><span class="bilingual-source">p.40 · S162</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $r_{i,t}(\theta)$ and $c$ are defined as in Equations 21 and 22. That is, MOPD minimizes the negative CISPO objective with the task advantage replaced by the clipped distillation advantage $A_{i,t}^{(d)}$. This one-sided cap limits large importance weights without imposing a lower clipping bound.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $r_{i,t}(\theta)$ 与 $c$ 的定义同式 21 和式 22。也就是说，MOPD 最小化负 CISPO 目标，并把任务优势替换为裁剪后的蒸馏优势 $A_{i,t}^{(d)}$。这一单侧上限限制了较大的重要性权重，但不设置下裁剪边界。

</div>
</div>
<div class="bilingual-pair" id="S163">
<div class="bilingual-meta"><span class="bilingual-source">p.40 · S163</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Sampled-token supervision is central to MOPD's scalability. It avoids expert rollout, which would require every expert to operate a separate environment fleet, and avoids materializing or communicating a vocabulary-sized expert distribution. Frozen experts instead score completed student trajectories through batched prefill. This allows experts to improve the student on states that the student itself visits while providing a measurable convergence signal at the token, domain, and reasoning-effort levels.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

采样 token 监督是 MOPD 可扩展性的核心。它避免了专家 rollout——否则每个专家都要运营独立的环境集群——也避免物化或传输词表规模的专家分布。冻结的专家改为通过批量 prefill 对学生完成的轨迹打分。这使专家能在学生自己访问到的状态上改进学生，同时在 token、领域和推理强度级别提供可度量的收敛信号。

#### 6.3.2 专家路由与混合平衡

</div>
</div>
<div class="bilingual-pair" id="S164">
<div class="bilingual-meta"><span class="bilingual-source">p.40 · S164</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Each training example is routed to the expert associated with its domain, and only that expert scores the student trajectory. A sampling weight determines how frequently each domain is selected for rollout. Within each domain, the proportions of different reasoning effort levels are configured separately. Importantly, sampling frequency does not directly determine a domain's influence on optimization. Environment failures, expert scoring failures, truncation, and sample filtering can all reduce the number of trajectories that reach training. Under token-level aggregation, domains with longer retained trajectories also contribute more valid training tokens, even when trajectory counts are balanced.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

每个训练样本被路由到与其领域对应的专家，并且只有该专家对学生轨迹打分。采样权重决定每个领域被选中进行 rollout 的频率。在每个领域内部，不同推理强度级别的比例单独配置。重要的是，采样频率并不直接决定领域对优化的影响力。环境失败、专家打分失败、截断和样本过滤都会减少进入训练的轨迹数量。在 token 级聚合下，即使各领域轨迹数相同，保留轨迹更长的领域也会贡献更多有效训练 token。

</div>
</div>
<div class="bilingual-pair" id="S165">
<div class="bilingual-meta"><span class="bilingual-source">p.40 · S165</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We set the entry weight of each domain based on four signals. The first three characterize the corresponding expert, including its improvement on its own domain, its OOD performance, and its token efficiency. The fourth measures how much gradient budget the student requires to acquire the target capability. A valuable expert whose capability is difficult for the student to absorb may require a larger share of training tokens. By contrast, an expert whose capability transfers quickly and reliably should not consume unnecessary gradient budget.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们基于四个信号设置每个领域的进入权重。前三个刻画对应专家：它在自身领域上的提升、它的 OOD 表现以及它的 token 效率。第四个衡量学生获得目标能力需要多少梯度预算。一个价值很高但学生难以吸收其能力的专家，可能需要更大份额的训练 token；相反，能力可以快速、可靠迁移的专家则不应占用不必要的梯度预算。

#### 6.3.3 MOPD 中的优化与训练稳定性

</div>
</div>
<div class="bilingual-pair" id="S166">
<div class="bilingual-meta"><span class="bilingual-source">p.41 · S166</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We track optimization dynamics in MOPD through the expert–student log-probability gap $\Delta_t^{(d)}$ in Equation 32 at the token, domain, and reasoning effort levels. Unlike SFT on a fixed offline dataset, MOPD optimizes against a shifting distribution produced by asynchronous student rollouts. On-policy RL updates are also much more selective, so many parameter matrices and singular directions carry little task signal and should ideally remain close to the SFT initialization. In this regime, we find that the default Muon momentum coefficient $\beta=0.95$ can produce severe early overshoot and a lower steady-state ceiling, which we address by reducing $\beta$ to 0.80.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们通过式 32 中的专家—学生对数概率差 $\Delta_t^{(d)}$，在 token、领域和推理强度级别跟踪 MOPD 的优化动态。与固定离线数据上的 SFT 不同，MOPD 针对异步学生 rollout 产生的漂移分布进行优化。同策略 RL 更新也更具选择性，因此许多参数矩阵和奇异方向几乎不携带任务信号，理想情况下应保持在 SFT 初始化附近。在这一区间，我们发现默认的 Muon 动量系数 $\beta=0.95$ 会造成严重的早期过冲和更低的稳态上限；我们通过把 $\beta$ 降到 0.80 来解决。

</div>
</div>
<div class="bilingual-pair" id="S167">
<div class="bilingual-meta"><span class="bilingual-source">p.41 · S167</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Muon normalizes the Nesterov-adjusted momentum matrix (Nesterov, 1983) and drives active singular values toward unity through Newton–Schulz iterations (Jordan et al., 2024; Liu et al., 2025), fixing the overall update scale at each step. Consequently, signal quality is reflected primarily in the update's directional structure rather than its raw magnitude. Conceptually, for a given weight matrix, the stochastic gradient at optimizer step $s$ can be written as

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

Muon 对 Nesterov 调整后的动量矩阵进行归一化（Nesterov, 1983），并通过 Newton–Schulz 迭代把活跃奇异值推向 1（Jordan et al., 2024; Liu et al., 2025），从而固定每一步的整体更新尺度。因此，信号质量主要体现在更新的方向结构上，而不是原始幅度。概念上，对于给定权重矩阵，优化器第 $s$ 步的随机梯度可以写成

</div>
</div>
<div class="paper-equation" id="E035">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (35)</span><span class="paper-equation-source">p.41</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-035.png" alt="Equation (35)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S168">
<div class="bilingual-meta"><span class="bilingual-source">p.41 · S168</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where $\mu_s^{signal}$ is the shifting learning signal, $\mu_s^{bias}$ captures weak systematic operator or engineering bias, and $\xi_s$ is zero-mean sampling noise. This structure explains two failure modes of large momentum.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 $\mu_s^{signal}$ 是漂移的学习信号，$\mu_s^{bias}$ 捕获微弱的系统性算子或工程偏差，$\xi_s$ 是零均值采样噪声。这一结构解释了大动量的两种失效模式。

</div>
</div>
<div class="bilingual-pair" id="S169">
<div class="bilingual-meta"><span class="bilingual-source">p.42 · S169</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

First, $\beta=0.95$ suppresses isotropic sampling variance too aggressively. Lowering this noise floor in a normalized update allows weak persistent biases $\mu_s^{bias}$ along otherwise neutral directions to stand out and be amplified by Newton–Schulz into coherent parameter drift. On noise-dominated matrices, although smaller momentum increases instantaneous directional noise, it reduces temporal correlation between successive normalized updates, resulting in greater step-to-step cancellation and less cumulative random-walk displacement. Lowering $\beta$ from 0.95 to 0.80 predicts a 100-step pure-noise displacement ratio of 0.466×, closely matching the 0.464× ratio measured across all 64 router layers in our MOPD runs.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

第一，$\beta=0.95$ 会过度抑制各向同性采样方差。在归一化更新中压低这一噪声底，会让原本中性方向上的微弱持续偏差 $\mu_s^{bias}$ 凸显出来，并被 Newton–Schulz 放大成连贯的参数漂移。在噪声主导的矩阵上，较小的动量虽然会增加瞬时方向噪声，但会降低相继归一化更新之间的时间相关性，导致更强的逐步抵消和更小的累积随机游走位移。把 $\beta$ 从 0.95 降到 0.80，预测的 100 步纯噪声位移比为 0.466×，与我们 MOPD 运行中全部 64 个 router 层实测的 0.464× 非常接近。

</div>
</div>
<div class="bilingual-pair" id="S170">
<div class="bilingual-meta"><span class="bilingual-source">p.42 · S170</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Second, large momentum compounds the lag of asynchronous rollouts when the student policy is changing rapidly. Unlike offline supervised learning, where overshooting an optimum generates a direct restoring gradient, overshoot in on-policy distillation can be difficult to reverse. Once excess inertia pushes the student into a degraded rollout regime or perturbs domain-irrelevant parameters, the experts only score the student's newly visited states and provide weak corrective signal elsewhere. As shown in Figure 18, the $\beta=0.95$ run experiences a sharp early drop in the mean log-probability gap and settles near $-0.060$, failing to reach the $-0.048$ plateau achieved with $\beta=0.80$.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

第二，当学生策略快速变化时，大动量会放大异步 rollout 的滞后。在离线监督学习中，越过最优点的过冲会产生直接的回复梯度；而在同策略蒸馏中，过冲很难逆转。一旦过量的惯性把学生推入退化的 rollout 区间，或扰动了与领域无关的参数，专家只会对学生新访问的状态打分，在其他地方提供的纠正信号很弱。如图 18 所示，$\beta=0.95$ 的运行在早期出现平均对数概率差骤降，随后稳定在约 $-0.060$，未能达到 $\beta=0.80$ 的 $-0.048$ 平台。

</div>
</div>
<div class="bilingual-pair" id="S171">
<div class="bilingual-meta"><span class="bilingual-source">p.42 · S171</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Notably, $\beta=0.80$ already makes the Muon update substantially less persistent than standard momentum at the same nominal $\beta$, because Muon applies Nesterov lookahead before orthogonalization. With momentum $m_s=\beta m_{s-1}+(1-\beta)g_s$, the orthogonalized update is computed from

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

值得注意的是，在相同名义 $\beta$ 下，$\beta=0.80$ 的 Muon 更新已经比标准动量持久性低得多，因为 Muon 在正交化之前应用了 Nesterov 前瞻。以动量 $m_s=\beta m_{s-1}+(1-\beta)g_s$ 为例，正交化更新由下式计算：

</div>
</div>
<div class="paper-equation" id="E036">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (36)</span><span class="paper-equation-source">p.42</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-036.png" alt="Equation (36)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S172">
<div class="bilingual-meta"><span class="bilingual-source">p.42 · S172</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The current gradient therefore receives linear weight $1-\beta^2$ rather than $1-\beta$. At $\beta=0.80$, $g_s$ already carries 36% of the linear weight and 74% of the variance energy, leaving a short effective memory that largely eliminates the inertia-induced overshoot and drift seen at $\beta=0.95$ while preserving basic variance smoothing. Consequently, reducing $\beta$ further to 0.50—even though it raises the current-step variance share to 96.4%—yields no additional gain in the converged gap: as shown in Figure 18, $\beta=0.80$ and $\beta=0.50$ reach essentially the same plateau.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，当前梯度获得的线性权重是 $1-\beta^2$，而不是 $1-\beta$。在 $\beta=0.80$ 时，$g_s$ 已携带 36% 的线性权重和 74% 的方差能量，留下较短的有效记忆，基本消除了 $\beta=0.95$ 时由惯性导致的过冲与漂移，同时保留了基本的方差平滑。因此，把 $\beta$ 进一步降到 0.50——尽管它把当前步的方差份额提高到 96.4%——并不会在收敛差距上带来额外收益：如图 18 所示，$\beta=0.80$ 与 $\beta=0.50$ 达到基本相同的平台。

</div>
</div>
<figure class="paper-figure" id="F018">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 18：不同 Muon 动量系数 β 下 MOPD 的平均专家—学生对数概率差</span><span class="paper-figure-source">p.41 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-18.png" alt="图 18" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 18 | Mean expert–student log-probability gap during MOPD under different Muon momentum coefficients β. A large momentum (β=0.95) causes a sharp early drop and converges to a worse plateau, whereas β=0.80 recovers rapidly and reaches a much smaller steady-state gap. Reducing β further to 0.50 brings no additional gain in the final plateau.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 18：不同 Muon 动量系数 β 下 MOPD 的平均专家—学生对数概率差。较大动量（β=0.95）导致早期急剧下降并收敛到更差的平台；β=0.80 则快速恢复并达到小得多的稳态差距。把 β 进一步降到 0.50 不会在最终平台上带来额外收益。</p>
</div>
</figure>


#### 6.3.4 通过分阶段视野扩展实现高效 MOPD

<div class="bilingual-pair" id="S173">
<div class="bilingual-meta"><span class="bilingual-source">p.42 · S173</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We adopt staged horizon expansion in MOPD, beginning training on a truncated trajectory prefix for both student rollouts and expert scoring (Wang et al., 2026). Three considerations motivate this design. First, in long-horizon tasks, the log-probability gap between the expert and the student is concentrated in the early steps, where the student's context remains closely aligned with states the expert itself would visit and the expert's predictions are well calibrated. Learning this initial segment already recovers the bulk of the expert's performance in most settings. Second, because MOPD samples trajectories from the student while scoring tokens under the student's interaction context, minor deviations in actions and environment outputs accumulate across turns, causing later contexts to drift increasingly out of distribution (OOD) for the expert. On these drifted tails, the expert's log probabilities become unreliable, introducing systematic context bias rather than zero-mean noise. Under token-level aggregation, training on full trajectories from the outset allows these biased tail tokens to dominate the gradient signal, diluting clean updates from early steps and plateauing the student's performance prematurely. Third, truncating rollouts avoids noisy long-tail generation and shortens sequence lengths across rollout, expert prefill, and optimization, packing significantly more updates into each GPU hour instead of spending most compute on unreliable tails.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们在 MOPD 中采用分阶段视野扩展：学生 rollout 和专家打分都从截断的轨迹前缀开始训练（Wang et al., 2026）。这一设计有三点考虑。第一，在长程任务中，专家与学生的对数概率差集中在早期步骤；此时学生的上下文仍与专家自己会访问的状态高度对齐，专家的预测也校准良好。在大多数设置中，学习这一初始片段已经能恢复专家的大部分性能。第二，由于 MOPD 从学生采样轨迹、并在学生的交互上下文中给 token 打分，动作和环境输出的微小偏差会跨轮次累积，使后续上下文越来越偏离专家分布（OOD）。在这些漂移的尾部，专家的对数概率变得不可靠，引入的是系统性上下文偏差而非零均值噪声。在 token 级聚合下，从一开始就用完整轨迹训练，会让这些有偏的尾部 token 主导梯度信号，稀释早期步骤的干净更新，使学生性能过早进入平台。第三，截断 rollout 可以避免噪声大的长尾生成，并缩短 rollout、专家 prefill 和优化的序列长度，把更多更新塞进每个 GPU 小时，而不是把大部分算力花在不可靠的尾部上。

</div>
</div>
<div class="bilingual-pair" id="S174">
<div class="bilingual-meta"><span class="bilingual-source">p.42 · S174</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Once the prefix stage converges, we assess each domain to determine whether an extended training horizon is warranted. Horizon extension is typically required when the expert relies on structured behaviors near the end of a trajectory, such as final checks or verification. Since the student has already mastered the earlier portion of the trajectory, longer rollouts remain better aligned with the expert's distribution, and continued training at the expanded horizon quickly approaches the expert's performance in relatively few steps.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

当前缀阶段收敛后，我们评估每个领域是否需要延长训练视野。当专家依赖轨迹末尾附近的结构化行为（如最终检查或验证）时，通常需要扩展视野。由于学生已经掌握轨迹的前半部分，更长的 rollout 反而能更好地与专家分布对齐；在扩展视野上继续训练，通常只需相对较少的步数就能快速接近专家性能。

</div>
</div>
<div class="bilingual-pair" id="S175">
<div class="bilingual-meta"><span class="bilingual-source">p.43 · S175</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Figure 19 compares staged horizon expansion with full-length training from the start on three representative benchmarks: DeepSWE v1.1 (Huang et al., 2026), ProgramBench (Yang et al., 2026), and AutomationBench (Shepard and Salimans, 2026). Before the first horizon expansion, the prefix stage already closes roughly 80% or more of the gap to the expert across these benchmarks while using roughly 10% to 15% of the GPU hours required for full-length training. Subsequent horizon expansions recover the remaining tail behaviors and bring the student close to or slightly above the domain expert within 40% of the full-length budget. In contrast, full-length training improves much more slowly and remains below the expert ceiling on DeepSWE v1.1 and ProgramBench, even after consuming more than 2.5× the compute used by staged expansion.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

图 19 在三个代表性基准上比较了分阶段视野扩展与从一开始就做全长训练：DeepSWE v1.1（Huang et al., 2026）、ProgramBench（Yang et al., 2026）和 AutomationBench（Shepard and Salimans, 2026）。在第一次视野扩展之前，前缀阶段已经弥合了与专家差距的约 80% 以上，而所用 GPU 小时仅为全长训练的约 10%–15%。随后的视野扩展恢复剩余的尾部行为，并在全长预算的 40% 以内使学生接近甚至略超领域专家。相反，全长训练提升慢得多，即使消耗了分阶段扩展 2.5 倍以上的算力，在 DeepSWE v1.1 和 ProgramBench 上仍低于专家上限。

</div>
</div>
<figure class="paper-figure" id="F019">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 19：在三个代表性基准上比较分阶段视野扩展与全长 MOPD：DeepSWE v1.1、ProgramBench 和 AutomationBench</span><span class="paper-figure-source">p.43 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-19.png" alt="图 19" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 19 | Staged horizon expansion versus full-length MOPD on three representative benchmarks: DeepSWE v1.1, ProgramBench, and AutomationBench. Vertical dotted lines mark horizon expansions, and horizontal dash-dotted lines indicate domain expert performance. Staged expansion closes most of the gap during the initial prefix stage and approaches or slightly exceeds the expert ceiling using only a fraction of the GPU hours required by full-length training.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 19：在三个代表性基准上比较分阶段视野扩展与全长 MOPD：DeepSWE v1.1、ProgramBench 和 AutomationBench。垂直点线标记视野扩展，水平点划线表示领域专家性能。分阶段扩展在前缀阶段就弥合了大部分差距，并且只用全长训练所需 GPU 小时的一小部分就接近或略超专家上限。</p>
</div>
</figure>


#### 6.3.5 自适应 MOPD 工作流

<div class="bilingual-pair" id="S176">
<div class="bilingual-meta"><span class="bilingual-source">p.43 · S176</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Building on staged horizon expansion, we run MOPD as an adaptive multi-stage workflow rather than a single run with a fixed configuration. At the start of each stage, we select the student initialization, the set of active domain experts, the training data, the training horizon, and the domain sampling weights based on the capabilities that remain to be consolidated. During training, we monitor benchmark performance, log-probability gaps to the experts, trajectory retention rates, and effective training token shares across domains. These signals guide stage transitions, where we refresh the data mixture, adjust sampling weights, extend the training horizon, and refine optimization settings. Because experts participate only through forward token scoring, newly trained or upgraded domain experts can also be added or swapped in across stages as independent RL tracks progress, without restarting consolidation from scratch. This iterative workflow allows the consolidation strategy to evolve alongside both the student and the expert portfolio, avoiding a fixed mixture or training schedule that may be inefficient across heterogeneous domains.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在分阶段视野扩展的基础上，我们把 MOPD 运行成自适应多阶段工作流，而不是固定配置的单次运行。每个阶段开始时，我们根据尚待整合的能力选择学生初始化、活跃领域专家集合、训练数据、训练视野和领域采样权重。训练期间，我们监控基准性能、与专家的对数概率差、轨迹保留率，以及各领域的有效训练 token 份额。这些信号指导阶段切换；切换时我们刷新数据混合、调整采样权重、延长训练视野并优化设置。由于专家只通过前向 token 打分参与，随着独立 RL 轨道推进，新训练或升级的领域专家可以在阶段之间加入或替换，而无需从头重启整合。这种迭代工作流使整合策略能随学生和专家组合共同演化，避免固定混合或训练计划在异构领域间效率低下。

### 6.4. Forge：稳健、高效的后训练基础设施

</div>
</div>
<div class="bilingual-pair" id="S177">
<div class="bilingual-meta"><span class="bilingual-source">p.43 · S177</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Turning the domain-specialized RL (Section 6.2) and adaptive MOPD (Section 6.3) recipes into production runs on a 2.74T model requires overcoming system bottlenecks that standard pre-training and serving stacks are not built to handle. Specifically, scaling reinforcement learning for dozens of external agent harnesses, heavy-tailed multi-turn rollouts, and dozens of experts hinges on three system properties: stability, efficiency, and flexibility. First, hardware and instance faults occur routinely during extended runs at cluster scale, yet policy weights update every RL step and long-horizon trajectories are expensive to generate; fine-grained online fault tolerance is therefore essential to avoid coarse-grained job restarts that roll back progress and waste compute. Second, multi-turn interactions produce heavy-tailed trajectory lengths and sharp intra-iteration shifts in workload regimes, while rollout and training share substantial reusable computation and intermediate states; static resource partitioning and isolated execution leave severe cluster bubbles and redundant work. Third, large-scale post-training must simultaneously support online RL and MOPD across diverse external agent harnesses and sandbox environments, requiring a clean decoupling between underlying resource scheduling and upper-layer task execution. To meet these demands at scale, we substantially advance our post-training framework Forge (Chen et al., 2026) and pair it with AFlow, a zero-intrusion agent execution layer, unifying predictive cluster scheduling, bidirectional rollout–training co-optimization, and tiered online fault tolerance.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

要把领域专用 RL（第 6.2 节）和自适应 MOPD（第 6.3 节）配方变成 2.74T 模型上的生产运行，必须克服标准预训练与服务栈并不擅长处理的系统瓶颈。具体而言，为数十个外部智能体框架、重尾多轮 rollout 和数十个专家扩展强化学习，取决于三项系统属性：稳定性、效率和灵活性。第一，在集群规模的长时间运行中，硬件和实例故障是常态，而策略权重每个 RL 步都会更新，长程轨迹的生成成本又很高；因此，细粒度在线容错至关重要，可避免粗粒度任务重启回滚进度、浪费算力。第二，多轮交互会产生重尾轨迹长度和迭代内负载区间的剧烈变化，而 rollout 与训练又共享大量可复用计算和中间状态；静态资源划分和隔离执行会留下严重的集群气泡与冗余工作。第三，大规模后训练必须同时支持跨多样外部智能体框架和沙箱环境的在线 RL 与 MOPD，这要求底层资源调度与上层任务执行干净解耦。为大规模满足这些需求，我们大幅推进了后训练框架 Forge（Chen et al., 2026），并搭配零侵入智能体执行层 AFlow，统一预测式集群调度、双向 rollout—训练协同优化和分层在线容错。

</div>
</div>
<figure class="paper-figure" id="F020">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 20：Forge 总体架构</span><span class="paper-figure-source">p.44 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-20.png" alt="图 20" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 20 | Overall architecture of Forge. Rollout and Trainer colocate on a shared accelerator pool orchestrated by the RL Scheduler, with Encode–Prefill–Decode (EPD) disaggregation, switchable P/D instances, and a low-latency Fast MegaEngine tier on the rollout side, alongside time-multiplexed Expert Nodes for OPD. Checkpoint Service, a distributed Storage Pool, and a Standby Node Pool form a unified weight, state, and cache plane, while AFlow decouples external agent harnesses and sandboxes behind the Inference Gateway.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 20：Forge 总体架构。Rollout 与 Trainer 共置在由 RL Scheduler 编排的共享加速器池上，具备编码—Prefill—解码（EPD）解耦、可切换的 P/D 实例，以及 rollout 侧的低延迟 Fast MegaEngine 层；OPD 则使用时分复用的专家节点。Checkpoint 服务、分布式存储池和备用节点池构成统一的权重、状态与缓存平面；AFlow 把外部智能体框架与沙箱解耦在推理网关之后。</p>
</div>
</figure>


#### 6.4.1 RL 架构与调度

<div class="bilingual-pair" id="S178">
<div class="bilingual-meta"><span class="bilingual-source">p.44 · S178</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Overall Architecture. Figure 20 illustrates the architecture of Forge. In the compute plane, Rollout and Trainer colocate on a shared accelerator pool, where the control-plane RL Scheduler dynamically switches all or a subset of nodes across roles according to the iteration phase and live workload. Within rollout, inference follows an Encode–Prefill–Decode (EPD) disaggregation: Vision Encoder nodes are shared between inference and training, Prefill and Regular Decode instances support online in-place role hot-switching, and the decode tier additionally provisions Fast MegaEngine (Section 3.3.5) instances dedicated to low-latency decoding of long-tail requests. Under on-policy distillation (OPD), a separate pool of Expert Nodes is managed by the Expert Scheduler, allowing multiple frozen expert models to swap weights on demand and time-multiplex shared hardware. Upper-layer task execution is hosted by the companion AFlow framework, which connects external agent harnesses and sandbox environments non-invasively through a unified Inference Gateway.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**总体架构。** 图 20 展示了 Forge 的架构。在计算平面，Rollout 与 Trainer 共置在共享加速器池上，控制平面的 RL Scheduler 根据迭代阶段和实时负载，动态地把全部或部分节点在角色之间切换。在 rollout 内部，推理遵循编码—Prefill—解码（EPD）解耦：视觉编码器节点在推理与训练之间共享；Prefill 和常规 Decode 实例支持在线原地角色热切换；decode 层还额外配置 Fast MegaEngine（第 3.3.5 节）实例，专门为长尾请求做低延迟解码。在同策略蒸馏（OPD）下，一个独立的专家节点池由 Expert Scheduler 管理，使多个冻结专家模型可以按需切换权重，并在共享硬件上时分复用。上层任务执行由配套的 AFlow 框架承载，它通过统一的推理网关以非侵入方式连接外部智能体框架和沙箱环境。

</div>
</div>
<div class="bilingual-pair" id="S179">
<div class="bilingual-meta"><span class="bilingual-source">p.44 · S179</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Connecting all compute components is Checkpoint Service, a unified weight and state plane for policy synchronization, trainer-state offloading, failure recovery, and expert hot-switching. Beyond the dedicated accelerator pool of each RL job, Forge pairs a distributed Storage Pool with a Standby Node Pool: the storage pool aggregates host DRAM and SSDs across active and standby nodes to host cached vision embeddings, the global prefix KV cache, and Checkpoint Service states for cross-stage reuse, while standby nodes run as preemptible low-priority rollout nodes during normal operation and can be reclaimed on demand by higher-priority cluster workloads or to replace faulty RL nodes online.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

连接所有计算组件的是 Checkpoint 服务——一个统一的权重与状态平面，用于策略同步、trainer 状态卸载、故障恢复和专家热切换。除每个 RL 任务的专用加速器池外，Forge 还把分布式存储池与备用节点池配对：存储池聚合活跃与备用节点上的主机 DRAM 和 SSD，用来承载缓存的视觉嵌入、全局前缀 KV 缓存和 Checkpoint 服务状态，以支持跨阶段复用；备用节点在正常运行时作为可抢占的低优先级 rollout 节点，并可按需被更高优先级的集群工作负载回收，或用于在线替换故障 RL 节点。

</div>
</div>
<figure class="paper-figure" id="F021">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 21：一个 RL 迭代的执行时间线</span><span class="paper-figure-source">p.45 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-21.png" alt="图 21" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 21 | Execution timeline across one RL iteration. Student rollout and trainer nodes transition from an all-prefill reprefill opening to workload-aware P/D hot-switching with proactive Fast MegaEngine routing, followed by a semi-asynchronous tail overlapped with policy training and weight synchronization (WS). Under OPD (top), Expert Nodes score completed trajectories in parallel with rollout and host Fast MegaEngine instances for residual student stragglers during the training window.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 21：一个 RL 迭代的执行时间线。学生 rollout 与 trainer 节点从全 prefill 的 reprefill 开场，过渡到负载感知的 P/D 热切换，并主动路由到 Fast MegaEngine；随后是半异步尾部，与策略训练和权重同步（WS）重叠。在 OPD 下（顶部），专家节点与 rollout 并行地给已完成轨迹打分，并在训练窗口内为剩余学生掉队请求托管 Fast MegaEngine 实例。</p>
</div>
</figure>


<div class="bilingual-pair" id="S180">
<div class="bilingual-meta"><span class="bilingual-source">p.45 · S180</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Execution Timeline of an RL Iteration. Figure 21 traces the role transitions across a single RL iteration. At the start of each iteration, freshly updated policy weights invalidate all KV caches from the preceding round, requiring every in-flight trajectory to reprefill its accumulated context under the new weights. All rollout nodes therefore begin in the Prefill role to maximize reprefill throughput. Once reprefill completes, execution enters steady-state generation, adapting the Prefill-to-Decode ratio from workload forecasts while routing predicted long-tail trajectories early to Fast MegaEngine. As soon as completed trajectories assemble a full training batch, the iteration enters a semi-asynchronous phase in which the primary node pool switches to Trainer for the policy update while the remaining nodes run Fast MegaEngine to finish residual stragglers. Upon completion of the training step, updated weights are broadcast through Checkpoint Service, and all nodes switch back to Prefill for the next iteration.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**RL 迭代的执行时间线。** 图 21 描绘了单次 RL 迭代中的角色转换。每次迭代开始时，刚更新的策略权重会使上一轮的所有 KV 缓存失效，要求每条在途轨迹在新权重下重新 prefill 累积的上下文（reprefill）。因此所有 rollout 节点都以 Prefill 角色启动，以最大化 reprefill 吞吐。reprefill 完成后，执行进入稳态生成：根据负载预测调整 Prefill 与 Decode 比例（P/D 比），同时把预测为长尾的轨迹提前路由到 Fast MegaEngine。一旦已完成轨迹凑满一个训练 batch，迭代进入半异步阶段：主节点池切换为 Trainer 执行策略更新，其余节点运行 Fast MegaEngine 完成剩余掉队请求。训练步完成后，更新权重通过 Checkpoint 服务广播，所有节点切回 Prefill 进入下一轮迭代。

</div>
</div>
<div class="bilingual-pair" id="S181">
<div class="bilingual-meta"><span class="bilingual-source">p.45 · S181</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Under OPD (Figure 21, top), Expert Nodes score completed student trajectories in parallel with rollout so scoring latency is hidden behind generation. During the training window, all student nodes switch to Trainer while unfinished stragglers migrate to Fast MegaEngine instances on the Expert Nodes.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 OPD 下（图 21 上方），专家节点与 rollout 并行地给学生完成的轨迹打分，使打分延迟隐藏在生成之后。在训练窗口内，所有学生节点切换为 Trainer，未完成的掉队请求则迁移到专家节点上的 Fast MegaEngine 实例。

</div>
</div>
<figure class="paper-figure" id="F022">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 22：AFlow 与 Forge RL Scheduler 之间的协同预测式 rollout 调度</span><span class="paper-figure-source">p.46 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-22.png" alt="图 22" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 22 | Coordinated predictive rollout scheduling between AFlow and the Forge RL Scheduler. AFlow tracks all active sessions in a Global Session Table and forecasts tool-return waves and remaining trajectory turns/tokens via a Unified Trajectory Predictor; the RL Scheduler consumes these live states and forecasts to drive proactive P/D role switching and early top-K long-tail routing to Fast MegaEngine.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 22：AFlow 与 Forge RL Scheduler 之间的协同预测式 rollout 调度。AFlow 在全局会话表中跟踪所有活跃会话，并通过统一轨迹预测器预测工具返回波次以及剩余轨迹轮次/token；RL Scheduler 消费这些实时状态与预测，驱动主动 P/D 角色切换，并把 top-K 长尾请求提前路由到 Fast MegaEngine。</p>
</div>
</figure>


<div class="bilingual-pair" id="S182">
<div class="bilingual-meta"><span class="bilingual-source">p.46 · S182</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Predictive Rollout Scheduling. Across and within agentic RL iterations, inference workload fluctuates sharply: at the start of each iteration, clearing stale KV caches from previous policy weights requires every active trajectory to reprefill its accumulated context; during steady-state multi-turn execution, the optimal Prefill-to-Decode (P/D) ratio shifts continuously; and toward the end of an iteration, even under Windowed FIFO control, residual long-tail stragglers leave serving concurrency sparse. Reactive autoscaling—such as lagging P/D reallocation driven by trailing traffic metrics—reflects an open-world online serving mindset where external arrival order, volume, and intervals are uncontrollable. In contrast, RL rollout is a closed, globally controlled system: total concurrency and session entry and exit are bounded by the framework, the active turn, tool call, and accumulated context of every session are centrally tracked, each completed tool call deterministically either enters the next inference turn or terminates the trajectory, and even simulated user turns fire instantaneously without unpredictable human delay. Upcoming inference demand can therefore be computed and forecast ahead of time to reconfigure serving capacity proactively.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**预测式 rollout 调度。** 在智能体 RL 迭代之间和迭代内部，推理负载会剧烈波动：每次迭代开始时，清除上一轮策略权重留下的陈旧 KV 缓存，要求每条活跃轨迹重新 prefill 累积上下文；在稳态多轮执行中，最优 Prefill 与 Decode 比例（P/D 比）持续变化；接近迭代结束时，即便有窗口化 FIFO 控制，残留的长尾掉队请求也会让服务并发变得稀疏。反应式自动扩缩——例如由滞后流量指标驱动的 P/D 重分配——反映的是开放世界在线服务思维：外部到达顺序、数量和间隔都不可控。相反，RL rollout 是一个封闭、全局受控的系统：总并发量以及会话的进入和退出都由框架限定；每个会话的活跃轮次、工具调用和累积上下文都被集中跟踪；每次完成的工具调用确定性地进入下一推理轮或终止轨迹；甚至模拟用户轮次也会瞬时触发，没有不可预测的人工延迟。因此，未来的推理需求可以提前计算和预测，从而主动重配服务容量。

</div>
</div>
<div class="bilingual-pair" id="S183">
<div class="bilingual-meta"><span class="bilingual-source">p.46 · S183</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Building on this insight, we co-design predictive rollout scheduling across AFlow and Forge (Figure 22). On the task-execution side, AFlow maintains a Global Session Table tracking the real-time state of every active session across external agent harnesses and sandboxes, paired with a model-based Unified Trajectory Predictor that forecasts remaining tool-call duration and tool-output token length—alongside remaining interaction turns and future generation tokens—from live session states. AFlow reports these standardized states and forecasts to Forge at fixed intervals (5 s in production), abstracting away upper-layer harness and sandbox details.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

基于这一洞察，我们在 AFlow 与 Forge 之间协同设计预测式 rollout 调度（图 22）。在执行侧，AFlow 维护一张全局会话表，跟踪跨外部智能体框架和沙箱的每个活跃会话的实时状态，并配有一个基于模型的统一轨迹预测器：它从实时会话状态预测剩余工具调用时长、工具输出 token 长度，以及剩余交互轮次和未来生成 token。AFlow 以固定间隔（生产中为 5 秒）把这些标准化状态和预测上报给 Forge，从而屏蔽上层框架与沙箱细节。

</div>
</div>
<div class="bilingual-pair" id="S184">
<div class="bilingual-meta"><span class="bilingual-source">p.46 · S184</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

On the control plane, Forge's global RL Scheduler formulates a lookahead cost model over online-captured prefill and decode profile tables, explicitly accounting for HBM KV capacity constraints and the cost of P/D switching itself. At each scheduling interval, it solves for the optimal P/D split over the upcoming horizon and triggers a proactive switch whenever the projected throughput gain exceeds a net-benefit threshold, while letting request queues absorb brief spikes that do not amortize switching overhead. In parallel, the scheduler ranks active sessions by predicted remaining generation length and turns, routing the top-$K$ long-tail trajectories early to low-latency Fast MegaEngine instances (Figures 20 and 21) to shave the heavy tail while preserving high aggregate throughput on Regular Decode pools.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在控制平面，Forge 的全局 RL Scheduler 基于在线采集的 prefill 与 decode 画像表构建前瞻成本模型，显式考虑 HBM KV 容量约束以及 P/D 切换本身的成本。在每个调度间隔，它求解未来视野内的最优 P/D 划分，并在预计吞吐收益超过净收益阈值时主动触发切换；对于不值得摊薄切换开销的短暂尖峰，则让请求队列吸收。并行地，调度器按预测的剩余生成长度和轮次对活跃会话排序，把 top-$K$ 长尾轨迹提前路由到低延迟 Fast MegaEngine 实例（图 20、图 21），削掉重尾，同时在常规 Decode 池上保持高聚合吞吐。

</div>
</div>
<div class="bilingual-pair" id="S185">
<div class="bilingual-meta"><span class="bilingual-source">p.47 · S185</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Realizing global throughput gains from lookahead scheduling hinges on both accurate demand prediction and minimal reconfiguration overhead. On M4, Forge achieves 5–10 s in-place P/D hot-switching: beyond the unavoidable weight communication and resharding across differing Prefill and Decode parallelism layouts, role transitions incur virtually zero extra overhead. All runtime states, execution graphs, and metadata required by both roles are pre-captured at startup within reserved virtual address ranges, with physical accelerator memory mapped on demand only for the active role, allowing interrupted in-flight requests to resume seamlessly with their emitted token prefixes intact. Compared with a fixed P/D split and reactive lagging P/D switching, predictive rollout scheduling improves effective rollout throughput (completed trajectories per unit time) by 51% and 13%, respectively.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

要让前瞻调度带来全局吞吐收益，既需要准确的需求预测，也需要极小的重配置开销。在 M4 上，Forge 实现了 5–10 秒的原地 P/D 热切换：除了不可避免的权重通信以及不同 Prefill/Decode 并行布局之间的重分片之外，角色转换几乎不产生额外开销。两种角色所需的全部运行时状态、执行图和元数据都在启动时预捕获到预留的虚拟地址范围内，物理加速器内存只为活跃角色按需映射，使被中断的在途请求能够在已生成 token 前缀完好的情况下无缝恢复。与固定 P/D 划分和反应式滞后 P/D 切换相比，预测式 rollout 调度分别把有效 rollout 吞吐（单位时间完成的轨迹数）提升 51% 和 13%。

</div>
</div>
<div class="bilingual-pair" id="S186">
<div class="bilingual-meta"><span class="bilingual-source">p.47 · S186</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Fast-Lane Semi-Asynchronous RL with Fast MegaEngine. Multi-turn tool interactions and extended reasoning chains produce a small fraction of extreme long-tail trajectories. When unfinished trajectories span multiple policy updates across iterations, they accumulate substantial off-policy staleness that degrades training stability; meanwhile, under the Windowed FIFO controller—which bounds off-policy staleness by consuming completed groups and admitting new prompts only within a bounded sliding window past the oldest unfinished group—persistent head-of-window stragglers stall window advancement and prompt replenishment, throttling effective cluster throughput. At the same time, RL training typically operates at a fixed global batch size dictated by algorithmic constraints; as trainer node counts scale linearly, rising pipeline bubbles and communication shares yield diminishing marginal gains in training throughput, allowing a small fraction of compute to be dedicated to straggler acceleration at negligible cost to training speed.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**基于 Fast MegaEngine 的快车道半异步 RL。** 多轮工具交互和长推理链会产生一小部分极端长尾轨迹。当未完成轨迹跨越多轮策略更新、横跨多个迭代时，它们会累积大量离策略陈旧度，损害训练稳定性；同时，在窗口化 FIFO 控制器下——它通过消费已完成组、并且只在超过最旧未完成组的有界滑动窗口内接纳新 prompt 来限制离策略陈旧度——持续存在的窗口头部掉队请求会阻塞窗口推进和 prompt 补充，压制有效集群吞吐。与此同时，RL 训练通常按算法约束使用固定的全局 batch 大小；随着 trainer 节点数线性扩展，流水气泡和通信占比上升，训练吞吐的边际收益递减，因此可以把一小部分算力专门用于加速掉队请求，而对训练速度的代价可以忽略。

</div>
</div>
<div class="bilingual-pair" id="S187">
<div class="bilingual-meta"><span class="bilingual-source">p.47 · S187</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To address both issues, Forge combines predictive long-tail routing, Fast MegaEngine, and semiasynchronous execution, where Fast MegaEngine (Section 3.3.5) leverages persistent megakernels to deliver ultra-low per-token decoding latency at small batch concurrency. During steady-state rollout, the scheduler leverages the Unified Trajectory Predictor to route predicted top-$K$ long-tail sequences to Fast MegaEngine early, compressing straggler duration at the source to keep the FIFO window advancing smoothly. Once completed trajectories within the window fill a training batch, Forge transitions immediately into the semi-asynchronous phase: the primary rollout pool switches to Trainer to start the policy update, while a small subset of Fast MegaEngine nodes forms a fast lane that absorbs remaining in-flight stragglers—migrating KV context states directly to avoid reprefill and recording per-segment policy versions and behavior log-probabilities for off-policy correction, thereby overlapping low-concurrency tail completion with training. Under OPD (Figure 21), because most trajectories are already scored in parallel with rollout, all student nodes enter training while residual student stragglers reuse lightly loaded Expert Nodes running Fast MegaEngine. In production training, this co-scheduled design reduces P90 and P99 off-policy staleness by 37% and 68%, respectively, without degrading overall rollout or training throughput.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为解决这两个问题，Forge 把预测式长尾路由、Fast MegaEngine 和半异步执行结合起来。Fast MegaEngine（第 3.3.5 节）利用持久化大内核，在小 batch 并发下提供极低的逐 token 解码延迟。在稳态 rollout 期间，调度器利用统一轨迹预测器把预测的 top-$K$ 长尾序列提前路由到 Fast MegaEngine，从源头压缩掉队时长，使 FIFO 窗口顺畅推进。一旦窗口内已完成轨迹凑满训练 batch，Forge 立即切换到半异步阶段：主 rollout 池切换为 Trainer 开始策略更新，而一小部分 Fast MegaEngine 节点组成快车道，吸收剩余在途掉队请求——直接迁移 KV 上下文状态以避免 reprefill，并记录逐段策略版本和行为对数概率以做离策略校正——从而把低并发的尾部完成与训练重叠。在 OPD 下（图 21），由于大多数轨迹已经与 rollout 并行打分，所有学生节点都进入训练，剩余学生掉队请求则复用负载较轻、运行 Fast MegaEngine 的专家节点。在生产训练中，这种协同调度设计把 P90 和 P99 离策略陈旧度分别降低 37% 和 68%，且不降低整体 rollout 或训练吞吐。

</div>
</div>
<div class="bilingual-pair" id="S188">
<div class="bilingual-meta"><span class="bilingual-source">p.47 · S188</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Checkpoint Service. During RL training, scenarios such as trainer-to-rollout weight synchronization, Prefill-Decode (PD) instance hot-switching, and time-multiplexing expert weights in MOPD all demand efficient and reliable weight conversion and transfer. Conventional storage services cannot manage tiered shared filesystems, DRAM, and accelerator HBM, whereas existing tiered-storage solutions cannot handle the intricate weight format conversions required across training and rollout frameworks. To bridge this gap, we built Checkpoint Service, unifying tiered storage management with general-purpose weight transformation into a single plane so that weights flow rapidly across all RL components.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**Checkpoint 服务。** 在 RL 训练中，trainer 到 rollout 的权重同步、Prefill-Decode（PD）实例热切换、MOPD 中专家权重的时分复用等场景，都需要高效可靠的权重转换与传输。传统存储服务无法管理分层共享文件系统、DRAM 和加速器 HBM，而现有的分层存储方案又无法处理训练与 rollout 框架之间所需的复杂权重格式转换。为填补这一空白，我们构建了 Checkpoint 服务，把分层存储管理与通用权重变换统一到单一平面，使权重能在所有 RL 组件之间快速流动。

</div>
</div>
<figure class="paper-figure" id="F023">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 23：无专家热切换与有专家热切换时的单实例打分吞吐</span><span class="paper-figure-source">p.48 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-23.png" alt="图 23" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 23 | Per-instance scoring throughput without and with expert hot-switching. (a) Without expert switching, dedicating one instance per expert leaves instances 2–4 largely underutilized or idle under skewed domain traffic. (b) With low-overhead expert switching, a shared instance time-multiplexes multiple experts to sustain high scoring throughput.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 23：无专家热切换与有专家热切换时的单实例打分吞吐。(a) 无专家切换时，在偏斜的领域流量下，为每个专家分配独立实例会使实例 2–4 大量闲置或空闲。(b) 有低开销专家切换时，共享实例通过时分复用多个专家来维持高打分吞吐。</p>
</div>
</figure>


<div class="bilingual-pair" id="S189">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S189</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Consider multi-expert scoring in MOPD. A single MOPD experiment in M4 may simultaneously run over 40 vertical-domain expert models to score trajectories generated by the student model. Because request volumes are highly skewed across domains, dedicating a separate instance to each expert leaves many accelerators idle and wastes compute (Figure 23). Only by sharing the same pool of instances across multiple experts via time-multiplexing can we fully saturate per-instance compute.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

以 MOPD 的多专家打分为例。M4 中的单次 MOPD 实验可能同时运行 40 多个垂直领域专家模型，为学生模型生成的轨迹打分。由于各领域请求量高度偏斜，为每个专家分配独立实例会让许多加速器闲置、浪费算力（图 23）。只有通过时分复用把同一实例池共享给多个专家，才能充分打满单实例算力。

</div>
</div>
<div class="bilingual-pair" id="S190">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S190</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

However, instance sharing is viable only if switching overhead is sufficiently low; loading weights from a filesystem on every switch would incur over 100 seconds of I/O latency, wiping out the compute savings gained from multiplexing. Checkpoint Service addresses this by preloading weights from the filesystem into a distributed storage pool. Once the Expert Scheduler issues a switch command, the target instance fetches its corresponding weight shards directly from the pool at high speed over RDMA. With this design, we cut the weight-switching latency of a 3T-parameter model to under 10 seconds.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

然而，实例共享只有在切换开销足够低时才可行；如果每次切换都从文件系统加载权重，会产生超过 100 秒的 I/O 延迟，抵消多路复用带来的计算节省。Checkpoint 服务通过把权重从文件系统预加载到分布式存储池来解决：一旦 Expert Scheduler 发出切换命令，目标实例就通过 RDMA 从池中高速直接获取对应的权重分片。借助这一设计，我们把 3T 参数模型的权重切换延迟降到 10 秒以内。

</div>
</div>
<div class="bilingual-pair" id="S191">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S191</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The Expert Scheduler decides when to trigger a switch. Under normal operation, switches are triggered only when a candidate expert's queue depth substantially exceeds that of the active expert (Figure 24a). Once the next training batch is stalled solely on a small number of unscored samples, the scheduler proactively issues a switch to drain the expert backlog blocking the window head (Figure 24b).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

Expert Scheduler 决定何时触发切换。正常运行时，只有当候选专家的队列深度显著超过活跃专家时才触发切换（图 24a）。一旦下一个训练 batch 仅仅因为少量未打分样本而停滞，调度器就会主动发出切换，清空阻塞窗口头部的专家积压（图 24b）。

</div>
</div>
<div class="bilingual-pair" id="S192">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S192</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Moreover, we introduced Delta-Based Expert Hot-Switching. Because domain experts are fine-tuned from a shared base model, the weight differences among them are relatively small. We precompute these weight deltas, compress them, and store them in the distributed pool; during an expert switch, instances simply fetch the compressed deltas over RDMA and decompress them directly on the accelerator. In our experiments, compressed weight deltas occupy just 1%–10% of the full checkpoint size, allowing the storage pool to hold significantly more expert models ready for rapid switching.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

此外，我们引入了基于增量的专家热切换。由于领域专家都从共享基础模型微调而来，它们之间的权重差异相对较小。我们预计算这些权重增量、压缩后存入分布式池；切换专家时，实例只需通过 RDMA 获取压缩增量，并直接在加速器上解压。在我们的实验中，压缩后的权重增量仅占完整 checkpoint 大小的 1%–10%，使存储池能容纳显著更多的专家模型以供快速切换。

</div>
</div>
<figure class="paper-figure" id="F024">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 24：MOPD 中基于增量的专家热切换</span><span class="paper-figure-source">p.49 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-24.png" alt="图 24" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 24 | Delta-based expert hot-switching for MOPD. (a) Normal mode: per-instance max-queue scheduling and parallel shard loading from Checkpoint Service. (b) Blocking mode: preemptive switching to the expert holding up the head-of-window trajectory under Windowed FIFO.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 24：MOPD 中基于增量的专家热切换。(a) 正常模式：逐实例最大队列调度，并从 Checkpoint 服务并行加载分片。(b) 阻塞模式：在窗口化 FIFO 下，抢占式切换到阻塞窗口头部轨迹的专家。</p>
</div>
</figure>


#### 6.4.2 双向 rollout—训练协同优化

<div class="bilingual-pair" id="S193">
<div class="bilingual-meta"><span class="bilingual-source">p.49 · S193</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Because RL training directly consumes trajectories generated by rollout, intermediate artifacts produced during rollout—branching call trees, MoE token routing decisions, actual speculative decoding trigger positions, and visual encodings—provide rich structural signals for accelerating training; conversely, training supplies subsequent rollouts with a continuously aligned draft model and rebalanced expert placements. We co-design four bidirectional rollout–training optimizations around this closed loop.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

由于 RL 训练直接消费 rollout 生成的轨迹，rollout 期间产生的中间产物——分支调用树、MoE token 路由决策、实际的投机解码触发位置和视觉编码——为加速训练提供了丰富的结构信号；反过来，训练又为后续 rollout 提供持续对齐的草稿模型和重新平衡的专家布局。围绕这一闭环，我们协同设计了四项双向 rollout—训练优化。

</div>
</div>
<div class="bilingual-pair" id="S194">
<div class="bilingual-meta"><span class="bilingual-source">p.49 · S194</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Tree-MSA: Prefix-Shared Tree Training. Agentic trajectories naturally exhibit tree structures: context compaction, history rewriting, and sub-agent calls cause multiple model invocations within a single trajectory to share long common prefixes before diverging. Expanding each call into a separate linear training sample recomputes shared prefixes across branches (Figure 25(a)), incurring substantial redundant compute at hundred-thousand-token contexts. We introduce Tree-MSA, which merges calls from the same trajectory along MSA2 KV-block boundaries (Section 2.1) into a single prefix tree on the data side, storing and computing shared prefixes once per packed sequence. On the model side, tree attention restricts each token to attend only to its branch's ancestor path, after which forward outputs are unmerged via position mappings to evaluate per-call losses, preserving exact loss and gradient equivalence with independent sequence training while eliminating prefix recomputation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**Tree-MSA：前缀共享的树训练。** 智能体轨迹天然呈树结构：上下文压缩、历史重写和子智能体调用，会使单条轨迹内的多次模型调用在分叉前共享很长的公共前缀。如果把每次调用展开成独立的线性训练样本，就会在不同分支间重复计算共享前缀（图 25(a)），在十万 token 级上下文下造成大量冗余计算。我们引入 Tree-MSA：在数据侧沿 MSA2 KV 块边界（第 2.1 节）把同一轨迹的多次调用合并成一棵前缀树，对每个打包序列只存储和计算一次共享前缀。在模型侧，树注意力限制每个 token 只能关注其分支的祖先路径；随后通过位置映射把前向输出拆开，分别计算每次调用的损失，在消除前缀重算的同时，与独立序列训练保持精确的损失与梯度等价性。

</div>
</div>
<div class="bilingual-pair" id="S195">
<div class="bilingual-meta"><span class="bilingual-source">p.49 · S195</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To bound single-step activation memory, merged inputs are packed into sequence rows of fixed capacity $M$. When a prefix tree exceeds $M$, its calls must be partitioned across multiple rows, with each row retaining the ancestor prefixes required by its assigned calls so forward and backward passes execute independently without passing state across micro-batches. Because agentic trajectories typically consist of one continuously extending main path alongside short branches left by earlier history rewrites, naive insertion-order packing fills the first row with early short branches and forces subsequent rows to replicate deep shared prefixes along the main path. Tree-MSA adopts main-path-first packing (Figure 25(b)), packing the longest main path and its deep forks into the primary row first while splitting out only shallow near-root branches; this minimizes cross-row prefix replication and leaves contiguous space in secondary rows to pack additional trajectory trees.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为限制单步激活内存，合并输入被装入固定容量 $M$ 的序列行。当前缀树超过 $M$ 时，其调用必须拆分到多行；每行保留所分配调用所需的祖先前缀，使前向和反向可以独立执行，无需跨微批传递状态。由于智能体轨迹通常由一条持续延伸的主路径和早期历史重写留下的短分支组成，朴素的插入顺序打包会用早期短分支填满第一行，迫使后续行复制主路径上的深层共享前缀。Tree-MSA 采用主路径优先打包（图 25(b))：先把最长主路径及其深分叉装入主行，只把靠近根部的浅分支拆出去；这最小化了跨行前缀复制，并在次级行留下连续空间来打包更多轨迹树。

</div>
</div>
<figure class="paper-figure" id="F025">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 25：Tree-MSA 前缀共享树训练与容量感知打包</span><span class="paper-figure-source">p.50 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-25.png" alt="图 25" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 25 | Tree-MSA prefix-shared tree training and capacity-aware packing. (a) Merging multi-turn calls of a trajectory into a prefix tree eliminates redundant prefix recomputation across branches under tree attention. (b) Under a fixed sequence-row capacity M, main-path-first packing avoids the cross-row deep-prefix replication incurred by insertion-order packing and preserves contiguous free capacity for other trees.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 25：Tree-MSA 前缀共享树训练与容量感知打包。(a) 把一条轨迹的多轮调用合并为前缀树，在树注意力下消除跨分支的冗余前缀重算。(b) 在固定序列行容量 M 下，主路径优先打包避免了插入顺序打包造成的跨行深层前缀复制，并为其他树保留连续的空闲容量。</p>
</div>
</figure>


<div class="bilingual-pair" id="S196">
<div class="bilingual-meta"><span class="bilingual-source">p.50 · S196</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Under M4's MSA2, the Index Branch is likewise constrained by the tree mask during historical scanning and top-$k$ block selection so invisible blocks on sibling branches are never selected. Moreover, under a tree mask, each query's index-scan volume scales with its visible ancestor path length rather than its physical sequence position; building on our tree-aware MSA2 indexer, Tree-MSA adapts context parallelism (Section 3.2.3) to partition ranks by actual scan workload, coalesce cross-node historical KV transfers at node granularity, and overlap communication with dual-branch MSA2 computation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 M4 的 MSA2 下，索引分支在历史扫描和 top-$k$ 块选择时同样受树掩码约束，因此兄弟分支上不可见的块永远不会被选中。此外，在树掩码下，每个查询的索引扫描量取决于其可见祖先路径长度，而不是物理序列位置；基于我们的树感知 MSA2 索引器，Tree-MSA 调整了上下文并行（第 3.2.3 节）：按实际扫描负载划分 rank，以节点为粒度合并跨节点历史 KV 传输，并让通信与双分支 MSA2 计算重叠。

</div>
</div>
<div class="bilingual-pair" id="S197">
<div class="bilingual-meta"><span class="bilingual-source">p.50 · S197</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Rollout-Driven Expert Load Balancing. Both MoE training and inference efficiency are sensitive to expert routing imbalance. Whereas pre-training expert parallelism load balancing (EPLB) (DeepSeek-AI, 2025a) can only extrapolate future load from historical steps, RL trains directly on trajectories just generated by rollout under bounded semi-asynchronous lag; per-token routing decisions recorded during rollout therefore accurately approximate the actual routing load of the upcoming training step while capturing load trends for the next rollout round. Forge implements rollout-driven EPLB by returning per-token expert assignments from inference engines during generation to jointly balance training and rollout (Figure 26).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**rollout 驱动的专家负载均衡。** MoE 训练和推理效率都对专家路由不均衡敏感。预训练的专家并行负载均衡（EPLB）（DeepSeek-AI, 2025a）只能从历史步骤外推未来负载，而 RL 直接在有界半异步滞后下、用 rollout 刚生成的轨迹训练；因此 rollout 期间记录的逐 token 路由决策能准确近似下一训练步的实际路由负载，同时捕获下一轮 rollout 的负载趋势。Forge 通过让推理引擎在生成期间返回逐 token 专家分配，实现 rollout 驱动的 EPLB，以同时平衡训练和 rollout（图 26）。

</div>
</div>
<figure class="paper-figure" id="F026">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 26：跨训练与 rollout 的 rollout 驱动 EPLB</span><span class="paper-figure-source">p.51 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-26.png" alt="图 26" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 26 | Rollout-driven EPLB across training and rollout. Per-token routing statistics recorded in step n−1 rollout guide (1) mini-batch cross-node Expert Shuffle and (2) per-layer intra-node temporary-buffer Expert Duplication during step n−1 training, as well as (3) static cross-node resident expert and replica placement upon weight synchronization into step n rollout.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 26：跨训练与 rollout 的 rollout 驱动 EPLB。第 n−1 步 rollout 记录的逐 token 路由统计指导：(1) 第 n−1 步训练中的微批跨节点 Expert Shuffle；(2) 每层节点内临时缓冲区 Expert Duplication；以及 (3) 权重同步进入第 n 步 rollout 时的静态跨节点常驻专家与副本放置。</p>
</div>
</figure>


<div class="bilingual-pair" id="S198">
<div class="bilingual-meta"><span class="bilingual-source">p.51 · S198</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Constrained by both optimizer-state memory and inter-node communication bandwidth, the trainer cannot dynamically replicate experts at scale across the cluster and instead resolves load skew across inter-node and intra-node tiers. Before each training step (e.g., step $n-1$), Forge executes a cross-node Expert Shuffle across the expert-parallel group from aggregated mini-batch routing counts, swapping clustered hot experts on overloaded nodes with cold experts on peer nodes—migrating expert parameters and optimizer states together—and keeping that placement fixed within the step. During each single-layer MoE execution inside the step, layer-local hotspots are resolved via intra-node Expert Duplication: hot expert weights for the current layer are streamed over high-bandwidth intra-node interconnects into a per-layer temporary buffer on peer accelerators within the same node, splitting that expert's token batch across multiple accelerators and reducing gradients in backward; the buffer lives only for the current layer and is immediately reused by the next layer without adding resident parameter or optimizer memory. On the rollout side, which carries no optimizer-state overhead, weight synchronization into step $n$ updates cross-node resident expert mappings and redundant replica slots directly from step $n-1$ routing statistics (Rollout EPLB), balancing accelerator loads via a static resident layout throughout the rollout step. Compared with a baseline without EPLB, this joint design improves training efficiency by ~15%, increases rollout Decode throughput by 18%, and yields a 6% rollout Prefill throughput gain in small-EP regimes.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

受优化器状态内存和节点间通信带宽约束，trainer 无法在集群范围内大规模动态复制专家，而是在节点间和节点内两级解决负载偏斜。在每个训练步（例如第 $n-1$ 步）之前，Forge 根据聚合的微批路由计数，在专家并行组内执行跨节点 Expert Shuffle：把过载节点上聚集的热点专家与 peer 节点上的冷专家交换——同时迁移专家参数和优化器状态——并在该步内保持这一布局固定。在步内的每次单层 MoE 执行中，层局部热点通过节点内 Expert Duplication 解决：当前层的热点专家权重通过高带宽节点内互联流入同一节点内 peer 加速器上的逐层临时缓冲区，把该专家的 token 批拆分到多个加速器，并在反向时归约梯度；该缓冲区只存在于当前层，随后立即被下一层复用，不增加常驻参数或优化器内存。在 rollout 侧，由于没有优化器状态开销，同步到第 $n$ 步的权重会直接依据第 $n-1$ 步的路由统计更新跨节点常驻专家映射和冗余副本槽位（Rollout EPLB），在整个 rollout 步内通过静态常驻布局平衡加速器负载。与没有 EPLB 的基线相比，这一联合设计把训练效率提升约 15%，rollout Decode 吞吐提升 18%，并在小 EP 区间带来 6% 的 rollout Prefill 吞吐增益。

</div>
</div>
<div class="bilingual-pair" id="S199">
<div class="bilingual-meta"><span class="bilingual-source">p.51 · S199</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Online DSpark Co-Training with Rollout Anchor Replay. The DSpark draft model (Cheng et al., 2026) (Section 2.4.3) is initially distilled from the starting policy. As RL continually updates the policy, distributional divergence between the draft and target models widens, causing speculative acceptance length to decay steadily. We therefore co-train DSpark online with the policy throughout RL: DSpark directly reuses backbone hidden states from the policy forward pass under a weighted auxiliary loss and is synchronized to inference engines alongside updated policy weights every step so the draft model tracks the evolving policy.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**带 rollout 锚点回放的在线 DSpark 协同训练。** DSpark 草稿模型（Cheng et al., 2026）（第 2.4.3 节）最初从起始策略蒸馏而来。随着 RL 持续更新策略，草稿模型与目标模型的分布差异不断扩大，导致投机接受长度稳步衰减。因此，我们在整个 RL 过程中让 DSpark 与策略在线协同训练：DSpark 在加权辅助损失下直接复用策略前向的主干隐藏状态，并在每一步随更新后的策略权重一起同步到推理引擎，使草稿模型跟上不断演化的策略。

</div>
</div>
<figure class="paper-figure" id="F027">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 27：在编码 RL 任务上，冻结草稿模型、无 Rollout Anchor Replay（RAR）的联合训练、以及带 RAR 的联合训练三种配置下，DSpark 的期望接受长度（EAL，含奖励 token）随 RL 训练步的变化</span><span class="paper-figure-source">p.52 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-27.png" alt="图 27" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 27 | Expected acceptance length (EAL, including the bonus token) of DSpark over RL training steps on a coding RL task under a frozen draft model, joint training without Rollout Anchor Replay (RAR), and joint training with RAR.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 27：在编码 RL 任务上，冻结草稿模型、无 Rollout Anchor Replay（RAR）的联合训练、以及带 RAR 的联合训练三种配置下，DSpark 的期望接受长度（EAL，含奖励 token）随 RL 训练步的变化。</p>
</div>
</figure>


<div class="bilingual-pair" id="S200">
<div class="bilingual-meta"><span class="bilingual-source">p.52 · S200</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The distribution of supervised positions is equally critical. During rollout, the draft model is most frequently rejected at high-entropy token positions of the target policy, which concurrently become the starting anchors for subsequent speculative drafting blocks; actual rollout drafting anchors are therefore distributed non-uniformly across sequences. Under a fixed training anchor budget, uniformly sampling anchors across the full sequence spends much of its supervision on low-entropy positions that already achieve high acceptance rates, under-allocating capacity to true rejection-induced block starts. We therefore introduce Rollout Anchor Replay (RAR), which records actual speculative anchor positions during rollout and samples training anchors directly from these true rollout anchor locations during optimization, substantially improving draft learning efficiency under the same anchor budget.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

监督位置的分布同样关键。在 rollout 期间，草稿模型最常在被目标策略的高熵 token 位置拒绝，而这些位置同时会成为后续投机起草块的起始锚点；因此，实际的 rollout 起草锚点在序列上分布不均匀。在固定的训练锚点预算下，沿完整序列均匀采样锚点，会把大量监督花在已经具有高接受率的低熵位置上，而对真正由拒绝产生的块起点分配不足。因此，我们引入 rollout 锚点回放（RAR）：记录 rollout 期间实际的投机锚点位置，并在优化时直接这些真实 rollout 锚点采样训练锚点，在相同锚点预算下显著提升草稿学习效率。

</div>
</div>
<div class="bilingual-pair" id="S201">
<div class="bilingual-meta"><span class="bilingual-source">p.52 · S201</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Figure 27 compares expected acceptance length (EAL, counting the bonus token) across three configurations on a coding RL task. With a frozen draft model, EAL declines steadily from a mean of 4.42 over the first 10 steps to 4.23 over the final 10 steps, a drop of roughly 0.2. Joint training without RAR closely tracks the frozen baseline, demonstrating that uniform joint supervision alone fails to counter policy drift. Combining joint training with RAR keeps EAL fluctuating within a narrow 4.4–4.6 band, preserving draft acceptance throughout RL training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

图 27 在编程 RL 任务上比较了三种配置的期望接受长度（EAL，含奖励 token）。草稿模型冻结时，EAL 从前 10 步平均 4.42 稳步下降到后 10 步平均 4.23，降幅约 0.2。没有 RAR 的联合训练基本跟随冻结基线，说明仅靠均匀联合监督无法抵消策略漂移。联合训练加 RAR 则使 EAL 在 4.4–4.6 的窄带内波动，在整个 RL 训练中保持草稿接受率。

</div>
</div>
<div class="bilingual-pair" id="S202">
<div class="bilingual-meta"><span class="bilingual-source">p.52 · S202</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Shared Vision Encoder. In naive multimodal RL, each image undergoes preprocessing and ViT forward computation once during rollout and again during training. When the ViT and projector are frozen during RL and image preprocessing is bitwise-aligned across inference and training, both passes produce identical embeddings, allowing training to directly reuse visual features already computed during rollout.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**共享视觉编码器。** 在朴素的多模态 RL 中，每张图像在 rollout 时做一次预处理和 ViT 前向，在训练时又做一次。当 RL 期间 ViT 与投影器冻结，且推理与训练的预处理按位对齐时，两次前向会产生完全相同的嵌入，因此训练可以直接复用 rollout 期间已经算好的视觉特征。

</div>
</div>
<div class="bilingual-pair" id="S203">
<div class="bilingual-meta"><span class="bilingual-source">p.52 · S203</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Building on EPD disaggregation, Forge decouples visual encoding into dedicated Vision Encoder nodes shared between rollout and training. Visual embeddings computed during rollout are written directly into the global Storage Pool and reused across both multi-turn prefill requests and trainer nodes. Upon cache misses, the trainer treats the shared Vision Encoder pool as a remote stage preceding pipeline stage 0, pipelining encoding at micro-batch granularity and streaming features over RDMA directly to trainer nodes so visual computation stays hidden behind language-model compute. Beyond eliminating redundant visual preprocessing and ViT forward passes on the trainer, this design clears raw image tensors and ViT activations from trainer accelerators and prevents heterogeneous ViT computation from disrupting language-model pipeline-parallel balance, improving average end-to-end throughput by 4.6% on multimodal RL workloads.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

基于 EPD 解耦，Forge 把视觉编码拆到专用的视觉编码器节点，在 rollout 与训练之间共享。rollout 期间计算的视觉嵌入直接写入全局存储池，并被多轮 prefill 请求和 trainer 节点复用。缓存未命中时，trainer 把共享视觉编码器池当作流水第 0 阶段之前的远程阶段，按微批粒度流水化编码，并通过 RDMA 把特征直接流式送到 trainer 节点，使视觉计算隐藏在语言模型计算之后。除了消除 trainer 上冗余的视觉预处理和 ViT 前向之外，这一设计还从 trainer 加速器中清除了原始图像张量和 ViT 激活，防止异构 ViT 计算破坏语言模型的流水并行平衡，在多模态 RL 负载上把平均端到端吞吐提升 4.6%。

#### 6.4.3 分层在线容错

</div>
</div>
<div class="bilingual-pair" id="S204">
<div class="bilingual-meta"><span class="bilingual-source">p.53 · S204</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

At cluster scale, hardware and process faults are routine, and RL recovery is harder than pre-training: policy weights change every step, ruling out per-step synchronous checkpointing, while long-horizon agent trajectories cannot be discarded on a single-instance crash. We therefore keep fast-recoverable copies of live states and apply the lowest-cost recovery per fault type:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在集群规模下，硬件和进程故障是常态，而 RL 恢复比预训练更难：策略权重每一步都在变化，排除了逐步同步 checkpoint 的可能；长程智能体轨迹也不能因为单个实例崩溃就被丢弃。因此，我们保留可快速恢复的活跃状态副本，并按故障类型采用成本最低的恢复方式：

</div>
</div>
<div class="bilingual-pair" id="S205">
<div class="bilingual-meta"><span class="bilingual-source">p.53 · S205</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Per-iteration async snapshots.** Each step, the trainer asynchronously persists model and optimizer states alongside weight sync and rollout, capping lost progress at one iteration. Once persisted, host-memory copies are freed and mounted into the rollout KV cache pool.
- **HBM-resident fast recovery.** After weight sync, inference engines pass accelerator weight handles by reference to a local holder daemon so live weights survive process crashes. A replacement instance reclaims them in ∼7 s (falling back to Checkpoint Service's memory plane for cross-node rebuilds), while AFlow sandboxes persist and in-flight requests fail over with prefixes intact.
- **Tiered fault handling.** Hardware health telemetry distinguishes transient crashes from machine-level failures (e.g., ECC or NIC faults): transient faults restart workers in place, whereas hardware faults swap in a standby node without restarting the job.
- **Preemptible standby pool.** Forge standby nodes run as low-priority rollout workers and contribute DRAM/SSD to the global KV-cache and Checkpoint Service pool until preempted by high-priority jobs (rerouting in-flight requests without losing trajectories) or RL failover (pulling live states from Checkpoint Service to join the target group).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **逐迭代异步快照。** 每一步，trainer 在权重同步和 rollout 的同时异步持久化模型与优化器状态，把进度损失限制在一个迭代以内。持久化完成后，主机内存副本被释放并挂载到 rollout KV 缓存池。
- **HBM 常驻快速恢复。** 权重同步后，推理引擎把加速器权重句柄按引用传给本地 holder 守护进程，使活跃权重在进程崩溃后仍能存活。替换实例可在约 7 秒内接管这些权重（跨节点重建时回退到 Checkpoint 服务的内存平面）；AFlow 沙箱会持久化，在途请求可在前缀完好的情况下故障转移。
- **分层故障处理。** 硬件健康遥测区分瞬时崩溃和机器级故障（如 ECC 或网卡故障）：瞬时故障就地重启 worker，硬件故障则换入备用节点而不重启整个任务。
- **可抢占备用池。** Forge 备用节点作为低优先级 rollout worker 运行，并向全局 KV 缓存和 Checkpoint 服务池贡献 DRAM/SSD，直到被高优先级任务抢占（在不丢失轨迹的情况下重路由在途请求）或用于 RL 故障转移（从 Checkpoint 服务拉取活跃状态以加入目标组）。

#### 6.4.4 AFlow：零侵入智能体执行框架

</div>
</div>
<div class="bilingual-pair" id="S206">
<div class="bilingual-meta"><span class="bilingual-source">p.53 · S206</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Agentic RL rollouts extend far beyond standalone token generation, requiring end-to-end execution loops that tightly couple models, tools, sandboxes, and evaluation logic. Because diverse tasks rely on distinct external agent harnesses, customizing the training framework—or instrumenting harness source code—for each integration would bottleneck scalability and introduce train–deploy skew. Paired with Forge, we introduce AFlow, a zero-intrusion agent execution framework that onboards arbitrary black-box harnesses into RL training with zero modifications to either the harness or the underlying training engine.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

智能体 RL rollout 远不止独立的 token 生成，它需要把模型、工具、沙箱和评估逻辑紧密耦合的端到端执行循环。由于不同任务依赖不同的外部智能体框架，为每种集成定制训练框架或给框架源码插桩，会成为可扩展性瓶颈，并引入训练—部署偏差。与 Forge 配套，我们引入 AFlow——一个零侵入的智能体执行框架，可以在不修改框架本身、也不修改底层训练引擎的情况下，把任意黑盒框架接入 RL 训练。

</div>
</div>
<div class="bilingual-pair" id="S207">
<div class="bilingual-meta"><span class="bilingual-source">p.53 · S207</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Gateway-Level Harness Decoupling. AFlow decouples agent execution from RL training via standard model-inference APIs. While AFlow orchestrates end-to-end environment interaction and evaluation, Forge interposes an OpenAI- and Anthropic-compatible Inference Gateway at the model boundary to transparently bind incoming requests to training tokens, behavior log-probabilities, and trajectory metadata. Consequently, any harness capable of routing its model endpoint to the gateway can participate directly in RL, sharing a unified task specification across training and evaluation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**网关级框架解耦。** AFlow 通过标准模型推理 API 把智能体执行与 RL 训练解耦。AFlow 负责编排端到端环境交互与评估，Forge 则在模型边界插入一个兼容 OpenAI 与 Anthropic 的推理网关，把传入请求透明地绑定到训练 token、行为对数概率和轨迹元数据。因此，任何能把模型端点路由到该网关的框架都可以直接参与 RL，并在训练与评估之间共享统一的任务规格。

</div>
</div>
<div class="bilingual-pair" id="S208">
<div class="bilingual-meta"><span class="bilingual-source">p.54 · S208</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To reconcile black-box harnesses with RL training semantics non-invasively, the gateway dynamically injects sampling parameters, generation budgets, and trajectory identifiers without touching harness internals. Moreover, because a single rollout often emits heterogeneous model calls, Forge classifies incoming requests into main dialogue turns, context compactions, and auxiliary invocations to selectively mask policy gradient updates, while centrally adjudicating trajectory termination and truncation within its data plane. Onboarding a new harness thus requires no changes to Forge while preserving production-faithful prompts, tool invocations, and context management.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为了以非侵入方式协调黑盒框架与 RL 训练语义，网关会动态注入采样参数、生成预算和轨迹标识符，而不触碰框架内部。此外，由于单次 rollout 经常发出异构模型调用，Forge 把传入请求分类为主对话轮、上下文压缩和辅助调用，以选择性屏蔽策略梯度更新，并在其数据平面集中裁定轨迹终止与截断。因此，接入新框架无需修改 Forge，同时保留与生产一致的 prompt、工具调用和上下文管理。

</div>
</div>
<div class="bilingual-pair" id="S209">
<div class="bilingual-meta"><span class="bilingual-source">p.54 · S209</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Three-Tier Architecture. AFlow is structured into three decoupled layers—Task Representation, Abstraction, and Runtime—designed to maximize benchmark compatibility, harness extensibility, and execution flexibility:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**三层架构。** AFlow 由三个解耦层组成——任务表示、抽象和运行时——旨在最大化基准兼容性、框架可扩展性和执行灵活性：

</div>
</div>
<div class="bilingual-pair" id="S210">
<div class="bilingual-meta"><span class="bilingual-source">p.54 · S210</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Task Representation.** Tasks are specified declaratively as data: each entry encapsulates the harness recipe, user query, sandbox image, reward logic, and runtime budgets (e.g., context window and output token limits). Alongside native AFlow schemas, this layer natively ingests Harbor and Uni-Agent formats, allowing existing benchmarks to be onboarded at minimal migration cost.
- **Abstraction.** AFlow factors agentic workloads into modular Agent and Service primitives. The Agent primitive wraps either white-box policies or heterogeneous external harnesses—such as Claude Code (Anthropic, 2026a), Codex (OpenAI, 2026a), OpenCode (OpenCode, 2026), and MiniMax Code—behind a uniform interface for drop-in harness swapping. Meanwhile, stateful external dependencies, ranging from CPU/accelerator sandboxes and Redis-backed key-value stores to composite reward evaluators, are encapsulated as pluggable Services.
- **Runtime.** Distributed workers concurrently orchestrate thousands of isolated, long-horizon stateful sessions, binding trajectories, execution logs, and rewards to persistent session identifiers across RL training, evaluation, and synthetic data generation. Beyond single-agent rollouts, the runtime supports flexible multi-worker topologies—such as collaborative or dual-agent workflows where distinct workers operate over shared service instances prior to reward aggregation—scaling RL to complex, realistic environments.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **任务表示。** 任务以声明式数据指定：每个条目封装框架配方、用户查询、沙箱镜像、奖励逻辑和运行时预算（如上下文窗口与输出 token 限制）。除原生 AFlow schema 外，该层还直接接收 Harbor 与 Uni-Agent 格式，使现有基准能以最小迁移成本接入。
- **抽象。** AFlow 把智能体负载分解为模块化的 Agent 与 Service 原语。Agent 原语把白盒策略或异构外部框架——如 Claude Code（Anthropic, 2026a）、Codex（OpenAI, 2026a）、OpenCode（OpenCode, 2026）和 MiniMax Code——包装在统一接口之后，实现框架的即插即换。与此同时，有状态外部依赖——从 CPU/加速器沙箱、Redis 键值存储到复合奖励评估器——被封装为可插拔的 Service。
- **运行时。** 分布式 worker 并发编排数千个隔离的长程有状态会话，在 RL 训练、评估和合成数据生成之间把轨迹、执行日志和奖励绑定到持久会话标识符。除单智能体 rollout 外，运行时还支持灵活的多 worker 拓扑——例如在奖励聚合前，由不同 worker 操作共享服务实例的协作式或双智能体工作流——从而把 RL 扩展到复杂、真实的环境。

### 6.5. Standard Benchmark Evaluation（标准基准评估）

#### 6.5.1 评估设置

</div>
</div>
<div class="bilingual-pair" id="S211">
<div class="bilingual-meta"><span class="bilingual-source">p.54 · S211</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Our post-training evaluation assesses M4's agentic and domain-specific capabilities across multiple domains:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们的后训练评估从多个领域考察 M4 的智能体能力与领域专用能力：

</div>
</div>
<div class="bilingual-pair" id="S212">
<div class="bilingual-meta"><span class="bilingual-source">p.54 · S212</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Agentic Coding.** FrontierCode-AA 2.0 (Artificial Analysis, 2026a), Terminal Bench 4.1 (Merrill et al., 2026), SWE-Marathon v1.2 (Desai et al., 2026), SWE-SWEEP (Lieret et al., 2026), Frontier SWE-v2 (Kondra et al., 2026), ProgramBench (Yang et al., 2026), NL2Repo-Pro Bench (Qi et al., 2026), Vibe Code Bench v1.1.1 (Tran et al., 2026), and our internal Code++ benchmark.
- **Research & Systems Engineering.** Terminal Bench Science (Terminal-Bench-Science Team, 2026), FrontierCS 2 (FCI) (Mang et al., 2026), FrontierRSI v1.1 (Abundant AI, 2026), Posttrain Bench v1.2 (Rank et al., 2026), and RSI-Infra Bench (researchBoost-Agent Team, 2026).
- **Computer Use.** OSWorld v2.1 (Yuan et al., 2026).
- **Circuit Engineering.** Analog Design Bench (Analog Design Bench Team, 2026) and Razavi-Bench (Zhang et al., 2026c).
- **Finance & Business.** Finance Agent v2 (Bigeard et al., 2025), Frontier Finance (Zhang et al., 2026b), Banker Tool Bench (Lau et al., 2026), EMB (Vals AI, 2026a), Tax Agent Bench (Vals AI, 2026b), and YC-Bench (He et al., 2026), for which we report net worth in USD.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **智能体编程。** FrontierCode-AA 2.0（Artificial Analysis, 2026a）、Terminal Bench 4.1（Merrill et al., 2026）、SWE-Marathon v1.2（Desai et al., 2026）、SWE-SWEEP（Lieret et al., 2026）、Frontier SWE-v2（Kondra et al., 2026）、ProgramBench（Yang et al., 2026）、NL2Repo-Pro Bench（Qi et al., 2026）、Vibe Code Bench v1.1.1（Tran et al., 2026），以及内部 Code++ 基准。
- **研究与系统工程。** Terminal Bench Science（Terminal-Bench-Science Team, 2026）、FrontierCS 2（FCI）（Mang et al., 2026）、FrontierRSI v1.1（Abundant AI, 2026）、Posttrain Bench v1.2（Rank et al., 2026）和 RSI-Infra Bench（researchBoost-Agent Team, 2026）。
- **计算机使用。** OSWorld v2.1（Yuan et al., 2026）。
- **电路工程。** Analog Design Bench（Analog Design Bench Team, 2026）和 Razavi-Bench（Zhang et al., 2026c）。
- **金融与商业。** Finance Agent v2（Bigeard et al., 2025）、Frontier Finance（Zhang et al., 2026b）、Banker Tool Bench（Lau et al., 2026）、EMB（Vals AI, 2026a）、Tax Agent Bench（Vals AI, 2026b）和 YC-Bench（He et al., 2026）；其中 YC-Bench 报告以美元计的净资产。

</div>
</div>
<div class="bilingual-pair" id="S213">
<div class="bilingual-meta"><span class="bilingual-source">p.54 · S213</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We additionally report results from three third-party arenas: Code Arena (WebDev Overall) (Arena Team, 2025), DesignArena (HTML) (Design Arena Team, 2026), and Agent Arena (Arena Team, 2026). Ratings are based on human votes before the report publish.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们另外报告三个第三方竞技场的结果：Code Arena（WebDev Overall）（Arena Team, 2025）、DesignArena（HTML）（Design Arena Team, 2026）和 Agent Arena（Arena Team, 2026）。评分基于报告发布前的人工投票。

</div>
</div>
<div class="bilingual-pair" id="S214">
<div class="bilingual-meta"><span class="bilingual-source">p.55 · S214</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Our default sampling configuration uses a temperature of 1.0 and a top-$p$ of 0.95. M4 results in the main evaluation table are reported at Max reasoning effort.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们的默认采样配置使用温度 1.0 和 top-$p$ 0.95。主评估表中的 M4 结果均在 Max 推理强度下报告。

</div>
</div>
<div class="bilingual-pair" id="S215">
<div class="bilingual-meta"><span class="bilingual-source">p.56 · S215</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Task-based results include internally conducted evaluations, evaluations performed by third-party providers, and publicly reported leaderboard or vendor scores. Benchmark-specific harnesses, scoring and aggregation procedures, result sources, and known differences in evaluation protocols are documented in Appendix B.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

基于任务的结果包括内部执行的评估、第三方提供方执行的评估，以及公开报告的榜单或厂商分数。各基准使用的框架、打分与聚合流程、结果来源，以及评估协议中的已知差异，记录在附录 B 中。

</div>
</div>
<div class="paper-table" id="T002">
<div class="paper-table-head"><span class="paper-table-title">表 2：五个能力领域的基准结果</span><span class="paper-table-source">p.55 · 表注</span></div>
<div class="paper-media paper-media-wide"><img src="/images/papers/minimax-m4/tables/table-02.png" alt="表 2" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Table 2 | Benchmark results across five capability domains.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>表 2：五个能力领域的基准结果。</p>
</div>
</div>


#### 6.5.2 评估结果

<div class="bilingual-pair" id="S216">
<div class="bilingual-meta"><span class="bilingual-source">p.56 · S216</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Table 2 summarizes MiniMax-M4's performance across five capability areas. MiniMax-M4 achieves the highest reported score among the compared open-weight models on 27 of the 30 benchmarks, demonstrating broad strength across agentic tasks and specialized professional domains.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

表 2 汇总了 MiniMax-M4 在五个能力领域的表现。在 30 个基准中，MiniMax-M4 在 27 个上取得所比较开放权重模型中的最高报告分数，展现出在智能体任务和专门专业领域的广泛实力。

</div>
</div>
<div class="bilingual-pair" id="S217">
<div class="bilingual-meta"><span class="bilingual-source">p.56 · S217</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Agentic Coding. MiniMax-M4 leads the open-weight comparison on 10 of the 11 agentic coding benchmarks. It scores 33.0 on FrontierCode-AA 2.0, 44.0 on SWE-Marathon v1.2, and 40.0 on ProgramBench, exceeding the next-best open-weight results by 4.8, 4.8, and 8.5 points, respectively. This strength extends to web development, where it achieves scores of 1725.0 on Code Arena (WebDev Overall) and 1440.0 on DesignArena (HTML). On the latter, its score is close to Claude Opus 5.5 (1445.0) and Gemini 4 Neon (1437.0).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**智能体编程。** MiniMax-M4 在 11 个智能体编程基准中的 10 个上领先开放权重模型。它在 FrontierCode-AA 2.0 上得 33.0 分，在 SWE-Marathon v1.2 上得 44.0 分，在 ProgramBench 上得 40.0 分，分别比次优开放权重结果高 4.8、4.8 和 8.5 分。这一优势也延伸到 Web 开发：它在 Code Arena（WebDev Overall）上得 1725.0 分，在 DesignArena（HTML）上得 1440.0 分；后者接近 Claude Opus 5.5（1445.0）和 Gemini 4 Neon（1437.0）。

</div>
</div>
<div class="bilingual-pair" id="S218">
<div class="bilingual-meta"><span class="bilingual-source">p.56 · S218</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Research and Systems Engineering. MiniMax-M4 obtains the highest open-weight scores on five of the six evaluations in this category. The largest margins are on FrontierCS 2 (FCI) and RSI-Infra Bench, where its scores of 46.6 and 22.5 exceed the next-best open-weight results by 12.6 and 8.3 points, respectively. It also leads the open-weight comparison on Terminal Bench Science (42.9), FrontierRSI v1.1 (15.8), and Posttrain Bench v1.2 (38.2). On PMPP-Hard, it scores 85.5, close to the best reported result of 86.9.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**研究与系统工程。** MiniMax-M4 在该类别六项评估中的五项上取得最高开放权重分数。优势最大的是 FrontierCS 2（FCI）和 RSI-Infra Bench：其 46.6 和 22.5 分分别比次优开放权重结果高 12.6 和 8.3 分。它还在 Terminal Bench Science（42.9）、FrontierRSI v1.1（15.8）和 Posttrain Bench v1.2（38.2）上领先开放权重比较。在 PMPP-Hard 上得 85.5 分，接近最佳报告结果 86.9。

</div>
</div>
<div class="bilingual-pair" id="S219">
<div class="bilingual-meta"><span class="bilingual-source">p.56 · S219</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

General Agent Capabilities. MiniMax-M4 ranks first among the compared open-weight models on Agent Arena (1194.0), Vals Index v2.2 (61.7), and OSWorld v2.1 (80.0). Its OSWorld result is 1.8 points below Claude Opus 5.5, indicating competitive performance on this computer-use evaluation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**通用智能体能力。** MiniMax-M4 在 Agent Arena（1194.0）、Vals Index v2.2（61.7）和 OSWorld v2.1（80.0）上在所比较开放权重模型中排名第一。其 OSWorld 结果比 Claude Opus 5.5 低 1.8 分，说明在这一计算机使用评估上具有竞争力。

</div>
</div>
<div class="bilingual-pair" id="S220">
<div class="bilingual-meta"><span class="bilingual-source">p.57 · S220</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Circuit Engineering. MiniMax-M4 achieves the highest open-weight scores on both Analog Design Bench (88.7) and Razavi-Bench (94.3). On Razavi-Bench, it exceeds Kimi K3.1 Pro by 9.5 points and GPT-6.2 Sol by 1.6 points, while remaining within 3.4 points of the best reported result, Claude Opus 5.5's 97.7.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**电路工程。** MiniMax-M4 在 Analog Design Bench（88.7）和 Razavi-Bench（94.3）上都取得最高开放权重分数。在 Razavi-Bench 上，它比 Kimi K3.1 Pro 高 9.5 分、比 GPT-6.2 Sol 高 1.6 分，同时与最佳报告结果 Claude Opus 5.5 的 97.7 分相差 3.4 分以内。

</div>
</div>
<div class="bilingual-pair" id="S221">
<div class="bilingual-meta"><span class="bilingual-source">p.57 · S221</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Finance and Business. MiniMax-M4 leads the open-weight comparison on all seven finance and business benchmarks. On Frontier Finance, it scores 64.1, exceeding DeepSeek-V4.1-Flash-1017 (57.4), Claude Opus 5.5 (57.2), and GPT-6.2 Sol (47.0), and remaining within 2.5 points of Gemini 4 Neon (66.6). Its scores of 66.7 on Finance Agent v2 and 75.5 on Banker Tool Bench are also close to the strongest reported proprietary results of 69.5 and 79.0, respectively. On YC-Bench, MiniMax-M4 achieves a reported net worth of USD 2.9 million, matching Claude Opus 5.5 at the displayed precision and exceeding all compared open-weight models.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**金融与商业。** MiniMax-M4 在全部七个金融与商业基准上领先开放权重比较。在 Frontier Finance 上得 64.1 分，超过 DeepSeek-V4.1-Flash-1017（57.4）、Claude Opus 5.5（57.2）和 GPT-6.2 Sol（47.0），并与 Gemini 4 Neon（66.6）相差 2.5 分以内。它在 Finance Agent v2 上得 66.7 分、在 Banker Tool Bench 上得 75.5 分，也分别接近最强闭源报告结果 69.5 和 79.0。在 YC-Bench 上，MiniMax-M4 报告净资产 290 万美元，在显示精度内与 Claude Opus 5.5 持平，并超过所有比较的开放权重模型。

</div>
</div>
<div class="bilingual-pair" id="S222">
<div class="bilingual-meta"><span class="bilingual-source">p.57 · S222</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Performance across Reasoning Effort Levels. MiniMax-M4 supports five reasoning effort levels: low, medium, high, xhigh, and max. As shown in Figure 28, both scores and output tokens per trajectory increase monotonically with effort on Code++ (Internal), OSWorld v2.1, and Frontier Finance. Moving from low to max improves scores by 18.3, 10.6, and 7.4 percentage points, respectively, using approximately 1.5×, 1.9×, and 5.7× as many output tokens. These settings allow users to balance token usage against task performance, with the cost of additional gains varying across workloads.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**跨推理强度的表现。** MiniMax-M4 支持五个推理强度级别：low、medium、high、xhigh 和 max。如图 28 所示，在 Code++（Internal）、OSWorld v2.1 和 Frontier Finance 上，分数与每条轨迹的输出 token 都随强度单调上升。从 low 提升到 max，分数分别提高 18.3、10.6 和 7.4 个百分点，输出 token 分别约为 1.5×、1.9× 和 5.7×。这些设置让用户在 token 用量与任务性能之间权衡，而额外收益的成本因负载而异。

</div>
</div>
<figure class="paper-figure" id="F028">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 28：在 Code++（内部）、OSWorld V2.1 和 Frontier Finance 上，五个推理强度级别（low、medium、high、xhigh、max）的分数与输出长度关系</span><span class="paper-figure-source">p.56 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-28.png" alt="图 28" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 28 | Score versus output length across the five reasoning effort levels (low, medium, high, xhigh, and max) on Code++ (internal), OSWorld V2.1, and Frontier Finance. Each effort level occupies a distinct operating point: on all three benchmarks, both output length and score increase monotonically from low to max, so higher levels consistently spend more tokens and achieve higher scores. Moving from low to max improves the score by 18.3, 10.6, and 7.4 points at 1.5×, 1.9×, and 5.7× the output tokens, respectively, allowing users to trade inference compute for performance in predictable steps.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 28：在 Code++（内部）、OSWorld V2.1 和 Frontier Finance 上，五个推理强度级别（low、medium、high、xhigh、max）的分数与输出长度关系。每个推理强度占据不同的工作点：在三个基准上，输出长度与分数都从 low 到 max 单调上升，因此更高级别持续消耗更多 token 并获得更高分数。从 low 到 max，分数分别提高 18.3、10.6 和 7.4 分，输出 token 分别约为 1.5×、1.9× 和 5.7×，让用户能以可预测的步长用推理算力换取性能。</p>
</div>
</figure>


### 6.6. Performance on Real-World Tasks（真实世界任务表现）

#### 6.6.1 构建带真实世界参照的复合设计任务

<div class="bilingual-pair" id="S223">
<div class="bilingual-meta"><span class="bilingual-source">p.57 · S223</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Code gives a single foundation model a common interface to tools for modeling geometry, simulating motion, and rendering scenes. Through these tools, the model can build digital artifacts that capture measurable features of the physical world, from the shape of a landscape to the motion of a mechanism. We examine how MiniMax-M4 uses this interface for 3D modeling, Game, and Code2Video.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

代码为单一基础模型提供了通往几何建模、运动仿真和场景渲染工具的统一接口。借助这些工具，模型可以构建数字产物，捕捉物理世界中可度量的特征——从地貌形状到机构运动。我们考察 MiniMax-M4 如何把这一接口用于三维建模、游戏和 Code2Video。

</div>
</div>
<div class="bilingual-pair" id="S224">
<div class="bilingual-meta"><span class="bilingual-source">p.57 · S224</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Two priorities guide our task design. First, we ground tasks in real-world references so that specific properties of the output can be checked directly. Second, we construct composite tasks in which later stages depend on results produced with other tools. These dependencies let us examine whether the model carries data and constraints reliably through a long workflow.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

任务设计遵循两个优先事项。第一，把任务锚定在真实世界参照上，使输出的具体属性可以被直接检查。第二，构建复合任务，让后续阶段依赖其他工具产生的结果。这些依赖关系使我们能够考察模型能否在长工作流中可靠地携带数据与约束。

</div>
</div>
<div class="bilingual-pair" id="S225">
<div class="bilingual-meta"><span class="bilingual-source">p.57 · S225</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Real-world references. When constructing a task, we identify an observable property in the reference and specify how the finished artifact should expose it. For a ski route, elevations exported from the game can be compared with survey data at the same coordinates. For a Jacquard loom, advancing the model one card at a time lets a reader check how the perforations select the hooks, following the mechanism described in the manual.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**真实世界参照。** 构建任务时，我们在参照物中识别一个可观测属性，并规定完成后的产物应如何呈现它。对于滑雪路线，可以把游戏导出的高程与同一坐标的测量数据比较。对于提花织机，逐张推进打孔卡可以让读者检查孔洞如何选择提综钩，从而对照手册描述的机构。

</div>
</div>
<div class="bilingual-pair" id="S226">
<div class="bilingual-meta"><span class="bilingual-source">p.57 · S226</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Composite production tasks. We connect production stages by requiring them to share intermediate results. In the railway bogie film, for example, the same simulation drives the suspension animation in Blender and supplies the displacement curves overlaid during compositing. When the film cuts to a close-up or switches to slow motion, the spring position and the plotted displacement must still correspond to the same instant in the simulation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**复合生产任务。** 我们通过要求各生产阶段共享中间结果来连接它们。例如，在铁路转向架影片中，同一个仿真既驱动 Blender 中的悬挂动画，又提供合成时叠加的位移曲线。当影片切到特写或慢动作时，弹簧位置与绘制的位移仍必须对应仿真中的同一时刻。

#### 6.6.1.1 三维建模

</div>
</div>
<div class="bilingual-pair" id="S227">
<div class="bilingual-meta"><span class="bilingual-source">p.57 · S227</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Masonry arch. MiniMax-M4 modeled a stone arch in Blender using two dimensions from a construction manual (Grigoletto and Hollevoet, 2013, Sec. 2.6): a span of 5 m and a keystone 0.38 m thick. The animation shows the stones resting on timber centering during assembly, the keystone closing the ring, and the completed arch after the centering is removed (Figure 29A–C).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**砌体拱。** MiniMax-M4 在 Blender 中依据施工手册（Grigoletto and Hollevoet, 2013, 第 2.6 节）的两个尺寸建模了一座石拱：跨度 5 米，拱顶石厚 0.38 米。动画展示了砌筑时石块搁在木制拱架上、拱顶石合龙，以及拆除拱架后完成的拱（图 29A–C）。

</div>
</div>
<div class="bilingual-pair" id="S228">
<div class="bilingual-meta"><span class="bilingual-source">p.58 · S228</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Jacquard handloom. MiniMax-M4 built an interactive model of the 200-hook Jacquard mechanism described by Posselt (1888). A sequence of 80 punched cards, generated for the demonstration, drives both the hook motion and the weave. Stepping through the cards in the browser shows how the holes in each card determine which warp threads pass over the weft (Figure 29D–F).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**提花手织机。** MiniMax-M4 依据 Posselt（1888）的描述，构建了 200 钩提花机构的交互式模型。为演示生成的 80 张打孔卡序列同时驱动提综钩运动和织造。在浏览器中逐张翻阅卡片，可以看到每张卡上的孔如何决定哪些经线从纬线之上通过（图 29D–F）。

</div>
</div>
<figure class="paper-figure" id="F029">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 29：石拱与提花织机</span><span class="paper-figure-source">p.58 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-29.png" alt="图 29" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 29 | Stone arch and Jacquard loom. The film frames show timber support before closure, the crown joint, and the opening after support removal (A–C). The browser views show the loom, the card that selects the warp threads, and the resulting interlacing (D–F).</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 29：石拱与提花织机。影片帧展示合龙前的木制拱架、拱顶接缝，以及拆除支撑后的开口（A–C）。浏览器视图展示织机、选择经线的打孔卡，以及由此形成的交织（D–F）。</p>
</div>
</figure>


#### 6.6.1.2 游戏

<div class="bilingual-pair" id="S229">
<div class="bilingual-meta"><span class="bilingual-source">p.58 · S229</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Grey Tide. MiniMax-M4 built a first-person shooter set in a container port (Figure 30A–B). For closed containers, the game sizes both the visible meshes and the collision boxes using published exterior lengths of 6.058 m for the 20-foot units and 12.192 m for the 40-foot units (German Insurance Association, n.d.). A scripted playthrough disabled all three relays and reached the extraction point.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**Grey Tide。** MiniMax-M4 构建了一个以集装箱港口为背景的第一人称射击游戏（图 30A–B）。对于封闭集装箱，游戏使用公开的外部尺寸来确定可见网格和碰撞盒：20 英尺箱 6.058 米，40 英尺箱 12.192 米（German Insurance Association, n.d.）。一次脚本化通关流程关闭了三个继电器并抵达撤离点。

</div>
</div>
<div class="bilingual-pair" id="S230">
<div class="bilingual-meta"><span class="bilingual-source">p.58 · S230</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Mont Blanc ski simulator. MiniMax-M4 used IGN lidar data for the ski slopes and Copernicus elevation data for the surrounding mountains (European Space Agency, n.d.; IGN, n.d.). The simulator renders the slopes from a 10 m grid and uses the local gradient to compute downhill acceleration (Figure 30C–D). We compared the game's exported elevations with the 4 m IGN-derived source grid at 2,002 points along the Vallée Blanche route. The median absolute difference was 0.30 m and the maximum was 14.1 m (Figure 30E).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**勃朗峰滑雪模拟器。** MiniMax-M4 使用 IGN 的激光雷达数据构建雪道，并使用 Copernicus 高程数据构建周围山脉（European Space Agency, n.d.; IGN, n.d.）。模拟器以 10 米网格渲染雪道，并用局部梯度计算下坡加速度（图 30C–D）。我们沿 Vallée Blanche 路线在 2,002 个点上比较游戏导出的高程与 4 米 IGN 源网格：绝对差中位数为 0.30 米，最大值为 14.1 米（图 30E）。

</div>
</div>
<figure class="paper-figure" id="F030">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 30：Grey Tide 的码头与仓库（A–B）</span><span class="paper-figure-source">p.59 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-30.png" alt="图 30" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 30 | Grey Tide's quay and warehouse (A–B). The ski route on survey contours and in the game (C–D). Elevation profiles and residuals at matching route positions (E).</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 30：Grey Tide 的码头与仓库（A–B）。测量等高线与游戏中的滑雪路线（C–D）。匹配路线位置上的高程剖面与残差（E）。</p>
</div>
</figure>


#### 6.6.1.3 Code2Video

<div class="bilingual-pair" id="S231">
<div class="bilingual-meta"><span class="bilingual-source">p.59 · S231</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

A continuous flight over Marina Bay. MiniMax-M4 used OpenStreetMap building footprints and shoreline data to reconstruct Singapore's Marina Bay waterfront. The browser renderers and Blender Cycles follow the same camera path through seven visual styles in a 75-second flight (Figure 31A–B). At 29.83 s, the roofline of Marina Bay Sands stays continuous across the wipe from Canvas polygons to CSS 3D (Figure 31C).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**飞越滨海湾。** MiniMax-M4 使用 OpenStreetMap 的建筑轮廓和海岸线数据重建了新加坡滨海湾水岸。浏览器渲染器与 Blender Cycles 沿同一相机路径，在 75 秒的飞行中穿越七种视觉风格（图 31A–B）。在第 29.83 秒，从 Canvas 多边形到 CSS 3D 的转场过程中，滨海湾金沙酒店的屋顶线保持连续（图 31C）。

</div>
</div>
<div class="bilingual-pair" id="S232">
<div class="bilingual-meta"><span class="bilingual-source">p.59 · S232</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Railway bogie suspension. MiniMax-M4 modeled the primary coil springs that connect the axle boxes to the frame of a three-axle bogie (The Engineering Blog, 2020). A single simulation supplies the wheelset positions for the Blender animation and the spring deflections for the overlaid plots. At one-eighth playback speed, the three traces respond in sequence as the axles cross the rail joint (Figure 31D–F).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**铁路转向架悬挂。** MiniMax-M4 建模了连接轴箱与三轴转向架架体的主螺旋弹簧（The Engineering Blog, 2020）。同一个仿真既为 Blender 动画提供轮对位置，又为叠加图表提供弹簧挠度。在以八分之一速度播放时，三条曲线随着车轴依次通过钢轨接缝而依次响应（图 31D–F）。

</div>
</div>
<figure class="paper-figure" id="F031">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 31：Cycles 最终画面中的滨海湾（A）、工作地图上的滨海湾（B），以及 Canvas 到 CSS 转场中的滨海湾（C）</span><span class="paper-figure-source">p.60 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/minimax-m4/figures/fig-31.png" alt="图 31" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 31 | Marina Bay in the Cycles finale (A), on the working map (B), and across the Canvas-to-CSS wipe (C). Map data © OpenStreetMap contributors. In the bogie film, the spring traces accompany the three axles crossing the joint (D). Close-ups show the leading wheel at the joint (E) and on the curve (F).</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 31：Cycles 最终画面中的滨海湾（A）、工作地图上的滨海湾（B），以及 Canvas 到 CSS 转场中的滨海湾（C）。地图数据 © OpenStreetMap 贡献者。在转向架影片中，弹簧轨迹伴随三根车轴通过接缝（D）。特写展示通过接缝时的前轮（E）和曲线上的前轮（F）。</p>
</div>
</figure>


#### 6.6.2 自动化密码分析

<div class="bilingual-pair" id="S233">
<div class="bilingual-meta"><span class="bilingual-source">p.60 · S233</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Cryptanalysis is a rigorous test of long-horizon reasoning, mathematics, and code execution: a theoretical insight only matters if it translates into an end-to-end exploit that recovers a key, forges a ciphertext, or produces a collision. We evaluated M4 across three cryptanalytic settings:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

密码分析是对长程推理、数学和代码执行的严格检验：理论洞见只有转化为端到端利用——恢复密钥、伪造密文或制造碰撞——才有意义。我们在三类密码分析设置下评估了 M4：

</div>
</div>
<div class="bilingual-pair" id="S234">
<div class="bilingual-meta"><span class="bilingual-source">p.60 · S234</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Peer-reviewed schemes:** M4 uncovered a structural flaw in the CAESAR winner COLM0 (Andreeva et al., 2024), enabling a nonce-respecting forgery in only two encryption queries. On the post-quantum signature SBCVOLE (Huth and Joux, 2026), it exploited a compression weakness to extract the full secret key from a single signature in 0.06 s across all six parameter sets. For the NSA block cipher ARADI (Greene et al., 2024), the model leveraged structure in the public constants to extend practical single-core key recovery from 5 to 8 rounds (2.4–16.0 s) and theoretical integral attacks to 9–12 rounds.
- **Past NIST candidates:** The model produced the first practical collisions on SHA-3 candidates Waterfall (Hattersley, 2008) (0.045 s) and full-round Blender-256 (Bradbury, 2008) (0.73 s). Turning to post-quantum KEMs, M4 first patched memory-corruption bugs in the LOCKER reference implementation (Aragon et al., 2017) to run its experiments, then compressed the attack's linear system from 42 PB to 58 MB, breaking all nine parameter sets in under 2 s. It similarly recovered an equivalent secret key for ROLLO-I-128 (Aguilar Melchor et al., 2019a) in 5.97 s, and autonomously discovered and exploited over a dozen previously unknown vulnerabilities across ten other candidates (Aguilar Melchor et al., 2019b; Andreeva et al., 2019; Baldi et al., 2017; Dobraunig et al., 2019; Iwata et al., 2019; Lu et al., 2019; Penazzi and Montes, 2019; Plantard et al., 2017; Yamada et al., 2017; Zhao et al., 2017).
- **Cryptographic challenges and open problems:** On the TII McEliece challenges (Technology Innovation Institute, 2023), M4 reduced the underlying algebraic system by up to 6.59×, solving 94 Track-2 instances (55 previously unbroken) at 6,180×–43,400× the speed of prior records (Bardet et al., 2026; Saarinen, 2026; Weis, 2026). On HAWK (Bos et al., 2025; Ducas et al., 2022), its algorithmic optimizations lowered attack complexity by 9.3–23.8 bits across all parameter sets and recovered a challenge key in 30.9 min on a single core (690× speedup). Beyond cryptanalysis, M4 disproved two of Tokareva's conjectures on Boolean bent functions (Tokareva, 2014, 2016), formalizing the counterexamples in Lean 4 (Feng et al., 2026).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **同行评审方案：** M4 在 CAESAR 获胜方案 COLM0（Andreeva et al., 2024）中发现了一个结构性缺陷，仅用两次加密查询就实现了尊重 nonce 的伪造。对于后量子签名 SBCVOLE（Huth and Joux, 2026），它利用压缩弱点，在全部六个参数集上都能于 0.06 秒内从单个签名中提取完整密钥。对于 NSA 分组密码 ARADI（Greene et al., 2024），模型利用公开常数中的结构，把实际单核密钥恢复从 5 轮扩展到 8 轮（2.4–16.0 秒），并把理论积分攻击扩展到 9–12 轮。
- **往届 NIST 候选方案：** 模型在 SHA-3 候选方案 Waterfall（Hattersley, 2008）上生成了首个实际碰撞（0.045 秒），并在全轮 Blender-256（Bradbury, 2008）上生成碰撞（0.73 秒）。在后量子 KEM 方面，M4 先修补 LOCKER 参考实现（Aragon et al., 2017）中的内存破坏漏洞以运行实验，然后把攻击的线性系统从 42 PB 压缩到 58 MB，在 2 秒内攻破全部九个参数集。它同样在 5.97 秒内恢复了 ROLLO-I-128（Aguilar Melchor et al., 2019a）的等价密钥，并在另外十个候选方案上自主发现并利用了十余个此前未知的漏洞（Aguilar Melchor et al., 2019b; Andreeva et al., 2019; Baldi et al., 2017; Dobraunig et al., 2019; Iwata et al., 2019; Lu et al., 2019; Penazzi and Montes, 2019; Plantard et al., 2017; Yamada et al., 2017; Zhao et al., 2017）。
- **密码学挑战与开放问题：** 在 TII McEliece 挑战（Technology Innovation Institute, 2023）中，M4 把底层代数系统最多缩小 6.59×，以此前记录 6,180×–43,400× 的速度解出 94 个 Track-2 实例（其中 55 个此前未被攻破）（Bardet et al., 2026; Saarinen, 2026; Weis, 2026）。在 HAWK（Bos et al., 2025; Ducas et al., 2022）上，其算法优化在全部参数集上把攻击复杂度降低 9.3–23.8 bit，并在单核上于 30.9 分钟内恢复挑战密钥（690× 加速）。除密码分析外，M4 还否证了 Tokareva 关于布尔 bent 函数的两个猜想（Tokareva, 2014, 2016），并在 Lean 4 中形式化了反例（Feng et al., 2026）。

</div>
</div>
<div class="bilingual-pair" id="S235">
<div class="bilingual-meta"><span class="bilingual-source">p.61 · S235</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Scope and responsible disclosure. None of these findings affect standardized or production cryptography. All targets are unstandardized submissions, round-reduced variants, or public challenges. We notified the respective authors prior to publication and released our verification scripts and artifacts at https://github.com/MiniMax-AI/Research.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**范围与负责任披露。** 这些发现均不影响已标准化或生产环境中的密码学。所有目标都是未标准化提交、轮数缩减变体或公开挑战。我们在发表前通知了各自作者，并在 https://github.com/MiniMax-AI/Research 发布了验证脚本与产物。

#### 6.6.3 真实仓库审计与风险收敛

</div>
</div>
<div class="bilingual-pair" id="S236">
<div class="bilingual-meta"><span class="bilingual-source">p.61 · S236</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Standard vulnerability benchmarks typically evaluate whether a model can spot a specific bug. Production security, by contrast, requires risk convergence: systematically auditing an entire repository to identify and patch as many vulnerabilities as possible without overwhelming maintainers with false positives.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

标准漏洞基准通常评估模型能否发现某个特定 bug。相反，生产安全要求风险收敛：系统性地审计整个仓库，尽可能识别并修补漏洞，同时不因假阳性淹没维护者。

</div>
</div>
<div class="bilingual-pair" id="S237">
<div class="bilingual-meta"><span class="bilingual-source">p.61 · S237</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To evaluate this aspect, we curated an end-to-end auditing benchmark spanning 10 production open-source repositories across six language ecosystems: rdesktop, proftpd, net-snmp, httpd, and 7zip (C/C++); grafana (Go/TypeScript); roundcubemail (PHP); django (Python); rails (Ruby); and spring-ai (Java). We initially seeded the benchmark with 198 historical CVEs tied to specific commit snapshots. During pilot runs, however, models repeatedly surfaced genuine, previously undocumented vulnerabilities that naive scoring would penalize as false positives. To establish a rigorous ground truth, we executed an exhaustive 24-pass sweep per repository (8 passes each across DeepSeek-V4.1-Flash, GLM-5.3, and MiniMax M3.1 Flash) and manually triaged every candidate report—confirming 358 previously undocumented vulnerabilities and expanding our ground truth to 556 verified flaws.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为评估这一方面，我们构建了一个端到端审计基准，覆盖六个语言生态中的 10 个生产级开源仓库：rdesktop、proftpd、net-snmp、httpd 和 7zip（C/C++）；grafana（Go/TypeScript）；roundcubemail（PHP）；django（Python）；rails（Ruby）；以及 spring-ai（Java）。基准最初以 198 个与特定提交快照绑定的历史 CVE 作为种子。然而在试点运行中，模型反复暴露出真实的、此前未记录的漏洞，而朴素打分会把它们当作假阳性惩罚。为建立严格真值，我们对每个仓库执行了 24 轮穷举扫描（DeepSeek-V4.1-Flash、GLM-5.3 和 MiniMax M3.1 Flash 各 8 轮），并人工分诊每份候选报告——确认了 358 个此前未记录的漏洞，把真值扩展到 556 个已验证缺陷。

</div>
</div>
<div class="bilingual-pair" id="S238">
<div class="bilingual-meta"><span class="bilingual-source">p.61 · S238</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Evaluation and Results. We evaluated M4 inside the standard Claude Code harness using a minimal, unguided prompt instructing the agent to audit the repository and patch any vulnerabilities it discovered. To reflect real-world triage economics—where missing a critical vulnerability is costlier than reviewing a plausible alert, yet noise must remain bounded—we use the $F_2$-score (weighting recall twice as heavily as precision) as our primary metric. Across all 556 ground-truth vulnerabilities, M4 autonomously locates and patches over 48.2% in a single unguided run (Pass@1) with an $F_2$-score of 52.4%, scaling to over 70.9% across three independent runs (Pass@3).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**评估与结果。** 我们在标准 Claude Code 框架内评估 M4，使用最小化、无引导的提示，指示智能体审计仓库并修补其发现的任何漏洞。为反映真实世界的分诊经济学——漏掉关键漏洞的代价高于审查一个看似合理的告警，但噪声又必须有界——我们使用 $F_2$ 分数（召回权重是精确率的两倍）作为主要指标。在全部 556 个真值漏洞上，M4 在单次无引导运行（Pass@1）中自主定位并修补超过 48.2%，$F_2$ 分数为 52.4%；三次独立运行（Pass@3）扩展到超过 70.9%。

#### 6.6.4 真实世界金融

</div>
</div>
<div class="bilingual-pair" id="S239">
<div class="bilingual-meta"><span class="bilingual-source">p.62 · S239</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Real-world finance and insurance practice requires turning thousands to tens of thousands of pages of raw filings and transaction ledgers into decision-ready models, diligence reports, and committee materials. Equipped with code execution and document tooling, M4 executes these engagements end to end—decomposing multi-stage objectives, authoring custom parsing and modeling scripts, embedding dynamic reconciliation checks, and grounding key figures in primary sources. To evaluate this capability under institutional standards, we introduce Finance-Last-Exam, an end-to-end financial deliverable benchmark co-developed with frontline experts at leading financial institutions across core high-value functions—private equity, investment banking, secondary-market funds, management consulting, and insurance and actuarial science—spanning both Greater China and global markets. Tasks pair realistic practitioner dispatches with uncurated data rooms retaining real-world version conflicts, definitional discrepancies, and noise; deliverables are verified via independent formula recalculation and practitioner-co-written rubrics covering financial accuracy, cross-statement reconciliation, and analytical completeness.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

真实世界的金融与保险实务，需要把数千到数万页的原始申报文件和交易台账转化为可决策的模型、尽职调查报告和委员会材料。凭借代码执行与文档工具，M4 能端到端执行这些工作——分解多阶段目标、编写自定义解析与建模脚本、嵌入动态对账检查，并把关键数字锚定在一手来源上。为在机构标准下评估这一能力，我们推出 Finance-Last-Exam——一个端到端金融交付物基准，与领先金融机构的一线专家共同开发，覆盖核心高价值职能：私募股权、投资银行、二级市场基金、管理咨询，以及保险与精算；范围涵盖大中华区和全球市场。任务把逼真的从业者指令与未经整理的数据室配对，保留真实世界的版本冲突、定义差异和噪声；交付物通过独立公式重算和从业者共同编写的评分规则验证，覆盖财务准确性、跨表对账和分析完整性。

</div>
</div>
<div class="bilingual-pair" id="S240">
<div class="bilingual-meta"><span class="bilingual-source">p.62 · S240</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

LBO Modeling and Investment Committee Deliverables. On a 116-file, 7,877-page data room spanning regulatory filings, deal materials, broker research, and industry data, M4 completed a single autonomous run (158 model calls, 164 tool calls) to deliver a three-statement LBO model alongside an assumptions memo. The workbook spans 1,078 rows and 3,846 live formulas (957 cross-sheet links) covering historical financials, operating projections, multi-tranche debt paydown, exit valuation, and return sensitivities. Independent recalculation confirmed zero formula errors across all 3,846 formulas, while ten self-constructed integrity checks—covering balance-sheet balancing, cash reconciliation, sources and uses, and the exit value bridge—all reconciled cleanly; without detailed specifications, M4 autonomously applied institutional conventions with full dynamic scenario recalculation. On a second assignment over the same data room, M4 completed a single autonomous run (189 model calls, 193 tool calls) to produce a high-density investment committee company profile with six native editable charts, eight financial and peer-comparison tables, and a formula-driven supporting workbook—completing both deliverables in under two hours, work that could require several working days from a seasoned practitioner.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**LBO 建模与投资委员会交付物。** 在一个包含 116 个文件、7,877 页的数据室中（涵盖监管申报、交易材料、券商研究和行业数据），M4 完成了一次自主运行（158 次模型调用、164 次工具调用），交付三表 LBO 模型和假设备忘录。工作簿包含 1,078 行、3,846 个活公式（957 个跨表链接），覆盖历史财务、经营预测、多档债务偿还、退出估值和回报敏感性。独立重算确认全部 3,846 个公式零错误；十项自建完整性检查——覆盖资产负债表平衡、现金对账、资金来源与用途、退出价值桥——全部干净对账；在没有详细规格的情况下，M4 自主应用机构惯例，并完成完整的动态情景重算。在同一数据室的第二项任务中，M4 完成了一次自主运行（189 次模型调用、193 次工具调用），产出高密度投资委员会公司概况，包含六张原生可编辑图表、八张财务与同业比较表，以及公式驱动的支持工作簿——两项交付物均在两小时内完成，而资深从业者可能需要数个工作日。

</div>
</div>
<div class="bilingual-pair" id="S241">
<div class="bilingual-meta"><span class="bilingual-source">p.62 · S241</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Large-Scale Due Diligence and Detail Recovery. In an IPO due diligence assignment over a 150-file, 11,464-page data room (spanning IPO filings, inquiry responses, peer disclosures, and broker research) containing an earlier draft prospectus and an error-bearing secondary summary table, M4 delivered in under an hour a 45-page, 12-section analytical report with 51 data tables—work that could require several working days from a deal team. M4 reconciled conflicting workspace records and anchored key offering terms, valuation metrics, and ownership structure to primary official filings. In a separate take-private diligence across a 587-file, 6,242-page workspace combining exchange announcements, shareholding disclosures, periodic reports, and broker research, M4 completed a run in under half an hour (121 model calls, 127 tool calls) to build a multi-sheet, dynamically linked shareholder-cost and offer-scenario workbook with zero recalculation errors, uncovering and incorporating a scattered, low-percentage related-party holding material to the independent-shareholder vote analysis.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**大规模尽职调查与细节恢复。** 在一个包含 150 个文件、11,464 页的 IPO 尽职调查数据室中（涵盖 IPO 申报、问询回复、同业披露和券商研究），其中包含一版早期招股书草稿和一份带错误的次级汇总表，M4 在一小时内交付了一份 45 页、12 节、含 51 张数据表的分析报告——交易团队可能需要数个工作日。M4 对冲突的工作区记录做了对账，并把关键发行条款、估值指标和股权结构锚定到官方一手申报文件。在另一项涉及 587 个文件、6,242 页工作区的私有化尽职调查中（结合交易所公告、持股披露、定期报告和券商研究），M4 在半小时内完成一次运行（121 次模型调用、127 次工具调用），构建了多工作表、动态链接的股东成本与要约情景工作簿，重算零错误，并发现了一个分散、低比例的关联方持股，将其纳入独立股东投票分析。

</div>
</div>
<div class="bilingual-pair" id="S242">
<div class="bilingual-meta"><span class="bilingual-source">p.62 · S242</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Full-Cycle Actuarial Reserving and Ratemaking. From a 621,255-row workspace for a CAD 485.5M Canadian commercial auto portfolio mixing valid ledgers with broken extracts, repeated installment premiums, and running reserve snapshots, M4 completed a single ∼3-hour autonomous run (177 model calls, 179 tool calls) to deliver a reconciled 12-file Pricing Committee package passing all deterministic verification checks—work that could require one to two weeks from an actuarial analyst. Centered on a 25-sheet, 557,450-row Excel workbook with 20,815 live formulas (10,300 cross-sheet links) alongside a PowerPoint deck, Word memo, diagnostic reports, and CSV schedules, M4 linked 376,450 canonical source rows to 69-month development triangles, a strictly causal 2024 backtest, 131,645 vehicle mileage records, and a live sensitivity table with zero formula or OOXML errors. It discarded 244,805 decoy rows, deduplicated 49,559 installment rows to match CAD 430.7M of earned premium within 0.05% (avoiding 3.9× inflation), separated reserve snapshots from paid increments across 195,246 claim rows, removed 1,785 pre-cutoff orphan claims, applied mid-year parallelogram rate splits, and rejected a decoy 10.0% schedule to compute the true 10.47% policy-weighted broker commission.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**全周期精算准备金与费率厘定。** 在一个 621,255 行的加拿大商业车险组合工作区中（组合规模 4.855 亿加元，混有有效台账、损坏的抽取结果、重复的分期保费和滚动准备金快照），M4 完成了一次约 3 小时的自主运行（177 次模型调用、179 次工具调用），交付通过全部确定性验证检查的 12 文件定价委员会材料包——精算分析师可能需要一到两周。核心是一个 25 工作表、557,450 行、含 20,815 个活公式（10,300 个跨表链接）的 Excel 工作簿，另有 PowerPoint 演示文稿、Word 备忘录、诊断报告和 CSV 附表；M4 把 376,450 条规范源行连接到 69 个月进展三角形、一个严格因果的 2024 回测、131,645 条车辆里程记录和一张实时敏感性表，公式与 OOXML 错误均为零。它丢弃了 244,805 行诱饵数据，对 49,559 行分期记录去重，使已赚保费在 0.05% 以内匹配 4.307 亿加元（避免了 3.9× 的虚增），在 195,246 行赔案中把准备金快照与已付增量分开，移除了 1,785 条截止日前孤儿赔案，应用了年中平行四边形费率拆分，并拒绝了一份 10.0% 的诱饵费率表，算出真实的 10.47% 保单加权经纪佣金。

</div>
</div>
<div class="bilingual-pair" id="S243">
<div class="bilingual-meta"><span class="bilingual-source">p.63 · S243</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Multi-Horizon Asset Management and Liquidity Risk Control. In asset management, we evaluated M4 on two mutual-fund tasks enforcing strict point-in-time isolation and contractual risk limits. On a four-round attribution and custodian-reconciliation cycle for a billion-RMB-scale active equity hybrid fund (251 files, 217 CSV ledgers, 22,130 rows across four reporting cutoffs), M4 delivered four review reports and four dynamically linked workbooks totaling 118 sheets and 18,100 rows with zero formula errors—covering trade-by-trade custodian reconciliation, Brinson attribution, rejection of misleading sales narratives, cash-drag analysis from a large subscription inflow during a sharp market reversal, and full-year benchmark and dividend reconciliation without future-data leakage. On a redemption liquidity-stress task for a multi-billion-RMB tech-themed active equity fund (32 files), M4 produced a 13-page deleveraging plan and a 22-sheet, 1,400-row dynamically linked scheduling workbook with zero formula errors enforcing the 65% contractual equity floor and stressed 10% ADV liquidation cap per stock while excluding post-cutoff news.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**多期限资产管理与流动性风险控制。** 在资产管理方面，我们在两个共同基金任务上评估 M4，要求严格遵守时点隔离和合同风险限额。在一个十亿元级主动权益混合基金的四轮归因与托管对账周期中（251 个文件、217 个 CSV 台账、四个报告截止日合计 22,130 行），M4 交付了四份审阅报告和四个动态链接工作簿，合计 118 个工作表、18,100 行，公式错误为零——覆盖逐笔托管对账、Brinson 归因、对误导性销售叙事的拒绝、市场急转期间大额申购流入造成的现金拖累分析，以及无未来数据泄漏的全年基准与分红对账。在一个数十亿元级科技主题主动权益基金的赎回流动性压力任务中（32 个文件），M4 产出了一份 13 页去杠杆计划和一份 22 工作表、1,400 行的动态链接排程工作簿，公式错误为零，并执行了 65% 的合同股票仓位下限和每只股票受压 10% ADV 的变现上限，同时排除了截止日后的新闻。

#### 6.6.5 真实世界芯片设计与 EDA

</div>
</div>
<div class="bilingual-pair" id="S244">
<div class="bilingual-meta"><span class="bilingual-source">p.63 · S244</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Real-world integrated circuit (IC) design requires turning a functional specification into a verified circuit and physical layout that simultaneously satisfies electrical, timing, area, and manufacturability constraints inside commercial Electronic Design Automation (EDA) toolchains. Unlike isolated RTL coding benchmarks that stop at short snippets or behavioral simulation, an industrial chip design task spans tightly coupled stages where downstream physical implementation and signoff depend directly on upstream architectural and circuit decisions. Equipped with code execution and commercial EDA tools, MiniMax-M4 executes these workflows end to end across both analog and digital domains: reading vendor documentation, manipulating native circuit databases, authoring multi-stage flow scripts, diagnosing signoff reports, and iterating until all engineering constraints close.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

真实世界的集成电路（IC）设计，需要把功能规格转化为经过验证的电路和物理版图，并在商用电子设计自动化（EDA）工具链内同时满足电气、时序、面积和可制造性约束。与只停留在短代码片段或行为仿真的孤立 RTL 编程基准不同，工业芯片设计任务跨越紧密耦合的阶段，下游物理实现和签核直接依赖上游的架构与电路决策。凭借代码执行和商用 EDA 工具，MiniMax-M4 能在模拟与数字两个领域端到端执行这些工作流：阅读厂商文档、操作原生电路数据库、编写多阶段流程脚本、诊断签核报告，并迭代直到所有工程约束收敛。

</div>
</div>
<div class="bilingual-pair" id="S245">
<div class="bilingual-meta"><span class="bilingual-source">p.63 · S245</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Analog Circuit Migration and Simulation. In analog IC design, M4 operates Empyrean's PyAether ecosystem across Aether and ALPS to automate design entry and verification. Rather than emitting disconnected netlist text, the agent manipulates the native circuit database directly, covering library creation, view editing, netlist connectivity, device property updates, hierarchy traversal, and parameterized cell operations, and couples these edits with automated DC, AC, and transient simulations in ALPS. On a real-world migration task, M4 batch-converted 200 open-source analog circuit topologies into readable, automatically verifiable native schematics in Aether, closing the loop from programmatic database editing to circuit-level simulation verification.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**模拟电路迁移与仿真。** 在模拟 IC 设计中，M4 操作华大九天（Empyrean）的 PyAether 生态，跨越 Aether 和 ALPS 实现设计录入与验证自动化。智能体不输出割裂的网表文本，而是直接操作原生电路数据库，覆盖库创建、视图编辑、网表连通性、器件属性更新、层次遍历和参数化单元操作，并将这些编辑与 ALPS 中的自动化 DC、AC 和瞬态仿真结合。在一项真实迁移任务中，M4 把 200 个开源模拟电路拓扑批量转换为 Aether 中可读、可自动验证的原生原理图，闭合了从程序化数据库编辑到电路级仿真验证的回路。

</div>
</div>
<div class="bilingual-pair" id="S246">
<div class="bilingual-meta"><span class="bilingual-source">p.63 · S246</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Digital Accelerator Implementation and Hardware Bring-Up. In digital IC design, we evaluated M4 (operating through MiniMax Code) on implementing a dedicated hardware accelerator for MiniMax Sparse Attention (MSA), which attends only to a small subset of selected KV blocks to reduce long-context compute and memory traffic. Starting from the MSA paper and a derived hardware architecture specification, M4 authored the RTL and verification testbenches, verified functional correctness bit-for-bit against a golden reference model, consulted EDA manuals to write flow scripts, and iteratively optimized timing, silicon area, and physical closure from tool reports.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**数字加速器实现与硬件上板。** 在数字 IC 设计中，我们评估 M4（通过 MiniMax Code 运行）实现一个面向 MiniMax 稀疏注意力（MSA）的专用硬件加速器；MSA 只关注选中的一小部分 KV 块，以减少长上下文计算与内存流量。从 MSA 论文和推导出的硬件架构规格出发，M4 编写了 RTL 与验证 testbench，对照黄金参考模型逐位验证功能正确性，查阅 EDA 手册编写流程脚本，并根据工具报告迭代优化时序、芯片面积和物理收敛。

</div>
</div>
<div class="bilingual-pair" id="S247">
<div class="bilingual-meta"><span class="bilingual-source">p.64 · S247</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Using Empyrean's seven-tool digital EDA suite (HimaSim, HimaSyn, HimaPDX, HimaFormal, HimaTime, RCExplorer, and Argus, spanning simulation, synthesis, place-and-route, formal verification, static timing analysis, parasitic extraction, and DRC/LVS), M4 completed physical implementation on the ASAP7 7 nm PDK, scaling the design to millions of gates within a compact die footprint. Beyond offline physical layout, we validated the accelerator on real hardware across two distinct FPGA platforms: an AMD Alveo V80 card and a VeriTiger-QV19P prototyping system. On physical hardware, the design closes timing at 100 MHz, passes 49.2 million test vectors with bit-exact agreement against the reference model, and executes a single 32K-context attention layer in 136 μs. We further deployed the FPGA alongside a GPU on the same server, executing the remaining layers on the GPU to run the open-weight MiniMax-H3 (H3-Base, 33.1B-parameter DiT backbone) text-to-video-and-audio pipeline in BF16. The heterogeneous system generated a verified 960×544, 5.17 s video clip with synchronized stereo audio, demonstrating a closed loop in which model-designed hardware directly serves live foundation-model inference.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

使用华大九天的七工具数字 EDA 套件（HimaSim、HimaSyn、HimaPDX、HimaFormal、HimaTime、RCExplorer 和 Argus，覆盖仿真、综合、布局布线、形式验证、静态时序分析、寄生抽取和 DRC/LVS），M4 在 ASAP7 7 nm PDK 上完成了物理实现，把设计扩展到数百万门并保持紧凑的芯片面积。除离线物理版图外，我们还在两个不同的 FPGA 平台上验证了真实硬件：AMD Alveo V80 卡和 VeriTiger-QV19P 原型系统。在物理硬件上，该设计在 100 MHz 下时序收敛，通过 4,920 万个测试向量并与参考模型逐位一致，单层 32K 上下文注意力执行时间为 136 μs。我们进一步把 FPGA 与 GPU 部署在同一台服务器上，由 GPU 执行其余层，以 BF16 运行开放权重的 MiniMax-H3（H3-Base，33.1B 参数 DiT 主干）文本生成视频与音频管线。异构系统生成了经过验证的 960×544、5.17 秒视频片段，并带同步立体声，展示了一个闭环：模型设计的硬件直接服务实时基础模型推理。

## 7. Conclusion, Limitations, and Future Directions（结论、局限与未来方向）

</div>
</div>
<div class="bilingual-pair" id="S248">
<div class="bilingual-meta"><span class="bilingual-source">p.64 · S248</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In this work, we present MiniMax-M4, an open-weight, natively multimodal MoE model with 2.74T total parameters, 66B active parameters, and a 1M-token context window. Efficient support for diverse accelerators allows both model development and commercial deployment to draw on heterogeneous hardware pools, providing flexibility in scaling compute and serving a broad user base. Powered by our inference stack, M4 delivers higher throughput and lower latency on domestic accelerators than several leading open-weight models running on GB300 in the evaluated serving configurations.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

本工作提出 MiniMax-M4，这是一个开放权重的原生多模态 MoE 模型，总参数 2.74T，激活参数 66B，上下文窗口 1M token。对多种加速器的高效支持，使模型开发和商业部署都能利用异构硬件池，在扩展算力和服务广泛用户群时提供灵活性。借助我们的推理栈，在评估的服务配置中，M4 在国产加速器上的吞吐高于、延迟低于若干运行在 GB300 上的领先开放权重模型。

</div>
</div>
<div class="bilingual-pair" id="S249">
<div class="bilingual-meta"><span class="bilingual-source">p.64 · S249</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

While M4 advances the capabilities of open-weight models, several limitations remain:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

尽管 M4 推进了开放权重模型的能力，仍有若干局限：

</div>
</div>
<div class="bilingual-pair" id="S250">
<div class="bilingual-meta"><span class="bilingual-source">p.64 · S250</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Pre-training.** Substantial headroom remains for scaling pre-training further, and our corpus still exhibits gaps in specialized-domain coverage. We will continue pushing pre-training to larger scales by closing these gaps through a comprehensive data meta-system alongside ongoing improvements in model architecture and training strategy.
- **Mid-Training.** Our mid-training data remains limited in scale, leaving room for substantial expansion. Evaluation coverage within the data pipeline is also incomplete: individual stages need more targeted assessments to determine how processing decisions affect data quality and downstream capabilities.
- **Gap to frontier proprietary models.** M4 achieves leading open-weight performance on a broad range of coding benchmarks, but a capability gap relative to frontier proprietary models remains. Closing this gap in software development remains an important objective of our continued scaling efforts.
- **Effort allocation and agent reliability.** M4 has room to improve in matching reasoning effort and token consumption to task demands. It also needs more reliable control over fine-grained requirements in expert tasks and stronger consistency between the artifacts it produces and the claims it makes about them. Future work will improve these aspects of execution reliability while strengthening the model's ability to proactively formulate goals and explore complex environments.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **预训练。** 预训练仍有很大的进一步扩展空间，我们的语料在专门领域覆盖上仍有缺口。我们将继续把预训练推向更大规模：通过全面的数据元系统弥补这些缺口，同时持续改进模型架构和训练策略。
- **中训练。** 我们的中训练数据规模仍然有限，有大幅扩展的空间。数据管线内部的评估覆盖也不完整：各个阶段需要更有针对性的评估，以确定处理决策如何影响数据质量和下游能力。
- **与前沿闭源模型的差距。** M4 在广泛的编程基准上取得领先的开放权重性能，但与前沿闭源模型仍存在能力差距。缩小软件开发上的这一差距，仍是我们持续扩展工作的重要目标。
- **推理强度分配与智能体可靠性。** M4 在让推理强度和 token 消耗匹配任务需求方面仍有改进空间。它还需要更可靠地控制专家任务中的细粒度需求，并提高其所产出工件与相关声明之间的一致性。未来工作将改进这些执行可靠性问题，同时增强模型主动制定目标和探索复杂环境的能力。

</div>
</div>
<div class="bilingual-pair" id="S251">
<div class="bilingual-meta"><span class="bilingual-source">p.65 · S251</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Practical computer use and human–agent collaboration.** Strong benchmark performance does not yet translate into consistently efficient real-world computer use. Multi-turn perception and reasoning overhead can make routine tasks slower to complete than manual human operation. Although some browser-based workflows support background execution, many desktop harnesses—particularly on Windows—still contend with the user for input and window focus, leaving users waiting while the agent operates. Improving practical usability requires greater token efficiency and lower interaction overhead, alongside coordinated improvements to models, harnesses, and operating systems for non-intrusive human–agent collaboration.
- **Realism, physical fidelity, and production scale in code-driven design.** In code-driven 3D modeling and video generation, organic subjects such as humans and animals remain challenging, particularly in visual realism and natural motion. Faithful physical behavior also remains difficult to maintain in complex dynamics and multi-object interactions. In game development, although M4 can reduce production effort, achieving AAA-grade quality still requires substantial advances in high-fidelity modeling, gameplay design, and the integration of these elements into complete productions.
- **Breadth and depth of scientific capabilities.** Our efforts to scale training for scientific tasks are still at an early stage. Although initial scaling has yielded substantial gains, scientific domains encompass a broad range of specialized knowledge, methods, and research workflows. Expanding coverage across this space and developing deeper domain-specific expertise remain important directions for future work.
- **Hero Run & Expert Consolidation.** There remains substantial room to scale RL data and environment complexity. In addition, different teachers can exhibit conflicting behaviors during expert consolidation, and the consolidated M4 model does not always match the best performance and token efficiency achieved by the corresponding expert capabilities, leaving substantial room for improvement in future generations.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **实际计算机使用与人机协作。** 强劲的基准表现尚未转化为稳定高效的真实计算机使用。多轮感知与推理开销可能使日常任务比人工操作更慢。虽然部分浏览器工作流支持后台执行，但许多桌面框架——尤其在 Windows 上——仍会与用户争夺输入和窗口焦点，让用户在智能体操作时等待。提升实际可用性需要更高的 token 效率和更低的交互开销，同时需要模型、框架和操作系统协同改进，以实现非侵入式人机协作。
- **代码驱动设计中的真实感、物理保真度与生产规模。** 在代码驱动的三维建模和视频生成中，人物和动物等有机主体仍然具有挑战性，尤其在视觉真实感和自然运动方面。在复杂动力学和多物体交互中，保持忠实的物理行为也很困难。在游戏开发中，虽然 M4 可以减少制作投入，但要达到 AAA 级品质，仍需在高保真建模、玩法设计以及把这些元素整合成完整作品方面取得实质进展。
- **科学能力的广度与深度。** 我们为科学任务扩展训练的努力仍处于早期阶段。尽管初步扩展已带来可观收益，科学领域涵盖广泛的专业知识、方法和研究工作流。扩大覆盖范围并发展更深的领域专业知识，仍是未来工作的重要方向。
- **Hero Run 与专家整合。** RL 数据和环境复杂度仍有很大的扩展空间。此外，不同教师在专家整合过程中可能表现出冲突行为，整合后的 M4 模型并不总能达到对应专家能力所实现的最佳性能和 token 效率，未来几代仍有很大改进空间。

</div>
</div>
<div class="bilingual-pair" id="S252">
<div class="bilingual-meta"><span class="bilingual-source">p.65 · S252</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Across the training stages and scales explored in this work, M4 continued to gain capabilities without clear signs of saturation. Together with our ability to train efficiently across diverse accelerators, these results provide a strong foundation for further scaling. We will continue to push the scaling frontier across pre-training, mid-training, and post-training, while addressing the limitations above to improve practical efficiency, execution reliability, and domain expertise.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在本工作探索的训练阶段和规模上，M4 持续获得能力提升，没有明显的饱和迹象。结合我们在多种加速器上高效训练的能力，这些结果为进一步扩展提供了坚实基础。我们将继续在预训练、中训练和后训练上推进扩展前沿，同时解决上述局限，以提升实际效率、执行可靠性和领域专业知识。

## 术语对照表

| 英文 | 中文 | 说明 |
| :--- | :--- | :--- |
| Mixture-of-Experts (MoE) | 混合专家（MoE） | 稀疏激活的专家网络结构 |
| MiniMax Sparse Attention 2 (MSA2) | MiniMax 稀疏注意力 2（MSA2） | M4 的核心注意力架构 |
| Index Branch / Main Branch | 索引分支 / 主分支 | MSA2 的双分支结构 |
| MFlashKV | MFlashKV | SSD 后备的 KV 缓存系统 |
| KV cache | KV 缓存 | 键值缓存 |
| HBM | HBM（高带宽内存） | 加速器显存 |
| pre-training / mid-training / post-training | 预训练 / 中训练 / 后训练 | 训练三阶段 |
| reinforcement learning (RL) | 强化学习（RL） | — |
| rollout | rollout（推演采样） | 策略生成轨迹的过程 |
| multi-teacher on-policy distillation (MOPD) | 多教师同策略蒸馏（MOPD） | 将多个专家整合为单一模型 |
| supervised fine-tuning (SFT) | 监督微调（SFT） | — |
| reasoning effort | 推理强度 | low / medium / high / xhigh / max |
| expert | 专家 | MoE 中的子网络 |
| routing | 路由 | token 到专家的分配 |
| load balancing | 负载均衡 | — |
| quantization-aware training (QAT) | 量化感知训练（QAT） | — |
| FP4 / FP8 / BF16 | FP4 / FP8 / BF16 | 数值精度格式 |
| tensor parallelism (TP) | 张量并行（TP） | — |
| expert parallelism (EP) | 专家并行（EP） | — |
| context parallelism (CP) | 上下文并行（CP） | — |
| data parallelism (DP) | 数据并行（DP） | — |
| prefill / decode | prefill / decode | 推理的两个阶段 |
| attention–FFN disaggregation (AFD) | 注意力—FFN 解耦（AFD） | — |
| speculative decoding | 投机解码 | — |
| draft model | 草稿模型 | 投机解码中的小模型 |
| acceptance length (EAL) | 期望接受长度（EAL） | — |
| harness | 智能体框架（harness） | 外部 agent 执行框架 |
| sandbox | 沙箱 | 隔离执行环境 |
| verifier | 验证器 | 任务正确性判定 |
| reward hacking | 奖励作弊 | 利用奖励漏洞取得高分 |
| false positive / false negative | 假阳性 / 假阴性 | — |
| agentic coding | 智能体编程 | — |
| computer use | 计算机使用 | — |
| long-horizon | 长程 | — |
| roofline | roofline（性能上界模型） | — |
| arithmetic intensity | 算术强度 | — |
| power wall | 功耗墙 | — |
| checkpoint | checkpoint（检查点） | — |
| fault tolerance | 容错 | — |
| straggler | 掉队请求 | 长尾慢请求 |

## References（参考文献，保留原文）

> 以下参考文献按原文保留英文，不做翻译；链接与年份信息以原文 PDF 为准。

<details>
<summary>展开参考文献列表（英文原文）</summary>

- Abundant AI. FrontierRSI: Open-ended AI research and engineering benchmark. Abundant AI, 2026. https://frontier-rsi.org/.
- Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, et al. On-policy distillation of language models: Learning from self-generated mistakes. In International Conference on Learning Representations, 2024.
- Carlos Aguilar Melchor, Nicolas Aragon, Magali Bardet, et al. ROLLO—Rank-Ouroboros, LAKE & LOCKER. Submission to the NIST Post-Quantum Cryptography Standardization Project, Round 2, April 2019a. https://pqc-rollo.org/doc/rollo-submission_2019-04-10.zip. Specification dated April 8, 2019.
- Carlos Aguilar Melchor, Nicolas Aragon, Slim Bettaieb, et al. Rank quasi-cyclic (RQC). Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 2, 2019b. https:// pqc-rqc.org/doc/rqc-submission_2019-04-10.zip. Second-round version, submission package of April 10, 2019.
- Noah Amsel, David Persson, Christopher Musco, and Robert M. Gower. The Polar Express: Optimal matrix sign methods and their application to the Muon algorithm. In International Conference on Learning Representations, 2026.
- Analog Design Bench Team. Long-horizon Analog Design Bench: Benchmarking agents on hourslong analog and mixed-signal circuit design tasks. arXiv preprint arXiv:2609.33356, 2026.
- Elena Andreeva, Virginie Lallemand, Antoon Purnal, Reza Reyhanitabar, Arnab Roy, and Damian Vizár. ForkAE v.1. Submission to the NIST Lightweight Cryptography Standardization Process, Round 1, 2019. https://csrc.nist.gov/CSRC/media/Projects/ Lightweight-Cryptography/documents/round-1/spec-doc/forkae-spec.pdf.
- Elena Andreeva, Andrey Bogdanov, Nilanjan Datta, et al. The COLM authenticated encryption scheme. Journal of Cryptology, 37(2):15, 2024.
- Anthropic. Introducing the model context protocol. Anthropic News, 2024. https://www. anthropic.com/news/model-context-protocol.
- Anthropic. Claude Code. Software, version 2.1.280, 2026a. https://github.com/anthropics/ claude-code.
- Anthropic. Claude Opus 5.5 system card. System card, Anthropic, September 2026b. https:// www.anthropic.com/claude-opus-5-5-system-card.
- Yulong Ao, Qingliang Zhang, Weitao Li, et al. MGraph: A multi-level graph-based system for observing, diagnosing, and simulating large-scale LLM training, 2026.
- Nicolas Aragon, Olivier Blazy, Jean-Christophe Deneuville, et al. LOCKER—LOw rank parity ChecK codes EncRyption. Submission to the NIST Post-Quantum Cryptography Standardization Project, Round 1, November 2017. https://pqc-rollo.org/doc/locker-submission_ 2017-11-30.zip. November 30, 2017.
- Arena Team. WebDev Arena: A live LLM leaderboard for web app development. Arena.ai, 2025. https://arena.ai/blog/webdev-arena.
- Arena Team. Introducing the Agent Arena Index. Arena.ai, 2026. https://arena.ai/blog/ introducing-the-agent-arena-index.
- Artificial Analysis. FrontierCode-AA 2.0 benchmark. Artificial Analysis, 2026a. https:// artificialanalysis.ai/evaluations/frontiercode-2-0.
- Artificial Analysis. Stirrup: The lightweight foundation for building agents. Software, 2026b. https: //github.com/ArtificialAnalysis/Stirrup.
- Marco Baldi, Alessandro Barenghi, Franco Chiaraluce, Gerardo Pelosi, and Paolo Santini. LEDAkem: Low density code-based key encapsulation mechanism. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 1, 2017. https://www.ledacrypt.org/ documents/LEDAkem_spec_latest.pdf. Specification revision 1.0, November 30, 2017.
- Magali Bardet, Axel Lemoine, and Jean-Pierre Tillich. An attack on the CFS scheme and on TII McEliece challenges. In Nadia Heninger and Mike Rosulek, editors, Advances in Cryptology – CRYPTO 2026, Part IV, volume 16803 of Lecture Notes in Computer Science, pages 380–412. Springer, 2026.
- Manish Bhatt, Sahana Chennabasappa, Cyrus Nikolaidis, et al. Purple Llama CyberSecEval: A secure coding benchmark for language models. arXiv preprint arXiv:2312.04724, 2023.
- Antoine Bigeard, Langston Nashold, Rayan Krishnan, and Shirley Wu. Finance Agent Benchmark: Benchmarking LLMs on real-world financial research tasks. arXiv preprint arXiv:2508.00828, 2025.
- Joppe W. Bos, Olivier Bronchain, Léo Ducas, et al. HAWK: Specification document. Submission to the NIST Additional Digital Signature Schemes process, February 2025. https://hawk-sign. info/hawk-spec.pdf. Version 1.1, February 5, 2025.
- Colin Bradbury. BLENDER: A proposed new family of cryptographic hash algorithms. Submission to the NIST SHA-3 Competition, October 2008. https://ehash.isec.tugraz.at/uploads/5/ 5e/Blender.pdf. October 25, 2008.
- Harrison Chase. LangChain. Software, 2022. https://github.com/langchain-ai/ langchain.
- Aili Chen, Aonian Li, Baichuan Zhou, et al. The MiniMax-M2 series: Mini activations unleashing max real-world intelligence. arXiv preprint arXiv:2605.26494, 2026.
- T. Chen, B. Xu, C. Zhang, and C. Guestrin. Training deep nets with sublinear memory cost. arXiv preprint arXiv:1604.06174, 2016.
- Xin Cheng, Xingkai Yu, Chenze Shao, et al. DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation. arXiv preprint arXiv:2607.05147, 2026.
- DeepSeek-AI. Expert parallelism load balancer (EPLB), 2025a. https://github.com/ deepseek-ai/EPLB.
- DeepSeek-AI. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025b.
- DeepSeek-AI. DeepSeek-V3.2: Pushing the frontier of open large language models. arXiv preprint arXiv:2512.02556, 2025c.
- DeepSeek-AI. DeepSeek-V4: Towards highly efficient million-token context intelligence. arXiv preprint arXiv:2606.19348, 2026a.
- DeepSeek-AI. DeepSeek-V4.1-Flash: Pushing the limits of KV cache compression. arXiv preprint arXiv:2609.19969, 2026b.
- Y. Deng, L. Zhang, Q. Wang, et al. Mycroft: Tracing dependencies in collective communication towards reliable LLM training. In Proceedings of the ACM Symposium on Operating Systems Principles (SOSP), 2025.
- Rishi Desai, Jesse Hu, Joan Cabezas, et al. SWE-Marathon: Can agents autonomously complete ultra-long-horizon software work? arXiv preprint arXiv:2606.07682, 2026. https://arxiv. org/abs/2606.07682.
- Design Arena Team. DesignArena: A crowdsourced benchmark for AI-generated design. Design Arena, 2026. https://www.designarena.ai/.
- Christoph Dobraunig, Maria Eichlseder, Stefan Mangard, et al. ISAP v2.0: Submission to NIST. Submission to the NIST Lightweight Cryptography Standardization Process, Round 1, March 2019. https://csrc.nist.gov/csrc/media/Projects/Lightweight-Cryptography/ documents/round-1/spec-doc/ISAP-spec.pdf.
- Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, et al. An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations, 2021.
- Léo Ducas, Eamonn W. Postlethwaite, Ludo N. Pulles, and Wessel van Woerden. Hawk: Module LIP makes lattice signatures fast, compact and simple. In Shweta Agrawal and Dongdai Lin, editors, Advances in Cryptology—ASIACRYPT 2022, Part IV, volume 13794 of Lecture Notes in Computer Science, pages 65–94. Springer, 2022.
- European Space Agency. Copernicus digital elevation model. Copernicus Data Space Ecosystem, n.d.
- Yansong Feng, Hao Jiang, Guancheng Li, Tianyi Li, and Lili Tang. A counterexample to Tokareva’s conjecture on sums of two bent functions. arXiv preprint arXiv:2610.32239, 2026.
- B. Frederickson. py-spy: Sampling profiler for Python programs, 2026. https://github.com/ benfred/py-spy.
- German Insurance Association. Container handbook, section 3.2: Container dimensions and weights, n.d. https://www.containerhandbuch.de/chb_e/stra/stra_03_02_00.html.
- GLM-5 Team, Aohan Zeng, Xin Lv, et al. GLM-5: From vibe coding to agentic engineering. arXiv preprint arXiv:2602.15763, 2026.
- Google Antigravity Team. Google antigravity CLI. Google Antigravity Blog, 2026. https: //antigravity.google/blog/introducing-google-antigravity-cli/.
- R. L. Graham. Bounds on multiprocessing timing anomalies. SIAM Journal on Applied Mathematics, 17(2):416–429, 1969.
- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, et al. The Llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.
- Patricia Greene, Mark Motley, and Bryan Weeks. ARADI and LLAMA: Low-latency cryptography for memory encryption. Cryptology ePrint Archive, Paper 2024/1240, 2024. https://eprint. iacr.org/2024/1240.
- Sophie Grigoletto and Steven Hollevoet. Stone Arch Bridges: A Strong & Cost Effective Technology for Rural Roads. Kasese District Local Government, 2013. https://roadsforwater. org/stone-arch-bridges-a-practical-manual-for-local-governments/. A practical manual for local governments.
- Y. Gu et al. CCL-D: A high-precision diagnostic system for slow and hang anomalies in large-scale model training. In Proceedings of the ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming (PPoPP), 2026.
- Suyog Gupta, Ankur Agrawal, Kailash Gopalakrishnan, and Pritish Narayanan. Deep learning with limited numerical precision. In International Conference on Machine Learning, pages 1737–1746. PMLR, 2015.
- Harbor Framework Team. Harbor: A framework for evaluating and optimizing agents and models in container environments. Software, 2026. https://github.com/harbor-framework/ harbor.
- Bob Hattersley. Waterfall Hash: Algorithm specification and analysis. Submission to the NIST SHA-3 Competition, October 2008. https://ehash.isec.tugraz.at/uploads/1/19/ Waterfall_Specification_1.0.pdf. Version 1.0, October 15, 2008.
- Muyu He, Adit Jain, Anand Kumar, et al. YC-Bench: Benchmarking AI agents for long-term planning and consistent execution. arXiv preprint arXiv:2604.01212, 2026.
- Alex Henry, Prudhvi Raj Dachapally, Shubham Shantaram Pawar, and Yuxuan Chen. Query-key normalization for transformers. In Findings of the Association for Computational Linguistics: EMNLP 2020, pages 4246–4253. Association for Computational Linguistics, 2020.
- Shengding Hu, Yuge Tu, Xu Han, et al. Minicpm: Unveiling the potential of small language models with scalable training strategies, 2024.
- Wenqi Huang, Charley Lee, Leonard Tng, and Serena Ge. DeepSWE: Measuring frontier coding agents on original, long-horizon engineering tasks. arXiv preprint arXiv:2607.07946, 2026.
- Janik Huth and Antoine Joux. VOLE-in-the-head signatures from subfield bilinear collisions. In Goichiro Hanaoka and Bo-Yin Yang, editors, Advances in Cryptology – ASIACRYPT 2025, Part IV, volume 16248 of Lecture Notes in Computer Science, pages 3–34. Springer, 2026.
- IGN. LiDAR HD: High-resolution elevation data for france. Institut national de l’information géographique et forestière, Licence Ouverte 2.0, n.d. https://geoservices.ign.fr/lidarhd.
- Tetsu Iwata, Mustafa Khairallah, Kazuhiko Minematsu, and Thomas Peyrin. Remus v1.0. Submission to the NIST Lightweight Cryptography Standardization Process, Round 1, March 2019. https://csrc.nist.gov/csrc/media/Projects/Lightweight-Cryptography/ documents/round-1/spec-doc/Remus-spec.pdf.
- Z. Jiang, H. Lin, Y. Zhong, et al. MegaScale: Scaling large language model training to more than 10,000 GPUs. In USENIX Symposium on Networked Systems Design and Implementation (NSDI), 2024.
- Keller Jordan, Yuchen Jin, Vlado Boza, et al. Muon: An optimizer for hidden layers in neural networks. Blog post, 2024. https://kellerjordan.github.io/posts/muon/.
- Kimi Team, Yifan Bai, Yiping Bao, et al. Kimi K2: Open agentic intelligence. arXiv preprint arXiv:2507.20534, 2025a.
- Kimi Team, Angang Du, Bofei Gao, et al. Kimi k1.5: Scaling reinforcement learning with LLMs. arXiv preprint arXiv:2501.12599, 2025b.
- Kimi Team, Tongtong Bai, Yifan Bai, et al. Kimi K2.5: Visual agentic intelligence. arXiv preprint arXiv:2602.02276, 2026.
- A. Kokolis, M. Kuchnik, J. Hoffman, et al. Revisiting reliability in large-scale machine learning research clusters. In IEEE International Symposium on High-Performance Computer Architecture (HPCA), 2025.
- Rishyanth Kondra, Sanket Mhatre, Akshit Kumar, et al. FrontierSWE v2. Proximal Blog, 2026. https://www.frontierswe.com/blog/v2.
- V. Korthikanti, J. Casper, S. Lym, et al. Reducing activation recomputation in large transformer models. In Proceedings of Machine Learning and Systems (MLSys), 2023.
- Xunhao Lai, Weiqi Xu, Yufeng Yang, et al. MiniMax Sparse Attention. arXiv preprint arXiv:2606.13392, 2026a.
- Xunhao Lai, Vito Zhang, Yufeng Yang, et al. MiniMax Sparse Attention 2: Hardware-Efficient Long- Context Modeling at Frontier Scale. Technical report, MiniMax, 2026b.
- Elaine Lau, Markus Dücker, Ronak Chaudhary, et al. BankerToolBench: Evaluating AI agents in end-to-end investment banking workflows. In Advances in Neural Information Processing Systems, 2026.
- K. Lei, L. Zheng, X. Li, et al. Safeguarding LLM training at scale: Online SDC detection and insights from 35 million GPU hours. In USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2026.
- Kilian Lieret, Jeffrey Jian Ma, Rahul Kindi, et al. SWE-sweep: Can agents autonomously find and fix bugs? Preprint, 2026. https://swesweep.com/.
- J. Lin, Z. Jiang, Z. Song, et al. Understanding stragglers in large model training using what-if analysis. In USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2025.
- Jingyuan Liu, Jianlin Su, Xingcheng Yao, et al. Muon is scalable for LLM training. arXiv preprint arXiv:2502.16982, 2025.
- LLM-Core Xiaomi. MiMo-V2-Flash technical report. arXiv preprint arXiv:2601.02780, 2026.
- Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In International Conference on Learning Representations, 2019.
- Xianhui Lu, Yamin Liu, Dingding Jia, et al. LAC: Lattice-based cryptosystems. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 2, 2019. https://csrc.nist.gov/CSRC/media/Projects/Post-Quantum-Cryptography/ documents/round-2/submissions/LAC-Round2.zip.
- J. J. Ma, H. Pei, L. Lausen, and G. Karypis. Understanding silent data corruption in LLM training. In Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL), 2025.
- Wenhan Ma, Jianyu Wei, Liang Zhao, et al. MOPD: Multi-teacher on-policy distillation for capability integration in LLM post-training. arXiv preprint arXiv:2606.30406, 2026.
- Qiuyang Mang, Wenhao Chai, Runyuan He, et al. FrontierCS 2: A benchmark for computer science R&D. arXiv preprint arXiv:2610.29932, 2026.
- Meituan LongCat Team. LongCat-Flash-Omni technical report. arXiv preprint arXiv:2511.00279, 2025.
- Mike Merrill, Alexander Shaw, Nicholas Carlini, et al. Terminal-Bench: Benchmarking agents on hard, realistic tasks in command line interfaces. In International Conference on Learning Representations, 2026.
- Paulius Micikevicius, Sharan Narang, Jonah Alben, et al. Mixed precision training. arXiv preprint arXiv:1710.03740, 2017.
- MiniMax. MiniMax-M1: Scaling test-time compute efficiently with lightning attention. arXiv preprint arXiv:2506.13585, 2025.
- J. Mohan, A. Phanishayee, and V. Chidambaram. CheckFreq: Frequent, fine-grained DNN checkpointing. In USENIX Conference on File and Storage Technologies (FAST), 2021.
- Yurii Nesterov. A method for unconstrained convex minimization problem with the rate of convergence 𝑂(1/𝑘2). Doklady Akademii Nauk SSSR, 269(3):543, 1983.
- OpenAI. Codex CLI. Software, version 0.153.4, 2026a. https://github.com/openai/codex.
- OpenAI. GPT-6 Astra system card. System card, OpenAI, September 2026b. https:// deploymentsafety.openai.com/gpt-6-astra.
- OpenAI. Perplexity and intelligence. Research report, OpenAI, 2026c. https://openai.com/ index/perplexity-and-intelligence/.
- OpenCode. OpenCode. Software, version 1.18.32, 2026. https://github.com/anomalyco/ opencode.
- OpenStreetMap contributors. Openstreetmap geographic data. Open Data Commons Open Database License, n.d. https://www.openstreetmap.org/copyright.
- Long Ouyang, Jeffrey Wu, Xu Jiang, et al. Training language models to follow instructions with human feedback. Advances in Neural Information Processing Systems, 35:27730–27744, 2022.
- Jiayi Pan, Xingyao Wang, Graham Neubig, et al. Training software engineering agents and verifiers with SWE-Gym. arXiv preprint arXiv:2412.21139, 2024.
- Daniel Penazzi and Miguel Montes. Shamash (and Shamashash) (version 1). Submission to the NIST Lightweight Cryptography Standardization Process, Round 1, 2019. https://csrc.nist.gov/CSRC/media/Projects/Lightweight-Cryptography/ documents/round-1/spec-doc/ShamashAndShamashash-spec.pdf.
- Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. YaRN: Efficient context window extension of large language models. In The Twelfth International Conference on Learning Representations, 2024.
- Thomas Plantard, Arnaud Sipasseuth, Cédric Dumondelle, and Willy Susilo. DRS: Diagonal dominant reduction for lattice-based signature. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 1, 2017. https://thomas-plantard.github.io/drs/ 2017/specification.pdf.
- E. A. Posselt. The Jacquard Machine Analyzed and Explained. Pennsylvania Museum and School of Industrial Art, Philadelphia, 1888.
- PyTorch. Flight recorder for debugging stuck jobs, 2026. https://pytorch.org/tutorials/ prototype/flight_recorder_tutorial.html.
- Heli Qi, Minghao Liu, Jiarui Liu, et al. NL2Repo-Pro: Benchmarking multilingual production-scale library development feature by feature. arXiv preprint arXiv:2611.38050, 2026.
- P. Qi, X. Wan, G. Huang, and M. Lin. Zero bubble pipeline parallelism. In International Conference on Learning Representations, 2024.
- Zihan Qiu, Zekun Wang, Xiao Li, et al. On the design of Qwen3.8-Next architecture: Evaluation, efficiency, and training stability. arXiv preprint arXiv:2608.30320, 2026.
- Ben Rank, Hardik Bhatnagar, Ameya Prabhu, et al. PostTrainBench: Can LLM agents automate LLM post-training? arXiv preprint arXiv:2603.08640, 2026.
- researchBoost-Agent Team. RSI-Infra Bench preview. AI4AI ResearchBoost, 2026. https:// ai4ai-for-anything.github.io/blog/rsi-infra-bench/.
- Markku-Juhani O. Saarinen. Two-anchor holdout/hermite: Solving the TII-254 McEliece key recovery challenge. Cryptology ePrint Archive, Paper 2026/1986, 2026. https://eprint.iacr. org/2026/1986.
- O. Salpekar, R. Varma, K. Yu, et al. Training LLMs with fault tolerant HSDP on 100,000 GPUs. arXiv preprint arXiv:2602.00277, 2026.
- Zhihong Shao, Peiyi Wang, Qihao Zhu, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.
- Noam Shazeer. Fast transformer decoding: One write-head is all you need. arXiv preprint arXiv:1911.02150, 2019.
- Daniel Shepard and Robin Salimans. AutomationBench. arXiv preprint arXiv:2604.18934, 2026.
- StepFun Team. Step-3 is large yet affordable: Model-system co-design for cost-effective decoding. arXiv preprint arXiv:2507.19427, 2025.
- Jianlin Su. Transformer upgrade path: 19. rotary position embedding of the second kind, April 2025. https://spaces.ac.cn/archives/10862. Scientific Spaces (Blog post, in Chinese).
- Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced transformer with rotary position embedding. arXiv preprint arXiv:2104.09864, 2023.
- Zewei Tao and Yunpeng Huang. MagiAttention: A distributed attention towards linear scalability for ultra-long context, heterogeneous mask training, 2025. https://github.com/SandAI-org/ MagiAttention/. SandAI.
- Technology Innovation Institute. The TII McEliece challenges. Public cryptographic challenge, 2023. https://www.herox.com/TIIMcElieceChallenges. Accessed December 1, 2026.
- Tencent. WorkBuddy: AI agent for everyday office work. Software, 2026. https://www. workbuddy.ai/.
- Terminal-Bench-Science Team. Terminal-Bench-Science: Evaluating AI agents on research workflows across scientific domains. Zenodo, 2026. https://github.com/harbor-framework/ terminal-bench-science.
- The Engineering Blog. Bogie of a railway locomotive: Design principle, wheelsets, suspension system & drive system, 2020. https://theengineeringblog.com/railway-locomotive-bogie/.
- P. Tillet, H. T. Kung, and D. Cox. Triton: An intermediate language and compiler for tiled neural network computations. In Proceedings of the ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL), 2019.
- Natalia N. Tokareva. On decomposition of a Boolean function into sum of bent functions. Siberian Electronic Mathematical Reports, 11:745–751, 2014.
- Natalia N. Tokareva. On the set of derivatives of a Boolean bent function. Prikladnaya Diskretnaya Matematika. Supplement, page 35, 2016. No. 9. In Russian.
- Hung Tran, Langston Nashold, Rayan Krishnan, Antoine Bigeard, and Alex Gu. Vibe Code Bench: Evaluating AI models on end-to-end web application development. In ACM Conference on AI and Agentic Systems (ACM CAIS ’26), 2026.
- Vals AI. Excel Modeling Benchmark (EMB). Vals AI, 2026a. https://www.vals.ai/benchmarks/ emb.
- Vals AI. Tax Agent Bench: Evaluating agents on US corporate tax research. Vals AI, 2026b. https: //www.vals.ai/benchmarks/tax_agent_bench.
- B. Wan, M. Han, Y. Sheng, et al. ByteCheckpoint: A unified checkpointing system for large foundation model development. In USENIX Symposium on Networked Systems Design and Implementation (NSDI), 2025a.
- B. Wan, G. Liu, Z. Song, et al. Robust LLM training infrastructure at ByteDance. In Proceedings of the ACM Symposium on Operating Systems Principles (SOSP), 2025b.
- Jiaqi Wang, Wenhao Zhang, Weijie Shi, Yaliang Li, and James Cheng. TCOD: Exploring temporal curriculum in on-policy distillation for multi-turn autonomous agents. arXiv preprint arXiv:2604.24005, 2026.
- Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai. Auxiliary-loss-free load balancing strategy for Mixture-of-Experts. arXiv preprint arXiv:2408.15664, 2024.
- Z. Wang, Z. Jia, S. Zheng, et al. GEMINI: Fast failure recovery in distributed training with in-memory checkpoints. In Proceedings of the ACM Symposium on Operating Systems Principles (SOSP), 2023.
- X. Wei, C. Jin, T. Dai, et al. UltraEP: Unleash MoE training and inference on rack-scale nodes with near-optimal load balancing. arXiv preprint arXiv:2606.04101, 2026.
- Stephen A. Weis. Improving GIJS key recovery for classic McEliece. Cryptology ePrint Archive, Paper 2026/1984, 2026. https://eprint.iacr.org/2026/1984.
- T. Wu, W. Wang, Y. Yu, et al. GREYHOUND: Hunting fail-slows in hybrid-parallel training at scale. In USENIX Annual Technical Conference (USENIX ATC), 2025.
- Tianbao Xie, Danyang Zhang, Jixuan Chen, et al. OSWorld: Benchmarking multimodal agents for open-ended tasks in real computer environments. Advances in Neural Information Processing Systems, 37:52040–52094, 2024.
- Y. Xiong, Y. Jiang, Z. Yang, et al. SuperBench: Improving cloud AI infrastructure reliability with proactive validation. In USENIX Annual Technical Conference (USENIX ATC), 2024.
- Atsushi Yamada, Edward Eaton, Kassem Kalach, Philip Lafrance, and Alex Parent. QC- MDPC KEM. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 1, 2017. https://csrc.nist.gov/Projects/post-quantum-cryptography/ post-quantum-cryptography-standardization/round-1-submissions.
- An Yang, Anfeng Li, Baosong Yang, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025.
- John Yang, Carlos Jimenez, Alexander Wettig, et al. SWE-agent: Agent-computer interfaces enable automated software engineering. Advances in Neural Information Processing Systems, 37:50528– 50652, 2024.
- John Yang, Kilian Lieret, Jeffrey Ma, et al. Programbench: Can language models rebuild programs from scratch? arXiv preprint arXiv:2605.03546, 2026.
- Z. Yao, P. Hu, C. Miao, et al. Holmes: Localizing irregularities in LLM training with mega-scale GPU clusters. In USENIX Symposium on Networked Systems Design and Implementation (NSDI), 2025.
- Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. CoCa: Contrastive captioners are image-text foundation models. arXiv preprint arXiv:2205.01917, 2022.
- Mengqi Yuan, Zilong Zhou, Xinzhuang Xiong, et al. OSWorld 2.0: Benchmarking computer use agents on long-horizon real-world tasks. arXiv preprint arXiv:2606.29537, 2026.
- Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, and Tri Dao. FlashAttention- 4: Algorithm and kernel pipelining co-design for asymmetric hardware scaling. arXiv preprint arXiv:2603.05451, 2026.
- Mario Zechner. Pi coding agent. Software, version 0.80.7, 2026. https://github.com/ earendil-works/pi.
- Andy K Zhang, Neil Perry, Riya Dulepet, et al. Cybench: A framework for evaluating cybersecurity capabilities and risks of language models. In International Conference on Learning Representations, 2025.
- Peiyuan Zhang, Matthew Noto, Wenxuan Tan, et al. Attn-QAT: 4-bit attention with quantizationaware training. In Proceedings of the 43rd International Conference on Machine Learning, 2026a.
- Yuhao Zhang, O. Ozan Koyluoglu, Thejas Venkatesh, et al. FrontierFinance: A challenging benchmark for measuring frontier intelligence of finance agents. arXiv preprint arXiv:2608.11683, 2026b.
- Zhishuai Zhang, Oscar Toomey, and Taekwang Jang. Razavi-Bench: Tracking AI progress in analog circuit reasoning. arXiv preprint arXiv:2611.20935, 2026c.
- C. Zhao, S. Zhou, L. Zhang, et al. DeepEP: An efficient expert-parallel communication library, 2025. https://github.com/deepseek-ai/DeepEP.
- Yunlei Zhao, Zhengzhong Jin, Boru Gong, and Guangye Sui. KCL: A modular and systematic approach to key establishment and public-key encryption based on LWE and its variants. Submission to the NIST Post-Quantum Cryptography Standardization Process, Round 1, 2017. https://csrc.nist.gov/CSRC/media/Projects/Post-Quantum-Cryptography/ documents/round-1/submissions/OKCN_AKCN_CNKE.zip.
- J. Zhou, L. Zeng, C. Chen, et al. ARGUS: Production-scale tracing and performance diagnosis for over 10,000-GPU clusters. arXiv preprint arXiv:2606.20374, 2026.
- R. Zhu, Z. Jiang, C. Jin, et al. MegaScale-Infer: Serving mixture-of-experts at scale with disaggregated expert parallelism. arXiv preprint arXiv:2504.02263, 2025.

</details>

## Appendix（附录）

### A. Contributors（贡献者）

</div>
</div>
<div class="bilingual-pair" id="S253">
<div class="bilingual-meta"><span class="bilingual-source">p.75 · S253</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The contributors to the report are listed in alphabetical order as follows:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

本报告贡献者按字母顺序排列如下：

<details>
<summary>展开贡献者名单（原文姓名，不翻译）</summary>

Alan Shen, An Chen, Aonian Li, Baichuan Zhou, Bangwei Gong, Ben Yu, Binyan Xu, Binyang Jiang, Bohan Zhang, Boji Shan, Canyu Cai, Changhao Li, Changqing Yu, Chao Han, Chenchu Zhou, Cheng Wang, Cheng Zhong, Cheng Zhu, Chenghao An, Chengjun Xiao, Chengyi Yang, Chenhao Zhang, Chenxi Wang, Chenyang Zhang, Chenyu Fang, Chi Zhang, Chi Zhou, Chuan Lin, Chunfu Zhou, Chunhao Zhang, Chunhui Du, Chunyu Zhao, Congchao Guo, Da Chen, Deming Ding, Dianjun Sun, Didi Zhu, Dingyan Zhang, Dong Chen, Dongxu Yang, Dongyu Zhang, Fanchen Meng, Fangqi Zhou, Feilong Tang, Fei Yu, Feng Ge, Gaofeng Liu, Gengcan Chen, Gengxin Li, Guancheng Li, Guangzhe Zhang, Guanle Wang, Guodong Zheng, Hai Cheng, Haichao Zhu, Haimo Zhang, Haitao Chen, Han Ding, Han Ke, Han Wu, Hanbo Song, Hang Shu, Hanglong Lv, Hao Jiang, Hao Zhang, Haohai Sun, Haojie Tang, Haonan Lu, Haotian Zhang, Haoyu Sun, Haoyu Tang, Haoyu Wang, Haoze Wu, Hezijian Xiao, Hongji Wu, Houle Yang, Huiyang Li, Jiachen Yu, Jiahao Zhao, Jiahao Zheng, Jialong Li, Jian Zhang, Jianhang Cao, Jianhui Li, Jianlong Yue, Jiaqi Huang, Jiaqi Wang, Jiarong Zhao, Jiarui Song, Jiawei Wang, Jiayao Li, Jiayi Liu, Jiayuan Song, Jiayuan Xin, Jichuan Zhang, Jie Wang, Jihao Gu, Jin Zhang, Jin Zhu, Jing Mai, Jingbo Chen, Jingkai Zhou, Jingtao Wu, Jingxian Chen, Jingxin Li, Jingxuan Hou, Jingyang Li, Jingze Zhuang, Jinkai Hu, Jinyao Guo, Jitao Liu, Jize Guo, Junjie Yan, Jun Tao, Jun Zhang, Jun Zhu, Junbin Ruan, Junhao Xu, Junjie Sheng, Junxi Qian, Kaicheng Shi, Kaixin Wang, Kang Xu, Ke Yang, Kecheng Xiao, Kewei Li, Keyu Duan, Kun Wang, Le Han, Lei Wang, Leyi Pan, Lianfei Yu, Liang Qing, Lidong Wang, Lili Tang, Lin Li, Lin Yang, Lingyu Yang, Lisheng Huang, Liyuan Zhang, Long Liao, Lu Chen, Lu Zhang, Lunbin Zeng, Mengxin Liu, Ming Li, Ming Xu, Mingliang Tao, Minlong Zhou, Mo Gu, Nan Hu, Ningxin Chen, Peilin Zhu, Peipei Sun, Peiyin Zhu, Peng Gao, Peng Lai, Peng Yu, Pengfei Jiang, Pengfei Li, Penglin Li, Pengyu Zhao, Qidi Xu, Qihua Han, Qijian Tian, Qin Wang, Qingchuan Li, Qingxin Ran, Qingyang Liu, Qingyao Li, Qingyuan Tian, Quan Chen, Quanliang Chen, Qunhong Zeng, Rong Tian, Rui Dong, Rui Gao, Ruichen Shao, Ruifeng Li, Ruilin Hu, Ruitao Leng, Ruiwen Zhou, Ruize Zhang, Rungeng Qiu, Runyu He, Runzhe Zhan, Shanqi Liu, Shaobo Wang, Shaopu Song, Shengdi Zhou, Shidong Yang, Shijie Xie, Shiqi Zhou, Shuai Liu, Shun Yao, Shuwen Li, Sichen Li, Sicheng Pan, Simin Xiong, Siqian Fu, Songlin Wu, Songquan Zhu, Taiyuan Yang, Tao He, Tao Li, Taozhu Zhou, Tian Xie, Tiancheng Qin, Tianrun Liang, Tianrun Zhang, Tianshuo Han, Tianyi Li, Tianyi Xu, Tianyu Wang, Tiehu Peng, Tong Chen, Vito Zhang, Wei Li, Wei Liu, Weiduan Sang, Weiqi Xu, Weitao Li, Weiwei Chen, Weixiang Chen, Weiyu Cheng, Weiyuan Xu, Wenhui Gu, Wenming Ding, Xi Su, Xiancai Chen, Xiang An, Xiangjun Song, Xiangxin Meng, Xiangyuan Wang, Xianzhen Luo, Xiao Deng, Xiaobo Li, Xiaodong Han, Xiaolong Li, Xiaoxu He, Xiaoyu He, Xiaoyu Tan, Xihao Song, Xincheng Wen, Xingjian Wu, Xingyi Han, Xinhao Song, Xinyu Guan, Xirui Nie, Xiule Lin, Xuan Lu, Xuan Ouyang, Xue Zhang, Xuesen Cai, Xuhang Chen, Xun Zou, Xunhao Lai, Xutong Li, Yan Gong, Yan Ying, Yan Zhang, Yang Wang, Yang Xiang, Yang Xu, Yang Zhang, Yansi Li, Yansong Feng, Yanxi Wu, Yao Yao, Ye Tang, Yichen Wang, Yicheng Chen, Yicun Yang, Yifang Qin, Yige Lou, Yiheng Cao, Yikuan Tuo, Yilun Jin, Yiwei Yin, Yiwen Huang, Yixuan Diao, Yizheng Zhu, Yonghong Duan, Yongshuo Huang, Yu Gao, Yu Wang, Yuan Li, Yuanxiang Ying, Yuanzhe Shen, Yudong Pan, Yufan Feng, Yufeng Yang, Yuhao Li, Yuhuan Liu, Yulin Hu, Yulong Ao, Yunan Huang, Yunji Li, Yuntao Wen, Yunyi Huang, Yunze Wu, Yusen Lin, Yusu Hong, Yutao Xie, Yuwen Liao, Yuxiang Tang, Yuxin Chen, Yuxin Zhang, Yuxuan Chen, Yuxuan Sun, Yuze Wenren, Zaiyuan Wu, Zehao Li, Zekun Li, Zeliang Chu, Zerui Chen, Zetao Liang, Zeyu Gu, Zezhou Wang, Zhaibin Cui, Zhaohui Wang, Zhaohui Zhong, Zhaowu Pan, Zhaoxuan Liu, Zhen Gao, Zheng Huang, Zheng Pan, Zhengbo Jiao, Zhengmao Zhu, Zhengting Wu, Zhengyuan Peng, Zhenhua Fan, Zhenjie Hong, Zhennan Shen, Zhenzhen Wang, Zhi Shi, Zhi Zhang, Zhichao Xu, Zhihang Lin, Zhihao Liang, Zhihao Luo, Zhikai Lei, Zhilin Wang, Zhishuai Zhang, Zhitao He, Zhiwang Shi, Zhiwei He, Zhixuan Li, Zhiyi Wan, Zhiyuan Liu, Zhongyuan Li, Zichen Wen, Zihang Ma, Zijia Wu, Zijian Zhou, Zijun Sun, Zishan Huang, Ziyao Ren, Zuhao Zhang

</details>

### B. Evaluation Details（评估细节）

</div>
</div>
<div class="bilingual-pair" id="S254">
<div class="bilingual-meta"><span class="bilingual-source">p.76 · S254</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Agentic Coding

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**智能体编程**

</div>
</div>
<div class="bilingual-pair" id="S255">
<div class="bilingual-meta"><span class="bilingual-source">p.76 · S255</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **FrontierCode-AA 2.0.** Evaluated by Artificial Analysis using Stirrup (Artificial Analysis, 2026b). Source: https://artificialanalysis.ai/evaluations/frontiercode-2-0.
- **Terminal Bench 4.1.** Competitor scores come from Artificial Analysis. Neon uses the AA / Antigravity CLI (Google Antigravity Team, 2026) result cited by Google; other competitors use AA / mini-swe-agent results. Source: https://artificialanalysis.ai/evaluations/terminalbench-4-1.
- **SWE-Marathon v1.2.** Scores from https://www.abundant.ai/.
- **SWE-SWEEP.** MiniMax-M4 and Kimi K3.1 Pro are evaluated internally using mini-swe-agent 2.4.5, with four runs per task, scored by bugs resolved. Other scores are sourced primarily from the Gemini 4 Neon model card, supplemented by the official leaderboard and paper: https://swesweep.com/.
- **Frontier SWE-v2.** MiniMax-M4, Kimi K3.1 Pro, and DeepSeek-V4.1-Flash are evaluated internally. Other reported scores come from official traces. No official result is available for GPT-6.2 Sol.
- **ProgramBench.** MiniMax-M4 is evaluated internally using OpenCode v2.2.7. Other scores come from vendor technical blogs, or https://www.vals.ai/benchmarks/programbench when unavailable.
- **NL2Repo-Pro Bench.** Scores from https://tokenwave.ai/.
- **Vibe Code Bench v1.1.1.** Evaluated by https://www.vals.ai/ on a private test set.
- **Code++ (Internal).** Internally evaluated on 50 tasks with eight runs per task, reporting mean pass rate. Neon uses Antigravity CLI, GPT-6.2 Sol uses Codex, and all other models use Claude Code.
- **Code Arena (WebDev Overall).** Source: https://arena.ai/leaderboard/code/webdev. MiniMax-M4 uses AutoEval; competitor scores are based on human votes. Scores as of December 3, 2026.
- **DesignArena (HTML).** Source: https://www.designarena.ai/leaderboard?board=code&section=overall. Scores are based on human preference votes, as of December 3, 2026.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **FrontierCode-AA 2.0。** 由 Artificial Analysis 使用 Stirrup 评估（Artificial Analysis, 2026b）。来源：https://artificialanalysis.ai/evaluations/frontiercode-2-0。
- **Terminal Bench 4.1。** 竞品分数来自 Artificial Analysis。Neon 使用 Google 引用的 AA / Antigravity CLI（Google Antigravity Team, 2026）结果；其他竞品使用 AA / mini-swe-agent 结果。来源：https://artificialanalysis.ai/evaluations/terminalbench-4-1。
- **SWE-Marathon v1.2。** 分数来自 https://www.abundant.ai/。
- **SWE-SWEEP。** MiniMax-M4 与 Kimi K3.1 Pro 使用 mini-swe-agent 2.4.5 内部评估，每个任务运行四次，按修复的 bug 数计分。其他分数主要来自 Gemini 4 Neon 模型卡，并以官方榜单和论文补充：https://swesweep.com/。
- **Frontier SWE-v2。** MiniMax-M4、Kimi K3.1 Pro 和 DeepSeek-V4.1-Flash 由内部评估。其他报告分数来自官方轨迹。GPT-6.2 Sol 无官方结果。
- **ProgramBench。** MiniMax-M4 使用 OpenCode v2.2.7 内部评估。其他分数来自厂商技术博客；不可得时使用 https://www.vals.ai/benchmarks/programbench。
- **NL2Repo-Pro Bench。** 分数来自 https://tokenwave.ai/。
- **Vibe Code Bench v1.1.1。** 由 https://www.vals.ai/ 在私有测试集上评估。
- **Code++（Internal）。** 在 50 个任务上内部评估，每个任务运行八次，报告平均通过率。Neon 使用 Antigravity CLI，GPT-6.2 Sol 使用 Codex，其他模型均使用 Claude Code。
- **Code Arena（WebDev Overall）。** 来源：https://arena.ai/leaderboard/code/webdev。MiniMax-M4 使用 AutoEval；竞品分数基于人工投票。分数截至 2026 年 12 月 3 日。
- **DesignArena（HTML）。** 来源：https://www.designarena.ai/leaderboard?board=code&section=overall。分数基于人类偏好投票，截至 2026 年 12 月 3 日。

</div>
</div>
<div class="bilingual-pair" id="S256">
<div class="bilingual-meta"><span class="bilingual-source">p.76 · S256</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Research & Systems Engineering

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**研究与系统工程**

</div>
</div>
<div class="bilingual-pair" id="S257">
<div class="bilingual-meta"><span class="bilingual-source">p.76 · S257</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **PMPP-Hard.** Internally evaluated using Claude Code v2.1.126 for all models, with one run per task.
- **Terminal Bench Science.** Competitor scores come from vendors or the official leaderboard, with AA used for DeepSeek 1017. Evaluation configurations vary by model. Leaderboard: https://www.terminal-bench-science.ai/.
- **FrontierCS 2 (FCI).** Evaluated using the official protocol at https://frontier-cs.org/#leaderboard.
- **FrontierRSI v1.1.** Based on official evaluation results from https://frontier-rsi.org/#leaderboard.
- **Posttrain Bench v1.2.** MiniMax-M4 is evaluated internally under the official v1.2 configuration. Kimi and DeepSeek scores come from Moonshot's official model page; other scores come from the official leaderboard. No official result is available for GPT-6.2 Sol.
- **RSI-Infra Bench.** Based on official evaluation results from https://ai4ai-for-anything.github.io.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **PMPP-Hard。** 所有模型均使用 Claude Code v2.1.126 内部评估，每个任务运行一次。
- **Terminal Bench Science。** 竞品分数来自厂商或官方榜单，DeepSeek 1017 使用 AA 结果。不同模型的评估配置不同。榜单：https://www.terminal-bench-science.ai/。
- **FrontierCS 2（FCI）。** 按 https://frontier-cs.org/#leaderboard 的官方协议评估。
- **FrontierRSI v1.1。** 基于 https://frontier-rsi.org/#leaderboard 的官方评估结果。
- **Posttrain Bench v1.2。** MiniMax-M4 按官方 v1.2 配置内部评估。Kimi 和 DeepSeek 分数来自 Moonshot 官方模型页；其他分数来自官方榜单。GPT-6.2 Sol 无官方结果。
- **RSI-Infra Bench。** 基于 https://ai4ai-for-anything.github.io 的官方评估结果。

</div>
</div>
<div class="bilingual-pair" id="S258">
<div class="bilingual-meta"><span class="bilingual-source">p.77 · S258</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

General Agent Capabilities

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**通用智能体能力**

</div>
</div>
<div class="bilingual-pair" id="S259">
<div class="bilingual-meta"><span class="bilingual-source">p.77 · S259</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Agent Arena.** Source: https://arena.ai/leaderboard/agent. Reports the overall Agent Arena Index, as of December 3, 2026.
- **Vals Index v2.2.** Scores evaluated and provided by Vals.ai. Source: https://www.vals.ai/benchmarks/vals_index.
- **GDPx v1.0 — Score.** Scores evaluated and provided by SemiAnalysis. Source: https://gdpx.semianalysis.com/.
- **OSWorld v2.1.** MiniMax-M4 is evaluated internally on the Full Set using Claude Code and MiniMax's Computer-Use MCP (Anthropic, 2024). Competitor scores come from K3.1 Pro's technical report. Fable 5.2 uses Anthropic's Offline Set result, which is not directly comparable with Full Set scores.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **Agent Arena。** 来源：https://arena.ai/leaderboard/agent。报告截至 2026 年 12 月 3 日的 Agent Arena 总指数。
- **Vals Index v2.2。** 分数由 Vals.ai 评估并提供。来源：https://www.vals.ai/benchmarks/vals_index。
- **GDPx v1.0 — Score。** 分数由 SemiAnalysis 评估并提供。来源：https://gdpx.semianalysis.com/。
- **OSWorld v2.1。** MiniMax-M4 在 Full Set 上使用 Claude Code 和 MiniMax 的 Computer-Use MCP（Anthropic, 2024）内部评估。竞品分数来自 K3.1 Pro 技术报告。Fable 5.2 使用 Anthropic 的 Offline Set 结果，与 Full Set 分数不可直接比较。

</div>
</div>
<div class="bilingual-pair" id="S260">
<div class="bilingual-meta"><span class="bilingual-source">p.77 · S260</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Circuit Engineering

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**电路工程**

</div>
</div>
<div class="bilingual-pair" id="S261">
<div class="bilingual-meta"><span class="bilingual-source">p.77 · S261</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Analog Design Bench.** MiniMax-M4 and Fable 5.2 are evaluated internally using Claude Code, with three and one runs per task, respectively. Other scores come from the official leaderboard.
- **Razavi-Bench.** MiniMax-M4 is evaluated internally under the official protocol. Other reported competitor scores come from the official leaderboard at maximum reasoning effort.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **Analog Design Bench。** MiniMax-M4 与 Fable 5.2 使用 Claude Code 内部评估，每个任务分别运行三次和一次。其他分数来自官方榜单。
- **Razavi-Bench。** MiniMax-M4 按官方协议内部评估。其他竞品报告分数来自最大推理强度下的官方榜单。

</div>
</div>
<div class="bilingual-pair" id="S262">
<div class="bilingual-meta"><span class="bilingual-source">p.77 · S262</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Finance & Business

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**金融与商业**

</div>
</div>
<div class="bilingual-pair" id="S263">
<div class="bilingual-meta"><span class="bilingual-source">p.77 · S263</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

- **Finance Agent v2.** Scores evaluated and provided by Vals.ai.
- **Vals Finance Index.** Scores evaluated and provided by Vals.ai. Source: https://www.vals.ai/benchmarks/finance_index.
- **Frontier Finance.** Internally evaluated using a LangChain (Chase, 2022) reimplementation of Finance Agent v2, with three M3.1-Flash judging runs and majority voting.
- **Banker Tool Bench.** Internally evaluated using OpenCode 1.17.18, with M3.1-Flash as the judge model.
- **EMB.** Scores evaluated and provided by Vals.ai.
- **Tax Agent Bench.** Scores evaluated and provided by Vals.ai.
- **YC-Bench (Net Worth, USD).** Internally evaluated using the official harness, reporting the mean across seeds 1, 2, and 3, with the latest 20 conversation turns retained.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- **Finance Agent v2。** 分数由 Vals.ai 评估并提供。
- **Vals Finance Index。** 分数由 Vals.ai 评估并提供。来源：https://www.vals.ai/benchmarks/finance_index。
- **Frontier Finance。** 使用基于 LangChain（Chase, 2022）的 Finance Agent v2 重实现内部评估，进行三次 M3.1-Flash 评判运行并多数投票。
- **Banker Tool Bench。** 使用 OpenCode 1.17.18 内部评估，以 M3.1-Flash 作为评判模型。
- **EMB。** 分数由 Vals.ai 评估并提供。
- **Tax Agent Bench。** 分数由 Vals.ai 评估并提供。
- **YC-Bench（净资产，美元）。** 使用官方框架内部评估，报告种子 1、2、3 的均值，保留最近 20 个对话轮次。

### C. Newton–Schulz Iterations（Newton–Schulz 迭代）

</div>
</div>
<div class="bilingual-pair" id="S264">
<div class="bilingual-meta"><span class="bilingual-source">p.78 · S264</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We use Newton–Schulz iterations to approximate the matrix sign function $\mathrm{msign}(X)$, where $X$ is scaled such that all of its singular values lie below 1. We orient $X$ so that the Gram matrix $X_kX_k^\top$ is formed along its smaller dimension (transposing $X$ if it has more rows than columns, and transposing back afterward). Starting from $X_0=X$, each step $k=1,\ldots,10$ takes the form

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们使用 Newton–Schulz 迭代近似矩阵符号函数 $\mathrm{msign}(X)$，其中 $X$ 经过缩放，使其所有奇异值都小于 1。我们调整 $X$ 的朝向，使 Gram 矩阵 $X_kX_k^\top$ 沿较小维度形成（如果行数多于列数，则先转置 $X$，之后再转置回来）。从 $X_0=X$ 出发，每一步 $k=1,\ldots,10$ 的形式为

</div>
</div>
<div class="paper-equation" id="E037">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (37)</span><span class="paper-equation-source">p.78</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/minimax-m4/equations/eq-037.png" alt="Equation (37)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S265">
<div class="bilingual-meta"><span class="bilingual-source">p.78 · S265</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where the iteration-specific coefficients $a_k$, $b_k$, and $c_k$ are given in Table 3.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中各步系数 $a_k$、$b_k$、$c_k$ 见表 3。

</div>
</div>
<div class="paper-table" id="T003">
<div class="paper-table-head"><span class="paper-table-title">表 3：M4 使用的 10 步 Newton–Schulz 调度系数</span><span class="paper-table-source">p.77 · 表注</span></div>
<div class="paper-media paper-media-wide"><img src="/images/papers/minimax-m4/tables/table-03.png" alt="表 3" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Table 3 | Coefficients of the 10-step Newton–Schulz schedule used in M4.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>表 3：M4 使用的 10 步 Newton–Schulz 调度系数。</p>
</div>
</div>


## 原文来源与版权

- **原文**：MiniMax-M4: Scaling Model Intelligence Under Compute Constraints，MiniMax，2026-12-03，共 78 页。
- **原始文件**：`MiniMax_M4_Technical_Report.pdf`。
- **官方研究页**：[MiniMax-AI/Research](https://github.com/MiniMax-AI/Research)（报告内引用的 MiniMax 研究页面）。
- **版权**：© 2026 MiniMax. All rights reserved. 原文版权归 MiniMax 所有。
- **译本说明**：本页为非官方中英对照译本，仅供学习与研究使用；译文由 AI 辅助生成，专有名词、数字、引用与公式以原文为准。若涉及版权问题，请联系站点维护者删除。
