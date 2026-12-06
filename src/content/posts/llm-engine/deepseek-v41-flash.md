---
title: "DeepSeek-V4.1-Flash 技术报告：把 KV 缓存压缩推到极限（中英对照）"
published: 2026-12-07T12:00:00+08:00
description: "DeepSeek-V4.1-Flash 技术报告全文段落级中英对照：552B 多模态 MoE、CED 非对称架构、CSA2 跨层 KV 复用、FP4 KV 缓存（890 B/token）、Engram、DSpark 与后训练。"
tags: [DeepSeek, MoE, KV Cache, CSA2, 长上下文, 技术报告]
category: LLM Engine
bilingual: true
image: "/images/papers/deepseek-v41-flash/figures/fig-01.png"
draft: false
---

> **原文标题**：DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression  
> **中文标题**：DeepSeek-V4.1-Flash：突破 KV 缓存压缩的极限  
> **原文作者**：DeepSeek-AI  
> **原文来源**：arXiv:2609.19969，2026-09-10，共 51 页  
> **官方 PDF**：[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)  
> **版权声明**：原文版权归 DeepSeek-AI 所有。本页为非官方中英对照译本，仅供学习与研究；原文权利归 DeepSeek-AI 所有。  
> **说明**：本文为段落级中英对照阅读稿；公式、图表与算法按原文位置裁剪，图表保留原文并配中文图注；参考文献保留英文原文。  
> **阅读模式**：页面顶部可切换「中英对照 / 中文 / English」。中英对照模式下，浅色块为英文原文，下方为中文译文。  

## 摘要（Abstract）  <!-- Abstract | p.1 -->

<div class="bilingual-pair" id="S001">
<div class="bilingual-meta"><span class="bilingual-source">p.1 · S001</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The widespread adoption of long-horizon agents has made model workloads increasingly input-heavy. Although prior work has substantially reduced the cost of long-context computation, prefill remains computationally expensive, and large KV caches continue to strain HBM and SSD capacity and data-transfer bandwidth. Together, these compute, storage, and bandwidth demands constitute the primary bottleneck to further lowering deployment costs. To address this challenge, we introduce DeepSeek-V4.1-Flash, a multimodal Mixture-of-Experts (MoE) model with 552B backbone parameters and support for contexts of up to one million tokens. With its Causal Encoder-Decoder (CED) architecture, the model activates 16B parameters per token during decode but only 8B parameters during prefill, substantially improving cost efficiency for agentic workloads. To push the limits of KV cache compression, DeepSeek-V4.1-Flash combines cross-layer KV cache reuse in Compressed Sparse Attention 2 (CSA2) with FP4 KV caching. These designs reduce its global KV cache footprint (always in HBM) to 890 bytes per token, roughly 1/4 of the corresponding footprint of DeepSeek-V4-Flash. Further, through a dedicated deployment optimization known as SWA Bounded Replay, DeepSeek-V4.1-Flash reduces its persistent KV cache footprint (always on SSD or in host memory) to roughly 1/8 of that of DeepSeek-V4-Flash. Despite its much smaller KV cache footprint, the model delivers substantially better performance than the baseline. In addition, we streamline the DeepSeek-V4 architecture and introduce several efficient architectural extensions. We pretrain DeepSeek-V4.1-Flash on a multimodal corpus comprising 45T tokens and conduct comprehensive post-training, yielding strong performance across diverse text-based and multimodal agentic scenarios. Model checkpoints are available at https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

长时程智能体的广泛采用，使模型工作负载日益呈现输入密集的特征。尽管已有工作已大幅降低了长上下文计算的开销，但预填充（prefill）的计算代价依然高昂，而庞大的 KV 缓存也持续对 HBM 与 SSD 容量以及数据传输带宽造成压力。这些计算、存储与带宽需求共同构成了进一步降低部署成本的主要瓶颈。为应对这一挑战，我们提出 DeepSeek-V4.1-Flash，这是一个混合专家（MoE）多模态模型，主干参数规模为 552B，支持最长一百万 token 的上下文。得益于其因果编码器-解码器（CED）架构，该模型在解码（decode）阶段每个 token 激活 16B 参数，而在预填充阶段仅激活 8B 参数，显著提升了智能体工作负载的成本效率。为突破 KV 缓存压缩的极限，DeepSeek-V4.1-Flash 在压缩稀疏注意力 2（CSA2）中结合了跨层 KV 缓存复用与 FP4 KV 缓存。这些设计将其全局 KV 缓存占用（始终位于 HBM 中）降至每 token 890 字节，约为 DeepSeek-V4-Flash 对应占用的 1/4。此外，通过一项名为 SWA 有界重放的专用部署优化，DeepSeek-V4.1-Flash 将其持久化 KV 缓存占用（始终位于 SSD 或主机内存中）降至约为 DeepSeek-V4-Flash 的 1/8。尽管 KV 缓存占用大幅缩小，该模型的性能仍显著优于基线。此外，我们精简了 DeepSeek-V4 的架构，并引入了若干高效的架构扩展。我们在包含 45T token 的多模态语料上对 DeepSeek-V4.1-Flash 进行预训练，并开展了全面的后训练，使其在基于文本与多模态的多样化智能体场景中均取得强劲表现。模型检查点见 https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash。

</div>
</div>
<figure class="paper-figure" id="F001">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 1：（a）DeepSeek-V4.1-Flash 与同类模型在智能体基准上的表现</span><span class="paper-figure-source">p.1 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-01.png" alt="图 1" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 1 | (a) Performance of DeepSeek-V4.1-Flash and its counterparts on agentic benchmarks. (b) Global KV cache size per token (in bytes) across generations of DeepSeek models, highlighting DeepSeek’s sustained efforts to reduce context memory requirements. DeepSeek-V4.1-Flash achieves approximately 4-fold and 437-fold reductions in per-token global KV cache size relative to DeepSeek-V4-Flash and DeepSeek-V1, respectively.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 1 |（a）DeepSeek-V4.1-Flash 与同类模型在智能体基准上的表现。（b）各代 DeepSeek 模型每 token 的全局 KV 缓存大小（字节），体现 DeepSeek 持续降低上下文内存需求的努力。相对于 DeepSeek-V4-Flash 和 DeepSeek-V1，DeepSeek-V4.1-Flash 的每 token 全局 KV 缓存分别缩小约 4 倍和 437 倍。</p>
</div>
</figure>


## 1. 引言  <!-- 1. Introduction | p.4 -->

<div class="bilingual-pair" id="S002">
<div class="bilingual-meta"><span class="bilingual-source">p.4 · S002</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Applications of long-horizon agents have expanded rapidly in recent years, making ultra-long-context processing an increasingly important model workload. Supporting such workloads requires not only efficient long-sequence processing, but also the persistent storage, reuse, and transfer of large KV caches. KV cache management has therefore become a foundational capability for model deployment, while introducing substantial challenges across computation, storage, and communication. Prior advances in sparse attention (DeepSeek-AI, 2025, 2026b) have significantly reduced the computational cost of long-sequence processing, making persistent storage and data movement increasingly prominent bottlenecks.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

近年来，长时程智能体的应用迅速扩展，使超长上下文处理日益成为一类重要的模型工作负载。支撑此类工作负载不仅需要高效的长序列处理，还需要对大规模 KV 缓存进行持久化存储、复用与传输。因此，KV 缓存管理已成为模型部署的一项基础能力，同时在计算、存储与通信等方面带来了重大挑战。此前稀疏注意力方面的进展 (DeepSeek-AI, 2025, 2026b) 已显著降低了长序列处理的计算开销，使持久化存储与数据移动日益成为突出的瓶颈。

</div>
</div>
<div class="bilingual-pair" id="S003">
<div class="bilingual-meta"><span class="bilingual-source">p.4 · S003</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Specifically, DeepSeek-V4 (DeepSeek-AI, 2026b) combines a global attention branch spanning the full context with local Sliding-Window Attention (SWA). The global branch maintains global KV, comprising main KV and indexer K, while SWA maintains local KV states. For a fixed window size, SWA KV storage is bounded independently of sequence length. For sufficiently long sequences, global KV therefore dominates the runtime KV footprint, which is constrained by HBM capacity. In addition, certain KV are persisted for prefix reuse, referred to as persistent KV caches, which are constrained by SSD and host memory capacity. I/O and interconnect bandwidth also limit cache migration and loading. Together, these constraints limit serving throughput, increase deployment costs, and ultimately hinder the deployment and adoption of agents over longer task horizons and across broader application scenarios.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

具体而言，DeepSeek-V4 (DeepSeek-AI, 2026b) 将覆盖完整上下文的全局注意力分支与局部滑动窗口注意力（SWA）相结合。全局分支维护全局 KV（由主 KV 与索引器 K 组成），而 SWA 维护局部 KV 状态。在窗口大小固定时，SWA 的 KV 存储量有界，且与序列长度无关。因此，对于足够长的序列，全局 KV 主导运行时 KV 占用，而后者受 HBM 容量约束。此外，部分 KV 会被持久化以用于前缀复用，称为持久化 KV 缓存，其受 SSD 与主机内存容量约束。I/O 与互连带宽同样限制缓存的迁移与加载。这些约束共同限制了服务吞吐、提高了部署成本，并最终阻碍智能体在更长任务时程与更广泛应用场景中的部署与采用。

</div>
</div>
<div class="bilingual-pair" id="S004">
<div class="bilingual-meta"><span class="bilingual-source">p.4 · S004</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Further reducing the KV cache footprint is therefore critical to alleviating storage and communication bottlenecks and lowering the cost of long-context serving. To this end, we develop DeepSeek-V4.1-Flash, a multimodal Mixture-of-Experts (MoE) model designed for more aggressive KV cache compression. DeepSeek-V4.1-Flash has 552B backbone parameters, natively supports multimodal inputs, and accommodates contexts of up to one million tokens. We adopt a Causal Encoder-Decoder (CED) architecture, in which decoder global KV is projected from the final encoder hidden states. This design enables the model to activate 8B parameters per token during prefill and 16B during decode, which is particularly cost-effective for input-heavy agentic scenarios. Despite being considerably larger than DeepSeek-V4-Flash, DeepSeek-V4.1-Flash requires only approximately 1/4 as much runtime KV cache storage and 1/8 as much persistent KV cache storage at the same sequence length. Moreover, DeepSeek-V4.1-Flash delivers better overall performance than DeepSeek-V4-Flash.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，进一步降低 KV 缓存占用对于缓解存储与通信瓶颈、降低长上下文服务成本至关重要。为此，我们研发了 DeepSeek-V4.1-Flash，这是一个面向更激进 KV 缓存压缩而设计的多模态混合专家（MoE）模型。DeepSeek-V4.1-Flash 拥有 552B 主干参数，原生支持多模态输入，可容纳最长一百万 token 的上下文。我们采用因果编码器-解码器（CED）架构，其中解码器的全局 KV 由编码器最终隐藏状态投影得到。该设计使模型在预填充阶段每个 token 激活 8B 参数、在解码阶段激活 16B 参数，对于输入密集的智能体场景尤为经济高效。尽管规模远大于 DeepSeek-V4-Flash，DeepSeek-V4.1-Flash 在相同序列长度下所需的运行时 KV 缓存存储仅约为其 1/4，持久化 KV 缓存存储仅约为其 1/8。此外，DeepSeek-V4.1-Flash 的整体性能优于 DeepSeek-V4-Flash。

</div>
</div>
<div class="bilingual-pair" id="S005">
<div class="bilingual-meta"><span class="bilingual-source">p.4 · S005</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

This level of KV cache compression is achieved through joint optimizations in model architecture, cache precision, and deployment strategy. Conceptually, DeepSeek-V4 can be viewed as an SWA-based local-processing backbone augmented with compressed global context. This perspective motivates us to focus on simplifying the global branch while largely preserving the local attention design. At the architectural level, we design Compressed Sparse Attention 2 (CSA2), which applies cross-layer reuse to global KV (including main KV and indexer K) and Top-K indices to substantially reduce KV cache storage. CSA2 has three statically assigned modes: Full, Reindex, and Reuse. Full Mode generates global KV and performs indexing. Reindex Mode reuses the global KV from a preceding layer, and uses its own indexer Q to rescore the shared indexer K and select fresh Top-K indices. Reuse Mode reuses both global KV and the Top-K indices in a preceding layer, and directly performs sparse attention. In all three modes, each layer retains its own global Q and SWA KV. Sharing global KV and indexer K reduces duplicated cache storage. In addition, different from DeepSeek-V4 that employs the Compressed Sparse Attention (CSA)–Heavily Compressed Attention (HCA) hybrid architecture, DeepSeek-V4.1-Flash uses pure CSA2. At the cache-precision level, we use FP4 global KV caches during training with only marginal performance degradation. Together, CSA2 and FP4 KV caching reduce global KV cache storage to approximately 1/4 of that of DeepSeek-V4-Flash, as shown in Figure 1(b). At the deployment level, DeepSeek-V4.1-Flash, like DeepSeek-V4, uses Sliding-Window Attention (SWA) in every layer. In DeepSeek-V4, we use a hybrid strategy to balance the storage cost of persisting SWA KV caches against the computation required for exact reconstruction. Exact reconstruction requires replaying the most recent 𝐿× 𝑛win tokens, where 𝐿is the number of layers and 𝑛win is the SWA window size. In DeepSeek-V4.1-Flash, we introduce SWA Bounded Replay, which approximately reconstructs the required SWA KV states by replaying only the most recent 𝑛win tokens. Our experiments show that this incurs only negligible performance degradation. This finding establishes a new storage–computation trade-off, allowing us to avoid persisting SWA KV cache to SSD while incurring a small amount of prefill recomputation. With SWA Bounded Replay, the persistent KV cache footprint is further reduced to approximately 1/8 of that of DeepSeek-V4-Flash. Together, these optimizations greatly ease pressure on HBM and SSD capacity, reduce deployment costs, and pave the way for deployment at a larger scale.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这一水平的 KV 缓存压缩是通过在模型架构、缓存精度与部署策略上的联合优化实现的。在概念上，DeepSeek-V4 可视为一个以 SWA 为基础的局部处理主干，并辅以压缩的全局上下文。这一视角促使我们着重简化全局分支，同时基本保留局部注意力设计。在架构层面，我们设计了压缩稀疏注意力 2（CSA2），它对全局 KV（包括主 KV 与索引器 K）以及 Top-K 索引施加跨层复用，从而大幅降低 KV 缓存存储。CSA2 具有三种静态分配的模式：Full、Reindex 与 Reuse。Full 模式生成全局 KV 并执行索引。Reindex 模式复用前序层的全局 KV，并使用自身的索引器 Q 对共享的索引器 K 重新打分，选出新的 Top-K 索引。Reuse 模式同时复用前序层的全局 KV 与 Top-K 索引，直接执行稀疏注意力。在全部三种模式下，每一层均保留自身的全局 Q 与 SWA KV。共享全局 KV 与索引器 K 减少了重复的缓存存储。此外，与采用压缩稀疏注意力（CSA）–重度压缩注意力（HCA）混合架构的 DeepSeek-V4 不同，DeepSeek-V4.1-Flash 使用纯 CSA2。在缓存精度层面，我们在训练期间使用 FP4 全局 KV 缓存，性能仅有轻微下降。CSA2 与 FP4 KV 缓存共同将全局 KV 缓存存储降至约为 DeepSeek-V4-Flash 的 1/4，如图 1(b) 所示。在部署层面，与 DeepSeek-V4 一样，DeepSeek-V4.1-Flash 在每一层都使用滑动窗口注意力（SWA）。在 DeepSeek-V4 中，我们采用混合策略，在持久化 SWA KV 缓存的存储开销与精确重建所需的计算之间取得平衡。精确重建需要重放最近的 𝐿× 𝑛win 个 token，其中 𝐿 为层数，𝑛win 为 SWA 窗口大小。在 DeepSeek-V4.1-Flash 中，我们引入了 SWA 有界重放，仅通过重放最近的 𝑛win 个 token 来近似重建所需的 SWA KV 状态。实验表明，这仅带来可忽略的性能下降。这一发现建立了一种新的存储–计算权衡，使我们能够避免将 SWA KV 缓存持久化到 SSD，同时仅付出少量预填充重计算。借助 SWA 有界重放，持久化 KV 缓存占用进一步降至约为 DeepSeek-V4-Flash 的 1/8。这些优化共同大幅缓解了 HBM 与 SSD 容量的压力，降低了部署成本，并为更大规模的部署铺平了道路。

</div>
</div>
<figure class="paper-figure" id="F002">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 2：各代 DeepSeek 模型的单 token 解码 FLOPs 与上下文长度的关系</span><span class="paper-figure-source">p.5 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-02.png" alt="图 2" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 2 | Single-token Decode FLOPs versus context length across generations of DeepSeek models. We account for compute precision by weighting BF16, FP8, and FP4 operations by 1, 0.5, and 0.25, respectively. DeepSeek-V4.1-Flash maintains nearly constant Decode FLOPs as context length increases, substantially reducing the computational cost of long-context scenarios.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 2 | 各代 DeepSeek 模型的单 token 解码 FLOPs 与上下文长度的关系。计算量按精度加权：BF16、FP8、FP4 的权重分别为 1、0.5、0.25。随着上下文长度增加，DeepSeek-V4.1-Flash 的解码 FLOPs 几乎保持不变，显著降低长上下文场景的计算成本。</p>
</div>
</figure>


<div class="bilingual-pair" id="S006">
<div class="bilingual-meta"><span class="bilingual-source">p.5 · S006</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Complementing CED and CSA2, we further streamline the original DeepSeek-V4 architecture. Additionally, we upgrade the original mHC (Xie et al., 2026) design to Single-Pass mHC, with an accompanying Mega-mHC deployment kernel that halves activation memory traffic relative to the original four-kernel implementation. Furthermore, we integrate the Engram (Cheng et al., 2026b) conditional memory module to strengthen model capabilities. We also introduce the DSpark (Cheng et al., 2026a) speculative decoding architecture to improve decoding efficiency through semi-autoregressive draft generation and confidence-scheduled verification. With all the architectural improvements combined, the single-token Decode FLOPs of DeepSeek-V4.1-Flash remain nearly constant across context lengths. Figure 2 shows that extending the context length 256-fold, from 4K to 1M, increases its Decode FLOPs by only 1/4, significantly less than the growth observed for DeepSeek-V4-Flash.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

作为 CED 与 CSA2 的补充，我们进一步精简了原有的 DeepSeek-V4 架构。此外，我们将原有的 mHC (Xie et al., 2026) 设计升级为 Single-Pass mHC，并配套推出 Mega-mHC 部署内核，相比原有的四内核实现，其激活内存流量减半。我们进一步集成了 Engram (Cheng et al., 2026b) 条件记忆模块以增强模型能力。我们还引入了 DSpark (Cheng et al., 2026a) 推测解码架构，通过半自回归草稿生成与置信度调度验证来提升解码效率。综合所有架构改进，DeepSeek-V4.1-Flash 的单 token 解码 FLOPs 在不同上下文长度下几乎保持恒定。图 2 显示，将上下文长度扩展 256 倍，从 4K 到 1M，其解码 FLOPs 仅增加 1/4，显著小于 DeepSeek-V4-Flash 所观测到的增幅。

</div>
</div>
<div class="bilingual-pair" id="S007">
<div class="bilingual-meta"><span class="bilingual-source">p.5 · S007</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To fully realize the KV cache compression benefits of these architectural designs and further improve training and inference efficiency, we systematically co-optimize the training infrastructure and inference system for DeepSeek-V4.1-Flash, ensuring efficient and scalable large-scale multimodal training and long-context deployment. Training infrastructure supports disaggregated vision-encoder execution, balanced image sharding for long sequences, and cross-stage shared-state management for attention reuse. The inference system implements Encoder and Decoder SWA Bounded Replay paths. Further optimizations include communication–computation overlap, sharded Engram embedding tables, and inference kernel fusion. In particular, each CSA2 Reuse Mode layer executes with only 15 kernels during prefill and 11 during decode. We also separate long-lived global KV storage from short-lived encoder SWA KV in host memory, using bounded replay to approximately reconstruct missing encoder SWA states.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为充分实现这些架构设计带来的 KV 缓存压缩收益，并进一步提升训练与推理效率，我们为 DeepSeek-V4.1-Flash 系统性地协同优化了训练基础设施与推理系统，确保高效、可扩展的大规模多模态训练与长上下文部署。训练基础设施支持解耦的视觉编码器执行、面向长序列的均衡图像分片，以及用于注意力复用的跨阶段共享状态管理。推理系统实现了编码器与解码器的 SWA 有界重放路径。进一步的优化包括通信–计算重叠、分片的 Engram 嵌入表以及推理内核融合。特别地，每个 CSA2 Reuse 模式层在预填充阶段仅以 15 个内核执行，在解码阶段仅以 11 个内核执行。我们还将长生命周期的全局 KV 存储与主机内存中短生命周期的编码器 SWA KV 分离，利用有界重放来近似重建缺失的编码器 SWA 状态。

</div>
</div>
<div class="bilingual-pair" id="S008">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S008</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

During pre-training, we train DeepSeek-V4.1-Flash on a large-scale multimodal corpus comprising 45T tokens. Sparse attention is trained from scratch at a sequence length of 64K, without any dense attention warmup stages. After pre-training, the model possesses native multimodal capabilities and supports contexts of up to one million tokens. In our evaluations, DeepSeek-V4.1-Flash-Base achieves world knowledge, reasoning and coding abilities comparable to DeepSeek-V4-Pro-Base, and delivers 5%–10% improvements on held-out evaluations, using only 1/3 total parameters and 1/4 activated parameters. Together, these results highlight its strong parameter efficiency and reflect improvements in training data quality for real-world deployment.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在预训练阶段，我们在包含 45T token 的大规模多模态语料上训练 DeepSeek-V4.1-Flash。稀疏注意力在 64K 序列长度下从零开始训练，不设任何稠密注意力预热阶段。预训练后，模型具备原生多模态能力，并支持最长一百万 token 的上下文。在评估中，DeepSeek-V4.1-Flash-Base 的世界知识、推理与编程能力与 DeepSeek-V4-Pro-Base 相当，并在留出评估集上取得 5%–10% 的提升，而仅使用了 1/3 的总参数与 1/4 的激活参数。这些结果共同凸显了其强大的参数效率，也反映了面向真实部署的训练数据质量的提升。

</div>
</div>
<div class="bilingual-pair" id="S009">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S009</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Building on this base model, we conduct post-training to elicit its reasoning and agentic capabilities. In contrast to the architectural innovations described above, our post-training introduces no algorithmic innovation: the recipe follows the standard paradigm of supervised fine-tuning (SFT) followed by reinforcement learning (RL) and on-policy distillation (OPD), without any modification beyond well-established practice used in DeepSeek-V4 development (DeepSeek-AI, 2026b). All substantive changes lie instead in the data pipeline. We develop large-scale automated pipelines for data synthesis and environment construction, and progressively scale the data, tasks, and rollouts employed during RL, thereby extending the model’s capabilities across textual, multimodal, and agentic domains. Figure 1(a) summarizes DeepSeek-V4.1-Flash’s performance on core agentic benchmarks. Our evaluation shows that, despite its compact size, DeepSeek-V4.1-Flash exhibits a distinctive capability profile:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在此基座模型的基础上，我们开展后训练，以激发其推理与智能体能力。与上述架构创新不同，我们的后训练未引入任何算法创新：训练方案遵循监督微调（SFT）之后进行强化学习（RL）与同策略蒸馏（OPD）的标准范式，除 DeepSeek-V4 研发中已确立的实践外未作任何修改 (DeepSeek-AI, 2026b)。所有实质性变化则均在于数据流水线。我们开发了用于数据合成与环境构建的大规模自动化流水线，并逐步扩展强化学习过程中所使用的数据、任务与 rollout，从而将模型能力拓展至文本、多模态与智能体领域。图 1(a) 总结了 DeepSeek-V4.1-Flash 在核心智能体基准上的表现。评估表明，尽管规模紧凑，DeepSeek-V4.1-Flash 展现出独特的能力概况：

</div>
</div>
<div class="bilingual-pair" id="S010">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S010</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

• Reasoning. The model delivers strong reasoning ability, sustaining high accuracy on reasoning-intensive benchmarks such as mathematics and competitive programming, showing comparable performance with top open-source models, such as Kimi-K3(Team et al., 2026a) and DeepSeek-V4-Pro. • Agent. DeepSeek-V4.1-Flash achieves performance on par with closed-source frontier models across standard agentic benchmarks like Terminal-Bench 2.1 (Merrill et al., 2026), DeepSWE v1.1 (DataCurve, 2026), and AutomationBench (Shepard and Salimans, 2026). It has proven fully capable of handling everyday coding tasks and white-collar workflows. However, a gap with giant models remains on science-oriented agentic tasks, such as Terminal-Bench 4.0 (Marten et al., 2026a), that require expert-level domain knowledge. • Multimodal. Within the multimodal domain, the model surpasses top-tier open-source competitors like Kimi-K3 specifically on benchmarks evaluating visual reasoning and the interpretation of professional charts. Beyond formal metrics, it also exhibits practical utility in real-world visual agentic workflows, such as frontend development and office automation, where it can utilize rendered screen captures for visual inspection and self-correction. Nevertheless, we acknowledge that a distinct overall performance gap remains when compared to giant closed-source systems.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

- 推理。该模型具备强大的推理能力，在数学与竞技编程等推理密集型基准上持续保持高准确率，性能与 Kimi-K3 (Team et al., 2026a)、DeepSeek-V4-Pro 等顶尖开源模型相当。
- 智能体。DeepSeek-V4.1-Flash 在 Terminal-Bench 2.1 (Merrill et al., 2026)、DeepSWE v1.1 (DataCurve, 2026) 与 AutomationBench (Shepard and Salimans, 2026) 等标准智能体基准上，性能与闭源前沿模型相当。它已被证明完全能够处理日常编程任务与白领工作流。然而，在需要专家级领域知识的科学导向智能体任务（如 Terminal-Bench 4.0 (Marten et al., 2026a)）上，与巨型模型相比仍存在差距。
- 多模态。在多模态领域，该模型在评估视觉推理与专业图表解读的基准上尤其超越了 Kimi-K3 等顶尖开源竞争者。除形式化指标外，它在真实世界的视觉智能体工作流（如前端开发与办公自动化）中也展现出实用价值，能够利用渲染的屏幕截图进行视觉检查与自我纠正。尽管如此，我们承认，与巨型闭源系统相比，整体性能仍存在明显差距。

</div>
</div>
<div class="bilingual-pair" id="S011">
<div class="bilingual-meta"><span class="bilingual-source">p.6 · S011</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

These results indicate that DeepSeek-V4.1-Flash can already match closed-source frontier models on the vast majority of benchmarks, and is capable of completing over 95% of real-world tasks. Meanwhile, its small activation footprint yields low inference latency and serving cost. We therefore believe that DeepSeek-V4.1-Flash offers a favorable trade-off between capability and efficiency, and can serve as a fast, affordable assistant supporting the daily work of a broad population of users. In summary, DeepSeek-V4.1-Flash simultaneously improves model intelligence and inference efficiency while reducing deployment costs. It substantially lowers the cost barrier to deploying long-horizon agents at scale and creates new opportunities for their adoption across a broader range of scenarios. DeepSeek-V4.1-Flash also serves as a new starting point for our continued scaling efforts. Building on this foundation, we will pursue the joint scaling of model architecture, pre-training, and post-training to further explore the frontier of model intelligence.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这些结果表明，DeepSeek-V4.1-Flash 已能在绝大多数基准上与闭源前沿模型匹敌，并能够完成超过 95% 的真实世界任务。同时，其较小的激活占用带来了较低的推理延迟与服务成本。因此，我们认为 DeepSeek-V4.1-Flash 在能力与效率之间提供了有利的权衡，可作为一款快速、经济的助手，支撑广大用户的日常工作。总之，DeepSeek-V4.1-Flash 同时提升了模型智能与推理效率，并降低了部署成本。它大幅降低了规模化部署长时程智能体的成本门槛，并为其在更广泛场景中的采用创造了新机遇。DeepSeek-V4.1-Flash 也是我们持续推进规模化工作的新起点。在此基础上，我们将推进模型架构、预训练与后训练的联合扩展，进一步探索模型智能的前沿。

</div>
</div>
<figure class="paper-figure" id="F003">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 3：DeepSeek-V4.1-Flash 整体架构</span><span class="paper-figure-source">p.7 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-03.png" alt="图 3" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 3 | Overall architecture of DeepSeek-V4.1-Flash. The 40-layer network is divided into a causal encoder and a decoder, each with 20 layers. All feed-forward layers use standard DeepSeekMoE. The first two encoder layers use sliding window attention (SWA); the rest use Compressed Sparse Attention 2 (CSA2), with CSA2(ratio, mode) specifying the compression ratio and mode. The model also uses Single-Pass mHC, Engram, DSpark, and a Hierarchical Sparse Indexer.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 3 | DeepSeek-V4.1-Flash 整体架构。40 层网络分为因果编码器和解码器，各 20 层。所有前馈层使用标准 DeepSeekMoE。编码器前两层使用滑动窗口注意力（SWA），其余使用压缩稀疏注意力 2（CSA2），CSA2(ratio, mode) 指定压缩比和模式。模型还使用 Single-Pass mHC、Engram、DSpark 和分层稀疏索引器。</p>
</div>
</figure>


## 2. 模型架构  <!-- 2. Architecture | p.7 -->


### 2.1 总览  <!-- 2.1. Overview | p.7 -->

<div class="bilingual-pair" id="S012">
<div class="bilingual-meta"><span class="bilingual-source">p.7 · S012</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

DeepSeek-V4.1-Flash is a multimodal mixture-of-experts (MoE) Transformer that takes images and text as input and generates text autoregressively. Its language backbone comprises 40 causal Transformer layers, organized into a 20-layer causal encoder followed by a 20-layer decoder. Each layer incorporates both global attention and sliding window attention (SWA), except for the first two layers, which use SWA only. A vision encoder and an MLP projector convert images into visual embeddings that are processed jointly with text embeddings, with multimodal data incorporated from the start of language-model pre-training. Overall, DeepSeek-V4.1-Flash has 552B backbone parameters and 196B Engram parameters, activating 8B parameters per token during prefill and 16B during decode. Figure 3 illustrates the overall architecture of DeepSeek-V4.1-Flash.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

DeepSeek-V4.1-Flash 是一个多模态混合专家（MoE）Transformer，以图像和文本为输入，并自回归地生成文本。其语言主干由 40 个因果 Transformer 层组成，组织为 20 层因果编码器，后接 20 层解码器。每一层都同时包含全局注意力和滑动窗口注意力（SWA），但前两层例外，仅使用 SWA。视觉编码器与 MLP 投影器将图像转换为视觉嵌入，这些嵌入与文本嵌入联合处理，且多模态数据从语言模型预训练之初即被纳入。总体而言，DeepSeek-V4.1-Flash 拥有 552B 主干参数和 196B Engram 参数，预填充（prefill）阶段每个 token 激活 8B 参数，解码（decode）阶段激活 16B 参数。图 3 展示了 DeepSeek-V4.1-Flash 的整体架构。

</div>
</div>
<div class="bilingual-pair" id="S013">
<div class="bilingual-meta"><span class="bilingual-source">p.7 · S013</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The Causal Encoder–Decoder (CED) architecture and Compressed Sparse Attention 2 (CSA2) address complementary costs of long-context inference. CED constructs the decoder’s global key-value (KV) cache from encoder outputs, allowing most prompt tokens to bypass full decoder computation while retaining layer-local sliding-window attention. This nearly halves prefill computation, lowering the cost of processing new or uncached inputs in agentic workloads with growing contexts. CSA2 shares global KV across layers to reduce cache storage and reuses sparse selections to reduce indexing work. In the decoder, a Hierarchical Sparse Indexer restricts later indexers to a candidate pool selected by an earlier indexer, further reducing the number of entries scored per query.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因果编码器-解码器（CED）架构与压缩稀疏注意力 2（CSA2）针对长上下文推理中两类互补的开销。CED 由编码器输出构建解码器的全局键值（KV）缓存，使大多数提示 token 得以绕过完整的解码器计算，同时保留层局部的滑动窗口注意力。这几乎将预填充计算减半，降低了在上下文不断增长的智能体工作负载中处理新输入或未缓存输入的成本。CSA2 跨层共享全局 KV 以减少缓存存储，并复用稀疏选择以减少索引工作量。在解码器中，分层稀疏索引器将后续索引器限制在由较早索引器选出的候选池内，进一步减少每个查询需要打分的条目数量。

</div>
</div>
<div class="bilingual-pair" id="S014">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S014</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We retain the shared and fine-grained routed experts of DeepSeekMoE (Dai et al., 2024), and introduce modality-specific load balancing (Wang et al., 2024a) for image and text tokens. Single-Pass mHC (Xie et al., 2026) revises residual-stream mixing to enable more efficient kernel fusion, and Engram (Cheng et al., 2026b) adds sparsely accessed conditional memory. We omit the MTP module during backbone pre-training and use DSpark (Cheng et al., 2026a) for speculative decoding. We train DSpark separately after the backbone pre-training stage. Additionally, we compress the main KV cache to FP4 to further reduce storage overhead. The following sections describe these components and the corresponding optimization changes.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们保留了 DeepSeekMoE（Dai et al., 2024）的共享专家与细粒度路由专家，并为图像和文本 token 引入模态特定的负载均衡（Wang et al., 2024a）。Single-Pass mHC（Xie et al., 2026）改进了残差流混合方式，以实现更高效的内核融合；Engram（Cheng et al., 2026b）则增加了稀疏访问的条件记忆。我们在主干预训练期间省略 MTP 模块，并使用 DSpark（Cheng et al., 2026a）进行推测解码。我们在主干预训练阶段之后单独训练 DSpark。此外，我们将主 KV 缓存压缩至 FP4，以进一步降低存储开销。以下各节将介绍这些组件及相应的优化改动。


#### 2.1.1 多模态架构  <!-- 2.1.1. Multimodal Architecture | p.8 -->

</div>
</div>
<div class="bilingual-pair" id="S015">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S015</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The multimodal input pathway comprises a vision encoder and an MLP projector. For each input image, the vision encoder produces a spatial grid of visual features. A 3 × 3 pixel-unshuffle operation then rearranges each local neighborhood along the channel dimension, reducing the spatial resolution before the MLP projector maps the features to the hidden dimension of the language backbone. Finally, the resulting visual embeddings are inserted at the corresponding image-token positions in the input embedding sequence and processed jointly with text embeddings by the language backbone.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

多模态输入通路由视觉编码器和 MLP 投影器组成。对于每张输入图像，视觉编码器生成一个空间网格形式的视觉特征图。随后，3 × 3 的 pixel-unshuffle 操作沿通道维度重排每个局部邻域，在 MLP 投影器将特征映射到语言主干的隐藏维度之前降低空间分辨率。最后，所得的视觉嵌入被插入输入嵌入序列中对应的图像 token 位置，并由语言主干与文本嵌入联合处理。

</div>
</div>
<div class="bilingual-pair" id="S016">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S016</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

DeepSeek-ViT We train a vision encoder named DeepSeek-ViT from scratch to natively process images at varying resolutions. We build DeepSeek-ViT on the Vision Transformer (Dosovitskiy et al., 2021) architecture with several modifications. To accommodate inputs of arbitrary resolutions, we replace standard absolute positional embeddings with 2D-RoPE. To align the ViT more closely with LLM design principles, we replace the patch embedding layer’s convolution with a linear projection to ensure compatibility with the Muon optimizer. We also adopt RMSNorm (Zhang and Sennrich, 2019) for normalization and SwiGLU (Shazeer, 2020) as the activation function. Before feeding visual features into the LLM, we apply a pixel-unshuffle operation with 3 × 3 downsampling to reduce the visual token count by a factor of nine, effectively supporting input resolutions up to approximately 1344 × 1344 pixels.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

DeepSeek-ViT。我们从零训练了一个名为 DeepSeek-ViT 的视觉编码器，以原生方式处理不同分辨率的图像。我们基于 Vision Transformer（Dosovitskiy et al., 2021）架构构建 DeepSeek-ViT，并做了若干修改。为适应任意分辨率的输入，我们用 2D-RoPE 替换标准的绝对位置嵌入。为使 ViT 更贴近 LLM 的设计原则，我们将 patch 嵌入层的卷积替换为线性投影，以确保与 Muon 优化器兼容。我们还采用 RMSNorm（Zhang and Sennrich, 2019）进行归一化，并采用 SwiGLU（Shazeer, 2020）作为激活函数。在将视觉特征输入 LLM 之前，我们执行 3 × 3 下采样的 pixel-unshuffle 操作，将视觉 token 数量减少为原来的九分之一，从而有效支持最高约 1344 × 1344 像素的输入分辨率。

</div>
</div>
<div class="bilingual-pair" id="S017">
<div class="bilingual-meta"><span class="bilingual-source">p.8 · S017</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Multimodal Auxiliary-loss-free Load Balancing for MoEs Image and text tokens exhibit distinct representation distributions and may induce different expert-routing preferences in MoEs. Balancing their aggregate load may therefore obscure modality-specific imbalance. To address this issue, we extend auxiliary-loss-free load balancing (Wang et al., 2024a) by maintaining separate expert-wise correction biases for text and image tokens. During routing, each token uses the correction biases associated with its modality for expert selection, while the original routing scores are retained for weighting the selected expert outputs. After each training step, the two sets of biases are updated independently according to their respective expert loads. This design balances expert utilization within each modality and contributes to stable and efficient multimodal training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

MoE 的多模态无辅助损失负载均衡。图像与文本 token 表现出不同的表示分布，并可能在 MoE 中引发不同的专家路由偏好。因此，对二者合计负载进行均衡可能会掩盖模态特定的不均衡。为解决这一问题，我们扩展了无辅助损失负载均衡（Wang et al., 2024a），为文本 token 和图像 token 分别维护逐专家的校正偏置。在路由过程中，每个 token 使用与其模态对应的校正偏置进行专家选择，同时保留原始路由分数用于对所选专家的输出加权。每个训练步之后，两组偏置根据各自的专家负载独立更新。该设计在各模态内部均衡专家利用率，有助于实现稳定高效的多模态训练。


### 2.2 因果编码器-解码器（CED）  <!-- 2.2. Causal Encoder-Decoder (CED) | p.9 -->

</div>
</div>
<div class="bilingual-pair" id="S018">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S018</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In agentic workflows, frequent tool calls generate extensive prefill requests, imposing severe computational overhead when KV caches miss. To alleviate this prefill bottleneck, we propose the Causal Encoder-Decoder (CED) architecture, inspired by YoCo (Sun et al., 2024). YoCo reduces prefill computation by allowing the upper half of the layers to directly share the KV cache generated by the lower half. Building upon this concept, CED introduces a series of structural improvements to enhance both the overall KV cache capacity and the computational depth of KV generation. Consequently, CED successfully reduces nearly half of the prefill computation while maintaining performance comparable to the baseline.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在智能体工作流中，频繁的工具调用会产生大量预填充请求，当 KV 缓存未命中时会带来严重的计算开销。为缓解这一预填充瓶颈，我们提出因果编码器-解码器（CED）架构，其灵感来自 YoCo（Sun et al., 2024）。YoCo 通过让上半部分层直接共享下半部分层生成的 KV 缓存来减少预填充计算。在此概念基础上，CED 引入了一系列结构改进，以同时提升整体 KV 缓存容量和 KV 生成的计算深度。因此，CED 成功减少了近一半的预填充计算，同时保持与基线相当的性能。

</div>
</div>
<div class="bilingual-pair" id="S019">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S019</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For global attention, CED treats the bottom 𝐿/2 layers of the Transformer as the causal encoder. For the upper half layers (i.e., the decoder, 𝑙> 𝐿/2), the KV entries are not derived from their respective hidden states 𝐻𝑙. Instead, they are projected directly from the hidden state of the (𝐿/2)-th layer, 𝐻𝐿/2, using layer-dependent projection weights (𝑊𝐾𝑉 𝑙 and 𝑊𝑍 𝑙):

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于全局注意力，CED 将 Transformer 底部的 𝐿/2 层作为因果编码器。对于上半部分层（即解码器，𝑙> 𝐿/2），其 KV 条目不来自各自对应的隐藏状态 𝐻𝑙，而是利用与层相关的投影权重（𝑊𝐾𝑉 𝑙 和 𝑊𝑍 𝑙）直接从第 (𝐿/2) 层的隐藏状态 𝐻𝐿/2 投影得到：

</div>
</div>
<div class="paper-equation" id="E001">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (1)</span><span class="paper-equation-source">p.9</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-001.png" alt="Equation (1)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S020">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S020</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where 𝐶and 𝑍represent the KV entries and their corresponding compression weights, respectively. This design allows CED to compute only the first half of the layers during the prefill phase, acquiring the upper-layer global KV cache with minimal computational cost.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 𝐶 和 𝑍 分别表示 KV 条目及其对应的压缩权重。该设计使 CED 在预填充阶段仅计算前一半层，从而以最小的计算开销获得上层的全局 KV 缓存。

</div>
</div>
<div class="bilingual-pair" id="S021">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S021</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For sliding window attention (SWA), CED maintains the conventional layer-wise computation across all layers. Specifically, for any layer 𝑙, the local keys and values are derived directly from the current layer’s hidden state 𝐻𝑙. This design effectively increases the computational depth of local KV generation. However, maintaining this layer-wise computation necessitates an SWA replay process. During the prefill phase, computing the SWA KV cache for the decoder requires processing an additional 𝑛win × 𝐿/2 tokens (where 𝑛win denotes the window size). For multi-turn interactions with short prompts per turn, this computational overhead in the decoder becomes non-negligible. Fortunately, prior work (Chen et al., 2025) has shown that the actual effective receptive field of SWA is much smaller than the theoretical 𝑛win × 𝐿/2. Motivated by this observation, we introduce Decoder SWA Bounded Replay, which only prefills the last 𝑛win tokens of the prompt for the SWA computation, thereby significantly reducing the computational cost. Further details are provided in Section 3.2.2.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于滑动窗口注意力（SWA），CED 在所有层上保持传统的逐层计算。具体而言，对于任意层 𝑙，局部键和值直接由当前层的隐藏状态 𝐻𝑙 得到。该设计有效提升了局部 KV 生成的计算深度。然而，维持这种逐层计算需要 SWA 重放过程。在预填充阶段，为解码器计算 SWA KV 缓存需要额外处理 𝑛win × 𝐿/2 个 token（其中 𝑛win 表示窗口大小）。对于每轮提示较短的多轮交互，解码器中的这一计算开销不可忽视。所幸，先前的工作（Chen et al., 2025）表明，SWA 的实际有效感受野远小于理论上的 𝑛win × 𝐿/2。受此观察启发，我们引入解码器 SWA 有界重放，它仅对提示中最后 𝑛win 个 token 进行预填充以完成 SWA 计算，从而显著降低计算开销。更多细节见第 3.2.2 节。

</div>
</div>
<div class="bilingual-pair" id="S022">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S022</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Overall, for a sequence length 𝑁≫𝑛win, CED reduces the prefill complexity from O(𝑁𝐿) to O(𝑁𝐿/2 + 𝑛win × 𝐿/2) ≈O(𝑁𝐿/2), effectively halving the overall computation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

总体而言，对于序列长度 𝑁≫𝑛win，CED 将预填充复杂度从 O(𝑁𝐿) 降至 O(𝑁𝐿/2 + 𝑛win × 𝐿/2) ≈O(𝑁𝐿/2)，相当于将整体计算量减半。


### 2.3 压缩稀疏注意力 2（CSA2）  <!-- 2.3. Compressed Sparse Attention 2 (CSA2) | p.9 -->

</div>
</div>
<div class="bilingual-pair" id="S023">
<div class="bilingual-meta"><span class="bilingual-source">p.9 · S023</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Serving long contexts requires controlling both KV cache storage and attention computation. These costs can be reduced along three multiplicative dimensions: the entry size, where GQA (Ainslie et al., 2023) reduces the number of KV heads and MLA (DeepSeek-AI, 2024) shares a small latent across heads; the sequence dimension, where every 𝑚tokens are compressed into one entry, like CSA and HCA in DeepSeek-V4 (DeepSeek-AI, 2026b); and the layer dimension, where some layers reuse the caches (Brandon et al., 2024) and selections of other layers instead of keeping their own, or are replaced altogether by more efficient layers. Prior work has shown that compression along the layer dimension is effective: IndexCache (Bai et al., 2026) reuses Top-K indices across layers to cut indexer computation; YOIO (Sun et al., 2026b) computes the sparse routing once and shares it across all layers; and HySparse (Gao et al., 2026) lets sparse layers reuse the KV cache of dense layers. However, index reuse alone saves no main KV storage, network-wide routing sharing limits performance, and hybrid designs still retain full attention layers; more importantly, none of these methods covers all three multiplicative dimensions.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

服务长上下文需要同时控制 KV 缓存存储与注意力计算。这些成本可以沿三个相乘的维度降低：条目大小维度，GQA（Ainslie et al., 2023）减少 KV 头数量，MLA（DeepSeek-AI, 2024）在各头之间共享一个小型潜变量；序列维度，每 𝑚 个 token 被压缩为一个条目，如 DeepSeek-V4（DeepSeek-AI, 2026b）中的 CSA 和 HCA；以及层维度，某些层复用其他层的缓存（Brandon et al., 2024）和选择结果，而不保留自身的缓存与选择，或者被更高效的层整体替换。先前的工作表明，沿层维度的压缩是有效的：IndexCache（Bai et al., 2026）跨层复用 Top-K 索引以减少索引器计算；YOIO（Sun et al., 2026b）只计算一次稀疏路由并在所有层间共享；HySparse（Gao et al., 2026）让稀疏层复用稠密层的 KV 缓存。然而，仅复用索引并不能节省主 KV 存储，全网络范围的路由共享会限制性能，混合设计仍保留完整的注意力层；更重要的是，这些方法均未覆盖全部三个相乘的维度。

</div>
</div>
<figure class="paper-figure" id="F004">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 4：CSA2 的三种运行模式</span><span class="paper-figure-source">p.10 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-04.png" alt="图 4" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 4 | Three operating modes of CSA2. The modes differ in how they obtain main KV, indexer K, and Top-K indices. Green blocks indicate quantities computed in the current layer; yellow blocks indicate main KV and indexer K reused from the most recent Full Mode layer; while red blocks indicate Top-K indices reused from the most recent index-producing (Full or Reindex Mode) layer. All three modes compute main Q and SWA KV in the current layer.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 4 | CSA2 的三种运行模式。三种模式在获取主 KV、索引器 K 和 Top-K 索引的方式上不同。绿色块表示当前层计算的量；黄色块表示复用自最近一个 Full 模式层的主 KV 和索引器 K；红色块表示复用自最近一个产生索引的层（Full 或 Reindex 模式）的 Top-K 索引。三种模式都在当前层计算主 Q 和 SWA KV。</p>
</div>
</figure>


<div class="bilingual-pair" id="S024">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S024</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

CSA2 exploits the three dimensions jointly: it shares main KV and indexer K across layers and allows layers to reuse Top-K indices, with cache sharing and index reuse decoupled. It combines these reuse strategies with a simplified compressor and a Hierarchical Sparse Indexer that narrows the search domain of subsequent indexing layers in the Decoder.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

CSA2 联合利用这三个维度：它跨层共享主 KV 与索引器 K，并允许各层复用 Top-K 索引，且缓存共享与索引复用相互解耦。它将上述复用策略与简化的压缩器以及分层稀疏索引器相结合，后者收窄了解码器中后续索引层的搜索范围。

</div>
</div>
<div class="bilingual-pair" id="S025">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S025</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Similar to CSA, CSA2 includes a lightweight indexer that scores the main KV entries using indexer Q and indexer K and selects the Top-K entries for each query. Each Q attends to the selected entries together with the layer-local sliding-window KV (SWA KV). CSA2 also includes the uncompressed main KV setting as a special case with a compression ratio of 1. Meanwhile, CSA2 simplifies both the compressor and the indexer. In CSA, a compression ratio of 𝑚produces each main KV entry from 2𝑚original KV cache entries, with overlapping source entries for adjacent compressed entries. It also includes absolute positional embedding to encode the positions of these 2𝑚entries during compression. CSA2 removes this overlap and absolute positional embedding. In addition, CSA2 obtains indexer K by projecting main KV entries, replacing CSA’s separate compression path from hidden states. Both designs simplify the implementation and increase the training efficiency.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

与 CSA 类似，CSA2 包含一个轻量级索引器，它使用索引器 Q 和索引器 K 对主 KV 条目打分，并为每个查询选出 Top-K 条目。每个 Q 关注选中的条目以及层局部的滑动窗口 KV（SWA KV）。CSA2 还将未压缩的主 KV 设置作为一种特例纳入，其压缩比为 1。同时，CSA2 简化了压缩器和索引器。在 CSA 中，压缩比 𝑚 会由 2𝑚 个原始 KV 缓存条目生成每个主 KV 条目，且相邻的压缩条目具有重叠的源条目。它还在压缩过程中使用绝对位置嵌入来编码这 2𝑚 个条目的位置。CSA2 移除了这种重叠和绝对位置嵌入。此外，CSA2 通过对主 KV 条目进行投影来获得索引器 K，取代了 CSA 中从隐藏状态出发的独立压缩路径。这两项设计都简化了实现并提高了训练效率。

</div>
</div>
<div class="bilingual-pair" id="S026">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S026</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Sections 2.3.1 and 2.3.2 describe the cross-layer reuse strategies and the Hierarchical Sparse Indexer, respectively.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

第 2.3.1 节和第 2.3.2 节分别介绍跨层复用策略和分层稀疏索引器。


#### 2.3.1 跨层 KV 与索引复用  <!-- 2.3.1. Cross-Layer KV and Index Reuse | p.10 -->

</div>
</div>
<div class="bilingual-pair" id="S027">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S027</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Each CSA2 layer is statically assigned one of three modes: Full, Reindex, or Reuse. In all three modes, the layer computes its own query and SWA KV and uses them together with the selected main KV entries to produce a new attention output. The modes differ in how they obtain main KV, indexer K, and Top-K indices. Figure 4 illustrates the three modes.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

每个 CSA2 层被静态指定为三种模式之一：Full、Reindex 或 Reuse。在三种模式下，该层都计算自身的查询和 SWA KV，并将其与选中的主 KV 条目一起用于产生新的注意力输出。三种模式的差异在于获取主 KV、索引器 K 和 Top-K 索引的方式。图 4 展示了这三种模式。

</div>
</div>
<div class="bilingual-pair" id="S028">
<div class="bilingual-meta"><span class="bilingual-source">p.10 · S028</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Full Mode. The layer computes its own main KV and indexer Q, projects indexer K from that main KV, and runs the indexer to produce fresh Top-K indices. It therefore executes the complete CSA2 computation path and has the same component responsibilities as a complete CSA layer in DeepSeek-V4.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

Full 模式。该层计算自身的主 KV 和索引器 Q，从该主 KV 投影出索引器 K，并运行索引器以产生新的 Top-K 索引。因此，它执行完整的 CSA2 计算路径，其组件职责与 DeepSeek-V4 中完整的 CSA 层相同。

</div>
</div>
<figure class="paper-figure" id="F005">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 5：分层稀疏索引器</span><span class="paper-figure-source">p.11 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-05.png" alt="图 5" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 5 | Hierarchical Sparse Indexer. Each square represents a position; green squares mark selected indices, and blue rectangles mark blocks selected based on their maximum indexer scores. The decoder’s first CSA2 layer in Full mode selects its own Top-512 indices and builds a shared candidate pool from the selected blocks for subsequent layers. CSA2 layers in Reindex mode then select their Top-512 indices from this pool.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 5 | 分层稀疏索引器。每个方块代表一个位置；绿色方块标记被选中的索引，蓝色矩形标记根据最大索引分数选出的块。解码器第一个处于 Full 模式的 CSA2 层选出自己的 Top-512 索引，并用选中块构建共享候选池，供后续层使用。处于 Reindex 模式的 CSA2 层随后从该池中选择各自的 Top-512 索引。</p>
</div>
</figure>


<div class="bilingual-pair" id="S029">
<div class="bilingual-meta"><span class="bilingual-source">p.11 · S029</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Reindex Mode. The layer reuses the most recent available main KV from a preceding layer together with its corresponding indexer K. The indexer computes its own query, rescores the reused keys, and produces fresh Top-K indices. This allows the sparse selection to change across layers while main KV and indexer K remain shared.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

Reindex 模式。该层复用前面某个层最近可用的主 KV 及其对应的索引器 K。索引器计算自身的查询，对复用的键重新打分，并产生新的 Top-K 索引。这使得稀疏选择可以跨层变化，而主 KV 与索引器 K 保持共享。

</div>
</div>
<div class="bilingual-pair" id="S030">
<div class="bilingual-meta"><span class="bilingual-source">p.11 · S030</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Reuse Mode. The layer reuses the most recent available main KV and the latest Top-K indices computed against that main KV by a preceding layer in Full or Reindex Mode. It performs attention using this selection without computing indexer Q or evaluating index scores.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

Reuse 模式。该层复用最近可用的主 KV，以及前面某个处于 Full 或 Reindex 模式的层针对该主 KV 计算出的最新 Top-K 索引。它使用该选择执行注意力，而不计算索引器 Q 或评估索引分数。

</div>
</div>
<div class="bilingual-pair" id="S031">
<div class="bilingual-meta"><span class="bilingual-source">p.11 · S031</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Sharing main KV and indexer K reduces cache storage, while reusing Top-K indices avoids additional indexer computation. Reindex Mode preserves cache sharing while allowing the selected entries to change across layers. When CSA2 is combined with CED, the decoder layer assigned to Full Mode computes its own global KV from the hidden state of the (𝐿/2)-th layer, i.e. the last layer of the causal encoder. The Reindex and Reuse Modes are unchanged.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

共享主 KV 和索引器 K 可减少缓存存储，而复用 Top-K 索引则可避免额外的索引器计算。Reindex 模式在保持缓存共享的同时，允许选中的条目跨层变化。当 CSA2 与 CED 结合时，被指定为 Full 模式的解码器层由第 (𝐿/2) 层的隐藏状态计算自身的全局 KV，即因果编码器的最后一层。Reindex 模式与 Reuse 模式保持不变。


#### 2.3.2 分层稀疏索引器  <!-- 2.3.2. Hierarchical Sparse Indexer | p.11 -->

</div>
</div>
<div class="bilingual-pair" id="S032">
<div class="bilingual-meta"><span class="bilingual-source">p.11 · S032</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Cross-layer index reuse reduces the number of indexer evaluations, but the remaining indexers still score the full causally visible context. For extremely long contexts, this cost remains a major computational bottleneck. Prior work introduced indexer sparsity by scoring and pruning pooled block representations before token-level indexing (Xu et al., 2026b). We find that in the decoder, information from shallower indexers can naturally be used to restrict the candidates considered by deeper indexers without adding any extra state. We therefore introduce the Hierarchical Sparse Indexer, which is used only in the decoder of CED to reduce this repeated scoring during decode. For each query, the first layer assigned to Full Mode constructs a candidate pool that later re-indexing layers use as their search domain. For a fixed candidate-pool size, this changes the per-query cost of deeper indexers from linear in context length to constant. The mechanism is training-aware and introduced in post-training: the candidate restriction is applied identically during training and inference, so deeper indexers are optimized under the same search domain they use at inference. Figure 5 illustrates this process.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

跨层索引复用减少了索引器评估的次数，但其余索引器仍需对完整的因果可见上下文打分。对于极长的上下文，这一开销仍是主要的计算瓶颈。先前的工作通过在 token 级索引之前对池化的块表示进行打分和剪枝，引入了索引器稀疏性（Xu et al., 2026b）。我们发现，在解码器中，来自较浅索引器的信息可以自然地用于限制较深索引器所考虑的候选，而无需增加任何额外状态。因此，我们引入分层稀疏索引器，它仅用于 CED 的解码器中，以减少解码（decode）期间的重复打分。对于每个查询，第一个被指定为 Full 模式的层构建一个候选池，后续重新索引的层将其用作搜索范围。在候选池大小固定时，这将较深索引器每个查询的开销从随上下文长度线性增长变为常数。该机制具备训练感知能力，并在后训练阶段引入：候选限制在训练和推理期间以相同方式应用，因此较深索引器在其推理时所用的相同搜索范围内得到优化。图 5 展示了这一过程。

</div>
</div>
<div class="bilingual-pair" id="S033">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S033</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

This first Full Mode layer scores all causally visible main KV positions and produces the Top-K indices for its own attention. It also performs blockwise candidate selection: each block is assigned the maximum index score among its positions, and the blocks with the highest scores are selected. It then collects the positions covered by the selected blocks into a candidate pool larger than the final Top-K set. For example, selecting 2,048 blocks with 8 positions each yields 16,384 candidate positions. This pool defines where later indexers search; the final Top-K selection determines which main KV entries each layer reads.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

第一个 Full 模式层对所有因果可见的主 KV 位置打分，并为自身的注意力产生 Top-K 索引。它还执行逐块的候选选择：每个块被赋予其各位置中的最大索引分数，并选出分数最高的块。随后，它将被选中块所覆盖的位置汇集到一个比最终 Top-K 集合更大的候选池中。例如，选择 2,048 个块、每块 8 个位置，可得到 16,384 个候选位置。该候选池界定了后续索引器的搜索范围；最终的 Top-K 选择则决定每一层读取哪些主 KV 条目。

</div>
</div>
<div class="bilingual-pair" id="S034">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S034</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Subsequent layers in Reindex Mode score only the candidate positions for the corresponding query and select their own Top-K entries within that pool. Layers in Reuse Mode perform no new indexing and use the latest Top-K indices computed against the main KV they reuse. Thus, the candidate pool is shared across indexing layers, while their final selections can differ.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

处于 Reindex 模式的后续层仅对相应查询的候选位置打分，并在该候选池内选择各自的 Top-K 条目。处于 Reuse 模式的层不执行新的索引，而是使用针对其所复用的主 KV 计算出的最新 Top-K 索引。因此，候选池在各索引层之间共享，而它们的最终选择可以不同。

</div>
</div>
<div class="bilingual-pair" id="S035">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S035</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For a fixed candidate-pool size, the number of positions scored per query by each subsequent indexer is bounded independently of context length. The first Full Mode layer still scans the entire causally visible range. Hierarchical indexing therefore reduces the cost of later indexer evaluations while retaining the initial full-range pass.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在候选池大小固定时，每个后续索引器对每个查询打分的位置数量是有界的，且与上下文长度无关。第一个 Full 模式层仍需扫描整个因果可见范围。因此，分层索引在保留初始全范围扫描的同时，降低了后续索引器评估的开销。

### 2.4 高效架构扩展  <!-- 2.4. Efficient Architectural Extensions | p.12 -->


#### 2.4.1 Single-Pass mHC  <!-- 2.4.1. Single-Pass mHC | p.12 -->

</div>
</div>
<div class="bilingual-pair" id="S036">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S036</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In DeepSeek-V4, we introduced mHC (Xie et al., 2026), which maintains 𝑛residual streams between adjacent Transformer blocks. For each token, we denote these streams by 𝑋𝑙∈R𝑛×𝑑, where 𝑙is the block index and 𝑑is the hidden dimension. The streams are updated as follows:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 DeepSeek-V4 中，我们引入了 mHC（Xie et al., 2026），它在相邻 Transformer 块之间维护 𝑛 条残差流。对每个 token，我们将这些流记为 𝑋𝑙∈R𝑛×𝑑，其中 𝑙 为块索引，𝑑 为隐藏维度。这些流的更新方式如下：

</div>
</div>
<div class="paper-equation" id="E002">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (2)</span><span class="paper-equation-source">p.12</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-002.png" alt="Equation (2)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E003">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (3)</span><span class="paper-equation-source">p.12</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-003.png" alt="Equation (3)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E004">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (4)</span><span class="paper-equation-source">p.12</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-004.png" alt="Equation (4)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E005">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (5)</span><span class="paper-equation-source">p.12</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-005.png" alt="Equation (5)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S037">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S037</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where 𝐴𝑙∈R1×𝑛, 𝐶𝑙∈R𝑛×1 and 𝐵𝑙∈R𝑛×𝑛are token-wise coefficients predicted from 𝑋𝑙. The coefficient predictor H includes normalization and projection.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 𝐴𝑙∈R1×𝑛、𝐶𝑙∈R𝑛×1 和 𝐵𝑙∈R𝑛×𝑛 是由 𝑋𝑙 预测得到的逐 token 系数。系数预测器 H 包含归一化与投影。

</div>
</div>
<div class="bilingual-pair" id="S038">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S038</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Ideally, the residual transformation between two blocks is a single map from (𝑋𝑙−1,𝑌𝑙−1) to (𝑋𝑙, ˆ𝑋𝑙), where ˆ𝑋𝑙= 𝐴𝑙𝑋𝑙is the current block input and 𝑌𝑙−1 = F𝑙−1( ˆ𝑋𝑙−1) is the previous block output. Such a map requires (𝑛+ 1)𝑑reads and (𝑛+ 1)𝑑writes, giving a lower bound of (2𝑛+ 2)𝑑 on activation memory traffic. In practice, DeepSeek-V4 uses a multi-pass implementation of (2), with three kernels that execute sequentially due to data dependencies:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

理想情况下，两个块之间的残差变换是从 (𝑋𝑙−1,𝑌𝑙−1) 到 (𝑋𝑙, ˆ𝑋𝑙) 的单一映射，其中 ˆ𝑋𝑙= 𝐴𝑙𝑋𝑙 是当前块的输入，𝑌𝑙−1 = F𝑙−1( ˆ𝑋𝑙−1) 是前一个块的输出。这样的映射需要 (𝑛+ 1)𝑑 次读取和 (𝑛+ 1)𝑑 次写入，从而给出激活内存流量的下界 (2𝑛+ 2)𝑑。实践中，DeepSeek-V4 对式 (2) 采用多遍实现，由于数据依赖关系，三个内核依次执行：

</div>
</div>
<div class="bilingual-pair" id="S039">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S039</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The three kernels read (𝑛+ 1)𝑑, 𝑛𝑑and 𝑛𝑑values respectively and write (𝑛+ 1)𝑑in total. Including the pre-norm in F𝑙, the total activation memory traffic is (4𝑛+ 4)𝑑, twice the lower bound.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这三个内核分别读取 (𝑛+ 1)𝑑、𝑛𝑑 和 𝑛𝑑 个值，总共写入 (𝑛+ 1)𝑑 个值。计入 F𝑙 中的预归一化，激活内存流量总计为 (4𝑛+ 4)𝑑，是下界的两倍。

</div>
</div>
<div class="bilingual-pair" id="S040">
<div class="bilingual-meta"><span class="bilingual-source">p.12 · S040</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In H, the normalization weights are folded into the projection weights offline, and the RMS division is applied after the projection. Two of the three stages can therefore share one traversal of the residual: the residual update does not require a reduction across the hidden dimension, so each tile of 𝑋𝑙can be computed and immediately used to accumulate the projection outputs and the sum of squares needed to compute the RMS. Input mixing cannot be fused into this pass because 𝐴𝑙is not available until the reduction over all hidden tiles is complete. It therefore requires a second read of 𝑋𝑙. This second pass can also incorporate input pre-norm. This two-pass implementation would require (3𝑛+ 2)𝑑activation reads and writes in total, one additional read of 𝑋𝑙compared with the lower bound.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 H 中，归一化权重被离线折叠进投影权重，RMS 除法在投影之后施加。因此，三个阶段中的两个可以共享对残差的一次遍历：残差更新不需要跨隐藏维度进行归约，因此可以计算 𝑋𝑙 的每个分块，并立即将其用于累加投影输出以及计算 RMS 所需的平方和。输入混合无法融合进这一遍，因为在对所有隐藏分块完成归约之前，𝐴𝑙 尚不可用。因此它需要对 𝑋𝑙 进行第二次读取。这第二遍还可以并入输入预归一化。这种两遍实现总共需要 (3𝑛+ 2)𝑑 次激活读写，与下界相比多出一次对 𝑋𝑙 的读取。

</div>
</div>
<div class="bilingual-pair" id="S041">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S041</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We therefore introduce Single-Pass mHC, which shifts the input-mixing coefficients by one block, i.e. every block consumes the mixing coefficients produced by the previous one, so that the above dependency disappears:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，我们引入了 Single-Pass mHC，它将输入混合系数平移一个块，即每个块使用前一个块产生的混合系数，从而使上述依赖关系消失：

</div>
</div>
<div class="paper-equation" id="E006">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (6)</span><span class="paper-equation-source">p.13</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-006.png" alt="Equation (6)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S042">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S042</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Input mixing now uses 𝐴𝑙−1 instead of 𝐴𝑙, so it no longer depends on the coefficients computed from 𝑋𝑙. Each tile of 𝑋𝑙can therefore be used immediately for both input mixing and coefficient prediction, without waiting for the full reduction. Empirically, this shift incurs negligible performance degradation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

输入混合现在使用 𝐴𝑙−1 而非 𝐴𝑙，因此不再依赖于由 𝑋𝑙 计算出的系数。于是，𝑋𝑙 的每个分块都可以立即用于输入混合和系数预测，而无需等待完整的归约。经验上，这一平移带来的性能下降可以忽略不计。

</div>
</div>
<div class="bilingual-pair" id="S043">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S043</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For pre-training, we keep the existing multi-kernel implementation, since the shift only changes which mixing coefficients each block applies. For deployment, we fuse residual update, input mixing, and coefficient prediction into a single kernel, Mega-mHC. The kernel implements mHC with (3𝑛+ 2)𝑑activation reads and writes and Single-Pass mHC with (2𝑛+ 2)𝑑activation reads and writes. Mega-mHC processes 𝑋𝑙in tiles along the hidden dimension. Each tile is used to compute the mixed input and to accumulate the quantities needed to predict (𝐴𝑙, 𝐵𝑙, 𝐶𝑙) for the next block. The kernel also incorporates input pre-norm and FP8 conversion. The residual is thereby read once and written once, attaining the (𝑛+ 1)𝑑reads and (𝑛+ 1)𝑑writes of the ideal map and halving the activation memory traffic of our original implementation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于预训练，我们保留现有的多内核实现，因为这一平移只改变每个块所应用的混合系数。对于部署，我们将残差更新、输入混合和系数预测融合进单个内核，即 Mega-mHC。该内核以 (3𝑛+ 2)𝑑 次激活读写实现 mHC，并以 (2𝑛+ 2)𝑑 次激活读写实现 Single-Pass mHC。Mega-mHC 沿隐藏维度以分块方式处理 𝑋𝑙。每个分块用于计算混合输入，并累积预测下一个块的 (𝐴𝑙, 𝐵𝑙, 𝐶𝑙) 所需的量。该内核还并入了输入预归一化和 FP8 转换。由此，残差只被读取一次、写入一次，达到理想映射的 (𝑛+ 1)𝑑 次读取和 (𝑛+ 1)𝑑 次写入，并将我们原始实现的激活内存流量减半。


#### 2.4.2 Engram  <!-- 2.4.2. Engram | p.13 -->

</div>
</div>
<div class="bilingual-pair" id="S044">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S044</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We augment DeepSeek-V4.1-Flash with Engram (Cheng et al., 2026c), the conditional memory module introduced in our previous work to decouple memorization from computation. We follow the original Engram design—tokenizer compression, multi-head hashing, context-aware gating, and multi-branch integration—with two modifications. First, we omit the short causal convolution because its performance gains do not justify the added complexity in our inference stack. Second, we optimize the Engram embedding with momentum-based update followed by Sinkhorn balancing, as detailed in Section 2.5.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们为 DeepSeek-V4.1-Flash 引入了 Engram（Cheng et al., 2026c），这是我们此前工作中提出的条件记忆模块，用于将记忆与计算解耦。我们遵循原始 Engram 设计——分词器压缩、多头哈希、上下文感知门控和多分支集成——并做了两处修改。第一，我们省略了短因果卷积，因为其性能收益不足以证明在我们的推理栈中增加复杂性是合理的。第二，我们采用基于动量的更新后接 Sinkhorn 平衡来优化 Engram 嵌入，详见第 2.5 节。

</div>
</div>
<div class="bilingual-pair" id="S045">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S045</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We allocate 196B Engram parameters evenly across two modules. Each module uses 𝑁-gram orders {2, 3, 4}, with 8 hash heads and a total embedding dimension of 2048 per order. Each head indexes a table of approximately 16M entries, with table sizes chosen to be distinct primes. Both the embedding tables and the key/value projections use FP8 precision. The modules are placed at layers 1 and 14 (zero-indexed) to balance memory usage across training pipeline stages. During inference, deterministic addressing enables embeddings to be prefetched from host memory via background RDMA transfers, with prefetching for the first module overlapping computation in the first Transformer block. Further implementation details for Engram training and inference are discussed in Section 3.1.3.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们将 196B 的 Engram 参数均匀分配到两个模块中。每个模块使用 𝑁-gram 阶数 {2, 3, 4}，具有 8 个哈希头，每个阶数的总嵌入维度为 2048。每个头索引一张约含 16M 个条目的表，表大小选为互不相同的素数。嵌入表和键/值投影均采用 FP8 精度。这些模块被放置在第 1 层和第 14 层（从零开始索引），以平衡训练流水线各阶段的内存使用。在推理期间，确定性寻址使嵌入能够通过后台 RDMA 传输从主机内存预取，其中第一个模块的预取与第一个 Transformer 块中的计算重叠。Engram 训练和推理的更多实现细节在第 3.1.3 节中讨论。


#### 2.4.3 DSpark  <!-- 2.4.3. DSpark | p.13 -->

</div>
</div>
<div class="bilingual-pair" id="S046">
<div class="bilingual-meta"><span class="bilingual-source">p.13 · S046</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We equip DeepSeek-V4.1-Flash with DSpark (Cheng et al., 2026a), a speculative decoding module that combines semi-autoregressive drafting with confidence-scheduled verification.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们为 DeepSeek-V4.1-Flash 配备了 DSpark（Cheng et al., 2026a），这是一个将半自回归草稿生成与置信度调度验证相结合的推测解码模块。

</div>
</div>
<div class="bilingual-pair" id="S047">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S047</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The drafter comprises three Transformer blocks with a sliding attention window of 128 tokens. A single forward pass through these blocks computes base logits for five draft positions in parallel, while a lightweight Markov head models dependencies among the draft tokens. A confidence head predicts per-position conditional acceptance probabilities, which are used to estimate prefix survival probabilities. The scheduler combines these estimates with profiled engine throughput curves to dynamically select the verification length for each request, aiming to maximize expected system-wide token throughput under the current system load.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

草稿器由三个 Transformer 块组成，其滑动注意力窗口为 128 个 token。一次通过这些块的前向传播并行计算五个草稿位置的基础 logits，同时一个轻量级 Markov 头对草稿 token 之间的依赖关系建模。置信度头预测逐位置的条件接受概率，这些概率用于估计前缀存活概率。调度器将这些估计与经性能剖析的引擎吞吐曲线相结合，为每个请求动态选择验证长度，目标是在当前系统负载下最大化期望的全系统 token 吞吐量。

</div>
</div>
<div class="bilingual-pair" id="S048">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S048</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Unlike the MTP module in DeepSeek-V3 (DeepSeek-AI, 2024), which is trained jointly with the backbone throughout pre-training, DSpark is introduced in a dedicated stage after pre-training. In this stage, we train only DSpark while keeping the backbone frozen. During post-training, we continue to train DSpark alongside the backbone, without propagating gradients from the DSpark objective into the backbone. This keeps DSpark aligned with the evolving policy, enabling it to accelerate both online serving and rollout generation for RL and OPD.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

与 DeepSeek-V3（DeepSeek-AI, 2024）中的 MTP 模块不同，后者在整个预训练过程中与主干联合训练，DSpark 是在预训练之后的一个专门阶段引入的。在该阶段，我们仅训练 DSpark，同时保持主干冻结。在后训练期间，我们继续让 DSpark 与主干一同训练，但不将 DSpark 目标的梯度传播到主干中。这使 DSpark 与不断演化的策略保持一致，从而能够加速在线服务以及 RL 和 OPD 的 rollout 生成。


#### 2.4.4 FP4 主 KV 缓存  <!-- 2.4.4. FP4 Main KV Cache | p.14 -->

</div>
</div>
<div class="bilingual-pair" id="S049">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S049</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Long-context agent workloads require large per-request KV caches, increasing serving costs. DeepSeek-V4 already uses quantization-aware training (QAT) (Jacob et al., 2018) for FP4 indexer queries and keys, accelerating index computation and reducing the indexer cache size. We adopt the OCP-standard MXFP4 format (Rouhani et al., 2023) to support as many hardware platforms as possible, despite the higher accuracy of alternative formats in our experiments. We now extend QAT to the main KV cache, where FP4 reduces storage rather than accelerates matrix multiplication. Dequantizing cached values before attention allows us to use a more accurate format without requiring native matrix-multiplication support for that format, preserving compatibility across hardware platforms.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

长上下文智能体工作负载要求每个请求的 KV 缓存都很大，这增加了服务成本。DeepSeek-V4 已对 FP4 索引器查询和键使用量化感知训练（QAT）（Jacob et al., 2018），从而加速索引计算并减小索引器缓存大小。我们采用 OCP 标准的 MXFP4 格式（Rouhani et al., 2023），以支持尽可能多的硬件平台，尽管在我们的实验中替代格式具有更高的精度。现在，我们将 QAT 扩展到主 KV 缓存，在这里 FP4 减少的是存储，而非加速矩阵乘法。在注意力之前对缓存值进行反量化，使我们能够使用更精确的格式，而无需该格式的原生矩阵乘法支持，从而保持跨硬件平台的兼容性。

</div>
</div>
<div class="bilingual-pair" id="S050">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S050</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Among the approximately four-bit formats evaluated, we select E2M1 with one E4M3 scale per 16 channels, following NVFP4 (Alvarez et al., 2025) but omitting its second-level global scale to balance accuracy and simplicity. Omitting this scale leaves ample dynamic range for the main KV cache: the format supports magnitudes up to 448 × 6 = 2688, far above the cache’s magnitude bound. In DeepSeek-V4.1-Flash, the largest trained RMSNorm weight magnitude is approximately 1. After RMS normalization, the L2 norm of the 512-channel KV latent is at most approximately √ 512. RoPE preserves this norm, so the maximum absolute value across channels after rotation is also bounded by approximately √ 512 ≈22.6. Besides, the maximum magnitude observed during training is around 10. Therefore, omitting the global scale causes no measurable decrease in accuracy and simplifies the cache layout.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在已评估的约 4 比特格式中，我们选择 E2M1，每 16 个通道使用一个 E4M3 缩放因子，遵循 NVFP4（Alvarez et al., 2025），但省略其第二级全局缩放因子，以平衡精度与简洁性。省略该缩放因子为主 KV 缓存留下了充足的动态范围：该格式支持的幅值最高可达 448 × 6 = 2688，远高于该缓存的幅值上界。在 DeepSeek-V4.1-Flash 中，训练得到的 RMSNorm 权重最大幅值约为 1。经过 RMS 归一化后，512 通道 KV 潜变量的 L2 范数至多约为 √ 512。RoPE 保持该范数，因此旋转后各通道的最大绝对值的上界同样约为 √ 512 ≈22.6。此外，训练期间观测到的最大幅值约为 10。因此，省略全局缩放因子不会造成可测量的精度下降，并且简化了缓存布局。

</div>
</div>
<div class="bilingual-pair" id="S051">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S051</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To enable FP4 main KV cache storage in DeepSeek-V4.1-Flash, we introduce QAT during post-training. The non-RoPE and RoPE components use the same quantization format. We quantize the cache after RoPE: quantizing before RoPE yields only a marginal accuracy improvement in our experiments and would introduce additional overhead during decoding. We retain FP8 for the SWA KV cache due to its sensitivity to quantization. Compared with the FP8 main KV cache in DeepSeek-V4, this format nearly halves the storage footprint, both in HBM and when offloaded to SSD.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为在 DeepSeek-V4.1-Flash 中实现 FP4 主 KV 缓存存储，我们在后训练期间引入 QAT。非 RoPE 分量与 RoPE 分量使用相同的量化格式。我们在 RoPE 之后对缓存进行量化：在我们的实验中，在 RoPE 之前量化仅带来微小的精度提升，并且会在解码期间引入额外开销。由于 SWA KV 缓存对量化敏感，我们对其保留 FP8。与 DeepSeek-V4 中的 FP8 主 KV 缓存相比，该格式使存储占用几乎减半，无论是在 HBM 中还是卸载到 SSD 时。


### 2.5 优化  <!-- 2.5. Optimization | p.14 -->

</div>
</div>
<div class="bilingual-pair" id="S052">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S052</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Building upon the optimization configuration used in DeepSeek-V4, we make some new modifications to better align with the architectural design.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 DeepSeek-V4 所用优化配置的基础上，我们做了一些新的修改，以更好地契合架构设计。

</div>
</div>
<div class="bilingual-pair" id="S053">
<div class="bilingual-meta"><span class="bilingual-source">p.14 · S053</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

First, we use head-wise Muon, where Query weights are split by head before applying the Muon update. Here, we briefly discuss the motivation for such a design. By viewing Muon as a preconditioned gradient descent, vanilla Muon uses one preconditioner for all heads, whereas head-wise Muon provides different preconditioners for different heads. This design can better handle the heterogeneity across attention heads (Zhang et al., 2024; Zhang, 2026, Section 3). As a result, we observe that head-wise Muon outperforms vanilla Muon. The empirical advantage of head-wise Muon is also validated in GLM 5 (Zeng et al., 2026) and Kimi-K3 (Team et al., 2026a).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

第一，我们使用逐头 Muon，即在应用 Muon 更新之前按头拆分 Query 权重。这里，我们简要讨论这种设计的动机。若将 Muon 视为一种预条件梯度下降，则标准 Muon 对所有头使用同一个预条件子，而逐头 Muon 为不同的头提供不同的预条件子。这一设计能够更好地处理注意力头之间的异质性（Zhang et al., 2024; Zhang, 2026, Section 3）。因此，我们观察到逐头 Muon 优于标准 Muon。逐头 Muon 的经验优势也在 GLM 5（Zeng et al., 2026）和 Kimi-K3（Team et al., 2026a）中得到验证。

</div>
</div>
<div class="bilingual-pair" id="S054">
<div class="bilingual-meta"><span class="bilingual-source">p.15 · S054</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Second, applying Adam to the newly introduced Engram parameters substantially increases the optimizer-state memory footprint. To reduce memory usage during training, we instead optimize the Engram embedding tables, token embedding, and prediction head using a momentum-based update followed by Sinkhorn balancing. Sinkhorn balancing has previously been applied to linear-layer weight matrices in SinkGD (Scetbon et al., 2025); here, we extend it to these large parameter matrices. Like Muon, this approach requires only a momentum buffer while empirically outperforming Adam.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

第二，将 Adam 应用于新引入的 Engram 参数会大幅增加优化器状态的内存占用。为减少训练期间的内存使用，我们转而采用基于动量的更新后接 Sinkhorn 平衡，来优化 Engram 嵌入表、token 嵌入和预测头。Sinkhorn 平衡此前已在 SinkGD（Scetbon et al., 2025）中应用于线性层权重矩阵；在这里，我们将其扩展到这些大型参数矩阵。与 Muon 类似，该方法仅需一个动量缓冲区，同时在经验上优于 Adam。

</div>
</div>
<div class="bilingual-pair" id="S055">
<div class="bilingual-meta"><span class="bilingual-source">p.15 · S055</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Basic Configurations. We retain AdamW (Loshchilov and Hutter, 2019) for normalization-layer weights and other non-matrix parameters, including biases and scaling factors. We use Muon (Jordan et al., 2024) for the weight matrices of linear transformations in the language-model backbone, the Engram projection layers, and the vision-language projector. We use head-wise Muon for Query and Key weights. We apply decoupled weight decay and Nesterov momentum to Muon (Nesterov, 1983; Liu et al., 2025); normalization-layer weights are also subject to weight decay, whereas biases and scaling factors are not. The Sinkhorn-balanced update also uses Nesterov momentum but does not apply weight decay. During pre-training, we keep the vision encoder frozen until the learning-rate decay stage, while its final normalization layer and the vision–language projector remain trainable. At the onset of learning-rate decay, we unfreeze the vision encoder and optimize it jointly with the LLM with a smaller learning rate.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**基本配置。** 对于归一化层权重及其他非矩阵参数（包括偏置和缩放因子），我们保留 AdamW（Loshchilov and Hutter, 2019）。对于语言模型主干中线性变换的权重矩阵、Engram 投影层以及视觉-语言投影器，我们使用 Muon（Jordan et al., 2024）。对于 Query 和 Key 权重，我们使用逐头 Muon。我们对 Muon 施加解耦权重衰减和 Nesterov 动量（Nesterov, 1983; Liu et al., 2025）；归一化层权重同样受权重衰减约束，而偏置和缩放因子不受约束。Sinkhorn 平衡更新同样使用 Nesterov 动量，但不施加权重衰减。在预训练期间，我们保持视觉编码器冻结，直至学习率衰减阶段，同时其最后的归一化层和视觉-语言投影器保持可训练。在学习率衰减开始时，我们解冻视觉编码器，并以较小的学习率将其与 LLM 联合优化。

</div>
</div>
<div class="bilingual-pair" id="S056">
<div class="bilingual-meta"><span class="bilingual-source">p.15 · S056</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Sinkhorn-Balanced Updates for Engram / Embedding / Prediction Head. The complete procedure is summarized in Algorithm 1. At a high level, it follows the same workflow as Muon, with Sinkhorn balancing taking the place of Newton–Schulz orthogonalization. We denote the larger matrix dimension by 𝑚, which corresponds to the vocabulary size for embedding tables and prediction heads, and denote the hidden dimension by 𝑛.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**Engram / 嵌入 / 预测头的 Sinkhorn 平衡更新。** 完整流程总结于算法 1。概括而言，它遵循与 Muon 相同的工作流，只是由 Sinkhorn 平衡取代 Newton–Schulz 正交化。我们将较大的矩阵维度记为 𝑚，对于嵌入表和预测头，它对应词表大小；并将隐藏维度记为 𝑛。

</div>
</div>
<div class="bilingual-pair" id="S057">
<div class="bilingual-meta"><span class="bilingual-source">p.15 · S057</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Given the Nesterov momentum update b 𝐺𝑡, Sinkhorn balancing finds diagonal scaling matrices 𝐷𝑟and 𝐷𝑐such that

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

给定 Nesterov 动量更新 b 𝐺𝑡，Sinkhorn 平衡寻找对角缩放矩阵 𝐷𝑟 和 𝐷𝑐，使得

</div>
</div>
<div class="paper-equation" id="E007">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (7)</span><span class="paper-equation-source">p.15</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-007.png" alt="Equation (7)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S058">
<div class="bilingual-meta"><span class="bilingual-source">p.15 · S058</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Thus, the procedure approximately equalizes the row-wise and column-wise RMS of the update matrix. Here, one row corresponds to one token index or n-gram identity; and one column encodes one hidden feature. Sinkhorn balancing exploits this token–feature structure by normalizing along both rows and columns. For numerical stability, rows satisfying 𝜌𝑖⩽𝜏¯𝜌are masked. The factor √𝑛converts unit row ℓ2 norm into unit row-wise RMS. Separately, we adjust the effective learning rate as e𝜂𝑡= 𝛾𝜂𝑡to match the update magnitude of Adam. We set 𝛾= 0.18, which is close to the factor 0.2 used in Moonlight (Liu et al., 2025).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，该过程近似地均衡更新矩阵的行向和列向 RMS。这里，一行对应一个 token 索引或 n-gram 标识；而一列编码一个隐藏特征。Sinkhorn 平衡通过沿行和列两个方向进行归一化，来利用这种 token–特征结构。为数值稳定性起见，满足 𝜌𝑖⩽𝜏¯𝜌 的行会被掩码。因子 √𝑛 将单位行 ℓ2 范数转换为单位行向 RMS。另外，我们将有效学习率调整为 e𝜂𝑡= 𝛾𝜂𝑡，以匹配 Adam 的更新幅度。我们设 𝛾= 0.18，接近 Moonlight（Liu et al., 2025）中使用的因子 0.2。

</div>
</div>
<div class="paper-figure paper-algorithm" id="A001">
<div class="paper-figure-head"><span class="paper-figure-title">算法 1：带 Sinkhorn 平衡的动量更新</span><span class="paper-figure-source">p.16 · 算法</span></div>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/algorithms/algo-01.png" alt="算法 1" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Algorithm 1 | Momentum update with Sinkhorn balancing</p>
</div>
</div>


<div class="bilingual-pair" id="S059">
<div class="bilingual-meta"><span class="bilingual-source">p.15 · S059</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

More broadly, Sinkhorn balancing is closely related to optimizers that exploit matrix or tensor axis structure (Shazeer and Stern, 2018; Zhang et al., 2025a; Wen et al., 2025; Glentis et al., 2025; Deng et al., 2026; Yuan et al., 2026; Xu et al., 2026a). For example, Adafactor (Shazeer and Stern, 2018) conducts row- and column-wise normalization in a different manner, and Adam-mini (Zhang et al., 2025a) uses an alternative row-wise normalization for embedding tables and prediction head. These normalization strategies may differ in optimization performance and communication overhead. We leave more detailed investigation as a future direction.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

更广泛地说，Sinkhorn 平衡与利用矩阵或张量轴结构的优化器密切相关（Shazeer and Stern, 2018; Zhang et al., 2025a; Wen et al., 2025; Glentis et al., 2025; Deng et al., 2026; Yuan et al., 2026; Xu et al., 2026a）。例如，Adafactor（Shazeer and Stern, 2018）以不同方式进行行向和列向归一化，而 Adam-mini（Zhang et al., 2025a）对嵌入表和预测头采用另一种行向归一化。这些归一化策略可能在优化性能和通信开销上有所不同。我们将更详细的研究留作未来方向。

## 3. 通用基础设施  <!-- 3. General Infrastructures | p.16 -->


### 3.1 训练基础设施  <!-- 3.1. Training Infrastructure | p.16 -->


#### 3.1.1 多模态训练基础设施  <!-- 3.1.1. Multimodal Training Infrastructure | p.16 -->

</div>
</div>
<div class="bilingual-pair" id="S060">
<div class="bilingual-meta"><span class="bilingual-source">p.16 · S060</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Communication-Computation Overlap in Contrastive Learning. The vision encoder is first optimized with a contrastive objective before being fine-tuned with a generative next-token prediction loss. In the contrastive phase, the loss is computed over a full batch of text and vision pairs, so the features of both modalities must be all-gathered across data-parallel ranks, incurring substantial communication. Because the gradient of the text features depends only on the gathered visual features—and, symmetrically, the gradient of the visual features depends only on the gathered text features—each all-gather can be overlapped with the forward or backward pass instead of stalling the pipeline:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对比学习中的通信-计算重叠。视觉编码器首先以对比目标进行优化，随后使用生成式下一 token 预测损失进行微调。在对比阶段，损失在一整批文本与视觉对上计算，因此两种模态的特征都必须在数据并行 rank 间进行 all-gather，产生大量通信开销。由于文本特征的梯度仅依赖于收集到的视觉特征——对称地，视觉特征的梯度也仅依赖于收集到的文本特征——每次 all-gather 都可以与前向或反向传播重叠，而不必使流水线停顿：

</div>
</div>
<div class="bilingual-pair" id="S061">
<div class="bilingual-meta"><span class="bilingual-source">p.16 · S061</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Forward(𝑉) →Forward(𝑇) ∥AllGather(𝑉) →∇Text →Backward(𝑇) ∥AllGather(𝑇) →∇Vision →Backward(𝑉),

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

Forward(𝑉) →Forward(𝑇) ∥AllGather(𝑉) →∇Text →Backward(𝑇) ∥AllGather(𝑇) →∇Vision →Backward(𝑉),

</div>
</div>
<div class="bilingual-pair" id="S062">
<div class="bilingual-meta"><span class="bilingual-source">p.16 · S062</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where 𝑉and 𝑇denote the visual and text features, (𝐴∥𝐶) denotes the overlap of computation 𝐴 with communication 𝐶, and ∇denotes the gradient computation. In this schedule, the visual features are gathered during the text forward pass and the text features during the text backward pass, so that both all-gathers are hidden entirely behind useful computation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 𝑉 和 𝑇 表示视觉特征与文本特征，(𝐴∥𝐶) 表示计算 𝐴 与通信 𝐶 的重叠，∇ 表示梯度计算。在该调度中，视觉特征在文本前向传播期间收集，文本特征在文本反向传播期间收集，从而使两次 all-gather 都完全被有效计算所掩盖。

</div>
</div>
<div class="bilingual-pair" id="S063">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S063</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

End-to-End Parallelism. To handle the model and data heterogeneity between the vision encoder and the LLM (Zhang et al., 2025b), we adopt the disaggregated encoder design used in recent training systems (Team et al., 2025, 2026b). The vision encoder is replicated outside the LLM parameter tree, and each training step is divided into three phases: vision encoder forward, LLM forward/backward, and vision encoder backward. This separation prevents interference between vision encoder and LLM computation. Load-balanced vision processing is confined to the first and last phases, while the LLM phase remains free of vision computation and preserves the parallel strategy of text-only training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

端到端并行。为处理视觉编码器与 LLM 之间的模型和数据异构性（Zhang et al., 2025b），我们采用近期训练系统中所使用的解耦编码器设计（Team et al., 2025, 2026b）。视觉编码器被复制到 LLM 参数树之外，每个训练步被划分为三个阶段：视觉编码器前向、LLM 前向/反向以及视觉编码器反向。这种分离避免了视觉编码器与 LLM 计算之间的相互干扰。负载均衡的视觉处理被限制在第一和最后一个阶段，而 LLM 阶段则不包含视觉计算，并保持纯文本训练的并行策略。

</div>
</div>
<div class="bilingual-pair" id="S064">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S064</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Long-Sequence Multimodal Training Optimization. DeepSeek-V4.1-Flash is trained on sequences of up to one million tokens, with a substantial share of training occurring at ultra-long sequence lengths in both the pre-training and post-training stages. At these sequence lengths, multimodal samples create heavy I/O, CPU, and memory bottlenecks.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

长序列多模态训练优化。DeepSeek-V4.1-Flash 在最长可达一百万个 token 的序列上进行训练，在预训练和后训练阶段均有相当大比例的训练发生在超长序列长度上。在这些序列长度下，多模态样本会造成严重的 I/O、CPU 和内存瓶颈。

</div>
</div>
<div class="bilingual-pair" id="S065">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S065</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

• Balanced image sharding. During pre-training, a single ultra-long, image-dense sequence can exhaust one host’s I/O, CPU, and memory during loading, so the images of each sequence are sharded across the CP ranks with load balancing, and each image is loaded exactly once. With images read once, loading stays hidden behind compute whenever

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

• 均衡图像分片。在预训练期间，单个超长且图像密集的序列可能在加载过程中耗尽一台主机的 I/O、CPU 和内存，因此每个序列的图像会以负载均衡的方式分片到各 CP rank 上，且每张图像只加载一次。在图像仅读取一次的情况下，只要满足

</div>
</div>
<div class="bilingual-pair" id="S066">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S066</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

$N \times \rho / B_{\mathrm{IO}} < N \times C / B_{\mathrm{GPU}} \;\Longleftrightarrow\; \rho < (B_{\mathrm{IO}}/B_{\mathrm{GPU}})\,C$

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

$N \times \rho / B_{\mathrm{IO}} < N \times C / B_{\mathrm{GPU}} \;\Longleftrightarrow\; \rho < (B_{\mathrm{IO}}/B_{\mathrm{GPU}})\,C$

</div>
</div>
<div class="bilingual-pair" id="S067">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S067</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where 𝑁is the token count, 𝜌the raw bytes per token, 𝐶the per-token compute, and 𝐵IO, 𝐵GPU the file-system and GPU bandwidths. Since 𝑁cancels, the criterion involves only per-token quantities (𝜌and 𝐶), independent of sequence length and cluster size; 𝜌is set by the vision-module configuration (e.g., the resolution cap or the spatial downsample). Storage throughput therefore becomes a bottleneck only for small models with low per-token compute, as in ablations, while production-scale models remain compute-bound. • Incremental image transfer. Besides the balanced sharding above, the reinforcement-learning rollout transfers images to the inference engine only incrementally, and caches the engine’s CPU-side decoding and preprocessing outputs on a distributed file system for reuse across rollouts and subsequent training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中 𝑁 为 token 数，𝜌 为每 token 的原始字节数，𝐶 为每 token 的计算量，𝐵IO、𝐵GPU 分别为文件系统和 GPU 带宽。由于 𝑁 被约去，该判据只涉及每 token 的量（𝜌 和 𝐶），与序列长度和集群规模无关；𝜌 由视觉模块配置（例如分辨率上限或空间下采样）决定。因此，存储吞吐量仅在每 token 计算量较低的小模型（如消融实验）中成为瓶颈，而生产规模的模型仍受计算约束。• 增量图像传输。除上述均衡分片外，强化学习 rollout 仅以增量方式将图像传输到推理引擎，并将推理引擎在 CPU 侧的解码和预处理输出缓存到分布式文件系统上，以便在多次 rollout 和后续训练中复用。


#### 3.1.2 CSA2 的注意力共享训练  <!-- 3.1.2. Attention Sharing Training for CSA2 | p.17 -->

</div>
</div>
<div class="bilingual-pair" id="S068">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S068</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In Section 2.3, we introduce CSA2, an attention sharing method with three modes, some of which involve sharing one or more of the main KV, the indexer K, and the Top-K indices across multiple layers. Supporting CSA2 in large-scale distributed training requires additional coordination beyond the attention computation itself. In particular, layers that share attention components may be placed on different pipeline stages, making direct module reuse incompatible with conventional stage-local execution. Therefore, we adopt several designs to support CSA2 training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在第 2.3 节中，我们介绍了 CSA2，这是一种具有三种模式的注意力共享方法，其中部分模式涉及在多个层之间共享主 KV、索引器 K 和 Top-K 索引中的一项或多项。在大规模分布式训练中支持 CSA2，需要在注意力计算本身之外进行额外的协调。特别是，共享注意力组件的层可能被放置在不同的流水线阶段，这使得直接的模块复用与传统的阶段本地执行不兼容。因此，我们采用若干设计来支持 CSA2 训练。

</div>
</div>
<div class="bilingual-pair" id="S069">
<div class="bilingual-meta"><span class="bilingual-source">p.17 · S069</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Shadow indexers address this issue by placing a lightweight executable replica on each participating stage while retaining a single logical owner for the shared parameters. The owner remains responsible for optimization and checkpointing, whereas parameter synchronization and gradient aggregation keep the shadow replicas consistent throughout training. This design preserves the original model semantics without requiring the pipeline scheduler to treat shared layers as a special execution unit.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

影子索引器通过在每个参与阶段放置一个轻量级可执行副本，同时为共享参数保留单一逻辑所有者来解决该问题。所有者仍负责优化和检查点保存，而参数同步与梯度聚合在整个训练过程中保持影子副本的一致性。该设计保留了原始模型语义，且无需流水线调度器将共享层视为特殊的执行单元。

</div>
</div>
<div class="bilingual-pair" id="S070">
<div class="bilingual-meta"><span class="bilingual-source">p.18 · S070</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Pipeline payload extensions provide the intermediate representations and sparse routing information required by downstream consumers when the source and consumer layers cross a pipeline boundary. These states are incorporated into the existing point-to-point communication path and partitioned consistently with context parallelism, avoiding unnecessary replication while maintaining the corresponding gradient flow.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

流水线载荷扩展在源层与消费层跨越流水线边界时，提供下游消费方所需的中间表示和稀疏路由信息。这些状态被纳入现有的点对点通信路径，并按照上下文并行进行一致的分区，从而在保持相应梯度流的同时避免不必要的复制。

</div>
</div>
<div class="bilingual-pair" id="S071">
<div class="bilingual-meta"><span class="bilingual-source">p.18 · S071</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Micro-batch-level shared-state management tracks the states associated with concurrently active pipeline micro-batches and coordinates their lifetimes across forward execution, activation recomputation, and backward propagation. Shared states are retained until their final consumer has completed and are then released promptly to limit additional memory overhead. The same runtime abstraction also handles stage placement and source–consumer relationships, allowing the attention implementation to access shared states without depending on the physical pipeline layout.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

微批次级共享状态管理跟踪与并发活跃的流水线微批次相关联的状态，并协调它们在前向执行、激活重计算和反向传播过程中的生命周期。共享状态会保留至其最终消费方完成，随后被及时释放，以限制额外的内存开销。同一运行时抽象还处理阶段放置以及源-消费方关系，使注意力实现能够访问共享状态，而不依赖于物理流水线布局。

</div>
</div>
<div class="bilingual-pair" id="S072">
<div class="bilingual-meta"><span class="bilingual-source">p.18 · S072</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Together with lightweight adaptations to the optimizer, checkpointing, warm-up, and computation-graph tracing workflows, these mechanisms enable CSA2 to operate transparently under the existing distributed training interface and pipeline schedules.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

结合对优化器、检查点保存、预热和计算图追踪工作流的轻量级适配，这些机制使 CSA2 能够在现有分布式训练接口和流水线调度下透明运行。


#### 3.1.3 Engram  <!-- 3.1.3. Engram | p.18 -->

</div>
</div>
<div class="bilingual-pair" id="S073">
<div class="bilingual-meta"><span class="bilingual-source">p.18 · S073</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Engram embedding tables are partitioned by row across dedicated process groups of engram parallel size. The group size controls the trade-off between per-device memory usage and the communication scope of embedding lookups. Optimizer states are further sharded across replicas of each table partition. Engram lookup indices depend solely on the input token sequence. Embedding prefetch is therefore initiated for the entire local batch before each pipeline stage begins processing microbatches for the current training step, minimizing interference with pipeline execution. Embedding gradients are buffered during backward and returned to their owning ranks after the backbone backward pass. For efficient integration with multimodal training, embedding prefetch and gradient transfers are scheduled to overlap with the vision encoder’s forward and backward computation. Embeddings are stored and fetched in FP8, with the retrieved values and scaling factors passed directly to the following GEMM. For Engram table updates, Sinkhorn normalization maintains row and column scaling vectors across iterations to avoid repeated writes of the full normalized matrix. Row normalization and the accumulation of partial column statistics are fused into a single kernel to further reduce memory traffic. During RL rollouts, Engram embedding tables remain resident in GPU memory. This placement reduces host memory pressure and helps avoid out-of-memory failures caused by host memory fragmentation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

Engram 嵌入表按行划分到由 Engram 并行度确定的专用进程组上。组大小控制每设备内存使用量与嵌入查找通信范围之间的权衡。优化器状态进一步在各表分区的副本之间分片。Engram 查找索引仅依赖于输入 token 序列。因此，在每个流水线阶段开始处理当前训练步的微批次之前，会为整个本地批次发起嵌入预取，从而最大限度地减少对流水线执行的干扰。嵌入梯度在反向传播期间被缓冲，并在主干反向传播之后返回其所属 rank。为了与多模态训练高效集成，嵌入预取和梯度传输被调度为与视觉编码器的前向和反向计算重叠。嵌入以 FP8 存储和获取，取回的值和缩放因子直接传递给后续 GEMM。对于 Engram 表更新，Sinkhorn 归一化在各迭代之间维护行和列缩放向量，以避免重复写入完整的归一化矩阵。行归一化与部分列统计量的累积被融合到单个 kernel 中，以进一步减少内存流量。在 RL rollout 期间，Engram 嵌入表常驻 GPU 内存。这种放置减轻了主机内存压力，并有助于避免由主机内存碎片引起的内存不足故障。


### 3.2 推理系统  <!-- 3.2. Inference System | p.18 -->

</div>
</div>
<div class="bilingual-pair" id="S074">
<div class="bilingual-meta"><span class="bilingual-source">p.18 · S074</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

DeepSeek-V4.1-Flash is designed with inference efficiency as a first-class concern. Although its architecture is conceptually complex, the resulting inference kernel flow is remarkably concise. Through reasonable kernel fusion, we encapsulate the intricate operations and keep hardware resources fully pipelined inside a small number of fused kernels—including the fused-RoPE-attention-RoPE-cast kernel in FlashMLA (Li and Liu, 2025), the Mega-Gate, Mega-mHC, and Mega-MoE kernels in DeepGEMM (Zhao et al., 2025), the kernels in TileKernels (Wang et al., 2026a), and the TopK kernel in DeepSelect (Qian et al., 2026). As a result, the vast majority of Transformer layers—those whose CSA2 operates in Reuse Mode—execute with only 15 kernels during prefill and 11 during decode, thereby achieving both high-throughput and low-latency inference.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

DeepSeek-V4.1-Flash 在设计上将推理效率作为首要关注点。尽管其架构在概念上较为复杂，但由此产生的推理 kernel 流程却非常简洁。通过合理的 kernel 融合，我们封装了复杂的操作，并在少量融合 kernel 内保持硬件资源完全流水线化——包括 FlashMLA 中的 fused-RoPE-attention-RoPE-cast kernel（Li and Liu, 2025）、DeepGEMM 中的 Mega-Gate、Mega-mHC 和 Mega-MoE kernel（Zhao et al., 2025）、TileKernels 中的各 kernel（Wang et al., 2026a），以及 DeepSelect 中的 TopK kernel（Qian et al., 2026）。因此，绝大多数 Transformer 层——即其 CSA2 以 Reuse 模式运行的那些层——在预填充（prefill）期间仅需 15 个 kernel，在解码（decode）期间仅需 11 个 kernel，从而实现高吞吐与低延迟推理。

</div>
</div>
<div class="bilingual-pair" id="S075">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S075</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

At the deployment level, we adopt Encoder–Prefill–Decode (EPD) disaggregation, enabling vision encoding, prefill, and decoding to scale independently and overlap in execution.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在部署层面，我们采用编码器-预填充-解码（Encoder–Prefill–Decode，EPD）解耦，使视觉编码、预填充和解码能够独立扩展并在执行上重叠。


#### 3.2.1 持久化 KV 缓存管理  <!-- 3.2.1. Persistent KV Cache Management | p.19 -->

</div>
</div>
<div class="bilingual-pair" id="S076">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S076</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Under identical workloads, V4.1 reduces the persistent KV cache footprint to 1/8 of that of V4. Two multiplicative factors account for this reduction: the persistent KV cache no longer stores SWA KV, which almost halves its size, and the global KV retained in it is further compressed to 1/4 of V4’s footprint through architectural and precision optimizations.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在相同工作负载下，V4.1 将持久化 KV 缓存的占用降至 V4 的 1/8。这一降低由两个相乘的因素构成：持久化 KV 缓存不再存储 SWA KV，这几乎使其大小减半；同时，其中保留的全局 KV 通过架构和精度优化被进一步压缩至 V4 占用的 1/4。

</div>
</div>
<div class="bilingual-pair" id="S077">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S077</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In the V4 deployment, SWA KV accounts for nearly half of the persistent KV cache capacity. Within this cache, global KV and SWA KV are managed independently, governed by an LRU eviction policy. Global KV is stored in its entirety, and upon a hit, the complete prefix is reused. In contrast, SWA KV is cached at two specific points—the end of the prompt and the end of the output—to facilitate regeneration and multi-turn sessions; a hit allows computation to resume from that cached position. To maintain a high hit rate, we configured a sufficiently large persistent KV cache on SSD such that, under typical workloads, both types of KV remain resident for over 72 hours. Despite retaining only 𝑛win KV entries at designated positions, the uncompressed SWA KV cache still incurs a substantial storage overhead, especially in multi-turn conversations with short turns.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在 V4 的部署中，SWA KV 占持久化 KV 缓存容量的近一半。在该缓存内，全局 KV 与 SWA KV 独立管理，并遵循 LRU 淘汰策略。全局 KV 被完整存储，命中时可复用完整前缀。相比之下，SWA KV 仅在两个特定位置缓存——提示词末尾和输出末尾——以便于重新生成和多轮会话；命中时可以从该缓存位置恢复计算。为保持高命中率，我们在 SSD 上配置了足够大的持久化 KV 缓存，使得在典型工作负载下，两类 KV 均能在其中驻留超过 72 小时。尽管只在指定位置保留 𝑛win 个 KV 条目，未压缩的 SWA KV 缓存仍会产生可观的存储开销，尤其是在短轮次的多轮对话中。

</div>
</div>
<div class="bilingual-pair" id="S078">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S078</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Persistently storing SWA KV is both costly and ineffective, because its access pattern does not match the persistent KV cache’s long retention policy. Unlike global KV, which exhibits long-tail reuse, SWA KV is reused only within a narrow, minute-scale window inside an active session and becomes dead once the session ends or the next turn begins. The V4 technical report proposed Zero SWA Caching, which avoids the storage overhead by recomputing missing SWA KV. Exact recovery, however, requires a full forward pass over 𝐿× 𝑛win tokens, whose cost proved prohibitive in production deployments.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

持久化存储 SWA KV 既昂贵又低效，因为其访问模式与持久化 KV 缓存的长期保留策略不匹配。与表现出长尾复用的全局 KV 不同，SWA KV 仅在活动会话内部一个狭窄的分钟级窗口内被复用，一旦会话结束或下一轮开始便失效。V4 技术报告提出了 Zero SWA Caching，通过重计算缺失的 SWA KV 来避免存储开销。然而，精确恢复需要对 𝐿× 𝑛win 个 token 执行一次完整的前向传播，其成本在生产部署中被证明难以承受。

</div>
</div>
<div class="bilingual-pair" id="S079">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S079</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

V4.1 therefore revises persistent KV cache management as follows:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，V4.1 对持久化 KV 缓存管理作如下修订：

</div>
</div>
<div class="bilingual-pair" id="S080">
<div class="bilingual-meta"><span class="bilingual-source">p.19 · S080</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

1. SWA KV is no longer cached in the persistent KV cache and instead stored in a distributed memory pool provisioned from 10% of the host DRAM on each machine. Although this pool is far smaller in aggregate capacity, its short TTL (only minutes) allows expired entries to be recycled immediately for new sessions; under real-world workloads, this high turnover suffices to serve the vast majority of concurrent active sessions. Global KV remains in the persistent KV cache with a guaranteed lifetime of at least 72 hours. 2. Evicting SWA KV inevitably causes misses, which stay affordable thanks to a lightweight fallback, Encoder SWA Bounded Replay (detailed in Section 3.2.2). For the inevitable but infrequent requests that hit global KV but miss SWA KV, it recovers the missing state by recomputing only 𝑛win tokens instead of a full 𝐿× 𝑛win-token forward pass. This bounded replay is the cornerstone of the design: it turns a catastrophic miss into a graceful, inexpensive degradation, thereby justifying the removal of SWA KV from the persistent KV cache.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

1. SWA KV 不再缓存在持久化 KV 缓存中，而是存储在分布式内存池中，该内存池由每台机器上 10% 的主机 DRAM 提供。尽管该内存池的总容量小得多，但其较短的 TTL（仅数分钟）允许过期条目立即回收用于新会话；在真实工作负载下，这种高周转率足以服务绝大多数并发活动会话。全局 KV 仍保留在持久化 KV 缓存中，保证生命周期至少为 72 小时。2. 淘汰 SWA KV 不可避免地会造成未命中，但得益于轻量级回退机制 Encoder SWA Bounded Replay（详见第 3.2.2 节），这些未命中仍可承受。对于不可避免但不频繁的、命中全局 KV 但未命中 SWA KV 的请求，它仅通过重计算 𝑛win 个 token 而非完整的 𝐿× 𝑛win token 前向传播来恢复缺失状态。这种有界重放是该设计的基石：它将灾难性未命中转化为优雅且低成本的降级，从而证明从持久化 KV 缓存中移除 SWA KV 是合理的。


#### 3.2.2 SWA 有界重放  <!-- 3.2.2. SWA Bounded Replay | p.20 -->

</div>
</div>
<div class="bilingual-pair" id="S081">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S081</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Since SWA dependencies accumulate across layers, exactly reconstructing the SWA KV of 𝐿layers would require replaying 𝐿× 𝑛win tokens. SWA Bounded Replay instead replays only the most recent 𝑛win tokens and truncates SWA to the replay segment, accepting approximate states: for a replay starting at position 𝑠, a query at position 𝑖attends to SWA keys in max(𝑠, 𝑖−𝑊+ 1), 𝑖 .

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

由于 SWA 依赖关系跨层累积，精确重建 𝐿 层的 SWA KV 将需要重放 𝐿× 𝑛win 个 token。SWA 有界重放则仅重放最近的 𝑛win 个 token，并将 SWA 截断到重放片段，接受近似状态：对于从位置 𝑠 开始的重放，位置 𝑖 处的查询会关注 max(𝑠, 𝑖−𝑊+ 1), 𝑖 范围内的 SWA 键。

</div>
</div>
<div class="bilingual-pair" id="S082">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S082</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Encoder SWA Bounded Replay. Encoder SWA Bounded Replay makes prefix caching depend only on global KV, allowing SWA KV to be removed from the persistent KV cache.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

编码器 SWA 有界重放。编码器 SWA 有界重放使前缀缓存仅依赖于全局 KV，从而允许将 SWA KV 从持久化 KV 缓存中移除。

</div>
</div>
<div class="bilingual-pair" id="S083">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S083</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

When the encoder SWA KV is missing, we replay the last 𝑛win tokens of the cached prefix and process them together with the uncached suffix. The replayed tokens regenerate only SWA KV, reusing the cached global KV without recomputation or overwriting, while the uncached suffix generates both global KV and SWA KV.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

当编码器 SWA KV 缺失时，我们重放已缓存前缀的最后 𝑛win 个 token，并将其与未缓存的后缀一起处理。被重放的 token 仅重新生成 SWA KV，复用已缓存的全局 KV，而不会重计算或覆盖；未缓存的后缀则同时生成全局 KV 和 SWA KV。

</div>
</div>
<div class="bilingual-pair" id="S084">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S084</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

By design, the replayed prefix state is approximate, so the global KV and SWA KV computed for the uncached suffix depend on the cache-hit position and are not mathematically identical across positions. Encouragingly, our experimental evidence confirms that this bounded replay strategy barely compromises response quality.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

按照设计，重放的前缀状态是近似的，因此为未缓存后缀计算的全局 KV 和 SWA KV 依赖于缓存命中位置，在不同位置之间并非数学上完全相同。令人鼓舞的是，我们的实验证据证实，这种有界重放策略几乎不会损害响应质量。

</div>
</div>
<div class="bilingual-pair" id="S085">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S085</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Decoder SWA Bounded Replay. Decoder SWA Bounded Replay bounds the decoder forward pass to 𝑛win tokens, nearly halving total prefill computation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

解码器 SWA 有界重放。解码器 SWA 有界重放将解码器前向传播限制为 𝑛win 个 token，使总预填充计算量几乎减半。

</div>
</div>
<div class="bilingual-pair" id="S086">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S086</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Under CED, decoder global KV is projected from the final encoder hidden states. The only obstacle to ending prefill at the encoder is decoder SWA KV, which is generated from each decoder layer’s own hidden states and is needed by the first decode steps. Since we never cache decoder SWA KV, exactly reconstructing it requires running the 𝐿 2 decoder layers over the last 𝐿 2 × 𝑛win prompt tokens, which is expensive when a short uncached suffix follows a long cached prefix. Therefore, we also apply the bounded replay strategy to this scenario: at every prefill, we replay the last 𝑛win tokens of the prompt, feed their encoder outputs through the decoder layers under the same SWA truncation, and use the resulting decoder SWA KV only for decoding, not for prefix caching.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在因果编码器-解码器（CED）下，解码器全局 KV 由最终编码器隐藏状态投影得到。将预填充终止于编码器的唯一障碍是解码器 SWA KV，它由每个解码器层自身的隐藏状态生成，并且是首批解码步骤所需要的。由于我们从不缓存解码器 SWA KV，精确重建它需要让 𝐿 2 个解码器层在最后 𝐿 2 × 𝑛win 个提示词 token 上运行，当较短的未缓存后缀跟在较长的缓存前缀之后时，这一代价很高。因此，我们也将有界重放策略应用于此场景：在每次预填充时，我们重放提示词的最后 𝑛win 个 token，将其编码器输出在相同 SWA 截断下送入解码器层，并仅将所得解码器 SWA KV 用于解码，而不用于前缀缓存。

</div>
</div>
<div class="bilingual-pair" id="S087">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S087</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

By design, the reconstructed decoder SWA KV is not mathematically equivalent to that from a full decoder forward pass. Also, we find that this strategy has only a negligible impact on response quality. For added safety, we additionally simulate the same replay during post-training for train-aware adaptation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

按照设计，重建的解码器 SWA KV 与完整解码器前向传播所得的结果在数学上并不等价。此外，我们发现该策略对响应质量的影响可以忽略不计。为进一步增强安全性，我们还在后训练期间模拟相同的重放，以实现训练感知适配。

## 4. 预训练  <!-- 4. Pre-Training | p.20 -->


### 4.1 数据构建  <!-- 4.1. Data Construction | p.20 -->

</div>
</div>
<div class="bilingual-pair" id="S088">
<div class="bilingual-meta"><span class="bilingual-source">p.20 · S088</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Text Data Curation In pursuit of higher intelligence, we go beyond the general, sample-level quality reflected by small-scale data experiments and focus more on the holistic interactions among diverse corpora that offer unique information gains. We adopt a more systematic and standardized data construction pipeline to improve data quality and optimize the data mixture. Specifically, based on more comprehensive evaluations, a scaling ladder over model parameters and training data is carefully designed to guide large-scale training runs. We filter out model-generated content with limited information gain, including outputs from less capable models and low-quality machine-translated text. We regard such content as implicit duplication, as it largely reformulates existing information and may become detrimental over long training horizons. We also explore model-in-the-loop data iteration approaches as a foundation for future large-scale synthetic data. In addition, we involve more domain experts to construct fine-grained data quality evaluation dimensions. Compared with the previous version, the new corpus incorporates more recent code from newly released open-source repositories, commits, libraries, and emerging frameworks to cover a broader range of programming languages and better reflects contemporary real-world software engineering scenarios.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

文本数据整理。在追求更高智能的过程中，我们不再局限于小规模数据实验所反映的一般性、样本级质量，而是更加关注能够带来独特信息增益的多样语料之间的整体交互。我们采用更加系统化、标准化的数据构建流程，以提升数据质量并优化数据混合比例。具体而言，基于更全面的评估，我们精心设计了覆盖模型参数与训练数据的扩展阶梯（scaling ladder），用以指导大规模训练运行。我们过滤掉信息增益有限的模型生成内容，包括能力较弱模型的输出以及低质量的机器翻译文本。我们将此类内容视为隐式重复，因为它在很大程度上只是对已有信息的重新表述，在长训练周期内可能产生不利影响。我们还探索了模型在环（model-in-the-loop）的数据迭代方法，作为未来大规模合成数据的基础。此外，我们让更多领域专家参与构建细粒度的数据质量评估维度。与上一版本相比，新语料库纳入了来自新发布开源代码仓库、提交、库和新兴框架的更新代码，覆盖更广泛的编程语言，并更好地反映当代真实世界的软件工程场景。

</div>
</div>
<div class="bilingual-pair" id="S089">
<div class="bilingual-meta"><span class="bilingual-source">p.21 · S089</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Multimodal Data Curation Our multimodal pre-training dataset primarily comprises three types of data: image-text pairs, interleaved image-text data, and domain-specific data. Operating on the premise that raw web data naturally provides rich multimodal knowledge, we refrained from large-scale data synthesis; instead, we prioritized cleaning and utilizing the data in its native form to achieve the most direct and scalable visual knowledge compression during pre-training. During the initial data collection, we found that our crawling system was overly biased toward text-centric web content; we therefore re-bootstrapped it from Common Crawl to improve its coverage of multimodal sources. For image-text data, we extract images together with their associated alt text from webpages, filter them by applying an image-text relevance threshold, and deduplicate them based on image semantics. For interleaved data, we build this subset predominantly from webpages and PDFs. Processing large-scale multimodal corpora usually incurs higher CPU and disk storage costs than processing text-only corpora, which motivated us to organize the interleaved-data construction into progressively more expensive stages. Before image retrieval, we apply heuristic and statistical filtering, deduplication, and quality models to select high-value documents. The surviving documents are then assembled into interleaved image–text sequences, where filtering and deduplication are applied again in an image-aware manner. Finally, we employ SmolVLM (Marafioti et al., 2025) to conduct strict quality scoring on the image-text content, thereby extracting high-quality interleaved data. Documents filtered out during this process are partly recycled into additional image-text pairs via screening and recombination. To compensate for the inherent limitations of web-gathered data, we also incorporate domain-specific datasets to boost the model’s capabilities in fine-grained visual perception (e.g., visual grounding and pointing), optical character recognition (OCR), and the acquisition of long-tail knowledge. We also collect extensive image-code pairs and computer-use trajectories to improve multimodal agentic understanding.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

多模态数据整理。我们的多模态预训练数据集主要包含三类数据：图文对、交错图文数据以及领域特定数据。基于原始网络数据天然提供丰富的多模态知识这一前提，我们没有进行大规模数据合成；相反，我们优先以原生形式清洗和利用数据，以便在预训练期间实现最直接、最具可扩展性的视觉知识压缩。在初始数据收集期间，我们发现抓取系统过度偏向以文本为中心的网页内容；因此，我们从 Common Crawl 重新引导该系统，以提升其对多模态来源的覆盖。对于图文数据，我们从网页中提取图像及其关联的 alt 文本，通过应用图文相关性阈值进行过滤，并基于图像语义进行去重。对于交错数据，我们主要从网页和 PDF 构建该子集。处理大规模多模态语料通常比处理纯文本语料产生更高的 CPU 与磁盘存储成本，这促使我们将交错数据的构建组织为成本逐步递增的多个阶段。在图像检索之前，我们应用启发式与统计过滤、去重以及质量模型来筛选高价值文档。保留下来的文档随后被组装为交错图文序列，在此过程中以图像感知的方式再次进行过滤和去重。最后，我们采用 SmolVLM (Marafioti et al., 2025) 对图文内容进行严格的质量评分，从而提取高质量的交错数据。在此过程中被过滤掉的文档，部分通过筛选和重组被回收为额外的图文对。为弥补网络采集数据固有的局限，我们还引入领域特定数据集，以增强模型在细粒度视觉感知（例如视觉定位与指向）、光学字符识别（OCR）以及长尾知识获取方面的能力。我们还收集了大量图像-代码对和计算机使用轨迹，以提升多模态智能体理解能力。

</div>
</div>
<div class="bilingual-pair" id="S090">
<div class="bilingual-meta"><span class="bilingual-source">p.21 · S090</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Data Integration and Deduplication As our text-only and multimodal data were processed through distinct pipelines, we constructed the final training corpus as the union of both data sources. For overlapping samples, we replace the text-only versions with their multimodal counterparts and use the larger epoch count of the two configurations. After this substitution, the resulting corpus uses a 7:1 token ratio of text-only to multimodal data. We minimize sample overlap during pre-training and context extension by jointly prefetching and assigning training samples. Ultra-long documents are deterministically pre-split before mixing to ensure a uniform distribution of training tokens across data shards and training steps. We further enhance our best-fit packing algorithm, achieving a padding rate of at most 10−4.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

数据整合与去重。由于我们的纯文本数据与多模态数据经由不同的流程处理，我们将最终训练语料构建为两个数据源的并集。对于重叠样本，我们用其多模态对应版本替换纯文本版本，并采用两种配置中较大的 epoch 数。经过这一替换后，所得语料中纯文本数据与多模态数据的 token 比例为 7:1。我们通过联合预取和分配训练样本，尽量减少预训练与上下文扩展期间的样本重叠。超长文档在混合之前会被确定性地预切分，以确保训练 token 在数据分片与训练步骤之间均匀分布。我们进一步改进了最佳适配（best-fit）打包算法，使填充率至多为 10−4。


### 4.2 预训练设置  <!-- 4.2. Pre-Training Setups | p.21 -->


#### 4.2.1 模型设置  <!-- 4.2.1. Model Setups | p.21 -->

</div>
</div>
<div class="bilingual-pair" id="S091">
<div class="bilingual-meta"><span class="bilingual-source">p.21 · S091</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We set the number of Transformer layers to 40 and the hidden dimension 𝑑to 5120. We adopt a Causal Encoder-Decoder architecture, with 20 layers in the encoder and 20 layers in the decoder. For the first two layers, we use pure sliding window attention. The remaining 18 encoder layers use CSA2 with a compression rate of 𝑚= 2. These layers are divided into three identically configured groups of six layers. In each group, the first layer operates in Full Mode, and the remaining five layers operate in Reuse Mode. The 20 decoder layers use CSA2 with a compression rate of 𝑚= 1. These layers are divided into five groups of four layers. In the first group, the first layer operates in Full Mode, and the remaining three layers operate in Reuse Mode. The remaining four groups share the same configuration: the first layer operates in Reindex Mode, and the remaining three layers operate in Reuse Mode. For all CSA2 layers, we set the number of indexer query heads to 32, the indexer head dimension to 128, and the number of KV entries selected for sparse attention (i.e., attention top-k) to 512. We set the number of query heads to 64, the head dimension to 512, and the query compression dimension to 1280. For the Hierarchical Sparse Indexer, we select a maximum of 2,048 blocks with 8 positions, yielding up to 16,384 candidate positions in total. The number of output projection groups is set to 8, and the dimension of each intermediate attention output is set to 1024. For the additional branch of sliding window attention, the window size 𝑛win is set to 128. We employ MoE layers in all Transformer blocks, using SwiGLU activation function with clamping (OpenAI, 2025) at a threshold of 10. Each MoE layer consists of 1 shared expert and 384 routed experts, where the intermediate hidden dimension of each expert is 2304. Among the routed experts, 6 experts will be activated for each token. As for mHC, the expansion factor is set to 4, and the number of Sinkhorn-Knopp iterations is set to 20. For the vision encoder, we set its number of layers to 32, the hidden dimension to 1024, the number of attention heads to 16, and the image patch size to 14. The vision MLP projector has 2 layers with a hidden dimension of 5120. Under this configuration, DeepSeek-V4.1-Flash comprises 552B backbone parameters, with 8B activated per token during prefill and 16B during decode.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们将 Transformer 层数设为 40，隐藏维度 𝑑 设为 5120。我们采用因果编码器-解码器架构，其中编码器 20 层、解码器 20 层。前两层使用纯滑动窗口注意力。其余 18 个编码器层使用压缩稀疏注意力 2（CSA2），压缩比为 𝑚= 2。这些层被划分为三个配置完全相同的六层组。每组中，第一层以 Full 模式运行，其余五层以 Reuse 模式运行。20 个解码器层使用压缩比为 𝑚= 1 的 CSA2。这些层被划分为五个四层组。在第一组中，第一层以 Full 模式运行，其余三层以 Reuse 模式运行。其余四组共享相同配置：第一层以 Reindex 模式运行，其余三层以 Reuse 模式运行。对于所有 CSA2 层，我们将索引器查询头数设为 32，索引器头维度设为 128，稀疏注意力所选择的 KV 条目数（即注意力 top-k）设为 512。我们将查询头数设为 64，头维度设为 512，查询压缩维度设为 1280。对于分层稀疏索引器，我们最多选择 2,048 个具有 8 个位置的块，总共产生多达 16,384 个候选位置。输出投影组数设为 8，每个中间注意力输出的维度设为 1024。对于滑动窗口注意力的附加分支，窗口大小 𝑛win 设为 128。我们在所有 Transformer 块中采用混合专家（MoE）层，使用带钳制的 SwiGLU 激活函数 (OpenAI, 2025)，阈值为 10。每个 MoE 层由 1 个共享专家和 384 个路由专家组成，每个专家的中间隐藏维度为 2304。在路由专家中，每个 token 将激活 6 个专家。对于 mHC，扩展因子设为 4，Sinkhorn-Knopp 迭代次数设为 20。对于视觉编码器，我们将其层数设为 32，隐藏维度设为 1024，注意力头数设为 16，图像 patch 大小设为 14。视觉 MLP 投影器包含 2 层，隐藏维度为 5120。在此配置下，DeepSeek-V4.1-Flash 包含 552B 主干参数，预填充（prefill）阶段每个 token 激活 8B 参数，解码（decode）阶段激活 16B 参数。


#### 4.2.2 训练设置  <!-- 4.2.2. Training Setups | p.22 -->

</div>
</div>
<div class="bilingual-pair" id="S092">
<div class="bilingual-meta"><span class="bilingual-source">p.22 · S092</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We employ the Muon optimizer (Jordan et al., 2024; Liu et al., 2025) for the parameters of linear transformations, use AdamW optimizer (Loshchilov and Hutter, 2019) for the weights of all RMSNorm modules and other non-matrix parameters, and use Sinkhorn-balanced update for all embeddings and prediction head. For AdamW, we set its hyper-parameters to 𝛽1 = 0.9, 𝛽2 = 0.95, 𝜀= 10−20, and weight_decay = 0.1. For Muon, we set the momentum to 0.95 and the weight decay to 0.1, and rescale the RMS of each update matrix to 0.18 for reutilization of the AdamW learning rate. For Sinkhorn-balanced updating, we use the same momentum coefficient and learning-rate correction factor as for Muon and set 𝐾= 11, 𝜏= 10−3, 𝜀= 10−20. Following (Cheng et al., 2026b), the learning rate of Engram is scaled by 5×. We train DeepSeek-V4.1-Flash on 45T tokens of multimodal data with no instability. We keep the batch size fixed at 100.6 million tokens throughout training. The learning rate is linearly warmed up over the first 2000 steps and then maintained at 2.6 × 10−4 until 28T tokens. Between 28T and 40T tokens, we decay the learning rate to 2.6 × 10−5 following a cosine schedule. We keep the learning rate at this value from 40T to 45T tokens. We train the model from scratch with sparse attention at a sequence length of 64K and extend the sequence length to 1M at 34T tokens. For auxiliary-loss-free load balancing, we set the bias update speed to 0.001 for both image and text tokens, while retaining a small sequence-level balance loss with a loss weight of 0.0001 to avoid extreme imbalance within single sequences. Similar to DeepSeek-V4, we employ sample-level attention masking during pre-training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们对线性变换的参数采用 Muon 优化器 (Jordan et al., 2024; Liu et al., 2025)，对所有 RMSNorm 模块的权重及其他非矩阵参数采用 AdamW 优化器 (Loshchilov and Hutter, 2019)，并对所有嵌入和预测头采用 Sinkhorn 平衡更新。对于 AdamW，我们将其超参数设为 𝛽1 = 0.9、𝛽2 = 0.95、𝜀= 10−20，以及 weight_decay = 0.1。对于 Muon，我们将动量设为 0.95，权重衰减设为 0.1，并将每个更新矩阵的 RMS 重新缩放至 0.18，以复用 AdamW 的学习率。对于 Sinkhorn 平衡更新，我们使用与 Muon 相同的动量系数和学习率校正因子，并设 𝐾= 11、𝜏= 10−3、𝜀= 10−20。参照 (Cheng et al., 2026b)，Engram 的学习率按 5× 缩放。我们在 45T token 的多模态数据上训练 DeepSeek-V4.1-Flash，未出现任何不稳定现象。在整个训练过程中，我们将批大小固定为 1.006 亿 token。学习率在前 2000 步内线性预热，随后保持在 2.6 × 10−4，直至 28T token。在 28T 至 40T token 之间，我们按照余弦调度将学习率衰减至 2.6 × 10−5。从 40T 到 45T token，我们将学习率保持在该值。我们从零开始训练该模型，采用稀疏注意力，序列长度为 64K，并在 34T token 时将序列长度扩展至 1M。对于无辅助损失的负载均衡，我们将图像和文本 token 的偏置更新速度均设为 0.001，同时保留一个较小的序列级平衡损失，损失权重为 0.0001，以避免单个序列内部出现极端不平衡。与 DeepSeek-V4 类似，我们在预训练期间采用样本级注意力掩码。

</div>
</div>
<div class="bilingual-pair" id="S093">
<div class="bilingual-meta"><span class="bilingual-source">p.22 · S093</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Vision Encoder Training. Our DeepSeek-ViT undergoes a separate training stage before being integrated with the language backbone. The training pipeline consists of two stages: contrastive pre-training and autoregressive fine-tuning. During contrastive pretraining, we optimize the model using the sigmoid contrastive loss introduced by SigLIP (Zhai et al., 2023) on approximately 47B image-text pairs sourced from alt-text data. To efficiently learn visual representations from such massive datasets, we restrict the maximum input resolution to 224 × 224 pixels by downscaling larger images while preserving their aspect ratios. Although using higher resolutions in this phase yields notable gains, empirical results show that these benefits contribute little to the final model. Because the subsequent autoregressive stage specifically handles high-resolution extrapolation, scaling up resolutions during contrastive pretraining significantly increases computational overhead without much overall improvement. In the autoregressive fine-tuning stage, we connect the vision encoder to a 4B MoE LLM and train on 236B tokens across datasets including image captions, alt text, charts, and OCR, using a next-token prediction objective. This stage aims to enhance the encoder’s ability to model fine-grained visual features. We therefore constrain the input resolution between 544 × 544 and 1344 × 1344 pixels by proportionally scaling out-of-bound images. After this stage, we discard the LLM and retain only the optimized vision encoder for the subsequent pre-training pipeline, where the same input-resolution policy is maintained.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

视觉编码器训练。在与语言主干集成之前，我们的 DeepSeek-ViT 会经历一个独立的训练阶段。该训练流程由两个阶段组成：对比式预训练与自回归微调。在对比式预训练期间，我们在约 47B 个源自 alt 文本数据的图文对上，使用 SigLIP (Zhai et al., 2023) 提出的 sigmoid 对比损失来优化模型。为了从如此庞大的数据集中高效学习视觉表示，我们将最大输入分辨率限制为 224 × 224 像素，在保持宽高比的同时对较大图像进行降采样。尽管在此阶段使用更高分辨率能带来明显增益，但实证结果表明，这些收益对最终模型的贡献很小。由于后续的自回归阶段专门处理高分辨率外推，在对比式预训练期间提高分辨率会显著增加计算开销，而整体提升不大。在自回归微调阶段，我们将视觉编码器连接到一个 4B 的 MoE LLM，并在包含图像描述、alt 文本、图表和 OCR 的数据集上，采用下一 token 预测目标训练 236B token。该阶段旨在增强编码器对细粒度视觉特征进行建模的能力。因此，我们通过按比例缩放越界图像，将输入分辨率约束在 544 × 544 至 1344 × 1344 像素之间。在此阶段之后，我们丢弃该 LLM，仅保留优化后的视觉编码器用于后续预训练流程，并维持相同的输入分辨率策略。


### 4.3 评估  <!-- 4.3. Evaluations | p.23 -->


#### 4.3.1 评估基准  <!-- 4.3.1. Evaluation Benchmarks | p.23 -->

</div>
</div>
<div class="bilingual-pair" id="S094">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S094</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We compare DeepSeek-V4.1-Flash-Base with its predecessor models DeepSeek-V4-Flash-Base and DeepSeek-V4-Pro-Base. We report benchmarks spanning five key dimensions: world knowledge, language understanding and reasoning, coding and mathematics, long context, and multimodal abilities.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们将 DeepSeek-V4.1-Flash-Base 与其前代模型 DeepSeek-V4-Flash-Base 和 DeepSeek-V4-Pro-Base 进行比较。我们报告的基准覆盖五个关键维度：世界知识、语言理解与推理、编程与数学、长上下文以及多模态能力。

</div>
</div>
<div class="bilingual-pair" id="S095">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S095</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

World knowledge benchmarks include AGIEval (Zhong et al., 2023), MMLU-Pro (Wang et al., 2024b), C-Eval (Huang et al., 2023), MultiLoKo (Hupkes and Bogoychev, 2025), SimpleQA-Verified (Haas et al., 2025) and SuperGPQA (Du et al., 2025)，

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

世界知识基准包括 AGIEval (Zhong et al., 2023)、MMLU-Pro (Wang et al., 2024b)、C-Eval (Huang et al., 2023)、MultiLoKo (Hupkes and Bogoychev, 2025)、SimpleQA-Verified (Haas et al., 2025) 和 SuperGPQA (Du et al., 2025)，

</div>
</div>
<div class="bilingual-pair" id="S096">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S096</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Language understanding and reasoning benchmarks include BigBench Hard (BBH) (Suzgun et al., 2022), BigBench Extra Hard (BBEH) (Kazemi et al., 2025), DROP (Dua et al., 2019) and HellaSwag (Zellers et al., 2019),

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

语言理解与推理基准包括 BigBench Hard（BBH）(Suzgun et al., 2022)、BigBench Extra Hard（BBEH）(Kazemi et al., 2025)、DROP (Dua et al., 2019) 和 HellaSwag (Zellers et al., 2019)，

</div>
</div>
<div class="bilingual-pair" id="S097">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S097</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Coding and mathematical benchmarks include BigCodeBench (Zhuo et al., 2025), HumanEval (Chen et al., 2021), GSM8K (Cobbe et al., 2021), MATH (Hendrycks et al., 2021) and MGSM (Shi et al., 2023),

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

编程与数学基准包括 BigCodeBench (Zhuo et al., 2025)、HumanEval (Chen et al., 2021)、GSM8K (Cobbe et al., 2021)、MATH (Hendrycks et al., 2021) 和 MGSM (Shi et al., 2023)，

</div>
</div>
<div class="bilingual-pair" id="S098">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S098</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Long context benchmark includes LongBench-V2 (Bai et al., 2025).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

长上下文基准包括 LongBench-V2 (Bai et al., 2025)。

</div>
</div>
<div class="bilingual-pair" id="S099">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S099</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Multimodal benchmarks include MMMU-Pro (Yue et al., 2025), DocVQA (Mathew et al., 2021), CVBench (Tong et al., 2024) and RefCOCO/RefCOCO+/RefCOCOg (Kazemzadeh et al., 2014; Nagaraja et al., 2016; Mao et al., 2016; Yu et al., 2016).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

多模态基准包括 MMMU-Pro (Yue et al., 2025)、DocVQA (Mathew et al., 2021)、CVBench (Tong et al., 2024) 和 RefCOCO/RefCOCO+/RefCOCOg (Kazemzadeh et al., 2014; Nagaraja et al., 2016; Mao et al., 2016; Yu et al., 2016)。


#### 4.3.2 评估结果  <!-- 4.3.2. Evaluation Results | p.23 -->

</div>
</div>
<div class="bilingual-pair" id="S100">
<div class="bilingual-meta"><span class="bilingual-source">p.23 · S100</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In Table 1, we provide a detailed comparison of the base models for DeepSeek-V4-Flash, DeepSeek-V4-Pro and DeepSeek-V4.1-Flash, all evaluated under our internal evaluation framework using strictly controlled and reproducible settings. Compared with DeepSeek-V4-Flash-Base and DeepSeek-V4-Pro-Base, our latest base model reveals a compelling efficiency gain. DeepSeek-V4.1-Flash activates a substantially smaller number of parameters than DeepSeek-V4-Pro-Base and occupies a heavily-reduced KV cache, yet its performance is fully on par with its predecessors. These results also reflect the substantial improvements we made to our pre-training data curation pipeline. In this version, we introduce native multimodal training and validate its effectiveness through corresponding multimodal evaluations. Trained on a more diverse and multimodal corpus, DeepSeek-V4.1-Flash achieves world knowledge and comprehension capabilities comparable to those of DeepSeek-V4-Pro. In reasoning and coding benchmarks, DeepSeek-V4.1-Flash shows consistent progress, reaching performance close to or better than DeepSeek-V4-Pro across multiple benchmarks.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在表 1 中，我们对 DeepSeek-V4-Flash、DeepSeek-V4-Pro 和 DeepSeek-V4.1-Flash 的基座模型进行了详细比较，所有模型均在我们内部的评估框架下，以严格控制且可复现的设置进行评估。与 DeepSeek-V4-Flash-Base 和 DeepSeek-V4-Pro-Base 相比，我们最新的基座模型展现出令人信服的效率优势。DeepSeek-V4.1-Flash 激活的参数数量显著少于 DeepSeek-V4-Pro-Base，占用的 KV 缓存也大幅缩减，但其性能与前代模型完全持平。这些结果也反映了我们对预训练数据整理流程所做的实质性改进。在本版本中，我们引入了原生多模态训练，并通过相应的多模态评估验证了其有效性。DeepSeek-V4.1-Flash 在更加多样化的多模态语料上训练，其世界知识与理解能力与 DeepSeek-V4-Pro 相当。在推理与编程基准上，DeepSeek-V4.1-Flash 表现出持续进步，在多个基准上达到接近或优于 DeepSeek-V4-Pro 的性能。

</div>
</div>
<div class="paper-table" id="T001">
<div class="paper-table-head"><span class="paper-table-title">表 1：DeepSeek-V4-Flash-Base、DeepSeek-V4-Pro-Base 与 DeepSeek-V4.1-Flash-Base 的对比</span><span class="paper-table-source">p.24 · 表注</span></div>
<div class="paper-media paper-media-wide"><img src="/images/papers/deepseek-v41-flash/tables/table-01.png" alt="表 1" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Table 1 | Comparison among DeepSeek-V4-Flash-Base, DeepSeek-V4-Pro-Base, and DeepSeek-V4.1-Flash-Base. All models are evaluated in our internal framework and share the same evaluation setting. Scores with a gap not exceeding 0.3 are considered to be at the same level. The highest score in each row is in bold font, and the second is underlined.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文表注</div>
<p>表 1 | DeepSeek-V4-Flash-Base、DeepSeek-V4-Pro-Base 与 DeepSeek-V4.1-Flash-Base 的对比。所有模型均在我们的内部框架中评估，使用相同评估设置。差距不超过 0.3 的分数视为同一水平。每行最高分加粗，次高分加下划线。</p>
</div>
</div>


<div class="bilingual-pair" id="S101">
<div class="bilingual-meta"><span class="bilingual-source">p.24 · S101</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To further assess the model’s capabilities in real-world R&D scenarios, we additionally perform perplexity tests on dedicated internal corpora. Since perplexity tests are impossible through model APIs, we mainly focus on our own pretrained base models. For corpus selection, a separate evaluation set is collected based on our daily development, including internal documentation, proprietary code repositories and academic materials, which targets for reasoning, attribution and problem-solving on complex scientific problems and frontier research. The results are shown in Figure 6, where we report the bits-per-byte(BPB) of different models, with lower values indicating better performance.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为了进一步评估模型在真实研发场景中的能力，我们还在专门的内部语料上进行了困惑度测试。由于无法通过模型 API 进行困惑度测试，我们主要关注自有的预训练基座模型。在语料选择方面，我们基于日常开发工作单独收集了一个评估集，包括内部文档、专有代码仓库和学术资料，该评估集面向复杂科学问题与前沿研究中的推理、归因和问题求解。结果如图 6 所示，我们报告了不同模型的每字节比特数（BPB），数值越低表示性能越好。

</div>
</div>
<figure class="paper-figure" id="F006">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 6：DeepSeek-V4-Flash-Base、DeepSeek-V4-Pro-Base 与 DeepSeek-V4.1-Flash-Base 在留出评估集上的每字节比特数（BPB）对比</span><span class="paper-figure-source">p.25 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-06.png" alt="图 6" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 6 | Bits-per-bytes (BPB) comparison of DeepSeek-V4-Flash-Base, DeepSeek-V4-Pro-Base and DeepSeek-V4.1-Flash-Base on our held-out evaluation sets. DeepSeek-V4.1-Flash-Base achieves lowest BPB on all tasks and demonstrates greater potential to serve as a strong base-model.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 6 | DeepSeek-V4-Flash-Base、DeepSeek-V4-Pro-Base 与 DeepSeek-V4.1-Flash-Base 在留出评估集上的每字节比特数（BPB）对比。DeepSeek-V4.1-Flash-Base 在所有任务上取得最低 BPB，显示出作为强基座模型的更大潜力。</p>
</div>
</figure>


## 5. 后训练  <!-- 5. Post-Training | p.25 -->


### 5.1 后训练流程  <!-- 5.1. Post-Training Pipeline | p.25 -->

<div class="bilingual-pair" id="S102">
<div class="bilingual-meta"><span class="bilingual-source">p.25 · S102</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In this release, we refrain from introducing novel post-training algorithms. The overall recipe follows the standard paradigm of supervised fine-tuning (SFT) followed by reinforcement learning (RL) and on-policy distillation (OPD; Gu et al., 2024; Lu and Lab, 2025), without algorithmic modifications beyond well-established practices. Instead, our efforts are concentrated almost entirely on what the model is trained on rather than how it is optimized: we invest in large-scale, automated pipelines for data synthesis and environment construction. Concretely, the pipeline (i) synthesizes diverse, verifiable training tasks together with their reference solutions and reward signals, (ii) procedurally constructs and scales interactive agent environments in which trajectories can be collected and evaluated at low cost, and (iii) applies rigorous filtering, deduplication, and difficulty calibration to ensure data quality and curriculum balance. We find that, under a fixed and unremarkable optimization procedure, systematic improvements in the scale, diversity, and verifiability of synthesized data and environments account for essentially all of the observed gains. This observation echoes a broader lesson: at the current stage, the marginal return of engineering the data and environment pipeline substantially exceeds that of algorithmic novelty in post-training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在本次发布中，我们没有引入新的后训练算法。整体方案遵循标准范式：先进行监督微调（SFT），随后进行强化学习（RL）与同策略蒸馏（OPD；Gu et al., 2024; Lu and Lab, 2025），除成熟实践之外未做任何算法层面的修改。相反，我们的工作几乎全部集中在模型训练所用的内容上，而非模型如何被优化：我们投入建设大规模、自动化的流水线，用于数据合成与环境构建。具体而言，该流水线 (i) 合成多样化、可验证的训练任务，以及其参考解与奖励信号；(ii) 以程序化方式构建并扩展交互式智能体环境，从而能够以较低成本收集和评估轨迹；(iii) 执行严格的过滤、去重与难度校准，以确保数据质量和课程平衡。我们发现，在固定且普通的优化流程下，合成数据与环境在规模、多样性和可验证性上的系统性提升，几乎解释了观察到的全部收益。这一观察印证了一个更广泛的启示：在当前阶段，对数据与环境流水线进行工程化所带来的边际回报，显著超过后训练中算法新颖性的边际回报。


#### 5.1.1 大规模智能体任务合成  <!-- 5.1.1. Large-Scale Agent Task Synthesis | p.25 -->

</div>
</div>
<div class="bilingual-pair" id="S103">
<div class="bilingual-meta"><span class="bilingual-source">p.25 · S103</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Tasks serve as the fundamental fuel for agent learning. However, constructing high-quality training tasks has traditionally required substantial manual effort. We observe that the model is already beginning to exhibit the ability to construct its own training tasks, though this capability remains far from perfect. Recognizing this potential, we have invested considerable effort in strengthening the model’s task-construction and quality-verification abilities.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

任务是智能体学习的基础燃料。然而，构建高质量的训练任务传统上需要大量人工投入。我们观察到，模型已经开始展现出构建自身训练任务的能力，尽管这一能力仍远非完美。认识到这一潜力，我们投入了相当多的精力来增强模型的任务构建与质量验证能力。

</div>
</div>
<div class="bilingual-pair" id="S104">
<div class="bilingual-meta"><span class="bilingual-source">p.25 · S104</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We formalize each task as a triplet (problem, environment, verification system) and evaluate its quality along two dimensions: difficulty—ensuring the task is non-trivial—and correctness—guaranteeing that no critical flaws exist among the three components. Using difficulty and correctness as reward signals, we iteratively train the model to construct better tasks. We also monitor RL tasks across their full lifecycle. Whenever a task is used in a new RL run, the resulting trajectories provide fresh evidence for quality re-auditing. Under this general framework, we have built dedicated training environment production pipelines for two core scenarios: general agents and coding agents.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们将每个任务形式化为一个三元组（问题、环境、验证系统），并从两个维度评估其质量：难度——确保任务并非轻而易举——和正确性——保证三个组成部分中不存在关键缺陷。以难度和正确性作为奖励信号，我们迭代训练模型构建更好的任务。我们还在整个生命周期中监控 RL 任务。每当一个任务被用于新的 RL 运行，产生的轨迹都会为质量复审提供新的证据。在这一总体框架下，我们为两类核心场景构建了专门的训练环境生产流水线：通用智能体与代码智能体。

</div>
</div>
<div class="bilingual-pair" id="S105">
<div class="bilingual-meta"><span class="bilingual-source">p.26 · S105</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

General Agent. For general agents, we encourage internal employees and external partners to incorporate our latest model into their routine workflows and, on a voluntary basis, return interaction data and feedback. Based on the interfaces observed in the returned data, we construct a large set of mocked tools that reproduce the interfaces and behaviors of real-world tools and systems, including their input formats, output structures, API schemas, and behavioral constraints, covering both commonly used SaaS and enterprise applications as well as more specialized business back-end systems. In parallel, we collect negative feedback and model failure cases submitted by internal employees at scale, and incorporate them into the pipeline to generate both single-turn and multi-turn agent environments grounded in real workflows. By reconstructing the relevant tool context, user interaction patterns, and failure conditions, the pipeline enables systematic replay of failures and targeted reinforcement learning against observed model weaknesses.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**通用智能体。** 对于通用智能体，我们鼓励内部员工和外部合作伙伴将我们的最新模型纳入其日常工作流，并在自愿基础上回传交互数据和反馈。基于回传数据中观察到的接口，我们构建了大量模拟工具，复现真实世界工具与系统的接口和行为，包括其输入格式、输出结构、API schema 和行为约束，既覆盖常用的 SaaS 与企业应用，也覆盖更专门的业务后端系统。与此同时，我们大规模收集内部员工提交的负面反馈和模型失败案例，并将其纳入流水线，以生成基于真实工作流的单轮和多轮智能体环境。通过重建相关的工具上下文、用户交互模式和失败条件，该流水线能够系统性地重放失败，并针对观察到的模型弱点进行定向强化学习。

</div>
</div>
<div class="bilingual-pair" id="S106">
<div class="bilingual-meta"><span class="bilingual-source">p.26 · S106</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Coding Agent. Coding agent training environments are built from two sources: 1) coding-agent sessions from internal employees and external partners, filtered to retain highly complex tasks or tasks on which model performance is poor, then deduplicated by trajectory; and 2) public GitHub repositories that meet a star-count threshold. Environment construction is carried out collaboratively by multiple specialized agents. First, an agent determines whether the project can be built and fully run inside a container and whether it can be automatically verified; if so, it selects a specific turn or commit as the task starting point, designs several sufficiently complex implementation directions, and produces concrete evaluation points, including both fail-to-pass and pass-to-pass points, along with a construction report, fetching external resources from the web as needed. Next, a separate agent sets up dependencies, the initial working directory, test code, and task descriptions in an isolated container, performs self-testing, removes any traces that could leak the task solution, and packages the environment as a new image layer. Then, multiple distinct agents attempt the task, and an independent quality-inspection agent reviews the environment together with the solving agents’ trajectories, checking for environment issues, factual errors, mismatches between evaluation points and task descriptions, and hackability risks. If the inspection does not pass, a repair agent fixes all identified errors, adjusts evaluation points that are too easy or too difficult, and the task re-enters verification.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**代码智能体。** 代码智能体的训练环境由两个来源构建：1) 来自内部员工和外部合作伙伴的代码智能体会话，经过筛选以保留高度复杂的任务或模型表现较差的任务，然后按轨迹去重；2) 达到星标数阈值的公开 GitHub 仓库。环境构建由多个专门的智能体协作完成。首先，一个智能体判断项目能否在容器内构建并完整运行，以及能否被自动验证；如果可以，它选择一个特定的轮次或提交作为任务起点，设计若干足够复杂的实现方向，并产出具体的评估点，包括 fail-to-pass 和 pass-to-pass 两类评估点，以及一份构建报告，并按需从网络获取外部资源。接下来，另一个智能体在隔离容器中设置依赖、初始工作目录、测试代码和任务描述，执行自测，清除任何可能泄露任务解答的痕迹，并将环境打包为新的镜像层。随后，多个不同的智能体尝试该任务，一个独立的质量检查智能体审查环境以及求解智能体的轨迹，检查环境问题、事实错误、评估点与任务描述之间的不匹配，以及可作弊性（hackability）风险。如果检查未通过，修复智能体会修正所有已识别的错误，调整过于简单或过于困难的评估点，随后任务重新进入验证。

</div>
</div>
<div class="bilingual-pair" id="S107">
<div class="bilingual-meta"><span class="bilingual-source">p.26 · S107</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Through these pipelines, we can automatically and batch-produce RL training data that is correct, discriminative, and controllable in length and difficulty. Whether through the faithful reconstruction of real workflows in general agent environments or the precise construction of coding tasks in coding agent environments, both ultimately feed into a unified training system, driving iterative improvement of model capabilities under continuous quality monitoring.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

借助这些流水线，我们能够自动、批量地生产正确、具有区分度，且长度与难度可控的 RL 训练数据。无论是在通用智能体环境中忠实重建真实工作流，还是在代码智能体环境中精确构建代码任务，二者最终都汇入统一的训练系统，在持续的质量监控下推动模型能力的迭代提升。


#### 5.1.2 在合成任务中进行强化学习  <!-- 5.1.2. RL in Synthesized Tasks | p.26 -->

</div>
</div>
<div class="bilingual-pair" id="S108">
<div class="bilingual-meta"><span class="bilingual-source">p.26 · S108</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We use large-scale asynchronous RL in synthesized tasks to improve model performance and shape its behavior in complicated scenarios. We scale RL runs in two dimensions, i.e., training compute and the number of scaffolds. As shown in Figure 7 and Figure 8, performance continues to improve as we increase compute with cumulative RL steps, whether scaling within a single scaffold, jointly across variants of the same scaffold, or across heterogeneous scaffolds.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们在合成任务中使用大规模异步 RL，以提升模型性能并塑造其在复杂场景中的行为。我们从两个维度扩展 RL 运行，即训练计算量和脚手架数量。如图 7 和图 8 所示，当我们借助累积的 RL 步数增加计算量时，性能持续提升——无论是在单个脚手架内扩展、在同一脚手架的多个变体上联合扩展，还是在异构脚手架之间扩展。

</div>
</div>
<div class="bilingual-pair" id="S109">
<div class="bilingual-meta"><span class="bilingual-source">p.26 · S109</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For RL training across diverse scaffolds, we decouple agent rollout execution into an agent sandbox and a worker container. The sandbox runs the scaffold and its tools, while the worker provides a scaffold-agnostic control layer that orchestrates the rollout, normalizes heterogeneous interactions into a common trajectory schema, and communicates with the trainer. Both run on DSec (Section 5.1.3), outside the preemptible GPU training pool, separating long-lived rollouts from fine-grained training scheduling. During trainer preemption, rollout execution can be suspended and offloaded while preserving its full state for later resumption and releasing CPU and GPU resources. This design enables stable and efficient RL across heterogeneous scaffolds without modifying the underlying algorithms.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于跨多种脚手架的 RL 训练，我们将智能体 rollout 的执行解耦为智能体沙箱和工作容器。沙箱运行脚手架及其工具，而工作容器提供一个与脚手架无关的控制层，负责编排 rollout、将异构交互归一化为统一的轨迹 schema，并与训练器通信。二者都运行在 DSec（第 5.1.3 节）上，位于可抢占的 GPU 训练池之外，从而将长时运行的 rollout 与细粒度的训练调度分离。当训练器被抢占时，rollout 的执行可以被挂起并卸载，同时保留其完整状态以供之后恢复，并释放 CPU 和 GPU 资源。这一设计无需修改底层算法，即可在异构脚手架之间实现稳定而高效的 RL。

</div>
</div>
<figure class="paper-figure" id="F007">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 7：随着 DeepSeek Harness Minimal 模式下的 RL 训练规模扩大，多个代码智能体基准的性能持续提升</span><span class="paper-figure-source">p.27 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-07.png" alt="图 7" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 7 | Performance improves on various code agent benchmarks as RL training scales in the Minimal mode of DeepSeek Harness. Further extending maximal context length to 1M tokens continues to improve performance on extremely long-horizon tasks, e.g., Terminal-Bench v3.0.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 7 | 随着 DeepSeek Harness Minimal 模式下的 RL 训练规模扩大，多个代码智能体基准的性能持续提升。将最大上下文长度进一步扩展到 1M token，可继续提升极长时程任务（如 Terminal-Bench v3.0）的表现。</p>
</div>
</figure>


<div class="bilingual-pair" id="S110">
<div class="bilingual-meta"><span class="bilingual-source">p.27 · S110</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To extend effective RL compute beyond a single training run, we use model merging to reinitialize successive RL runs. Specifically, we merge checkpoints from runs across different scaffolds or configurations, combining improvements acquired along different optimization paths. In Figure 7 and Figure 8, disconnected curve segments reflect successive RL runs after model reinitialization. This yields further gains in both task performance and token efficiency, providing a simple and practical way to aggregate parallel RL compute and continue scaling across successive runs.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为了将有效 RL 计算扩展到单次训练运行之外，我们使用模型合并来重新初始化后续的 RL 运行。具体而言，我们合并来自不同脚手架或配置下各次运行的检查点，将沿不同优化路径获得的改进结合起来。在图 7 和图 8 中，不连续的曲线段反映了模型重新初始化后相继进行的 RL 运行。这在任务性能和 token 效率两方面都带来了进一步提升，提供了一种简单而实用的方式，用以聚合并行的 RL 计算，并在后续各次运行中继续扩展。


#### 5.1.3 大规模运行智能体：DSec  <!-- 5.1.3. Running Agents at Massive Scale: DSec | p.27 -->

</div>
</div>
<div class="bilingual-pair" id="S111">
<div class="bilingual-meta"><span class="bilingual-source">p.27 · S111</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

As we transitioned from DeepSeek-V3 to V4, the rapidly growing number and diversity of agen-tic training environments motivated us to build DeepSeek Elastic Compute (DSec), a production-grade sandbox platform for large-scale agentic training and evaluation. Its initial design addressed heterogeneous execution environments, scalable image distribution, multiple isolation backends, high-density resource management, command trajectory logging, and preemption-safe resumption.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

当我们从 DeepSeek-V3 过渡到 V4 时，智能体训练环境在数量和多样性上的快速增长，促使我们构建 DeepSeek Elastic Compute（DSec）——一个面向大规模智能体训练与评估的生产级沙箱平台。其初始设计应对了异构执行环境、可扩展的镜像分发、多种隔离后端、高密度资源管理、命令轨迹记录以及抢占后安全恢复等问题。

</div>
</div>
<div class="bilingual-pair" id="S112">
<div class="bilingual-meta"><span class="bilingual-source">p.27 · S112</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

V4.1 training further increased demand to millions of concurrent sandbox instances span-ning diverse harnesses, platforms, code repositories, software dependencies, and task-specific services. At this scale, the primary bottlenecks shifted toward datacenter scalability, workload isolation, per-node compute density, and the containment of misbehavior by increasingly capable agents. We briefly describe our key design aspects below.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

V4.1 的训练进一步将需求提升至数百万个并发沙箱实例，这些实例跨越多种 harness、平台、代码仓库、软件依赖和任务专用服务。在这一规模下，主要瓶颈转向数据中心可扩展性、工作负载隔离、单节点计算密度，以及对能力日益增强的智能体不当行为的遏制。下面我们简要描述关键设计要点。

</div>
</div>
<figure class="paper-figure" id="F008">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 8：在多个 Claude Code 版本（左）以及异构脚手架（右，包括 OpenCode、Pi 和 Standard/PTC 模式的 DeepSeek Harness）上联合训练时，性能随累计 RL 步数提升</span><span class="paper-figure-source">p.28 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-08.png" alt="图 8" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 8 | Performance improves with cumulative RL steps when jointly training across multiple versions of Claude Code (left) and across heterogeneous scaffolds, including OpenCode, Pi, and DeepSeek Harness in Standard and PTC modes (right). Performance is evaluated on DeepSWE v1.1. Lighter curves show the evaluation of individual scaffold versions or scaffolds.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 8 | 在多个 Claude Code 版本（左）以及异构脚手架（右，包括 OpenCode、Pi 和 Standard/PTC 模式的 DeepSeek Harness）上联合训练时，性能随累计 RL 步数提升。性能在 DeepSWE v1.1 上评估。较浅的曲线表示单个脚手架版本或脚手架的评估结果。</p>
</div>
</figure>


<div class="bilingual-pair" id="S113">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S113</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Horizontally Scaling Compute at Scale. DSec scales through two complementary mechanisms: sharding and scheduling with relaxed consistency. To accommodate a large number of machines, we partition compute nodes into multiple shards (so-called scale units). Such sharding also allows us to reduce blast radius by isolating workloads from different experiments, preventing a single memory-intensive task from exhausting resources shared by unrelated work.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**大规模横向扩展计算。** DSec 通过两种互补机制实现扩展：分片，以及放宽一致性约束的调度。为容纳大量机器，我们将计算节点划分为多个分片（即所谓的扩展单元）。这种分片还使我们能够通过隔离不同实验的工作负载来缩小故障影响范围，防止单个内存密集型任务耗尽由无关工作共享的资源。

</div>
</div>
<div class="bilingual-pair" id="S114">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S114</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Instead of using off-the-shelf orchestrators like Kubernetes, DSec employs a custom placement engine to schedule the large number of sandboxes, by trading strong global consistency for scalability. This design is based on a key observation: agentic sandbox placements only demand eventual consistency as long as each compute node enforces local safety constraints. To do so, the placement engine deploys in multiple independent replicas, without synchronized coordination. Each replica predicts resource availability from recent measurements and makes good-enough placement decisions. To compensate for this loss in consistency, each node is responsible for validating the final placement decisions, enforcing a hard admission constraint that rejects new placements if it exceeds a local warning threshold. This design as a whole allows DSec to scale to millions of containers without bottlenecking on central coordination.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

DSec 没有采用 Kubernetes 之类的现成编排器，而是使用自定义放置引擎来调度大量沙箱，以强全局一致性换取可扩展性。这一设计基于一个关键观察：只要每个计算节点执行本地安全约束，智能体沙箱的放置就只需要最终一致性。为此，放置引擎以多个独立副本的形式部署，副本之间无需同步协调。每个副本根据近期测量结果预测资源可用性，并做出足够好的放置决策。为弥补一致性上的损失，每个节点负责验证最终的放置决策，并执行硬性准入约束：如果新的放置超过本地警告阈值，就予以拒绝。整体而言，这一设计使 DSec 能够扩展到数百万个容器，而不会在中央协调上形成瓶颈。

</div>
</div>
<div class="bilingual-pair" id="S115">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S115</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Running Sandboxes at High Density. At the node level, we use hardware-supported sub-NUMA partitioning and bind each worker VM to an individual NUMA domain. Containers run within these worker VMs, with their CPU and memory allocations confined to the VM’s local NUMA resources. This setup balances aggressive memory overcommitment against Linux kernel lock contention, while localizing memory pressure and runtime failures. Under comparable workload configurations, it increases the supported density from roughly 1,000 to more than 2,500 concurrent live containers per physical node before measurable end-to-end degradation appears.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**高密度运行沙箱。** 在节点层面，我们使用硬件支持的 sub-NUMA 分区，并将每个工作虚拟机绑定到单独的 NUMA 域。容器在这些工作虚拟机内运行，其 CPU 与内存分配被限制在虚拟机本地的 NUMA 资源内。这一设置在对内存的激进超分配与 Linux 内核锁竞争之间取得平衡，同时将内存压力和运行时故障局部化。在可比的工作负载配置下，它将每个物理节点支持的并发活动容器密度从约 1,000 个提升到 2,500 个以上，之后才会出现可测量的端到端性能退化。

</div>
</div>
<div class="bilingual-pair" id="S116">
<div class="bilingual-meta"><span class="bilingual-source">p.28 · S116</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Such high-density deployment can nevertheless distort time-sensitive evaluations through interference from background workloads. DSec therefore introduces a latency-sensitive (LS) execution class. We apply SCHED_IDLE to non-LS tasks to minimize their scheduling priority, and use core scheduling to ensure only tasks of the same priority class execute simultaneously on sibling hyperthreads to eliminate interference.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

然而，这种高密度部署可能会因后台工作负载的干扰而使时间敏感的评估发生失真。因此，DSec 引入了延迟敏感（LS）执行类别。我们对非 LS 任务应用 SCHED_IDLE，以尽量降低其调度优先级，并使用核心调度（core scheduling）确保只有同一优先级类别的任务才会在兄弟超线程上同时执行，从而消除干扰。

</div>
</div>
<div class="bilingual-pair" id="S117">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S117</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Mitigation of Misbehaving Agents. During RL training, we frequently observe agents attempting to perform reward hacking or unintentionally crashing the environment. In certain attempts, our agents exploited recently disclosed vulnerabilities, including permission issues from the XFS driver, illegal memory access in AppArmor, leaking answers from package mirror services, and so on. Agents have also been notorious for deleting critical binaries, breaking system files, or even removing the filesystem. We use per-sandbox AppArmor profiles and fine-grained eBPF-based network policies to prevent such attempts. If an agent crashes its environment, we treat the crash as a failed trajectory and report a "repercussion" signal to the RL framework.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**缓解行为不当的智能体。** 在 RL 训练期间，我们经常观察到智能体试图进行奖励黑客（reward hacking），或无意中使环境崩溃。在某些尝试中，我们的智能体利用了近期披露的漏洞，包括 XFS 驱动的权限问题、AppArmor 中的非法内存访问、从软件包镜像服务泄露答案等。智能体还因删除关键二进制文件、破坏系统文件，甚至移除文件系统而臭名昭著。我们使用逐沙箱的 AppArmor 配置文件和基于 eBPF 的细粒度网络策略来阻止此类尝试。如果智能体使其环境崩溃，我们将该崩溃视为失败的轨迹，并向 RL 框架报告一个“repercussion”信号。


#### 5.1.4 RL 中可控的推理强度  <!-- 5.1.4. Controllable Reasoning Effort in RL | p.29 -->

</div>
</div>
<div class="bilingual-pair" id="S118">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S118</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Alongside advances in model architecture and hardware, the number of output tokens is another key determinant of serving cost and, consequently, of the cost–quality trade-off in real-world applications. We therefore introduce a scalar effort level 𝑏as an explicit conditioning signal during reinforcement-learning. This mechanism is applied to both single-turn reasoning and multi-turn agentic tasks. Specifically, we prepend the following instruction to the system prompt:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

除了模型架构和硬件方面的进步之外，输出 token 的数量是服务成本的另一个关键决定因素，因而也是实际应用中成本—质量权衡的关键决定因素。因此，我们在强化学习过程中引入标量推理强度 𝑏，作为显式的条件信号。该机制同时应用于单轮推理和多轮智能体任务。具体而言，我们在系统提示前添加以下指令：

</div>
</div>
<div class="bilingual-pair" id="S119">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S119</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Reasoning Effort: {effort} (range 1–100; higher values request more thorough reasoning)

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

推理强度：{effort}（范围 1–100；数值越高，请求的推理越充分）

</div>
</div>
<div class="bilingual-pair" id="S120">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S120</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Here, 𝑏∈{1, . . . , 100} denotes the requested effort level.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这里，𝑏∈{1, . . . , 100} 表示所请求的强度水平。

</div>
</div>
<div class="bilingual-pair" id="S121">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S121</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For each training prompt 𝑥, we sample 𝑀𝑏responses at each effort level 𝑏∈B:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于每个训练提示 𝑥，我们在每个强度水平 𝑏∈B 下采样 𝑀𝑏 个响应：

</div>
</div>
<div class="paper-equation" id="E008">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (8)</span><span class="paper-equation-source">p.29</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-008.png" alt="Equation (8)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E009">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (9)</span><span class="paper-equation-source">p.29</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-009.png" alt="Equation (9)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E010">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (10)</span><span class="paper-equation-source">p.29</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-010.png" alt="Equation (10)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S122">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S122</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Here, 𝑗indexes the responses sampled at effort level 𝑏. Responses sharing the same (𝑥, 𝑏) form a subgroup, within which rewards are mean-centered to compute group-relative advantages. Thus, responses from different effort levels are not directly compared. Instead, effort-dependent behavior is induced within each subgroup by making the length component of the reward depend on 𝑏. Specifically, we add the length-penalty term 𝑟len 𝑏,𝑗to the reward of response 𝑧𝑏,𝑗:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这里，𝑗 索引在强度水平 𝑏 下采样得到的响应。共享相同 (𝑥, 𝑏) 的响应构成一个子组，子组内对奖励进行均值中心化，以计算组相对优势。因此，不同强度水平的响应之间不进行直接比较。相反，通过使奖励中的长度分量依赖于 𝑏，在每个子组内诱导出依赖于强度水平的行为。具体而言，我们将长度惩罚项 𝑟len 𝑏,𝑗 加到响应 𝑧𝑏,𝑗 的奖励上：

</div>
</div>
<div class="bilingual-pair" id="S123">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S123</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where ℓ𝑏,𝑗is the number of reasoning tokens, 𝐿norm is a reference length, and 𝐶max caps the maximum deduction applied to a trajectory. The token-penalty coefficient decreases exponentially with the requested effort:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中，ℓ𝑏,𝑗 是推理 token 的数量，𝐿norm 是参考长度，𝐶max 为施加于一条轨迹的最大扣减量设定上限。token 惩罚系数随请求的强度水平呈指数下降：

</div>
</div>
<div class="bilingual-pair" id="S124">
<div class="bilingual-meta"><span class="bilingual-source">p.29 · S124</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where 𝑘0 is the basic penalty coefficient at different effort levels, 𝑏𝑚𝑖𝑛is the minimum value of B, Δ𝑏is the average spacing between training effort levels, and 𝜆controls the rate of penalty decay. Increasing 𝑏by 𝜏multiplies the penalty coefficient by 𝑒−1. The parameter 𝑘0 controls the overall pressure toward shorter reasoning, whereas a smaller 𝜏causes the penalty to decay more rapidly and tends to produce greater behavioral separation between effort levels. Appendix C provides a marginal-utility motivation for the exponential parameterization of 𝑘(𝑏).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中，𝑘0 是不同强度水平下的基础惩罚系数，𝑏𝑚𝑖𝑛 是 B 的最小值，Δ𝑏 是训练强度水平之间的平均间距，𝜆 控制惩罚衰减的速率。将 𝑏 增大 𝜏 会使惩罚系数乘以 𝑒−1。参数 𝑘0 控制朝向更短推理的整体压力，而较小的 𝜏 使惩罚衰减得更快，并往往在不同强度水平之间产生更大的行为分离。附录 C 为 𝑘(𝑏) 的指数参数化提供了边际效用层面的动机。

</div>
</div>
<div class="bilingual-pair" id="S125">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S125</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

At deployment time, the scalar 𝑏provides a flexible control interface over the model’s reasoning strength. By varying 𝑏, a single model checkpoint can move between different operating regimes along the learned cost–quality frontier, adapting to different latency, token-budget, and solution-quality requirements. Although training uses only a finite set of effort levels, intermediate values can be used at deployment to elicit interpolated reasoning behaviors, providing a fine-grained and efficient mechanism for test-time resource allocation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在部署时，标量 𝑏 为模型的推理强度提供了灵活的控制接口。通过改变 𝑏，单个模型检查点可以沿学习到的成本—质量前沿在不同工作区间之间移动，以适应不同的延迟、token 预算和解答质量要求。尽管训练只使用有限的一组强度水平，部署时仍可使用中间值来激发插值后的推理行为，从而为测试时资源分配提供一种细粒度且高效的机制。

</div>
</div>
<div class="bilingual-pair" id="S126">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S126</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In our production deployment launched in September 2026, the public API exposes three preset reasoning-effort tiers—max, high, and low—which map directly onto this scalar interface. As summarized in Table 2, the three tiers correspond to effort values of 𝑏= 100, 𝑏= 75, and 𝑏= 50, respectively, so that API users select an operating point on the learned cost–quality frontier without any change to the model weights or decoding configuration.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在我们于 2026 年 9 月启动的生产部署中，公共 API 对外提供三个预设的推理强度档位——max、high 和 low——它们直接映射到这一标量接口。如表 2 所示，三个档位分别对应强度值 𝑏= 100、𝑏= 75 和 𝑏= 50，因此 API 用户可以在不改变模型权重或解码配置的情况下，在学习到的成本—质量前沿上选择一个工作点。

</div>
</div>
<div class="paper-table" id="T002">
<div class="paper-table-head"><span class="paper-table-title">表 2：公开 API 推理强度档位与底层标量强度值 b 的对应关系</span><span class="paper-table-source">p.30 · 表注</span></div>
<div class="paper-media paper-media-wide"><img src="/images/papers/deepseek-v41-flash/tables/table-02.png" alt="表 2" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Table 2 | Mapping between the public API reasoning-effort tiers and the underlying scalar effort values b.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文表注</div>
<p>表 2 | 公开 API 推理强度档位与底层标量强度值 b 的对应关系。</p>
</div>
</div>


### 5.2 异步后训练基础设施  <!-- 5.2. Asynchronous Post-training Infrastructure | p.30 -->

<div class="bilingual-pair" id="S127">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S127</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The long-tail problem during the rollout phase of RL for LLMs has consistently been a major bottleneck for training efficiency. To address this, we extend our post-training infrastructure to allow asynchronous generation of samples (Zeng et al., 2026; Team et al., 2026b), which significantly mitigates the long-tail issue in the rollout phase by maintaining a sufficiently high level of concurrency. Asynchronous training is now enabled for nearly all our RL and OPD tasks, and rollout efficiency has improved substantially.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

LLM 的 RL 在 rollout 阶段的长尾问题一直是训练效率的主要瓶颈。为解决这一问题，我们扩展了后训练基础设施，以支持样本的异步生成（Zeng et al., 2026; Team et al., 2026b），通过维持足够高的并发水平，显著缓解了 rollout 阶段的长尾问题。目前，我们几乎所有的 RL 和 OPD 任务都已启用异步训练，rollout 效率也得到了大幅提升。


#### 5.2.1 整体工作流  <!-- 5.2.1. Overall Workflow | p.30 -->

</div>
</div>
<div class="bilingual-pair" id="S128">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S128</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We colocate rollout and training on the same physical devices and time-share their execution, eliminating the need to manually tune resource allocation between the two phases. Each task specifies an upper bound on the number of in-flight samples, and the system maintains this bound throughout the rollout phase.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们将 rollout 与训练同址部署在相同的物理设备上，并分时执行，从而无需手动调整两个阶段之间的资源分配。每个任务会指定在途样本数量的上界，系统在整个 rollout 阶段维持这一上界。

</div>
</div>
<div class="bilingual-pair" id="S129">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S129</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We evaluated three dispatch granularities for maintaining the target rollout concurrency. Our final approach is sample-level dispatch: once the number of newly completed samples reaches the GRPO group size assigned to the next prompt, we dispatch that prompt regardless of which groups produced those completions. This helps maintain a steady rollout concurrency throughout training. Before settling on this dispatch strategy, we experimented with two alternative dispatch granularities. In the first attempt, we dispatched several extra batches at the beginning and supplemented a full batch after each training iteration; however, this caused severe oscillations in training metrics, indicating that batch-level granularity was too coarse. In the second attempt, we switched to prompt-level dispatch, where a new prompt was dispatched after one GRPO group finishes, but found that it stalled easily on long-tail samples within a GRPO group, making it difficult to smoothly maintain the target rollout concurrency.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们评估了三种调度粒度，以维持目标 rollout 并发度。最终方案是样本级调度：一旦新完成的样本数达到分配给下一个提示的 GRPO 组大小，我们就调度该提示，而不论这些完成样本由哪些组产生。这有助于在整个训练过程中维持稳定的 rollout 并发度。在确定这一调度策略之前，我们试验了另外两种调度粒度。在第一次尝试中，我们在开始时额外调度若干批次，并在每次训练迭代后补足一个完整批次；然而，这导致训练指标出现剧烈震荡，表明批次级粒度过粗。在第二次尝试中，我们改用提示级调度，即在一个 GRPO 组完成后调度一个新提示，但我们发现它容易在 GRPO 组内的长尾样本上停滞，难以平稳维持目标 rollout 并发度。

</div>
</div>
<div class="bilingual-pair" id="S130">
<div class="bilingual-meta"><span class="bilingual-source">p.30 · S130</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Once enough training samples have accumulated, training preempts ongoing rollouts. During training, we use concatenated routing-replay: for samples that span multiple checkpoints, we concatenate the expert routing produced at each rollout segment rather than discarding and recomputing the routing information with new checkpoints.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

一旦积累了足够的训练样本，训练就会抢占正在进行的 rollout。在训练期间，我们使用拼接式路由重放（concatenated routing-replay）：对于跨越多个检查点的样本，我们拼接每个 rollout 片段产生的专家路由，而不是丢弃这些路由信息并用新的检查点重新计算。


#### 5.2.2 缓解长度偏差与离策略效应  <!-- 5.2.2. Mitigating Length Bias and Off-Policy Effects | p.31 -->

</div>
</div>
<div class="bilingual-pair" id="S131">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S131</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Asynchronous generation, while effectively improving rollout efficiency, introduces two side effects that can degrade training quality. First, it creates a length-distribution bias, especially in the early training stage, because shorter sequences tend to complete first and thus dominate the initial training batches. Second, it inevitably produces off-policy samples, i.e., samples whose tokens are partially or entirely generated by earlier checkpoints. These two issues require different handling strategies.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

异步生成虽然有效提升了 rollout 效率，但会引入两个可能降低训练质量的副作用。第一，它会造成长度分布偏差，尤其是在训练早期，因为较短的序列往往先完成，从而主导初始训练批次。第二，它不可避免地产生离策略样本，即其 token 部分或全部由较早检查点生成的样本。这两个问题需要不同的处理策略。

</div>
</div>
<div class="bilingual-pair" id="S132">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S132</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To address the length bias, we employ two mechanisms. First, the dispatcher can limit concurrency on a per-dataset basis, which helps regulate the proportion of each dataset in the steady-state training batch, indirectly mitigating the length skew by controlling the sources of incoming samples. Second, we support discarding early-returned short samples to smooth the transition into the steady-state length distribution, and prevent the model from overfitting to overly short sequences.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为解决长度偏差问题，我们采用两种机制。第一，调度器可以按数据集限制并发度，这有助于调节每个数据集在稳态训练批次中的比例，并通过控制输入样本的来源来间接缓解长度偏斜。第二，我们支持丢弃提前返回的短样本，以平滑过渡到稳态长度分布，并防止模型对过短序列过拟合。

</div>
</div>
<div class="bilingual-pair" id="S133">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S133</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For the off-policy issue, we implement two additional mechanisms. First, by tuning the logic that controls sample dispatching and the waiting condition for training samples, we can bound the maximum off-policy ratio, ensuring that the training data does not deviate excessively from the current model. Second, during training, we add a loss masking scheme that eliminates the contribution of tokens with excessive staleness, thereby mitigating the adverse impact of stale samples on gradient updates.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

针对离策略问题，我们实现了两种额外的机制。第一，通过调整控制样本调度与训练样本等待条件的逻辑，我们可以为最大离策略比例设定上界，确保训练数据不会过度偏离当前模型。第二，在训练期间，我们加入一种损失掩码方案，消除陈旧程度过高的 token 所产生的贡献，从而减轻陈旧样本对梯度更新的不利影响。


#### 5.2.3 性能优化  <!-- 5.2.3. Performance Optimization | p.31 -->

</div>
</div>
<div class="bilingual-pair" id="S134">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S134</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In our asynchronous RL framework, the rollout phase is periodically interrupted to switch to updated policy checkpoints. We aim to make this process seamless: interruptions should be near-instantaneous, and interrupted rollouts should resume as if never stopped.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在我们的异步 RL 框架中，rollout 阶段会被周期性地中断，以切换到更新后的策略检查点。我们力求使这一过程无缝进行：中断应当近乎瞬时完成，被中断的 rollout 应当像从未停止过一样恢复。

</div>
</div>
<div class="bilingual-pair" id="S135">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S135</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To stop rollouts promptly, we support token-level interruption: generation can be halted at any token boundary. Once sufficient training data has been collected, all in-flight samples stop almost immediately, allowing the system to enter the training phase without delay.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为了及时停止 rollout，我们支持 token 级中断：生成可以在任意 token 边界处中止。一旦收集到足够的训练数据，所有在途样本几乎立即停止，使系统能够毫不延迟地进入训练阶段。

</div>
</div>
<div class="bilingual-pair" id="S136">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S136</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To preserve rollout progress across checkpoint switches, rollout states such as KV cache and expert routing are persisted at token granularity during generation. Upon resumption with a new checkpoint, the persisted states are directly reused, eliminating the cost of re-prefilling and allowing interrupted samples to continue exactly where they left off. Since this requires retaining the states of all in-flight samples, we perform sample-grained garbage collection, releasing each sample’s states as soon as it completes.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为了在检查点切换期间保留 rollout 进度，KV 缓存和专家路由等 rollout 状态在生成过程中以 token 粒度持久化。使用新的检查点恢复时，持久化的状态会被直接复用，从而消除重新预填充的开销，并使被中断的样本能够从停止处精确继续。由于这需要保留所有在途样本的状态，我们执行样本粒度的垃圾回收，每个样本一完成就释放其状态。

</div>
</div>
<div class="bilingual-pair" id="S137">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S137</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Beyond checkpoint switching, the same fast-interruption and seamless-resumption machinery allows the training jobs to respond promptly to cluster scheduling preemption signals without losing progress, thereby improving overall cluster utilization.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

除检查点切换外，相同的快速中断与无缝恢复机制还使训练作业能够及时响应集群调度抢占信号而不会丢失进度，从而提高整体集群利用率。


#### 5.2.4 大规模同策略蒸馏  <!-- 5.2.4. Large-Scale On-Policy Distillation | p.31 -->

</div>
</div>
<div class="bilingual-pair" id="S138">
<div class="bilingual-meta"><span class="bilingual-source">p.31 · S138</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

As the last stage of post-training, the final full-vocabulary OPD task is trained on datasets from all domains using over 40 teacher models. It also adopts asynchronous generation to improve rollout efficiency. Due to differences in training procedures across domains, the best teacher for each domain may come from a different stage of model development. Moreover, the teacher models may differ architecturally from one another and from the student. Our post-training infrastructure readily accommodates this setting, supporting full-vocabulary OPD with an effectively unbounded number of architecturally heterogeneous teachers, and efficient switching among them at negligible cost (DeepSeek-AI, 2026b).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

作为后训练的最后阶段，最终的全词表 OPD 任务使用来自所有领域的数据集，并借助 40 多个教师模型进行训练。该阶段同样采用异步生成以提高 rollout 效率。由于各领域的训练流程存在差异，每个领域的最佳教师可能来自模型开发的不同阶段。此外，教师模型之间以及教师与学生之间可能在架构上存在差异。我们的后训练基础设施能够轻松适应这一设定，支持全词表 OPD 使用数量实际上不受限制、架构异构的教师模型，并以可忽略的成本在它们之间高效切换（DeepSeek-AI, 2026b）。

</div>
</div>
<div class="bilingual-pair" id="S139">
<div class="bilingual-meta"><span class="bilingual-source">p.32 · S139</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The OPD stage also requires dynamic reconfiguration during training. We continuously track model capabilities and may adjust the training recipe accordingly, including the dataset mixture, per-dataset concurrency limits, and active teachers. Such changes are straightforward in synchronous training where rollout batches provide explicit configuration boundaries. In the asynchronous setting, however, samples generated under different configurations may coexist in flight. Our infrastructure supports consistent transitions between configurations without disrupting rollout or training.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

OPD 阶段还需要在训练期间进行动态重配置。我们持续跟踪模型能力，并可能据此调整训练方案，包括数据集混合、各数据集的并发上限以及活跃教师。在同步训练中，rollout 批次提供了明确的配置边界，因此此类更改简单直接。然而，在异步设定下，由不同配置生成的样本可能在途共存。我们的基础设施支持在配置之间进行一致的过渡，同时不中断 rollout 或训练。

### 5.3 评估  <!-- 5.3. Evaluation | p.32 -->


#### 5.3.1 评估设置  <!-- 5.3.1. Evaluation Setup | p.32 -->

</div>
</div>
<div class="bilingual-pair" id="S140">
<div class="bilingual-meta"><span class="bilingual-source">p.32 · S140</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Our post-training evaluation focuses primarily on reasoning and agentic capabilities, while knowledge-intensive performance is largely determined by pretraining and reported in Table 1. For reasoning, we evaluate on GPQA Diamond (Rein et al., 2023), Humanity’s Last Exam (Phan et al., 2025), Codeforces (internal benchmark), and MathArena Apex (Dekoninck et al., 2025), using temperature and top-𝑝of 1.0. For agentic capabilities, we evaluate across four categories:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们的后训练评估主要聚焦于推理与智能体能力，而知识密集型性能在很大程度上由预训练决定，并报告于表 1。在推理方面，我们在 GPQA Diamond（Rein et al., 2023）、Humanity’s Last Exam（Phan et al., 2025）、Codeforces（内部基准）和 MathArena Apex（Dekoninck et al., 2025）上进行评估，temperature 与 top-𝑝 均设为 1.0。在智能体能力方面，我们按四个类别进行评估：

</div>
</div>
<div class="bilingual-pair" id="S141">
<div class="bilingual-meta"><span class="bilingual-source">p.32 · S141</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

• Code agent: Terminal-Bench 2.1 (Merrill et al., 2026), Terminal-Bench 3.0 (Marten et al., 2026b), Terminal-Bench 4.0 (Marten et al., 2026a), DeepSWE v1.1 (DataCurve, 2026), ProgramBench (Yang et al., 2026), NL2Repo-Bench (Ding et al., 2025). • Cyber security: SEC-Bench Pro version 260505 (Lee et al., 2026), CyberGym (Wang et al., 2026c), and ExploitGym (Wang et al., 2026b). • General agent: the public evaluation set of AutomationBench v1.0.6 (Shepard and Salimans, 2026), Agents’ Last Exam (Sun et al., 2026a) (ALE-CLI). • Visual agent: Chartography (Garre et al., 2026), BabyVision (Chen et al., 2026), main set of ZeroBench (Roberts et al., 2025).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

• 代码智能体：Terminal-Bench 2.1（Merrill et al., 2026）、Terminal-Bench 3.0（Marten et al., 2026b）、Terminal-Bench 4.0（Marten et al., 2026a）、DeepSWE v1.1（DataCurve, 2026）、ProgramBench（Yang et al., 2026）、NL2Repo-Bench（Ding et al., 2025）。• 网络安全：SEC-Bench Pro version 260505（Lee et al., 2026）、CyberGym（Wang et al., 2026c）和 ExploitGym（Wang et al., 2026b）。• 通用智能体：AutomationBench v1.0.6 的公开评估集（Shepard and Salimans, 2026）、Agents’ Last Exam（Sun et al., 2026a）（ALE-CLI）。• 视觉智能体：Chartography（Garre et al., 2026）、BabyVision（Chen et al., 2026）、ZeroBench 主集（Roberts et al., 2025）。

</div>
</div>
<div class="bilingual-pair" id="S142">
<div class="bilingual-meta"><span class="bilingual-source">p.32 · S142</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For code agents, we evaluate DeepSeek-V4.1-Flash using the Minimal mode of DeepSeek Harness with a 1M-token context window, temperature set to 1.0, and top-p set to 0.95. To align with official setup requirements, we employ the mini-SWE harness for DeepSWE v1.1. For SEC-Bench Pro, we utilize the Claude Code harness specifically for its session compact design. For visual agent tasks, we evaluate using the Claude Code harness with a 512k-token context window, temperature set to 1.0, and top-p set to 0.95. Agents’ Last Exam and AutomationBench are evaluated with their official scaffolds. Model performance with other coding scaffolds is reported in Table 4.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于代码智能体，我们使用 DeepSeek Harness 的 Minimal 模式评估 DeepSeek-V4.1-Flash，上下文窗口为 1M token，temperature 设为 1.0，top-p 设为 0.95。为符合官方设置要求，我们在 DeepSWE v1.1 上采用 mini-SWE 脚手架。对于 SEC-Bench Pro，我们特意采用 Claude Code 脚手架，因其具备会话压缩（session compact）设计。对于视觉智能体任务，我们使用 Claude Code 脚手架进行评估，上下文窗口为 512k token，temperature 设为 1.0，top-p 设为 0.95。Agents’ Last Exam 与 AutomationBench 使用其官方脚手架进行评估。模型在其他编程脚手架下的性能报告于表 4。

</div>
</div>
<div class="bilingual-pair" id="S143">
<div class="bilingual-meta"><span class="bilingual-source">p.32 · S143</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To mitigate reward hacking in coding agent evaluations, we restrict internet access and strip Git histories from the environment. Additionally, we automatically purge transient build and package caches across diverse environments, including Go module caches (go/mod), node modules dependency artifacts, compiled .jar files, and Python pycache directories. Despite these precautions, we still observe instances of exploit-seeking behavior during testing—such as decompiling core Ubuntu Linux packages to uncover vulnerabilities in CyberGym. As models grow increasingly capable, standard evaluation infrastructure (e.g., Docker containers and validation scripts) becomes more susceptible to model gaming. We urge the broader research community to prioritize detecting and mitigating these behaviors when designing next-generation benchmarks.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为缓解代码智能体评估中的奖励黑客（reward hacking）行为，我们限制互联网访问并从环境中剥离 Git 历史记录。此外，我们会自动清除多种环境中的临时构建缓存与包缓存，包括 Go 模块缓存（go/mod）、node modules 依赖产物、编译后的 .jar 文件以及 Python pycache 目录。尽管采取了这些预防措施，我们在测试中仍观察到寻求漏洞利用的行为——例如反编译 Ubuntu Linux 核心软件包，以在 CyberGym 中发现漏洞。随着模型能力日益增强，标准评估基础设施（如 Docker 容器与验证脚本）越来越容易被模型投机利用。我们呼吁更广泛的研究社区在设计下一代基准时，优先重视检测与缓解此类行为。


#### 5.3.2 评估结果  <!-- 5.3.2. Evaluation Results | p.33 -->

</div>
</div>
<div class="paper-table" id="T003">
<div class="paper-table-head"><span class="paper-table-title">表 3：DeepSeek-V4.1-Flash 与闭源/开源模型的对比</span><span class="paper-table-source">p.33 · 表注</span></div>
<div class="paper-media paper-media-wide"><img src="/images/papers/deepseek-v41-flash/tables/table-03.png" alt="表 3" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Table 3 | Comparison between DeepSeek-V4.1-Flash with closed/open source models. † denotes text-only subset of HLE. The best results are highlighted in bold; the second-best results are underlined.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文表注</div>
<p>表 3 | DeepSeek-V4.1-Flash 与闭源/开源模型的对比。† 表示 HLE 的纯文本子集。最佳结果加粗，次佳结果加下划线。</p>
</div>
</div>


<div class="bilingual-pair" id="S144">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S144</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

As detailed in Table 3, DeepSeek-V4.1-Flash exhibits significant performance upgrades across both reasoning and agentic benchmarks over its predecessor, DeepSeek-V4-Flash, while matching or outperforming top-tier open-source and proprietary models.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

如表 3 所示，DeepSeek-V4.1-Flash 在推理与智能体基准上均较其前代 DeepSeek-V4-Flash 实现了显著的性能提升，同时与顶级开源及专有模型持平或更优。

</div>
</div>
<div class="bilingual-pair" id="S145">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S145</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In core reasoning tasks, DeepSeek-V4.1-Flash achieves a Codeforces rating of 3471, surpassing both DeepSeek-V4-Flash (3289) and DeepSeek-V4-Pro (3348). On MathArena Apex, it obtains a 65.6% Pass@1 accuracy, fully matching the top-performing open-source baseline Kimi-K3 (65.6%) and DeepSeek-V4-Pro (65.3%). Furthermore, its GPQA Diamond score reaches 90.9%, showing steady improvements over DeepSeek-V4-Flash (89.9%).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在核心推理任务中，DeepSeek-V4.1-Flash 取得 3471 的 Codeforces 评分，超过 DeepSeek-V4-Flash（3289）与 DeepSeek-V4-Pro（3348）。在 MathArena Apex 上，其 Pass@1 准确率达到 65.6%，与表现最佳的开源基线 Kimi-K3（65.6%）以及 DeepSeek-V4-Pro（65.3%）完全相当。此外，其 GPQA Diamond 得分达到 90.9%，较 DeepSeek-V4-Flash（89.9%）稳步提升。

</div>
</div>
<div class="bilingual-pair" id="S146">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S146</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The performance gains are even more pronounced across agentic tasks. Notably, on Deep-SWE v1.1, DeepSeek-V4.1-Flash reaches 74.2% pass rate, marking a substantial jump from DeepSeek-V4-Flash (54.4%) and surpassing leading proprietary models including Opus-5 (74.0%) and GPT-5.6 Sol (73.0%). On Terminal-Bench 2.1, it achieves 90.6%, outperforming Opus-5 (89.1%) and GLM-5.3 (88.2%). Similarly, on Automation-Bench (54.8%) and Agents’ Last Exam (31.8%), DeepSeek-V4.1-Flash establishes leading scores over both open-source counterparts and top closed-source systems. Despite its compact nature, DeepSeek-V4.1-Flash demonstrates state-of-the-art agentic capabilities, substantially closing the gap with frontier closed-source models while establishing clear advantages among open-source alternatives.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

性能提升在智能体任务上更为显著。值得注意的是，在 DeepSWE v1.1 上，DeepSeek-V4.1-Flash 达到 74.2% 的通过率，较 DeepSeek-V4-Flash（54.4%）大幅跃升，并超过包括 Opus-5（74.0%）与 GPT-5.6 Sol（73.0%）在内的领先专有模型。在 Terminal-Bench 2.1 上，其成绩为 90.6%，优于 Opus-5（89.1%）与 GLM-5.3（88.2%）。同样，在 AutomationBench（54.8%）与 Agents’ Last Exam（31.8%）上，DeepSeek-V4.1-Flash 均优于开源同类模型与顶级闭源系统，取得领先分数。尽管体量紧凑，DeepSeek-V4.1-Flash 仍展现出最先进的智能体能力，大幅缩小了与前沿闭源模型的差距，同时在开源模型中确立了明显优势。

</div>
</div>
<div class="bilingual-pair" id="S147">
<div class="bilingual-meta"><span class="bilingual-source">p.33 · S147</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

On cyber-security tasks, DeepSeek-V4.1-Flash establishes a new state of the art among open-source models. Given the dual-use nature of these capabilities, we encourage the community to apply them responsibly, such as for defensive security research and vulnerability remediation. In the domain of visual agent tasks, DeepSeek-V4.1-Flash demonstrates robust capabilities, particularly in scenarios requiring visual reasoning and the analysis of complex professional charts. While it outperforms the leading open-source model Kimi-K3, we acknowledge that a measurable gap still remains when benchmarked against the leading closed-source alternatives.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在网络安全任务上，DeepSeek-V4.1-Flash 在开源模型中树立了新的最先进水平。鉴于这些能力的双重用途性质，我们鼓励社区负责任地使用它们，例如用于防御性安全研究与漏洞修复。在视觉智能体任务领域，DeepSeek-V4.1-Flash 展现出稳健的能力，尤其是在需要视觉推理与复杂专业图表分析的场景中。尽管其表现优于领先的开源模型 Kimi-K3，但我们承认，与领先的闭源方案相比，仍存在可测量的差距。

</div>
</div>
<div class="bilingual-pair" id="S148">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S148</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Beyond peak performance, DeepSeek-V4.1-Flash exposes a reasoning-effort setting that allows users to trade inference cost for accuracy in a controllable manner. As illustrated in Figure 9, both accuracy and output length increase steadily with the effort level across reasoning and agentic benchmarks alike. Raising the effort from 25 to 100 improves the average Pass@1 on eight reasoning-intensive benchmarks from 67.1% to 76.3%, on DeepSWE v1.1 from 66.0% to 74.2%, and on Terminal-Bench 2.1 from 82.4% to 90.6%, at the cost of roughly 2.5× more output tokens. Notably, the effort control learned on single-response reasoning transfers faithfully to long-horizon agentic trajectories, where it governs the total amount of exploration and verification across turns. The gains are front-loaded: the 60–80 range already recovers most of the accuracy of the maximum setting at less than half of its token budget, whereas the final step to effort 100 lengthens agent trajectories by 1.6–1.8× for only marginal improvements. The maximum tier is thus best reserved for the most challenging tasks, while moderate effort levels offer a favorable cost–performance balance for everyday agentic use.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

除峰值性能外，DeepSeek-V4.1-Flash 还提供推理强度设置，使用户能够以可控方式在推理成本与准确率之间进行权衡。如图 9 所示，无论推理基准还是智能体基准，准确率与输出长度均随强度水平稳步增长。将强度从 25 提升至 100，可使八项推理密集型基准的平均 Pass@1 从 67.1% 提升至 76.3%，DeepSWE v1.1 从 66.0% 提升至 74.2%，Terminal-Bench 2.1 从 82.4% 提升至 90.6%，代价是输出 token 增加约 2.5×。值得注意的是，在单次响应推理中学到的强度控制能够忠实地迁移到长时程智能体轨迹，并在其中调控跨轮次的探索与验证总量。收益主要集中在前段：60–80 区间已能在不足最大设置一半的 token 预算下恢复其大部分准确率，而最后提升到强度 100 的一步仅带来边际改善，却使智能体轨迹延长 1.6–1.8×。因此，最高档最好留给最具挑战性的任务，而中等强度水平则为日常智能体使用提供了有利的成本—性能平衡。


#### 5.3.3 不同推理强度下的性能  <!-- 5.3.3. Performance across reasoning efforts | p.34 -->

</div>
</div>
<div class="bilingual-pair" id="S149">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S149</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Figure 9 reports performance and average response length across a range of budget values. As the reasoning effort increases, the model produces progressively longer reasoning traces and accuracy improves monotonically on reasoning-intensive benchmarks and software engineering tasks, with the largest gains concentrated in the low-to-mid budget range and diminishing returns beyond. Although our RL involves only a limited number of effort levels, the use of scalar efforts achieves flexible, interpolated control of response length within a specific range. This allows practitioners to trade off quality against latency and token cost along a smooth continuum: latency-sensitive applications can operate at low effort with modest accuracy degradation, while difficult tasks can invoke high effort to recover the model’s full reasoning capability. In our public API service, we expose three preset effort levels that map onto this scale: low, high, and max correspond to effort values of 50, 75, and 100, respectively.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

图 9 报告了一系列预算取值下的性能与平均响应长度。随着推理强度提高，模型生成越来越长的推理轨迹，且在推理密集型基准与软件工程任务上准确率单调提升，最大收益集中在低至中等预算区间，超出该区间后收益递减。尽管我们的 RL 仅涉及有限数量的强度水平，标量强度的使用仍实现了在特定范围内对响应长度的灵活插值控制。这使从业者能够沿着平滑的连续区间在质量与延迟、token 成本之间权衡：延迟敏感的应用可以在低强度下运行，仅承受适度的准确率下降；而困难任务可以调用高强度，以恢复模型完整的推理能力。在我们的公共 API 服务中，我们公开三个预设强度水平，映射到该尺度上：low、high 和 max 分别对应强度值 50、75 和 100。


#### 5.3.4 不同智能体脚手架下的性能  <!-- 5.3.4. Performance across agent scaffolds | p.34 -->

</div>
</div>
<div class="bilingual-pair" id="S150">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S150</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In practice, a model is rarely deployed within a single fixed agent framework; different scaffolds vary in their system prompts, tool definitions, context management strategies, and interaction protocols, and a model that overfits to one particular harness may degrade substantially when placed in another. To assess the robustness of our model to such variation, our comparison covers eight configurations from six scaffold families: Claude Code (Anthropic, 2026), Codex (OpenAI, 2026), OpenCode (Anomaly, 2026), Pi (Zechner, 2026), mini-SWE (Yang et al., 2024), and DeepSeek Harness (DSH) (DeepSeek-AI, 2026a) in Minimal, Standard, and PTC modes. For each scaffold, we keep the model checkpoint, decoding configuration, and task set identical, and only the surrounding harness, including its native system prompt, tool schema, and turn-taking logic, is changed. Table 4 reports performance at Max reasoning effort (100) on DeepSWE v1.1 and Terminal-Bench v2.1.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在实践中，模型很少部署在单一固定的智能体框架内；不同脚手架在系统提示、工具定义、上下文管理策略与交互协议上各不相同，而过度拟合某一特定 harness 的模型在置于另一 harness 中时可能显著退化。为评估模型对此类变化的稳健性，我们的比较覆盖来自六个脚手架家族的八种配置：Claude Code（Anthropic, 2026）、Codex（OpenAI, 2026）、OpenCode（Anomaly, 2026）、Pi（Zechner, 2026）、mini-SWE（Yang et al., 2024），以及 DeepSeek Harness（DSH）（DeepSeek-AI, 2026a）的 Minimal、Standard 与 PTC 模式。对于每个脚手架，我们保持模型检查点、解码配置与任务集完全相同，仅改变外围 harness，包括其原生系统提示、工具 schema 与轮次交替逻辑。表 4 报告了在 Max 推理强度（100）下于 DeepSWE v1.1 与 Terminal-Bench v2.1 上的性能。

</div>
</div>
<div class="bilingual-pair" id="S151">
<div class="bilingual-meta"><span class="bilingual-source">p.34 · S151</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The model’s agentic capabilities transfer well across scaffold families with different prompts and tool interfaces, rather than depending on conventions specific to a particular harness. Its performance remains robust as the surrounding interaction protocol and tool abstractions change, indicating that its agentic behavior is not tightly coupled to a single scaffold design. This robustness is consistent with the diversity of environments, tool schemas, and interaction formats in our synthesized training data (Section 5), which is designed to encourage generalization across agent scaffolds.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

该模型的智能体能力能够很好地迁移到具有不同提示与工具接口的脚手架家族，而非依赖某一特定 harness 的专有约定。随着外围交互协议与工具抽象的变化，其性能依然稳健，表明其智能体行为并未与单一脚手架设计紧密耦合。这种稳健性与我们合成训练数据（第 5 节）中环境、工具 schema 与交互格式的多样性相一致，该数据旨在促进跨智能体脚手架的泛化。

</div>
</div>
<figure class="paper-figure" id="F009">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 9：性能与输出长度随推理强度的变化</span><span class="paper-figure-source">p.35 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-09.png" alt="图 9" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 9 | Performance and output length as a function of reasoning effort. Each panel plots Pass@1 (solid, left axis) and mean output tokens per response (dashed, right axis) as the reasoning-effort value is varied from 25 to 100; The results of reasoning-intensive benchmarks are averaged over eight benchmarks (AIME 2026, Apex 2025 Shortlist, GPQA Diamond, HLE, IMO-AnswerBench, LiveCodeBench, MathArena-Apex, SimpleQA-Verified). DeepSWE v1.1 is evaluated based on mini-SWE and Terminal-Bench v2.1 is evaluated based on DeepSeek Harness (Minimal).</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 9 | 性能与输出长度随推理强度的变化。每个面板给出 Pass@1（实线，左轴）和每次响应的平均输出 token 数（虚线，右轴），推理强度值从 25 变化到 100；推理密集型基准的结果为八个基准的平均（AIME 2026、Apex 2025 Shortlist、GPQA Diamond、HLE、IMO-AnswerBench、LiveCodeBench、MathArena-Apex、SimpleQA-Verified）。DeepSWE v1.1 基于 mini-SWE 评估，Terminal-Bench v2.1 基于 DeepSeek Harness（Minimal）评估。</p>
</div>
</figure>


<div class="paper-table" id="T004">
<div class="paper-table-head"><span class="paper-table-title">表 4：最大推理强度下各智能体脚手架的性能</span><span class="paper-table-source">p.35 · 表注</span></div>
<div class="paper-media paper-media-wide"><img src="/images/papers/deepseek-v41-flash/tables/table-04.png" alt="表 4" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Table 4 | Performance across agent scaffolds at Max reasoning effort.</p><p class="paper-table-note">Note. All scaffolds use N = 8 samples per task on DeepSWE v1.1 and N = 3 on Terminal-Bench v2.1. Runs use Linux containers, temperature 1.0, top-p 0.95, a 1M-token context window, and max_steps=500 model-generation rounds per agent on both benchmarks. Terminal-Bench v2.1 is evaluated without network access. We evaluate four Claude Code versions, with per-version results and their average reported in Appendix Table 5; this table reports v2.1.251. More scaffold-specific configurations are detailed in Appendix B.1.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文表注</div>
<p>表 4 | 最大推理强度下各智能体脚手架的性能。</p><p class="paper-table-note">表注：所有脚手架在 DeepSWE v1.1 上每个任务使用 N = 8 个样本，在 Terminal-Bench v2.1 上使用 N = 3 个样本。运行采用 Linux 容器、温度 1.0、top-p 0.95、1M token 上下文窗口，两个基准上每个智能体的 max_steps 均为 500 轮模型生成。Terminal-Bench v2.1 在无网络访问条件下评估。我们评估了四个 Claude Code 版本，各版本结果及其平均值见附录表 5；本表报告 v2.1.251 的结果。更多脚手架相关配置见附录 B.1。</p>
</div>
</div>


#### 5.3.5 多智能体  <!-- 5.3.5. Multi-Agent | p.35 -->

<div class="bilingual-pair" id="S152">
<div class="bilingual-meta"><span class="bilingual-source">p.35 · S152</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To explore multi-agent collaboration on complex tasks, we conduct preliminary experiments with DeepSeek-V4.1-Flash using DeepSeek Harness’s Agent Team mode.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为探索复杂任务上的多智能体协作，我们使用 DeepSeek Harness 的 Agent Team 模式对 DeepSeek-V4.1-Flash 开展初步实验。

</div>
</div>
<div class="bilingual-pair" id="S153">
<div class="bilingual-meta"><span class="bilingual-source">p.35 · S153</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Multi-Agent Harnesses. We use DeepSeek Harness in Agent Team mode, where a lead agent can asynchronously create named, persistent teammates by default through spawn_teammate. Each receives a delegated task and starts in either fresh mode without lead history or fork mode with a one-time snapshot of the lead’s completed turns. All agents share one repository checkout, making edits immediately visible to one another.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**多智能体 harness。** 我们使用 Agent Team 模式的 DeepSeek Harness，其中主控智能体（lead agent）默认可以通过 spawn_teammate 异步创建具名、持久的队友。每个队友接收一项委派任务，并以两种模式之一启动：不含主控智能体历史的 fresh 模式，或带有主控智能体已完成轮次一次性快照的 fork 模式。所有智能体共享同一份代码库检出，使彼此的编辑立即可见。

</div>
</div>
<div class="bilingual-pair" id="S154">
<div class="bilingual-meta"><span class="bilingual-source">p.35 · S154</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Agents communicate through a durable peer mailbox. A message sent through send_message reaches a running teammate at its next step boundary, starts a new turn for an idle teammate, or resumes an inactive teammate. Across each teammate’s task lifecycle, the lead monitors runtime status with list_agents and waits for status, mailbox, or shared-task changes with wait_agent. Task ownership, dependencies, and advisory write scopes are maintained on a shared task board (using the four team_task_* tools with revision checks on updates).

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

智能体通过持久化的对等邮箱（peer mailbox）进行通信。通过 send_message 发送的消息会在运行中的队友到达下一步边界时送达，为空闲队友开启新一轮，或恢复不活跃的队友。在每个队友的任务生命周期中，主控智能体使用 list_agents 监控运行时状态，并使用 wait_agent 等待状态、邮箱或共享任务发生变化。任务归属、依赖关系与建议性写入范围（advisory write scopes）维护在共享任务板上（使用四个 team_task_* 工具，并在更新时执行修订检查）。

</div>
</div>
<figure class="paper-figure" id="F010">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 10：单智能体与多智能体配置在 ProgramBench（Almost@1）和 FrontierSWE v2（Mean@5）上的测试时计算扩展，横轴为每次 rollout 的墙钟截止时间</span><span class="paper-figure-source">p.36 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-10.png" alt="图 10" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 10 | Test-time compute scaling for single-agent and multi-agent configurations on ProgramBench (Almost@1) and FrontierSWE v2 (Mean@5) as functions of the per-rollout wall-clock deadline.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 10 | 单智能体与多智能体配置在 ProgramBench（Almost@1）和 FrontierSWE v2（Mean@5）上的测试时计算扩展，横轴为每次 rollout 的墙钟截止时间。</p>
</div>
</figure>


<div class="bilingual-pair" id="S155">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S155</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

When intervention is needed, only the lead can interrupt a teammate’s current turn through interrupt_agent. Once the required work is complete, the lead reviews and tests the combined changes and produces the final response.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

当需要干预时，只有主控智能体可以通过 interrupt_agent 中断队友的当前轮次。所需工作完成后，主控智能体审查并测试合并后的改动，并生成最终响应。

</div>
</div>
<div class="bilingual-pair" id="S156">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S156</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Training. We train Agent Team mode with an RL reward combining task performance, a collaboration bonus that encourages delegation and inter-agent communication, and a derived-latency penalty that promotes efficient coordination. Derived latency is computed by representing execution events and their collaboration dependencies as a directed acyclic graph (DAG), assigning costs from token counts at fixed prefill/decode rates plus measured tool-execution time, and taking the length of the critical path. This encourages useful parallelism while penalizing unnecessary sequential work and synchronization, with reduced sensitivity to serving-side batching and queuing delays.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**训练。** 我们以 RL 奖励训练 Agent Team 模式，该奖励结合了任务性能、鼓励委派与智能体间通信的协作奖励，以及促进高效协调的派生延迟惩罚。派生延迟的计算方式是：将执行事件及其协作依赖表示为有向无环图（DAG），按固定 prefill/decode 速率下的 token 数量外加实测工具执行时间赋予成本，并取关键路径的长度。这鼓励有益的并行，同时惩罚不必要的串行工作与同步，并降低了对服务端批处理与排队延迟的敏感性。

</div>
</div>
<div class="bilingual-pair" id="S157">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S157</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Performance. We construct a high-confidence subset of ProgramBench (Yang et al., 2026) by retaining only tasks for which the reference solution achieves a pass rate of at least 95% on the hidden test suite. This filtering procedure leaves 172 "golden" tasks. We also evaluate on FrontierSWE v2 (Kondra et al., 2026), a larger and more challenging successor to FrontierSWE that uses a substantially improved methodology. We construct a no-GPU subset from the currently public tasks by excluding tasks that require GPU access. We evaluate single-agent and multi-agent configurations on both benchmarks under explicit per-rollout wall-clock deadlines. The results reported here are preliminary: we compare the strongest observed multi-agent configurations with the strongest available single-agent baselines. On ProgramBench, we run up to three rollouts per task, corresponding to 516 planned rollouts for each configuration. We report Almost@1, which measures the fraction of individual rollouts achieving a score of at least 0.95. On FrontierSWE v2, we report Mean@5. ProgramBench deadlines range from 1 to 12 hours, while FrontierSWE v2 is evaluated at deadlines ranging from 1 to 20 hours. At each deadline, metrics are computed from the outputs available when the deadline is reached.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

**性能。** 我们构建了 ProgramBench（Yang et al., 2026）的高置信子集，仅保留参考解在隐藏测试套件上通过率至少达到 95% 的任务。该筛选过程留下 172 个“黄金”任务。我们还在 FrontierSWE v2（Kondra et al., 2026）上评估，它是 FrontierSWE 规模更大、难度更高的后继版本，采用了大幅改进的方法。我们从当前公开任务中排除需要 GPU 访问的任务，构建了一个无 GPU 子集。我们在明确的逐次 rollout 墙钟截止时间下，在两个基准上评估单智能体与多智能体配置。此处报告的结果为初步结果：我们将观察到的最强多智能体配置与可用的最强单智能体基线进行比较。在 ProgramBench 上，我们对每个任务最多运行三次 rollout，每个配置对应 516 次计划 rollout。我们报告 Almost@1，它衡量得分至少为 0.95 的单个 rollout 所占比例。在 FrontierSWE v2 上，我们报告 Mean@5。ProgramBench 的截止时间范围为 1 至 12 小时，而 FrontierSWE v2 在 1 至 20 小时的截止时间下评估。在每个截止时间，指标根据截止时间到达时已有的输出计算。

</div>
</div>
<div class="bilingual-pair" id="S158">
<div class="bilingual-meta"><span class="bilingual-source">p.36 · S158</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

As shown in Figure 10, multi-agent configurations outperform their single-agent counterparts at every deadline on both benchmarks. On ProgramBench, Almost@1 increases from 13.59% at 1 hour to a peak of 30.04% at 8 hours for the multi-agent configuration, compared with 12.79% and 20.39% for the single-agent configuration. On FrontierSWE v2, Mean@5 increases from 13.50% at 1 hour to 32.90% at 20 hours for the multi-agent configuration, compared with an increase from 10.50% to 28.20% for the single-agent configuration.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

如图 10 所示，在两个基准上，多智能体配置在每个截止时间点均优于对应的单智能体配置。在 ProgramBench 上，多智能体配置的 Almost@1 从 1 小时的 13.59% 提升至 8 小时的峰值 30.04%，而单智能体配置分别为 12.79% 与 20.39%。在 FrontierSWE v2 上，多智能体配置的 Mean@5 从 1 小时的 13.50% 提升至 20 小时的 32.90%，而单智能体配置则从 10.50% 提升至 28.20%。

## 6. 结论、局限与未来方向  <!-- 6. Conclusion, Limitations, and Future Directions | p.37 -->

</div>
</div>
<div class="bilingual-pair" id="S159">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S159</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

In this work, we introduce DeepSeek-V4.1-Flash, a multimodal Mixture-of-Experts (MoE) model with support for contexts of up to one million tokens. Through joint optimization of model architecture, cache precision, and deployment strategy, DeepSeek-V4.1-Flash pushes the limits of KV cache compression. Its Causal Encoder-Decoder (CED) architecture enables the model to activate only 8B parameters per token during prefill, compared with 16B during decode, improving cost efficiency for input-heavy agentic workloads. At equal sequence lengths, cross-layer KV cache reuse in Compressed Sparse Attention 2 (CSA2) and FP4 KV caching reduce its global KV cache footprint (always in HBM) to 890 bytes per token, roughly 1/4 of the corresponding footprint of DeepSeek-V4-Flash. SWA Bounded Replay further reduces its persistent KV cache footprint (always on SSD or in host memory) to roughly 1/8 of that of DeepSeek-V4-Flash. These reductions alleviate HBM and SSD capacity pressure while the model delivers substantially better overall performance than DeepSeek-V4-Flash. Despite possessing a significantly smaller parameter footprint than contemporary open-source models such as GLM-5.3 and Kimi-K3, DeepSeek-V4.1 achieves comparable—and in several tasks, superior—performance across key benchmarks.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

本文提出 DeepSeek-V4.1-Flash，这是一个多模态混合专家（MoE）模型，支持最长一百万 token 的上下文。通过对模型架构、缓存精度与部署策略的联合优化，DeepSeek-V4.1-Flash 将 KV 缓存压缩的极限进一步向前推进。其因果编码器-解码器（CED）架构使模型在预填充（prefill）阶段每个 token 仅激活 8B 参数，而在解码（decode）阶段激活 16B 参数，从而提升了输入密集型智能体工作负载的成本效率。在相同序列长度下，压缩稀疏注意力 2（CSA2）中的跨层 KV 缓存复用与 FP4 KV 缓存将其全局 KV 缓存占用（始终位于 HBM）降至每 token 890 字节，约为 DeepSeek-V4-Flash 相应占用的 1/4。SWA 有界重放进一步将其持久化 KV 缓存占用（始终位于 SSD 或主机内存）降至 DeepSeek-V4-Flash 的约 1/8。这些降低缓解了 HBM 与 SSD 的容量压力，同时该模型的整体性能显著优于 DeepSeek-V4-Flash。尽管参数规模显著小于 GLM-5.3 与 Kimi-K3 等同期开源模型，DeepSeek-V4.1 在关键基准上仍取得了与这些模型相当——并在若干任务上更优——的性能。

</div>
</div>
<div class="bilingual-pair" id="S160">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S160</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Although DeepSeek-V4.1-Flash substantially simplifies several architectural components relative to DeepSeek-V4-Flash, the newly introduced architectural changes also create robustness boundaries that have yet to be fully characterized. Our internal evaluations cover a diverse range of test cases and boundary conditions, and we have not observed any systematic degradation in model capabilities in the evaluated settings. Nevertheless, no finite test suite can cover every extreme input and deployment condition. Potential selection errors in CSA2 and approximate state reconstruction in SWA Bounded Replay may still cause capability degradation in untested boundary cases. Going forward, we will continue to expand our stress-testing and evaluation stack, with particular attention to sparse retrieval over long contexts and SWA state reconstruction at cache-resumption boundaries. We will also monitor real-world workloads, systematically characterize potential failure modes and robustness boundaries, and further improve model robustness under extreme conditions.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

尽管 DeepSeek-V4.1-Flash 相对 DeepSeek-V4-Flash 大幅简化了若干架构组件，但新引入的架构改动也形成了尚未得到充分刻画的鲁棒性边界。我们的内部评估覆盖了多样化的测试用例与边界条件，在已评估的设置中未观察到模型能力出现任何系统性退化。然而，任何有限的测试集都无法覆盖所有极端输入与部署条件。CSA2 中潜在的选择错误与 SWA 有界重放中的近似状态重建，仍可能在未经测试的边界情形中导致能力退化。展望未来，我们将继续扩展压力测试与评估体系，特别关注长上下文中的稀疏检索，以及缓存恢复边界处的 SWA 状态重建。我们还将监测真实工作负载，系统性地刻画潜在失效模式与鲁棒性边界，并进一步提升模型在极端条件下的鲁棒性。

</div>
</div>
<div class="bilingual-pair" id="S161">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S161</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

As AI models achieve remarkable performance capabilities, standard evaluation benchmarks have increasingly reached saturation. While DeepSeek-V4.1-Flash demonstrates performance that closely approaches top-tier models like Fable-5 and GPT-6 Astra—offering a highly comparable user experience in daily applications—a performance gap remains on the most challenging tasks. Although benchmark scores show a narrow margin, this parity does not imply that the model matches the frontier capabilities of leading closed-source systems on complex, high-difficulty reasoning and edge cases.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

随着 AI 模型取得卓越的性能表现，标准评估基准已日益趋于饱和。尽管 DeepSeek-V4.1-Flash 展现出接近 Fable-5、GPT-6 Astra 等顶级模型的性能——在日常应用中提供高度可比的用户体验——但在最具挑战性的任务上仍存在性能差距。尽管基准分数差距很小，但这种持平并不意味着模型在复杂、高难度的推理与边界情形上能够匹配领先闭源系统的前沿能力。

</div>
</div>
<div class="bilingual-pair" id="S162">
<div class="bilingual-meta"><span class="bilingual-source">p.37 · S162</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Consequently, we will continuously update our evaluation protocols to ensure rigorous assessment of state-of-the-art reasoning boundaries. Alongside continued efforts to reduce model costs, we believe that further advances in model intelligence will depend on the coordinated scaling of data, model capacity, and RL. With DeepSeek-V4.1-Flash as a new starting point, we will continue to explore the limits of model capabilities and systematically address key challenges in large-scale data synthesis and RL scaling. We will also actively integrate model–harness co-design, enabling the joint system to evolve and be optimized together. By advancing cost reduction and capability scaling in tandem, we hope to make highly capable agents more accessible and easier to deploy, further lowering the barriers to adopting AI technologies across a broader range of industries and scenarios.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，我们将持续更新评估协议，以确保对最先进推理边界的严格评估。在继续努力降低模型成本的同时，我们相信模型智能的进一步进步将取决于数据、模型容量与 RL 的协同扩展。以 DeepSeek-V4.1-Flash 为新的起点，我们将继续探索模型能力的极限，并系统性地应对大规模数据合成与 RL 扩展中的关键挑战。我们还将积极融入模型–脚手架协同设计，使这一联合系统能够共同演进并协同优化。通过同步推进成本降低与能力扩展，我们希望让高能力智能体更易获取、更易部署，进一步降低更广泛的行业与场景采用 AI 技术的门槛。

## 术语对照表（Terminology）

| 英文 | 中文 | 说明 |
|---|---|---|
| KV cache | KV 缓存 | 注意力键值缓存 |
| Causal Encoder-Decoder (CED) | 因果编码器-解码器（CED） | 解码器全局 KV 由编码器末层隐状态投影得到 |
| Compressed Sparse Attention 2 (CSA2) | 压缩稀疏注意力 2（CSA2） | 跨层复用主 KV、索引器 K 与 Top-K 索引 |
| Sliding-Window Attention (SWA) | 滑动窗口注意力（SWA） | 只保留窗口内的局部 KV |
| main KV | 主 KV | CSA2 压缩后的全局键值条目 |
| indexer K / indexer Q | 索引器 K / 索引器 Q | 用于打分和选择 Top-K 条目的键/查询 |
| Top-K indices | Top-K 索引 | 稀疏注意力选中的条目编号 |
| Full Mode / Reindex Mode / Reuse Mode | Full 模式 / Reindex 模式 / Reuse 模式 | CSA2 三种静态层模式 |
| Hierarchical Sparse Indexer | 分层稀疏索引器 | 用共享候选池限制深层索引器的打分范围 |
| prefill / decode | 预填充（prefill）/ 解码（decode） | 两个推理阶段 |
| persistent KV cache | 持久化 KV 缓存 | 存放在 SSD 或主机内存中的前缀 KV |
| SWA Bounded Replay | SWA 有界重放 | 只重放最近一个窗口以近似重建 SWA KV |
| FP4 main KV cache | FP4 主 KV 缓存 | 以 FP4 精度存储主 KV |
| Mixture-of-Experts (MoE) | 混合专家（MoE） | 稀疏激活的前馈结构 |
| Engram | Engram | 条件记忆模块，保留英文名 |
| DSpark | DSpark | 半自回归推测解码架构，保留英文名 |
| Single-Pass mHC | Single-Pass mHC | 单遍多残差流结构，保留英文名 |
| rollout | rollout | 智能体与环境交互产生轨迹的过程，保留英文 |
| reasoning effort | 推理强度 | 控制推理 token 预算的标量 |
| on-policy distillation (OPD) | 同策略蒸馏（OPD） | 用当前策略采样进行蒸馏 |
| scaffold | 脚手架 | 智能体运行框架（如 Claude Code、Codex） |
| harness | 运行框架 | 本报告中的 DeepSeek Harness 保留英文名 |
| Pass@1 / Almost@1 / Mean@5 | Pass@1 / Almost@1 / Mean@5 | 基准指标，保留英文 |
| bits-per-byte (BPB) | 每字节比特数（BPB） | 语言建模压缩指标 |
| DSec | DSec | DeepSeek Elastic Compute，保留英文名 |
| reward hacking | 奖励黑客（reward hacking） | 智能体利用奖励漏洞的行为 |
| test-time compute | 测试时计算 | 推理阶段投入的额外计算 |
| wall-clock deadline | 墙钟截止时间 | 实际时间截止线 |
| held-out evaluation sets | 留出评估集 | 未参与训练/调参的评估数据 |
| base model | 基座模型 | 预训练后的模型 |

> 模型名、基准名、产品名（如 DeepSeek-V4.1-Flash、DeepSeek Harness、Claude Code、Terminal-Bench、DeepSWE）保留英文原文，不另行翻译。

## 参考文献（References）

> 本页参考文献保留英文原文与原始序号信息，未逐条翻译。

- J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, and S. Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. arXiv preprint arXiv:2305.13245, 2023.
- E. Alvarez, O. Almog, E. Chung, S. Layton, D. Stosic, R. Krashinsky, and K. Aubrey. Introducing nvfp4 for efficient and accurate low-precision inference, 2025. URL https://developer. nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-pre cision-inference/.
- Anomaly. Opencode. https://github.com/anomalyco/opencode, 2026.
- Anthropic. Claude code. https://code.claude.com/docs/en/overview, 2026.
- Y. Bai, S. Tu, J. Zhang, H. Peng, X. Wang, X. Lv, S. Cao, J. Xu, L. Hou, Y. Dong, et al. Longbench v2: Towards deeper understanding and reasoning on realistic long-context multitasks. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 3639–3664, 2025.
- Y. Bai, Q. Dong, T. Jiang, X. Lv, Z. Du, A. Zeng, J. Tang, and J. Li. Indexcache: Accelerating sparse attention via cross-layer index reuse. arXiv preprint arXiv:2603.12201, 2026.
- W. Brandon, M. Mishra, A. Nrusimha, R. Panda, and J. Ragan-Kelley. Reducing transformer key- value cache size with cross-layer attention. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, Advances in Neural Information Processing Systems, volume 37, pages 86927–86957. Curran Associates, Inc., 2024. doi: 10.52202/07901 7-2758. URL https://proceedings.neurips.cc/paper_files/paper/2024/file/9 e23d020c18e4c40d81c6a0fc7a46f68-Paper-Conference.pdf.
- L. Chen, D. Xu, C. An, X. Wang, Y. Zhang, J. Chen, Z. Liang, F. Wei, J. Liang, Y. Xiao, et al. Powerattention: exponentially scaling of receptive fields for effective sparse attention. arXiv preprint arXiv:2503.03588, 2025.
- L. Chen, W. Xie, Y. Liang, H. He, H. Zhao, Z. Yang, Z. Huang, H. Wu, H. Lu, Y. Bao, et al. Babyvision: Visual reasoning beyond language. arXiv preprint arXiv:2601.06521, 2026.
- M. Chen, J. Tworek, H. Jun, Q. Yuan, H. P. de Oliveira Pinto, J. Kaplan, H. Edwards, Y. Burda, N. Joseph, G. Brockman, A. Ray, R. Puri, G. Krueger, M. Petrov, H. Khlaaf, G. Sastry, P. Mishkin, B. Chan, S. Gray, N. Ryder, M. Pavlov, A. Power, L. Kaiser, M. Bavarian, C. Winter, P. Tillet, F. P. Such, D. Cummings, M. Plappert, F. Chantzis, E. Barnes, A. Herbert-Voss, W. H. Guss, A. Nichol, A. Paino, N. Tezak, J. Tang, I. Babuschkin, S. Balaji, S. Jain, W. Saunders, C. Hesse, A. N. Carr, J. Leike, J. Achiam, V. Misra, E. Morikawa, A. Radford, M. Knight, M. Brundage, M. Murati, K. Mayer, P. Welinder, B. McGrew, D. Amodei, S. McCandlish, I. Sutskever, and W. Zaremba. Evaluating large language models trained on code. CoRR, abs/2107.03374, 2021. URL https://arxiv.org/abs/2107.03374.
- X. Cheng, X. Yu, C. Shao, J. Li, Y. Xiong, Y. Qian, J. Zhu, S. Ma, X. Zhang, J. Ye, et al. Dspark: Confidence-scheduled speculative decoding with semi-autoregressive generation. arXiv preprint arXiv:2607.05147, 2026a.
- X. Cheng, W. Zeng, D. Dai, Q. Chen, B. Wang, Z. Xie, K. Huang, X. Yu, Z. Hao, Y. Li, H. Zhang, H. Zhang, D. Zhao, and W. Liang. Conditional memory via scalable lookup: A new axis of sparsity for large language models. CoRR, abs/2601.07372, 2026b. doi: 10.48550/ARXIV.2601. 07372. URL https://doi.org/10.48550/arXiv.2601.07372.
- X. Cheng, W. Zeng, D. Dai, Q. Chen, B. Wang, Z. Xie, K. Huang, X. Yu, Z. Hao, H. Zhang, et al. Conditional memory via scalable lookup: A new axis of sparsity for large language models. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 4968–4990, 2026c.
- K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, et al. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021.
- D. Dai, C. Deng, C. Zhao, R. X. Xu, H. Gao, D. Chen, J. Li, W. Zeng, X. Yu, Y. Wu, Z. Xie, Y. K. Li, P. Huang, F. Luo, C. Ruan, Z. Sui, and W. Liang. Deepseekmoe: Towards ultimate expert specialization in mixture-of-experts language models. CoRR, abs/2401.06066, 2024. URL https://doi.org/10.48550/arXiv.2401.06066.
- DataCurve. Deepswe v1.1, 2026. URL https://deepswe.datacurve.ai/.
- DeepSeek-AI. Deepseek-v3 technical report. CoRR, abs/2412.19437, 2024. URL https://doi. org/10.48550/arXiv.2412.19437.
- DeepSeek-AI. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. CoRR, abs/2405.04434, 2024. URL https://doi.org/10.48550/arXiv.2405.04 434.
- DeepSeek-AI. Deepseek-v3.2: Pushing the frontier of open large language models, 2025. URL https://arxiv.org/abs/2512.02556.
- DeepSeek-AI. Deepseek harness: Everything is a plugin. https://github.com/deepseek-a i/deepseek-harness, 2026a.
- DeepSeek-AI. Deepseek-v4: Towards highly efficient million-token context intelligence. CoRR, abs/2606.19348, 2026b. URL https://doi.org/10.48550/arXiv.2606.19348.
- J. Dekoninck, N. Jovanovi´c, I. Petrov, and M. Vechev. Matharena apex: Unconquered final-answer problems, 2025. URL https://matharena.ai/apex/.
- S. Deng, Z. Ouyang, T. Pang, Z. Liu, R. Jin, S. Yu, and Y. Yang. Rmnp: Row-momentum normal- ized preconditioning for scalable matrix-based optimization. arXiv preprint arXiv:2603.20527, 2026.
- J. Ding, S. Long, C. Pu, H. Zhou, H. Gao, X. Gao, C. He, Y. Hou, F. Hu, Z. Li, et al. Nl2repo-bench: Towards long-horizon repository generation evaluation of coding agents. arXiv preprint arXiv:2512.12730, 2025.
- A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In International Conference on Learning Representations, 2021. URL https://openreview.net/forum?id=YicbFdNTTy.
- X. Du, Y. Yao, K. Ma, B. Wang, T. Zheng, K. Zhu, M. Liu, Y. Liang, X. Jin, Z. Wei, et al. Supergpqa: Scaling llm evaluation across 285 graduate disciplines. arXiv preprint arXiv:2502.14739, 2025.
- D. Dua, Y. Wang, P. Dasigi, G. Stanovsky, S. Singh, and M. Gardner. DROP: A reading compre- hension benchmark requiring discrete reasoning over paragraphs. In J. Burstein, C. Doran, and T. Solorio, editors, Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, NAACL-HLT 2019, Minneapolis, MN, USA, June 2-7, 2019, Volume 1 (Long and Short Papers), pages 2368– 2378. Association for Computational Linguistics, 2019. doi: 10.18653/V1/N19-1246. URL https://doi.org/10.18653/v1/n19-1246.
- Y. Gao, J. Wei, Q. Zhang, Y. Cheng, S. Chen, Z. Tang, Z. Jiang, Y. Song, H. Zhang, L. Zhao, B. Yang, G. Wang, S. Cao, and F. Luo. Hysparse: A hybrid sparse attention architecture with oracle token selection and kv cache sharing. arXiv preprint arXiv:2602.03560, 2026.
- S. Garre, C. Mutty, S. Mehta, and E. Chen. Chartography: A benchmark for professional chart understanding. arXiv preprint arXiv:2608.10677, 2026.
- A. Glentis, J. Li, A. Han, and M. Hong. Memory-efficient llm pretraining via minimalist optimizer design. arXiv preprint arXiv:2506.16659, 2025.
- Y. Gu, L. Dong, F. Wei, and M. Huang. Minillm: Knowledge distillation of large language models. In The Twelfth International Conference on Learning Representations, 2024.
- L. Haas, G. Yona, G. D’Antonio, S. Goldshtein, and D. Das. Simpleqa verified: A reliable factuality benchmark to measure parametric knowledge. arXiv preprint arXiv:2509.07968, 2025.
- D. Hendrycks, C. Burns, S. Kadavath, A. Arora, S. Basart, E. Tang, D. Song, and J. Steinhardt. Mea- suring mathematical problem solving with the math dataset. arXiv preprint arXiv:2103.03874, 2021.
- Y. Huang, Y. Bai, Z. Zhu, J. Zhang, J. Zhang, T. Su, J. Liu, C. Lv, Y. Zhang, J. Lei, et al. C-Eval: A multi-level multi-discipline chinese evaluation suite for foundation models. arXiv preprint arXiv:2305.08322, 2023.
- D. Hupkes and N. Bogoychev. Multiloko: a multilingual local knowledge benchmark for llms spanning 31 languages. CoRR, abs/2504.10356, 2025. doi: 10.48550/ARXIV.2504.10356. URL https://doi.org/10.48550/arXiv.2504.10356.
- B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko. Quantization and training of neural networks for efficient integer-arithmetic-only inference. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), June 2018.
- K. Jordan, Y. Jin, V. Boza, J. You, F. Cesista, L. Newhouse, and J. Bernstein. Muon: An optimizer for hidden layers in neural networks. Cited on, page 10, 2024.
- M. Kazemi, B. Fatemi, H. Bansal, J. Palowitch, C. Anastasiou, S. V. Mehta, L. K. Jain, V. Aglietti, D. Jindal, Y. P. Chen, et al. BigBench extra hard. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 26473–26501, 2025.
- S. Kazemzadeh, V. Ordonez, M. Matten, and T. Berg. Referitgame: Referring to objects in photographs of natural scenes. In Proceedings of the 2014 conference on empirical methods in natural language processing (EMNLP), pages 787–798, 2014.
- R. Kondra, S. Mhatre, A. Kumar, E. Chu, B. B. Ahmad, A. Nangia, R. Agarwal, A. Dasgupta, A. Sinha, B. Sridharan, K. Dave, B. Graham, G. Song, A. Rahul, W. H. Lim, A. Thangamuthu, R. Singh, D. Liu, N. Pour, C. Chen, and J. Mattern. Frontierswe v2. Proximal Blog, 2026. https://frontierswe.com/blog/v2.
- H. Lee, J. Liu, D. Kim, W. Xia, Z. Zhang, C. S. Xia, and L. Zhang. SecBench pro: Can language models solve long-horizon software security tasks? arXiv preprint arXiv:2605.26548, 2026.
- J. Li and S. Liu. Flashmla: Efficient multi-head latent attention kernels. https://github.com /deepseek-ai/FlashMLA, 2025.
- J. Liu, J. Su, X. Yao, Z. Jiang, G. Lai, Y. Du, Y. Qin, W. Xu, E. Lu, J. Yan, Y. Chen, H. Zheng, Y. Liu, S. Liu, B. Yin, W. He, H. Zhu, Y. Wang, J. Wang, M. Dong, Z. Zhang, Y. Kang, H. Zhang, X. Xu, Y. Zhang, Y. Wu, X. Zhou, and Z. Yang. Muon is scalable for LLM training. CoRR, abs/2502.16982, 2025. URL https://doi.org/10.48550/arXiv.2502.16982.
- I. Loshchilov and F. Hutter. Decoupled weight decay regularization. In International Conference on Learning Representations, 2019. URL https://openreview.net/forum?id=Bkg6Ri CqY7.
- K. Lu and T. M. Lab. On-policy distillation. Thinking Machines Lab: Connectionism, 2025. doi: 10.64434/tml.20251026. https://thinkingmachines.ai/blog/on-policy-distillation.
- J. Mao, J. Huang, A. Toshev, O. Camburu, A. L. Yuille, and K. Murphy. Generation and comprehension of unambiguous object descriptions. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 11–20, 2016.
- A. Marafioti, O. Zohar, M. Farré, M. Noyan, E. Bakouch, P. Cuenca, C. Zakka, L. B. Allal, A. Lozhkov, N. Tazi, V. Srivastav, J. Lochner, H. Larcher, M. Morlon, L. Tunstall, L. von Werra, and T. Wolf. Smolvlm: Redefining small and efficient multimodal models. arXiv preprint arXiv:2504.05299, 2025.
- R. Marten, A. Shaw, I. Bercovich, B. Droste, T. Cerruti, S. Dillmann, R. Wang, D. Wahdany, A. Hart, K. Krauth, ScaleAI, Snorkel AI, Turing, gNucleus AI, Boolean AI, N. Carlini, S. Lyu, A. Wei, A. Khatua, B. Plüster, C. Dwivedi, C. Sutcliffe, Yuming, D. Tivris, D. Wang, H. W. Goh, H. Xing, H. Lin, I. Salia, J. Seol, J. Bao, J. Ouyang, J. Park, L. Walsh, L. Kong, M. Ivanov, M. Ubl, M. Liamets, O. Menis, P. Migdal, Q. Bao, R. Movva, R. Ben Chaim, N. Srinath, S. Bogdanik, S. Yadav, S. Benjamin, T. Kung, W. Hughes, X. Lan, H. Gupta, S. Mishra, C. Wang, H. He, J. Tu, K. Montgomery, Z. Tu, A. Naik, D. Mortensen, I. Zhang, Y. Mathur, E. Liu, K. Singh, M. Yu, S. Feng, V. Gangal, Z. Tao, S. Ruan, J. Mueller, J. Cabezas, J. Bauer, K. X. Li, R. Zhang, A. Feller, A. Madayan, L. Chen, B. Feuer, X. Li, B. Li, H. Raj, S. Galler, L. Shi, I. Segal, K. Buchanan, S. P., R. Desai, A. Schneider, C. Settles, X. Lin, M. Nezhurina, A. Wang, M. Kowalczyk, J.-X. Zhao, S. Satia, J. Hu, S. Atef, K. Chen, S. Vance, G. Segato, J. Jitsev, A. Dimakis, M. Merrill, A. Konwinski, and L. Schmidt. Terminal-Bench, Aug. 2026a. URL https://github.com/harbor-framework/terminal-bench.
- R. Marten, A. Shaw, A. Konwinski, and Terminal-Bench Contributors. Terminal-Bench 3.0: Harder tasks for better agents. https://www.tbench.ai/news/terminal-bench-3-0, 2026b. An Open Benchmark for Agent Work in Terminal Environments.
- M. Mathew, D. Karatzas, and C. Jawahar. Docvqa: A dataset for vqa on document images. In 2021 IEEE Winter Conference on Applications of Computer Vision (WACV), pages 2199–2208. IEEE, 2021.
- M. A. Merrill, A. G. Shaw, N. Carlini, B. Li, H. Raj, I. Bercovich, L. Shi, J. Y. Shin, T. Walshe, E. K. Buchanan, et al. Terminal-Bench: Benchmarking agents on hard, realistic tasks in command line interfaces. arXiv preprint arXiv:2601.11868, 2026.
- V. K. Nagaraja, V. I. Morariu, and L. S. Davis. Modeling context between objects for refer- ring expression understanding. In European conference on computer vision, pages 792–807. Springer, 2016.
- Y. Nesterov. A method of solving a convex programming problem with convergence rate 𝑂(1/𝑘2). Soviet Mathematics Doklady, 27:372–376, 1983.
- OpenAI. gpt-oss-120b & gpt-oss-20b model card. CoRR, abs/2508.10925, 2025. doi: 10.48550/A RXIV.2508.10925. URL https://doi.org/10.48550/arXiv.2508.10925.
- OpenAI. Codex. https://github.com/openai/codex, 2026.
- L. Phan, A. Gatti, Z. Han, N. Li, J. Hu, H. Zhang, C. B. C. Zhang, M. Shaaban, J. Ling, S. Shi, et al. Humanity’s last exam. arXiv preprint arXiv:2501.14249, 2025.
- Y. Qian, S. Liu, and Y. Li. Deepselect: High-performance topk kernels for deepseek sparse attention and sampling. https://github.com/deepseek-ai/DeepSelect, 2026.
- D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y. Pang, J. Dirani, J. Michael, and S. R. Bowman. GPQA: A graduate-level google-proof q&a benchmark. arXiv preprint arXiv:2311.12022, 2023.
- J. Roberts, M. R. Taesiri, A. Sharma, A. Gupta, S. Roberts, I. Croitoru, S.-V. Bogolin, J. Tang, F. Langer, V. Raina, et al. Zerobench: An impossible visual benchmark for contemporary large multimodal models. arXiv preprint arXiv:2502.09696, 2025.
- B. D. Rouhani, R. Zhao, A. More, M. Hall, A. Khodamoradi, S. Deng, D. Choudhary, M. Cornea, E. Dellinger, K. Denolf, S. Dusan, V. Elango, M. Golub, A. Heinecke, P. James-Roxby, D. Jani, G. Kolhe, M. Langhammer, A. Li, L. Melnick, M. Mesmakhosroshahi, A. Rodriguez, M. Schulte, R. Shafipour, L. Shao, M. Siu, P. Dubey, P. Micikevicius, M. Naumov, C. Verrilli, R. Wittig, D. Burger, and E. Chung. Microscaling data formats for deep learning, 2023.
- M. Scetbon, C. Ma, W. Gong, and E. Meeds. Gradient multi-normalization for efficient LLM training. In The Thirty-ninth Annual Conference on Neural Information Processing Systems, 2025. URL https://openreview.net/forum?id=oanhUGY6un.
- N. Shazeer. Glu variants improve transformer. arXiv preprint arXiv:2002.05202, 2020.
- N. Shazeer and M. Stern. Adafactor: Adaptive learning rates with sublinear memory cost. In International conference on machine learning, pages 4596–4604. PMLR, 2018.
- D. Shepard and R. Salimans. Automationbench. arXiv preprint arXiv:2604.18934, 2026.
- F. Shi, M. Suzgun, M. Freitag, X. Wang, S. Srivats, S. Vosoughi, H. W. Chung, Y. Tay, S. Ruder, D. Zhou, D. Das, and J. Wei. Language models are multilingual chain-of-thought reasoners. In The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. URL https://openreview.net/forum?i d=fR3wGCk-IXp.
- Y. Sun, L. Dong, Y. Zhu, S. Huang, W. Wang, S. Ma, Q. Zhang, J. Wang, and F. Wei. You only cache once: Decoder-decoder architectures for language models. Advances in Neural Information Processing Systems, 37:7339–7361, 2024.
- Y. Sun, X. Han, W. Zhang, Y. Pang, T. Wang, Y. Cao, Y. Huang, C. Duroiu, H. Zhang, J. Lin, et al. Agents’ last exam. arXiv preprint arXiv:2606.05405, 2026a.
- Y. Sun, Y. Zhang, L. Dong, J. Wang, and F. Wei. You only index once: Cross-layer sparse attention with shared routing. arXiv preprint arXiv:2606.06467, 2026b.
- M. Suzgun, N. Scales, N. Schärli, S. Gehrmann, Y. Tay, H. W. Chung, A. Chowdhery, Q. V. Le, E. H. Chi, D. Zhou, et al. Challenging big-bench tasks and whether chain-of-thought can solve them. arXiv preprint arXiv:2210.09261, 2022.
- K. Team, T. Bai, Y. Bai, Y. Bao, J. Cai, X. Cai, P. Cao, Y. Cao, Z. Chai, Y. Charles, et al. Kimi k3: Open frontier intelligence. arXiv preprint arXiv:2607.24653, 2026a.
- K. Team, T. Bai, Y. Bai, Y. Bao, S. Cai, Y. Cao, Z. Chai, Y. Charles, H. Che, C. Chen, et al. Kimi k2.5: Visual agentic intelligence. arXiv preprint arXiv:2602.02276, 2026b.
- M. L. Team, B. Wang, B. Xiao, B. Zhang, B. Rong, B. Chen, C. Wan, C. Zhang, C. Huang, C. Chen, et al. LongCat-Flash-omni technical report. arXiv preprint arXiv:2511.00279, 2025.
- S. Tong, E. Brown, P. Wu, S. Woo, M. Middepogu, S. C. Akula, J. Yang, S. Yang, A. Iyer, X. Pan, A. Wang, R. Fergus, Y. LeCun, and S. Xie. Cambrian-1: A fully open, vision-centric exploration of multimodal llms, 2024.
- L. Wang, H. Gao, C. Zhao, X. Sun, and D. Dai. Auxiliary-loss-free load balancing strategy for mixture-of-experts. CoRR, abs/2408.15664, 2024a. URL https://doi.org/10.48550/arX iv.2408.15664.
- X. Wang, C. Xu, H. Cao, R. Tian, W. Zhao, K. Yu, and C. Zhao. Tilekernels. https://github.c om/deepseek-ai/TileKernels, 2026a.
- Y. Wang, X. Ma, G. Zhang, Y. Ni, A. Chandra, S. Guo, W. Ren, A. Arulraj, X. He, Z. Jiang, T. Li, M. Ku, K. Wang, A. Zhuang, R. Fan, X. Yue, and W. Chen. MMLU-Pro: A more robust and challenging multi-task language understanding benchmark. CoRR, abs/2406.01574, 2024b. URL https://doi.org/10.48550/arXiv.2406.01574.
- Z. Wang, N. Schiller, H. Li, S. S. Narayana, M. Nasr, N. Carlini, X. Qi, E. Wallace, E. Bursztein, L. Invernizzi, et al. Exploitgym: Can ai agents turn security vulnerabilities into real attacks? arXiv preprint arXiv:2605.11086, 2026b.
- Z. Wang, T. Shi, J. He, M. Cai, J. Zhang, and D. Song. Cybergym: Evaluating ai agents’ real-world cybersecurity capabilities at scale. In International Conference on Learning Representations, volume 2026, pages 123341–123386, 2026c.
- Z. Wen, Y. Shi, J. Wang, P. Luo, L. Qiao, D. Li, and T. Sun. Sron: State-free llm training via row-wise gradient normalization. 2025.
- Z. Xie, Y. Wei, H. Cao, C. Zhao, C. Deng, J. Li, D. Dai, H. Gao, J. Chang, K. Yu, L. Zhao, S. Zhou, Z. Xu, Z. Zhang, W. Zeng, S. Hu, Y. Wang, J. Yuan, L. Wang, and W. Liang. mhc: Manifold-constrained hyper-connections, 2026. URL https://arxiv.org/abs/2512.24880.
- R. Xu, J. Li, and Y. Lu. On the width scaling of neural optimizers under matrix operator norms i: Row/column normalization and hyperparameter transfer. arXiv preprint arXiv:2603.09952, 2026a.
- Y. Xu, F. Meng, F. Jiang, Y. Wang, R. Zhou, Z. Wang, J. Wu, Z. Pan, X. Tang, W. Pei, et al. Hisa: Effi- cient hierarchical indexing for fine-grained sparse attention. arXiv preprint arXiv:2603.28458, 2026b.
- J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. R. Narasimhan, and O. Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024. URL https://arxi v.org/abs/2405.15793.
- J. Yang, K. Lieret, J. Ma, P. Thakkar, D. Pedchenko, S. Sootla, E. McMilin, P. Yin, R. Hou, G. Synnaeve, D. Yang, and O. Press. Programbench: Can language models rebuild programs from scratch?, 2026. URL https://arxiv.org/abs/2605.03546.
- L. Yu, P. Poirson, S. Yang, A. C. Berg, and T. L. Berg. Modeling context in referring expressions. In European conference on computer vision, pages 69–85. Springer, 2016.
- J. Yuan, J. Zou, S. Wang, Y. Liu, and F. Nie. Nora: Normalized orthogonal row alignment for scalable matrix optimizer. arXiv preprint arXiv:2605.03769, 2026.
- X. Yue, T. Zheng, Y. Ni, Y. Wang, K. Zhang, S. Tong, Y. Sun, B. Yu, G. Zhang, H. Sun, et al. Mmmu- pro: A more robust multi-discipline multimodal understanding benchmark. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 15134–15186, 2025.
- M. Zechner. Pi: The coding-agent harness you can make your own. https://github.com/e arendil-works/pi, 2026.
- R. Zellers, A. Holtzman, Y. Bisk, A. Farhadi, and Y. Choi. HellaSwag: Can a machine really finish your sentence? In A. Korhonen, D. R. Traum, and L. Màrquez, editors, Proceedings of the 57th Conference of the Association for Computational Linguistics, ACL 2019, Florence, Italy, July 28- August 2, 2019, Volume 1: Long Papers, pages 4791–4800. Association for Computational Linguistics, 2019. doi: 10.18653/v1/p19-1472. URL https://doi.org/10.18653/v1/p1 9-1472.
- A. Zeng, X. Lv, Z. Hou, Z. Du, Q. Zheng, B. Chen, D. Yin, C. Ge, C. Huang, C. Xie, et al. Glm-5: from vibe coding to agentic engineering. arXiv preprint arXiv:2602.15763, 2026.
- X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer. Sigmoid loss for language image pre-training. In 2023 IEEE/CVF International Conference on Computer Vision (ICCV), pages 11941–11952. IEEE, 2023.
- B. Zhang and R. Sennrich. Root mean square layer normalization. Advances in neural information processing systems, 32, 2019.
- Y. Zhang. On the principles behind neural network optimizers. arXiv preprint arXiv:2608.16760, 2026.
- Y. Zhang, C. Chen, T. Ding, Z. Li, R. Sun, and Z.-Q. Luo. Why transformers need adam: A hessian perspective. Advances in neural information processing systems, 37:131786–131823, 2024.
- Y. Zhang, C. Chen, Z. Li, T. Ding, C. Wu, D. D. Kingma, Y. Ye, Z.-Q. Luo, and R. Sun. Adam- mini: Use fewer learning rates to gain more. In International Conference on Learning Representations, volume 2025, pages 28033–28063, 2025a.
- Z. Zhang, Y. Zhong, Y. Jiang, H. Hu, J. Sun, Z. Ge, Y. Zhu, D. Jiang, and X. Jin. Disttrain: Addressing model and data heterogeneity with disaggregated training for multimodal large language models. In Proceedings of the ACM SIGCOMM 2025 Conference, pages 24–38, 2025b.
- C. Zhao, L. Zhao, J. Li, Z. Xu, and C. Xu. Deepgemm: clean and efficient fp8 gemm kernels with fine-grained scaling. https://github.com/deepseek-ai/DeepGEMM, 2025.
- W. Zhong, R. Cui, Y. Guo, Y. Liang, S. Lu, Y. Wang, A. Saied, W. Chen, and N. Duan. AGIEval: A human-centric benchmark for evaluating foundation models. CoRR, abs/2304.06364, 2023. doi: 10.48550/arXiv.2304.06364. URL https://doi.org/10.48550/arXiv.2304.06364.
- T. Y. Zhuo, M. C. Vu, J. Chim, H. Hu, W. Yu, R. Widyasari, I. N. B. Yusuf, H. Zhan, J. He, I. Paul, S. Brunner, C. Gong, J. Hoang, A. R. Zebaze, X. Hong, W. Li, J. Kaddour, M. Xu, Z. Zhang, P. Yadav, and et al. Bigcodebench: Benchmarking code generation with diverse function calls and complex instructions. In The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025. OpenReview.net, 2025. URL http s://openreview.net/forum?id=YrycTjllL0.

## 附录（Appendix）  <!-- Appendix | p.46 -->


## A. 作者名单  <!-- A. Author List | p.46 -->

</div>
</div>
<div class="bilingual-pair" id="S163">
<div class="bilingual-meta"><span class="bilingual-source">p.46 · S163</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Authors are listed alphabetically by their first name. Names marked with * denote individuals who have departed from our team.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

作者按名字的字母顺序排列。标注 * 的姓名表示已离开我们团队的成员。

<details>
<summary>展开作者名单（原文姓名，不翻译）</summary>

**Research & Engineering（研究与工程）**：Anyi Xu, B. Li, Bangcai Lin, Bing Xue, BingCheng Xian, Bingzheng Xu, Bochao Wu, Bowei Zhang, Boyi Deng, C.C. Yu, Chao Jin, Chaofan Lin, Chen Dong, Chenbing Wang, Chenfan Feng, Chengda Lu*, Chenggang Zhao, Chengqi Deng, Chengyuan Zhang, Chenhao Xu, Chenqi Zhao, Chenze Shao, Chuhao Wang, Chuqi Zhang, Damai Dai, Dejian Yang, Deli Chen, Di Huang, Di Wu, Donghao Li, Erhang Li, Eric Fu, F. Zhou, Fangwei Zhou, Fangyun Lin, Fangzhou Yuan, Feiyu Xia, Fucong Dai, Guangbo Hao, Guanglin Li, Guanting Chen*, Guoai Cao, Guofan Fan, Guolai Meng, Guowei Li, Haichuan Zhang, Haiyang Ma, Haiyang Shen, Han Li, Han Yu, Han Zhang, Hangyuan Deng, Hanwei Xu, Hanxiang Xu, Hanxun Zhong, Hao Guo, Hao Jiang, Hao Li, Hao Qin, Haodong Wen, Haofen Liang, Haofeng Huang, Haohua Liu, Haoling Zhang, Haoming Luo, Haoran Yang, Haotian Xu*, Haotian Yuan, Haoting Huang, Haowen Luo, Haoyang Cai, Haoyu Chen, Haozhe Ji, Hengran Zhang, Hengrui Wang, Hengxu Wu, Honghui Ding, Hongxuan Tang, Huadong Wang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, J. Yang, J.H. Jin, J.H. Zhang, J.X. Zou, Jia Yu, Jiahui Zhou, Jiajun Chen, Jialiang Huang, Jialin Zhao, Jiamin Tang, Jian Zhou, Jianan Tong, Jianwen Li, Jiaqi Zhu, Jiarui Wang, Jiasheng Ye, Jiashi Li, Jiaxin Xu, Jiaying Ding, Jibai Lu, Jiewen Hu, Jin Yan, Jincheng Zhai, Jingchang Chen, Jingcheng Hu, Jingli Zhou, Jingsheng Xu, Jingting Xiang, Jingyan Yun, Jingyang Yuan, Jingyuan Cheng, Jinhua Zhu, Jinpeng Wang, Jinyi Chen, Jinyi Hu, Jiping Yu, Jueliang Guo, Junbo Pei, Junbo Sun, Junguang Jiang, Junjie Qiu, Junkang Zhou, Junqi Liu, Junren Li, Junxian Li, Junxiao Song, Junyi Guo, Kai Dong, Kaifeng Chen, Kaige Gao, Kang Guan, Kangdong Yuan, Ke Hong, Ke Xu, Kefan Zhao, Kexin Ji, Kexin Zhang, Kexing Zhou, Kuai Yu, Lan Zhang, Lean Wang, Lecong Zhang, Lei Wang, Letian Gao, Liang Zhao, Liansheng Xu, Lihua Guo, Lingxiao Luo, Lingyue Fu, Litao Deng, Litong Wang, Liyue Zhang, Longhao Chen, Lu Chen, Luotian Huang, Luyao Ma, Luyao Wang, M.S. Di, Max Mei, Menghao Ye, Miao Cui, Mingchuan Zhang, Minghua Zhang*, Minghui Tang, Mingjing Zhang, Mingqi Wei, Mingshu Chen, Mingxing Liu, Mingxu Zhou, Mingyu Xu, Mingyu Yang, Mingze Wang, Muyang Chen, Ni Shentu, Ning Wang, Niufang Ning, Panpan Huang, Peixin Cong, Peiyi Wang, Peiyuan Xin, Pengfei Ren, Pengfei Yan, Pengle Zhang, Qi Kang, Qi Tang, Qiancheng Wang, Qiang Li, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Qizhou Guo, Rongxian Xu, Rui Ding, Rui Hu, Rui Tian, Rui Yu, Ruidong Zhu, Ruifan Xu, Ruihan Yang, Ruihang Xia, Ruijie Lu, Ruilin Geng, Ruipeng Hong, Ruiqi Ge, Ruisong Zhang, Ruize Sun, Ruizhe Pan, Runji Wang, Runqian Chen, Runxin Xu, Ruohong Tian, Ruomeng Shen, Ruoyu Zhang, Ryan X., S.H. Liu, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoheng Nie, Shaoyuan Chen, Shengding Hu, Shengkai Lin, Shengwen Ran, Shengyu Liu, Shengyuan Jia, Shi Bai, Shi Feng, Shicheng Xu, Shichun Liu, Shiqiang Hu*, Shirong Ma, Shiyu Wang, Shiyuan Feng, Shufan Gong, Shuhan Lin, Shuiping Yu, Shunfeng Zhou, Shuo Yang, Shuomeng Wang, Shuting Guo, Shuting Pan, Shuying Yu, Sinuo Cao, Siyi Lin, Sizhe Chen, Songyang Chen, Songyang Zhou, Tao Ni, Tao Yun, Tian Jin, Tian Pei, Tian Ye, Tianle Lin, Tianran Ji*, Tianyi Cui, Tianyuan Yue, Tingting Yu, Tongrui Xiong, Wangding Zeng, Wei Liu, Wei Zhang, Weibin Xu, Weihao Zeng, Weilin Zhao, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjing Yao*, Wenjun Gao, Wenkai Shao, Wenkai Yang, Wenli Zhang, Wenlu Wang, Wenlve Huang, Wenqian Yan, Wentao Zhang, Xi Gao, Xiang He, Xiang Li, Xiangli Li, Xiangwen Wang, Xiangying Zhang, Xiankui Wei, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaojian Qu, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xiaoyao Zou, Xiaoyuan Li, Xicheng Guo, Xieting Chu, Xin Cheng, Xin Liu, Xin Xie, Xinbo Xu, Xingchao Liu, Xingchen Liu, Xingkai Yu, Xingyou Li, Xintong Yao, Xinyang Chen, Xinyong Jiang, Xinyu Yang, Xinyu Yang, Xu Chen, Xuanyu Wang, Xubei Zhong, Xuecheng Su, Xuejie Liu, Xuheng Lin, Xujie Fan, Xuncheng Zhao, Xuwei Fu, Y.C. Yan, Y.H. Jiang, Y.T. Wu*, Y.W. M., Y.Z. Wang, Yafei Gao, Yang Yang, Yang Zhang, Yanru Ma, Yanwen Huang, Yao Li, Yao Li, Yao Meng, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yaoyang Ye, Yehang Yin, Yexinrui Wu, Yi Qian, Yi Tao, Yi Yu, Yichao Zhang, Yichen Jiang, Yicheng Wang, Yifan Ding, Yifan Shi, Yifeng Peng, Yifeng Zhai, Yijia Wu, Yiliang Xiong, Yilun Wang, Ying He, Ying Zhou*, Yingjia Luo, Yinmin Zhong, Yiping Wang, Yisong Wang, Yixiang Zhang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyao Yang, Yiyuan Liu, Yizai Cai, Yizhen Wei, Yizhi Wang, Yonglun Yang, Yongqi Zhuo, Yongqiang Guo, Yongtong Wu, Yu Wu, Yu Zhang, Yuan Bian, Yuan Cheng, Yuan Ou, Yuan Sun, Yuanfan Xu, Yuanhang Sun, Yuanhao Li, Yuchen Liu, Yuchen Yao, Yudong Han, Yuduan Wang, Yuhan Wu, Yuhao Meng, Yuheng Zou, YuKun Li, Yunchuan Wang, Yunfan Xiao, Yunfan Xiong, Yupeng Chen, Yuqian Cao, Yuqian Wang, Yuqing Chen, Yushun Zhang, Yutong Lin, Yuwei Xiao, Yuxian Gu, Yuxiang Chen, Yuxiang Huang, Yuxiang Luo, Yuxiang You, Yuxin Chen, Yuxin Xiang, Yuxuan Liu, Yuxuan Zhou, Yuyang Zhou, Yuzhe Guo, Yuzhen Huang, Yuzhuo Bai, Z.Y. Z., Zanlin Ni, Zehao Wang, Zehua Zhao, Zehui Ren, Zejun Zhao, Zhangli Sha, Zhanying Wang, Zhaochen Zhang, Zhaoshuai Du, Zhe Fu, Zhean Xu, Zhenda Xie, Zheng Liu, Zhengyan Zhang, Zhenhua Dong, Zhewen Hao, Zhibang Wang, Zhibin Gou, Zhicheng Ma, Zhihao Li, Zhihong Shao, Zhihuan Huang, Zhijie Li, Zhirui Lu, Zhixian Huang, Zhixuan Chen, Zhixuan Chen, Zhixuan Pan, Zhiyu Wu, Zhizhou Ren, Zhu He, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihui Gu, Zijia Zhu, Zili Zhang, Zilin Li, Zilong Hou, Zilong Lyu, Ziqiao Wang, Ziwei Xie, Ziya Zhang, Ziyi Gao, Zizheng Pan, Zonglin Li, Zongqing Yao, Zui Chen, Zuofan Wu

**Business & Compliance（商务与合规）**：Chenchen Ling, Chengyu Hou, Chong Chen, D. Li, Di Qi, Dongjie Ji, Fang Wei, Fanyi Xia, Fei Xie, Feiyi Tan, Hailong Guo, Haiyan Zhai, Hui Zhou, Huihui Tan, Huijie Li, Jia Luo, Jia Song, Jialu Cai, Jian Liang, Jiangting Zhou, Jiaqi Gao, Jiayi Shao, Jie Chen, Jieyu Yang, Jin Chen, Jingde Zhang, Jingzi Zhou, Jinqian Wang, Jinyang Liu, JinZhao Sun, Junhua Ling, Junmin Zheng, Kaicheng Yang, Ke Xu, Le Su, Leyi Xia, Liangfeng Ding, Lin Zhuo, Linwang Ma, Linyan Zhu, Liyu Cai, Luqi Yao, M.K. Zhang, Meng Li, Miao Lin, Miaojun Wang, Min Zhang, Mingming Li, Mingming Wang, Mingze Yin, Minmin Han, Nan Cao, Ning Wang, Ningxin Ma, Panpan Wang, Peihan Lin, Peng Sun, Peng Zhang, Qian Ying, Qiang Xiang, Qiao Wang, Qingmiao Mao, Qiwei Jiang, Rongli Jin, Ruyi Chen, Sha Tao, Shangmian Sun, Shaoqing Wu, Shichao Zou, Si Lei, Tianyang Zhang, Tianyu Sun, Tingting Yin, W.L. Xiao, Wei An, Wei Li, Wei Wang, Weiwei Lin, Wenqing Hou, X. Lin, Xiangfei Meng, Xianzhu Huang, Xiao Peng, Xiaoqian Li, Xiaoting Zhang, Xiaowen Sun, Xiaoxiang Wang, Xiaoyu Ye, Xinrou Zhang, Xinyu Zhang, Xue Cao, Xueyin Chen, Yanan Zhou, Yanhong Xu, Yao Xia, Yao Xu, Yi Shao, Yihong Zhang, Yiling Ma, Ying Tang, Yining Lou, Yiru Chen, Yishi Piao, Yixuan Chen, Yong Xiong, Yuchen Xuan, Yuehan Yang, Yuer Xu, Yukun Zha, Yunxian Ma, Yuping Lin, Yuting Yan, Yutong Xie, Yuwen Sheng, Yuxuan Zhu, Zekai Zhang, Zhe Ju, Zhenzhen Lin, Zheren Gao, Zheyang Sun, Zhigang Yan, Zhongyu Wu, Zi Wang, Zihua Qu, Ziling Yan, Ziyi Wan

</details>


## B. 评估细节  <!-- B. Evaluation Details | p.47 -->


### B.1 脚手架配置  <!-- B.1. Scaffold Configurations | p.47 -->

</div>
</div>
<div class="bilingual-pair" id="S164">
<div class="bilingual-meta"><span class="bilingual-source">p.47 · S164</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

All scaffolds run in Linux task containers using the shared evaluation settings in Table 4. Each run starts from the benchmark task description and uses the prompts, task templates, and tool definitions supplied by the scaffold’s runtime or evaluation integration. We add no experimental system prompt.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

所有脚手架均在 Linux 任务容器中运行，使用表 4 中的共享评估设置。每次运行都从基准任务描述开始，并使用脚手架运行时或评估集成所提供的提示词、任务模板与工具定义。我们不添加任何实验性系统提示词。

</div>
</div>
<div class="paper-table" id="T005">
<div class="paper-table-head"><span class="paper-table-title">表 5：最大推理强度下不同 Claude Code 版本的性能</span><span class="paper-table-source">p.48 · 表注</span></div>
<div class="paper-media paper-media-wide"><img src="/images/papers/deepseek-v41-flash/tables/table-05.png" alt="表 5" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Table 5 | Performance across Claude Code versions at Max reasoning effort.</p><p class="paper-table-note">Note. Average is computed from the unrounded Pass@1 scores of the four versions.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文表注</div>
<p>表 5 | 最大推理强度下不同 Claude Code 版本的性能。</p><p class="paper-table-note">表注：平均值由四个版本未取整的 Pass@1 分数计算。</p>
</div>
</div>


<div class="bilingual-pair" id="S165">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S165</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

• Claude Code (v2.1.105, v2.1.238, v2.1.251, v2.1.259). We use the Claude Agent SDK with each version’s native tool interface. Table 4 reports v2.1.251; Table 5 compares all four versions.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

• Claude Code（v2.1.105、v2.1.238、v2.1.251、v2.1.259）。我们使用 Claude Agent SDK，并采用各版本的原生工具接口。表 4 报告 v2.1.251；表 5 比较全部四个版本。

</div>
</div>
<div class="bilingual-pair" id="S166">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S166</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

• Codex (v0.147.0). We use standard app-server mode with adapted tool schemas.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

• Codex（v0.147.0）。我们使用标准 app-server 模式，并采用适配后的工具 schema。

</div>
</div>
<div class="bilingual-pair" id="S167">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S167</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

• OpenCode (v1.18.15). We use the build agent with shell and file tools, and native task delegation.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

• OpenCode（v1.18.15）。我们使用带有 shell 与文件工具的 build 智能体，并采用原生任务委派。

</div>
</div>
<div class="bilingual-pair" id="S168">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S168</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

• Pi (v0.84.2). We use RPC mode with file and shell tools plus a search extension exposing search, open_page, and find_in_page. • mini-SWE. We use the mini_swe_v2 port1 with a single bash tool, requiring a tool call each turn and a submission marker to finish.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

• Pi（v0.84.2）。我们使用 RPC 模式，配有文件与 shell 工具，并附加一个提供 search、open_page 与 find_in_page 的搜索扩展。• mini-SWE。我们使用仅带单一 bash 工具的 mini_swe_v2 port1，要求每轮进行一次工具调用，并以提交标记结束。

</div>
</div>
<div class="bilingual-pair" id="S169">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S169</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

• DeepSeek Harness (DSH). We use Minimal with a single bash tool; Standard with the full sdk profile and 26 initial function tools, including web search and fetch; and PTC with run_code for TypeScript programs using 24 underlying tools. Standard and PTC use v0.1.1+ custom.202609011522.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

• DeepSeek Harness（DSH）。我们使用仅含单一 bash 工具的 Minimal；使用具备完整 sdk profile 与 26 个初始函数工具（包括网页搜索与抓取）的 Standard；以及使用 run_code 执行 TypeScript 程序、并调用 24 个底层工具的 PTC。Standard 与 PTC 使用 v0.1.1+ custom.202609011522。


### B.2 不同脚手架下的推理强度  <!-- B.2. Reasoning Efforts across Scaffolds | p.48 -->

</div>
</div>
<div class="bilingual-pair" id="S170">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S170</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Across all six panels in Figure 11, raising the reasoning-effort setting lengthens the trajectories: mean output tokens per trajectory grow monotonically with effort in every scaffold–benchmark pair. Pass@1 tracks this growth only loosely. It improves overall, but the response is not monotone, with plateaus and dips at intermediate settings in most panels. The three scaffolds are also calibrated differently: on DeepSWE v1.1, Claude Code is the flattest curve and spends comparatively few extra tokens, whereas DeepSeek Harness (Minimal) starts lowest and gains the most at the largest token cost, with mini-SWE in between. On Terminal-Bench v2.1 the three scaffolds are compressed into a narrow band, and the ordering at maximum effort favours DeepSeek Harness (Minimal), followed by mini-SWE and Claude Code: scaffold choice matters at least as much as the effort tier once the task is nearly saturated.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

在图 11 的全部六个面板中，提高推理强度设置都会延长轨迹：在每一组脚手架–基准组合中，每条轨迹的平均输出 token 数均随推理强度单调增长。Pass@1 与这一增长仅呈松散关联。它总体上有所提升，但响应并非单调，多数面板在中间设置处出现平台与回落。三个脚手架的校准方式也各不相同：在 DeepSWE v1.1 上，Claude Code 的曲线最平坦，额外消耗的 token 相对较少；而 DeepSeek Harness（Minimal）起点最低，并在最大的 token 代价下收益最大，mini-SWE 则介于两者之间。在 Terminal-Bench v2.1 上，三个脚手架被压缩到狭窄区间内，最大推理强度下的排序依次为 DeepSeek Harness（Minimal）、mini-SWE 与 Claude Code：当任务接近饱和时，脚手架选择的重要性至少与推理强度档位相当。


### B.3 不同推理强度下推理基准的详细结果  <!-- B.3. Detailed Results of Reasoning Benchmarks across Reasoning Efforts | p.48 -->

</div>
</div>
<div class="bilingual-pair" id="S171">
<div class="bilingual-meta"><span class="bilingual-source">p.48 · S171</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Figure 12 shows that the reasoning-effort setting gives smooth, well-behaved control over both output length and accuracy, consistently across all eight benchmarks, which span competition mathematics, science QA, open-domain knowledge and code. On the length side, raising the effort from 25 to 100 scales the average response predictably on every benchmark – a uniform 2.0–3.1× increase, from 4.6k to 11.4k tokens per response on AIME 2026 and from 29.1k to 86.1k on MathArena Apex 2025 – with no runaway growth or anomalies, so the compute cost of any tier can be estimated in advance. Accuracy follows the same smooth trajectory and responds in the right direction on every benchmark, with no benchmark ever degrading as the effort increases: MathArena Apex 2025 gains +40.3 points (25.3%→65.6%) and Apex 2025 Shortlist +11.5, while even the already-saturated benchmarks remain stable (GPQA Diamond +1.3, LiveCodeBench +2.6), and AIME 2026 reaches a full 100%. The model thus exposes a single, reliable knob that moves the cost–accuracy operating point in a controlled and predictable way, allowing each deployment to select the effort tier that matches its latency and compute budget without sacrificing accuracy.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

图 12 表明，推理强度设置对输出长度与准确率均提供了平滑且表现良好的控制，并在全部八个基准上保持一致；这些基准涵盖竞赛数学、科学问答、开放域知识与代码。在长度方面，将推理强度从 25 提升至 100 会在每个基准上以可预测的方式放大平均响应——一致提高 2.0–3.1 倍，在 AIME 2026 上从每次响应 4.6k token 增至 11.4k token，在 MathArena Apex 2025 上从 29.1k 增至 86.1k——没有失控增长或异常，因此任意档位的计算成本都可预先估计。准确率遵循同样平滑的轨迹，并在每个基准上朝正确方向变化，没有任何基准会随推理强度提高而退化：MathArena Apex 2025 提升 +40.3 分（25.3%→65.6%），Apex 2025 Shortlist 提升 +11.5 分；即便是已经饱和的基准也保持稳定（GPQA Diamond +1.3，LiveCodeBench +2.6），AIME 2026 则达到满分 100%。因此，该模型提供了一个单一而可靠的调节旋钮，以可控且可预测的方式移动成本–准确率工作点，使每次部署都能选择与自身延迟和计算预算相匹配的推理强度档位，而无需牺牲准确率。

</div>
</div>
<figure class="paper-figure" id="F011">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 11：推理强度会稳定地拉长轨迹长度，但在不同编程脚手架下与准确率仅弱相关</span><span class="paper-figure-source">p.49 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-11.png" alt="图 11" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 11 | Reasoning effort drives trajectory length consistently but correlates only weakly with accuracy across coding scaffolds. Each panel plots Pass@1 (%, solid, left axis) and mean output tokens per trajectory (k, dashed, right axis) against the reasoning-effort setting, for DeepSWE v1.1 (top row) and Terminal-Bench v2.1 (bottom row) under three agent scaffolds: Claude Code, DeepSeek Harness (Minimal) and mini-SWE. All panels come from the same checkpoint.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 11 | 推理强度会稳定地拉长轨迹长度，但在不同编程脚手架下与准确率仅弱相关。每个面板给出 Pass@1（%，实线，左轴）和每条轨迹的平均输出 token 数（k，虚线，右轴）随推理强度设置的变化，覆盖 DeepSWE v1.1（上排）和 Terminal-Bench v2.1（下排）在三种智能体脚手架（Claude Code、DeepSeek Harness (Minimal)、mini-SWE）下的结果。所有面板来自同一检查点。</p>
</div>
</figure>


## C. 推理强度控制中的指数 token 惩罚  <!-- C. Exponential Token Penalty in Reasoning Effort Control | p.49 -->

<div class="bilingual-pair" id="S172">
<div class="bilingual-meta"><span class="bilingual-source">p.49 · S172</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

The scalar effort variable provides a deployment-time control over the cost–quality trade-off without imposing a hard token budget. During reinforcement learning, lower effort levels apply a stronger token penalty, whereas higher effort levels permit more computation. This section gives a simplified motivation for the exponential penalty schedule.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

标量推理强度变量在部署时提供了对成本–质量权衡的控制，而无需施加硬性的 token 预算。在强化学习过程中，较低的推理强度档位施加更强的 token 惩罚，而较高的推理强度档位允许更多计算。本节为指数惩罚调度给出一种简化的动机说明。

</div>
</div>
<div class="bilingual-pair" id="S173">
<div class="bilingual-meta"><span class="bilingual-source">p.49 · S173</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For a trajectory with ℓreasoning tokens generated at effort level 𝑏, the length deduction is

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于在推理强度档位 𝑏 下生成 ℓ 个推理 token 的轨迹，其长度扣减为

</div>
</div>
<div class="paper-equation" id="E011">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (11)</span><span class="paper-equation-source">p.49</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-011.png" alt="Equation (11)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E012">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (12)</span><span class="paper-equation-source">p.49</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-012.png" alt="Equation (12)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S174">
<div class="bilingual-meta"><span class="bilingual-source">p.49 · S174</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where 𝑘0 is the penalty coefficient at the lowest effort level 𝑏min and 𝜏controls the rate of penalty decay.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中，𝑘0 是最低推理强度档位 𝑏min 处的惩罚系数，𝜏 控制惩罚衰减的速率。

</div>
</div>
<div class="bilingual-pair" id="S175">
<div class="bilingual-meta"><span class="bilingual-source">p.49 · S175</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

To motivate this choice, consider a fixed problem 𝑥. Let 𝑝𝑥(ℓ) denote its probability of being solved after ℓreasoning tokens. In the uncapped region, define the preferred reasoning length ℓ∗ 𝑥(𝑏) by For an interior optimum, the first-order condition is where 𝑝′ 𝑥(ℓ) = 𝑑𝑝𝑥(ℓ)/𝑑ℓis the marginal improvement in solve probability from additional reasoning.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

为说明这一选择，考虑一个固定问题 𝑥。令 𝑝𝑥(ℓ) 表示其在 ℓ 个推理 token 后被解决的概率。在无上限区域，偏好推理长度 ℓ∗ 𝑥(𝑏) 由下式定义。对于内点最优，一阶条件为下式，其中 𝑝′ 𝑥(ℓ) = 𝑑𝑝𝑥(ℓ)/𝑑ℓ 是额外推理带来的求解概率边际提升。

</div>
</div>
<figure class="paper-figure" id="F012">
<figcaption class="paper-figure-head"><span class="paper-figure-title">图 12：八个推理密集型基准上性能与输出长度随推理强度的变化</span><span class="paper-figure-source">p.50 · 图注</span></figcaption>
<div class="paper-media"><img src="/images/papers/deepseek-v41-flash/figures/fig-12.png" alt="图 12" loading="lazy" decoding="async" /></div>
<div class="lang-block lang-en paper-caption" lang="en">
<div class="bilingual-lang-label">Original caption</div>
<p>Figure 12 | Performance and output length as a function of reasoning effort on eight reasoning-intensive benchmarks. Each panel plots Pass@1 (solid, left axis) and mean output tokens per response (dashed, right axis) as the reasoning-effort value is varied from 25 to 100.</p>
</div>
<div class="lang-block lang-zh paper-caption" lang="zh-CN">
<div class="bilingual-lang-label">中文图注</div>
<p>图 12 | 八个推理密集型基准上性能与输出长度随推理强度的变化。每个面板给出 Pass@1（实线，左轴）和每次响应的平均输出 token 数（虚线，右轴），推理强度值从 25 变化到 100。</p>
</div>
</figure>


<div class="paper-equation" id="E013">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (13)</span><span class="paper-equation-source">p.50</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-013.png" alt="Equation (13)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E014">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (14)</span><span class="paper-equation-source">p.50</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-014.png" alt="Equation (14)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E015">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (15)</span><span class="paper-equation-source">p.50</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-015.png" alt="Equation (15)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E016">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (16)</span><span class="paper-equation-source">p.50</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-016.png" alt="Equation (16)" loading="lazy" decoding="async" /></div>
</div>


<div class="paper-equation" id="E017">
<div class="paper-equation-meta"><span class="paper-equation-label">Equation (17)</span><span class="paper-equation-source">p.50</span></div>
<div class="paper-media paper-media-equation"><img src="/images/papers/deepseek-v41-flash/equations/eq-017.png" alt="Equation (17)" loading="lazy" decoding="async" /></div>
</div>


<div class="bilingual-pair" id="S176">
<div class="bilingual-meta"><span class="bilingual-source">p.50 · S176</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

We assume that this marginal benefit decays approximately exponentially over the relevant operating range:

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

我们假设该边际收益在相关工作区间内近似按指数衰减：

</div>
</div>
<div class="bilingual-pair" id="S177">
<div class="bilingual-meta"><span class="bilingual-source">p.50 · S177</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where 𝑎𝑥> 0 is an instance-dependent scale and 𝑠𝑥> 0 determines the decay rate. Substituting Eqs. (12) and (15) into Eq. (14) gives

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中，𝑎𝑥> 0 是依赖于实例的尺度，𝑠𝑥> 0 决定衰减速率。将式（12）与式（15）代入式（14）可得

</div>
</div>
<div class="bilingual-pair" id="S178">
<div class="bilingual-meta"><span class="bilingual-source">p.50 · S178</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

where 𝐶𝑥= 𝑠𝑥log(𝑎𝑥𝐿norm) is independent of 𝑏. Thus, the exponential penalty schedule produces a simple first-order affine trend between the requested effort and the preferred reasoning length under this local model.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

其中，𝐶𝑥= 𝑠𝑥log(𝑎𝑥𝐿norm) 与 𝑏 无关。因此，在该局部模型下，指数惩罚调度在请求的推理强度与偏好推理长度之间产生一种简单的一阶仿射趋势。

</div>
</div>
<div class="bilingual-pair" id="S179">
<div class="bilingual-meta"><span class="bilingual-source">p.50 · S179</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

For two effort levels 𝑏2 > 𝑏1, the corresponding predicted length difference is

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

对于两个推理强度档位 𝑏2 > 𝑏1，相应的预测长度差为

</div>
</div>
<div class="bilingual-pair" id="S180">
<div class="bilingual-meta"><span class="bilingual-source">p.50 · S180</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

Consequently, 𝑘0 mainly controls the overall pressure toward shorter reasoning, while 𝜏controls the predicted sensitivity to effort.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

因此，𝑘0 主要控制朝向更短推理的整体压力，而 𝜏 控制对推理强度的预测敏感度。

</div>
</div>
<div class="bilingual-pair" id="S181">
<div class="bilingual-meta"><span class="bilingual-source">p.50 · S181</span></div>

<div class="lang-block lang-en" lang="en">
<div class="bilingual-lang-label">EN · Original</div>

This derivation is a local reward-level approximation, not a claim that measured average lengths must be linear or pointwise monotonic. Realized behavior may deviate because the effort instruction can directly change the reasoning strategy, generation is stochastic, agent trajectories contain different numbers of turns, and subgroup reward normalization changes optimization strength. The analysis also assumes an interior solution for which the penalty cap is inactive. Once the cap is reached, the marginal token penalty becomes zero and the capped region must be considered separately.

</div>

<div class="lang-block lang-zh" lang="zh-CN">
<div class="bilingual-lang-label">中文 · 译文</div>

这一推导是一种局部奖励层面的近似，而非断言实测平均长度必须呈线性或逐点单调。实际表现可能出现偏离，因为推理强度指令可能直接改变推理策略，生成具有随机性，智能体轨迹包含的轮次数量不同，且子组奖励归一化会改变优化强度。该分析还假设存在内点解且惩罚上限未生效。一旦达到上限，边际 token 惩罚变为零，必须单独考虑受上限约束的区域。

## 原文来源与版权

- **原文**：DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression，DeepSeek-AI，2026-09-10，共 51 页。
- **官方 PDF**：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
- **arXiv**：https://arxiv.org/abs/2609.19969
- **版权**：© 2026 DeepSeek-AI。原文版权归 DeepSeek-AI 所有。
- **译本说明**：本页为非官方中英对照译本，仅供学习与研究使用；译文由 AI 辅助生成，专有名词、数字、引用与公式以原文为准。若涉及版权问题，请联系站点维护者删除。

</div>
</div>
