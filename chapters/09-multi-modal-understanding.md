> [← 第 8 章 多 Agent 系统](./08-multi-agent-systems.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#09-multi-modal-understanding) · [术语表](../glossary.md) · [第 10 章 编程 Agent 与代码大模型 →](./10-code-agents-and-code-llms.md)

# 第 9 章 多模态理解

面向真实场景构建的 Agentic 系统潜力巨大。然而，现实应用并不局限于通用 LLM 所擅长的纯文本信息：Agent 可能需要解析视频、审视图片以评估网页设计，或是直接听懂语音指令。

理解书面文本之外的图像、音频、视频等多种信息，这一能力称为多模态理解。这就好比观看带字幕的视频时，人脑会将画面、声音与文字信号整合成统一的认知。

多模态大语言模型（MLLM）的设计思路与此类似：同时接收多种模态的输入并联合处理，以生成更准确的响应。仅能读写文本的 Agent 在实际场景中会遗漏大量关键信息，例如开发应用 UI，或是通过 Agentic 浏览器协同解析网页图文。

部分 MLLM 不仅能接收多模态输入，还能直接输出多种模态。如果模型除文本外还能生成音频或图像，便能直接“开口”进行语音交互，或为网站自动生成配图。

MLLM 在单 Agent 系统与多 Agent 系统（MAS）中均处于核心地位。凭借处理异构信息的能力，MLLM 常作为系统的中枢“大脑”，在任务拆解与委派上也更具优势。[GPT-5](https://oreil.ly/DyLK2)、[Google Gemini 3.0](https://oreil.ly/UYyFg) 及 [Claude 4.5](https://oreil.ly/hDFl4) 系列便是典型代表，除文本外还能处理图像、音频等模态并展开跨模态推理。MLLM 从根本上重塑了大模型的应用形态及其与外部世界的交互方式。

本章将探讨 MLLM 的构建方法，剖析模型如何在各类场景中*理解*不同模态。

## 什么是多模态大语言模型？

MLLM 是指除文本外，还能处理或生成其他数据类型（即*模态*）的 LLM。常见输入模态包括文本、图像、音频和视频（图 9-1）。

![MLLM 可以处理多种输入模态，也可以生成多种输出模态](../site/assets/agai_0901.png)

***图 9-1.** MLLM 可以处理多种输入模态，也可以生成多种输出模态*

大多数 MLLM 侧重于*编码*多模态*输入*，而非直接*生成*多模态*输出*。编码的计算开销要低得多，且无需大幅改动模型架构（图 9-2）。因此，非文本输入模态通常作为任务上下文，用于引导模型的文本生成。

![大多数 MLLM 专注于编码多模态信息，并仅生成单一模态（通常是文本）](../site/assets/agai_0902.png)

***图 9-2.** 大多数 MLLM 专注于编码多模态信息，并仅生成单一模态（通常是文本）*

以负责搭建网站的 LLM Agent 为例：如果它能亲眼“看见”渲染出的网页效果，优化体验无疑会直接得多（图 9-3）。

![同时处理文本和图像以优化网站设计的 MLLM](../site/assets/agai_0903.png)

***图 9-3.** 同时处理文本和图像以优化网站设计的 MLLM*

构建 MLLM 主要包含*三个*核心组件，以及*第四个*可选组件（图 9-4）：

- **编码器（Encoder）**：将特定模态（图像、音频等）编码为特征（嵌入向量）
- **连接器（Connector）**：对编码后的特征加以转换，供 LLM 使用
- **LLM**：处理编码特征并生成文本的（预训练）模型
- **生成器（Generator，可选）**：生成文本以外的其他模态

![多模态理解通常将不同模态的编码器接入常规 LLM（左），而多模态生成则在 LLM 后端连接生成器以输出不同模态（右）](../site/assets/agai_0904.png)

***图 9-4.** 多模态理解通常将不同模态的编码器接入常规 LLM（左），而多模态生成则在 LLM 后端连接生成器以输出不同模态（右）*

如图 9-4 所示，构建 MLLM 通常要先单独训练一个基座 LLM，再为其扩展多模态能力。

本章重点讨论面向*输入*模态的*多模态理解*，而非面向*输出*模态的*多模态生成*，核心涵盖多模态特征编码方法，以及使特征适配 LLM 输入空间的转换技术。

## 模态编码

多模态编码的本质，是将文本、图像、音频等原始输入转换为嵌入向量（Embedding）（图 9-5）。

![不同模态使用各自对应的编码器，生成的嵌入向量也各不相同](../site/assets/agai_0905.png)

***图 9-5.** 不同模态使用各自对应的编码器，生成的嵌入向量也各不相同*

在“赋予 LLM 多模态能力”的整条流水线中，这一步至关重要，因为 LLM 需要接收嵌入向量作为输入（图 9-6）。

![在多模态理解流水线中，编码器负责将输入转换为嵌入向量](../site/assets/agai_0906.png)

***图 9-6.** 在多模态理解流水线中，编码器负责将输入转换为嵌入向量*

本节依次梳理常见模态的主流编码方法，首先从 MLLM 的骨干网络——LLM 本身谈起。

### 文本

要理解非文本模态为何需要专门的编码方式，需先审视 LLM 的核心组件。

在 LLM 架构设计中，常见做法是先用分词器（Tokenizer）将输入文本切分成若干片段，即 Token，再将每个 Token 转换为嵌入向量，随后送入仅解码器（Decoder-Only）架构的 LLM（图 9-7）。

![本章所用的 Transformer 模型结构示例](../site/assets/agai_0907.png)

***图 9-7.** 本章所用的 Transformer 模型结构示例*

文本模态的核心编码过程由分词器和嵌入层共同完成（图 9-8）。

![Transformer 模型的前半部分负责将文本转换为嵌入向量](../site/assets/agai_0908.png)

***图 9-8.** Transformer 模型的前半部分负责将文本转换为嵌入向量*

生成的 Token 嵌入向量是 LLM 处理输入信息的核心载体。越过表层的词元文本与 Token ID，这些连续数值表征才是进入 LLM 主干网络的实际输入，也是接入其他模态的主要切入点：只要将其他模态同样编码为嵌入向量，LLM 就能以统一的数据形态一并处理（图 9-9）。

![图像编码器与 Transformer 都会将各自的输入转换为嵌入向量](../site/assets/agai_0909.png)

***图 9-9.** 图像编码器与 Transformer 都会将各自的输入转换为嵌入向量*

换个角度看，分词器与嵌入层（Token 嵌入层）组合在一起，本质上就构成了文本编码器（图 9-10）。

![Transformer 将文本转换为嵌入向量的过程，本质上与编码器完全一致](../site/assets/agai_0910.png)

***图 9-10.** Transformer 将文本转换为嵌入向量的过程，本质上与编码器完全一致*

不过，仅仅把其他模态编码成向量还不够。如图 9-11 所示，一种模态（如图像）生成的嵌入向量，在结构和维度上可能与另一种模态（如音频）截然不同。

![各编码器在特定数据上独立训练，因此生成的表示信息各异，无法直接横向比较](../site/assets/agai_0911.png)

***图 9-11.** 各编码器在特定数据上独立训练，因此生成的表示信息各异，无法直接横向比较*

为此，还需借助投影模块将各模态嵌入映射至统一的特征空间，使其维度一致且数值分布对齐。在深入投影技术之前，先剖析各类模态的具体编码方法。

### 图像

图像编码沿用了与文本编码器相似的思路，通常采用针对视觉任务改造的 Transformer 架构——[视觉 Transformer（ViT）](https://arxiv.org/pdf/2010.11929/1000)[^1]。

#### Vision-Transformer（ViT）

ViT 的第一步是模拟文本 Token。不过它并不会生成文本词元，而是将图像切分成一个个图像块（Patch），每个图像块就相当于一个“单词”（图 9-12）。

![ViT 借鉴 LLM 分词器的思路，将输入图像切分为若干小块，即图像块](../site/assets/agai_0912.png)

***图 9-12.** ViT 借鉴 LLM 分词器的思路，将输入图像切分为若干小块，即图像块*

完成输入图像的“分词”后，ViT 会把切出的图像块展平并执行线性投影，使常规 Transformer 编码器能够像处理 Token 一样处理这些图像输入（图 9-13）。

![ViT 中的图像处理与理解流程](../site/assets/agai_0913.png)

***图 9-13.** ViT 中的图像处理与理解流程*

最终输出的嵌入向量与常规嵌入向量用法相同，可直接用于分类、聚类、检索等任务。

#### 对比语言-图像预训练

ViT 本身已是出色的图像编码器，但目前应用最广泛的视觉编码方案实际上能同时编码图像与文本，即[对比语言-图像预训练（CLIP）](https://arxiv.org/abs/2103.00020)[^2]。CLIP 结合 ViT 与常规 Transformer 编码器分别提取图像和文本嵌入，再基于正负样本图文对（即语义匹配与不匹配的配对数据）开展对比学习，将双模态嵌入对齐至同一表征空间（图 9-14）。

通过这种训练，两个编码器的参数会不断更新，最终满足以下特性（图 9-15）：

- *相似配对*生成的嵌入向量具有*高相似度*。
- *不相似配对*生成的嵌入向量具有*低相似度*。

![CLIP 基于对比学习的训练过程](../site/assets/agai_0914.png)

***图 9-14.** CLIP 基于对比学习的训练过程*

![语义相近的数据点在语义空间中彼此靠近，反之则相距较远](../site/assets/agai_0915.png)

***图 9-15.** 语义相近的数据点在语义空间中彼此靠近，反之则相距较远*

训练充分后，语义相似文本的嵌入向量会彼此靠近（高相似度），而不相似文本的嵌入向量则会相距较远（低相似度）。

对比学习效果极为突出：模型在区分正负样本的过程中，能够习得精准的输入语义表征。后文还会看到，CLIP 之所以成为 MLLM 首选的图像编码器，很大程度上正是因为其图像嵌入在预训练阶段便已与文本模态建立过“接触”与对齐。

### 音频

音频编码领域同样涌现出多种基于 Transformer 架构的方案，其中不少设计直接借鉴了图像与文本编码器的思路。

#### wav2vec 2.0

[wav2vec 2.0](https://oreil.ly/O7OOJ)[^3] 是早期最具代表性的音频编码方法之一。该技术按固定步幅对输入音频进行重叠采样，从而构造出与文本词元或图像块类似的音频 Token（图 9-16）。

![wav2vec 2.0 中的分词器模仿常规分词器，将输入切分为彼此重叠的片段，称为跨步波形（Strided Waveform）](../site/assets/agai_0916.png)

***图 9-16.** wav2vec 2.0 中的分词器模仿常规分词器，将输入切分为彼此重叠的片段，称为跨步波形（Strided Waveform）*

随后，模型利用卷积神经网络（CNN）从这些跨步音频片段中提取局部特征（嵌入向量），再将其送入常规 Transformer 编码器，生成融合全局上下文的特征表征（图 9-17）。

![wav2vec 2.0 中的音频处理与理解流程](../site/assets/agai_0917.png)

***图 9-17.** wav2vec 2.0 中的音频处理与理解流程*

其训练流程包含三个关键步骤（图 9-18）：

- **掩码语言建模（Masked Language Modeling）**：随机遮盖部分输入，交由 Transformer 进行预测
- **量化嵌入向量（Quantized Embeddings）**：构建量化嵌入向量的码本（词表），减少需要表征的嵌入向量数量
- **对比学习（Contrastive Learning）**：更新模型参数，使生成的嵌入向量靠近相似输入、远离不相似输入

![wav2vec 2.0 基于对比学习的训练过程](../site/assets/agai_0918.png)

***图 9-18.** wav2vec 2.0 基于对比学习的训练过程*

如前所述（后文也将反复印证），对比学习是表征学习与嵌入构建的利器。沿此路线的代表性改进工作是 [HuBERT](https://arxiv.org/pdf/2106.07447)，它用离线聚类算法替代了原本的量化步骤，从而为对比学习任务构造离散目标特征[^4]。

#### Whisper

为 LLM 接入音频模态时，Whisper 是最常用的音频编码模型之一。Whisper 专为自动语音识别（ASR）设计，采用编码器-解码器（Encoder-Decoder）架构：编码器负责提取音频表征，解码器负责生成转录文本[^5]。

Whisper 的架构十分直观：模型先将原始音频转换为声谱图（Spectrogram），即刻画频率（音高）与能量（响度）随时间演化的二维“声音图像”（图 9-19）；随后经由卷积层提取局部特征，并送入编码器-解码器网络完成上下文建模。

![Whisper 架构中的音频处理与理解流程](../site/assets/agai_0919.png)

***图 9-19.** Whisper 架构中的音频处理与理解流程*

该模型在多语种语音识别、语音翻译等多种任务上进行训练。每项任务都配有专属控制 Token（例如转录任务对应“TRANSCRIBE”，翻译任务对应“TRANSLATE”），以便解码器明确当前要执行的任务。此外，模型还会加入语种标识、是否存在人声、时间戳等辅助 Token。

将 Whisper 集成到 MLLM 中时，通常只保留其编码器来提取音频表征，而生成部分则直接交由 LLM 接管（图 9-20）。

![音频编码器如何融入多模态理解流水线](../site/assets/agai_0920.png)

***图 9-20.** 音频编码器如何融入多模态理解流水线*

与 CLIP 类似，Whisper 之所以备受 MLLM 青睐，关键也在于其音频嵌入在预训练阶段便已与文本模态建立过“接触”与监督关联。

#### CLAP

CLIP 在视觉领域大获成功后，这一范式很快被推广至其他模态。[对比语言-音频预训练（CLAP）](https://arxiv.org/pdf/2211.06687)便沿用了 CLIP 的架构思想，只是将输入模态从图像替换为音频[^6]。

给定片段时长 *d*（例如 10 秒），CLAP 会按以下两种方式之一处理音频波形（图 9-21）：

- 若音频不足 10 秒，先重复拼接原音频，再用零值填充补齐。
- 若音频超过 10 秒，先将整段输入降采样至 10 秒，同时再从原音频中随机截取三个 10 秒片段。

![CLAP 的音频处理与训练流程](../site/assets/agai_0921.png)

***图 9-21.** CLAP 的音频处理与训练流程*

作者测试了多种音频编码器，发现[分层 Token 语义音频 Transformer（HTS-AT）](https://arxiv.org/pdf/2202.00874)效果最佳。HTS-AT 会把音频转换为声谱图，再从中提取图块来生成“Token”，做法与前文探讨的图像编码如出一辙[^7]。

随后，这些高维的图块 Token 嵌入经由多级分层 Transformer 网络逐层下采样，压缩为更紧凑的特征表征（图 9-22）。

![使用 HTS-AT 处理音频的流程](../site/assets/agai_0922.png)

***图 9-22.** 使用 HTS-AT 处理音频的流程*

在此基础上，CLAP 结合文本编码器与音频编码器，利用“音频-文本”配对数据（文本通常为音频样本的标注或内容描述）开展对比学习。

### 视频

视频编码与图像编码高度相通，但也存在几处关键差异。首先，视频本质上是按时间排列的图像帧序列，因此额外引入了需要建模的*时间*维度；其次，由于音轨、字幕与画面内容紧密耦合，编码时往往还需考虑将音频或字幕一并纳入（图 9-23）。

![视频至少包含三个需要处理的维度，具体还取决于是否将音频、字幕等其他要素纳入其中](../site/assets/agai_0923.png)

***图 9-23.** 视频至少包含三个需要处理的维度，具体还取决于是否将音频、字幕等其他要素纳入其中*

也就是说，视频编码的核心难点在于*时间*维度建模：如何有效刻画连续图像帧之间的时序演化？

最朴素的做法是直接复用 ViT 或类 CLIP 模型：从视频中采样若干图像帧，逐帧提取嵌入向量后对所有帧向量取均值（图 9-24）。

![将视频作为图像序列进行处理的示例](../site/assets/agai_0924.png)

***图 9-24.** 将视频作为图像序列进行处理的示例*

但这种平均操作会抹去*时间*维度信息，导致 LLM 无法分辨视频的起止与先后顺序。

那么，如何更精细地利用 ViT 或 CLIP 嵌入向量来保留时序信息？下文将介绍几种进阶方案。

#### ViViT

将类 ViT 模型迁移到视频领域的早期代表作是[视频视觉 Transformer（ViViT）](https://oreil.ly/KLMis)[^8]。该方法采用不同组合的 Transformer 模型，分别处理*空间*信息（单帧图像本身）和*时间*信息（连续图像帧之间的变化）。

首先，作者提出了两种从视频中提取 Token 的方式。第一种是均匀帧采样：按固定间隔抽取视频帧并送入 ViT，为每个采样帧中的各个图像块生成对应的 Token（图 9-25）。

![ViViT 中对单帧图像的处理方式](../site/assets/agai_0925.png)

***图 9-25.** ViViT 中对单帧图像的处理方式*

第二种方式是构建*时空管块（Tubelet）*嵌入向量。时空管块是从连续多帧的同一局部区域截取像素构成的三维图块，既能捕捉局部空间画面，又能记录其随时间的动态变化。此时送入 ViT 的不再是单帧二维图像块，而是跨越连续多帧、互不重叠的三维时空管块，由此提取的嵌入同时编码了视频的*空间*与*时间*双重特征（图 9-26）。

![ViViT 中对时空管块嵌入向量的处理方式](../site/assets/agai_0926.png)

***图 9-26.** ViViT 中对时空管块嵌入向量的处理方式*

ViViT 的作者尝试了多种架构变体，其中最具代表性的方案是将上述任一类型的嵌入向量送入专门处理空间信息的 Transformer 编码器组（图 9-27）。

![ViViT 中组合不同类型 Transformer 编码器以分别处理空间与时间信息的示例](../site/assets/agai_0927.png)

***图 9-27.** ViViT 中组合不同类型 Transformer 编码器以分别处理空间与时间信息的示例*

纵观上述方案，不难发现一条清晰的共性脉络：无论何种模态，编码的第一步都是将原始输入离散或切分并表征为某种形式的 *Token*。

#### TimeSformer

除组合多个编码器外，也有研究尝试在单个 Transformer 内部解耦视频的时间与空间维度，代表作便是 [TimeSformer](https://arxiv.org/pdf/2102.05095)[^9]。与 ViViT 类似，TimeSformer 先对视频采样并切分图像块，但起初并不构造三维时空管块，而是将二维图像块直接展平后送入同一个 Transformer（图 9-28）。

![TimeSformer 对视频帧的处理流程](../site/assets/agai_0928.png)

***图 9-28.** TimeSformer 对视频帧的处理流程*

不过，TimeSformer 并没有为不同维度（*时间*与*空间*）分别搭建独立的 Transformer，而是在同一模型中引入了各司其职的注意力机制，即时间注意力与空间注意力（图 9-29）。这两种注意力的底层计算逻辑与自注意力（详见第 2 章）完全一致，只是作用在不同的图像块分组上：时间注意力沿着时间轴将同位置的图像块组成时空管块，专门捕捉运动模式；空间注意力则作用在单帧内部的各个图像块上，专注于捕捉物体空间关系等结构特征。

![TimeSformer 编码器块的内部架构](../site/assets/agai_0929.png)

***图 9-29.** TimeSformer 编码器块的内部架构*

这类注意力机制统称为*分离式时空注意力（Divided Space-Time Attention）*，相比仅使用空间注意力或普通 ViT，它能学习到更优质的视频表征（图 9-30）。

不难看出，上述方案的底层逻辑高度一致：采样视频帧、切分图像块 Token、提取嵌入向量，最后将其作为 Token 嵌入送入某种 Transformer 编码器变体。[VideoBERT](https://oreil.ly/PpHUo)、[Frozen in Time](https://oreil.ly/qloO4) 和 [VideoMae](https://oreil.ly/nHMPx) 等代表性工作均循此路线。受篇幅所限，此处不再逐一展开，下文转而介绍一种更为轻量的思路——直接复用 CLIP。

![论文[《Is Space-Time Attention All You Need for Video Understanding?》](https://arxiv.org/pdf/2102.05095)中的带注释对比图](../site/assets/agai_0930.png)

***图 9-30.** 论文[《Is Space-Time Attention All You Need for Video Understanding?》](https://arxiv.org/pdf/2102.05095)中的带注释对比图*

#### “只用” CLIP

前文各方案均在 ViT 或 CLIP 嵌入的基础上叠加额外处理，专门针对时间维度建模，再经由连接器（后文详述）将所得表征送入 LLM（图 9-31）。

![多模态理解流水线中的常规视频处理方式](../site/assets/agai_0931.png)

***图 9-31.** 多模态理解流水线中的常规视频处理方式*

不过，这套链路存在明显冗余：嵌入向量在进入 LLM 之前先后经过了两级 Transformer 编码器。更简洁的做法是直接省去第二级时序编码器，由连接器承担必要的格式转换，将时序关系的建模直接交由 LLM 完成（图 9-32）。

![在多模态理解流水线中省去显式时序编码器后的视频处理方式](../site/assets/agai_0932.png)

***图 9-32.** 在多模态理解流水线中省去显式时序编码器后的视频处理方式*

背后的核心逻辑在于：既然解码器架构的 LLM 本就擅长处理文本中的时序关系，那么只要把每一帧图像（或每一个图像块）视作一串 Token 序列，LLM 同样能够处理视频中的时间维度。

由此可见，文本与视频同属沿时间轴展开的序列数据，二者在时序本质上高度相通（图 9-33）。

![拆解为序列后，视频可以看作一连串图像帧（视频 Token），正如文本可以看作一连串子词（Token）](../site/assets/agai_0933.png)

***图 9-33.** 拆解为序列后，视频可以看作一连串图像帧（视频 Token），正如文本可以看作一连串子词（Token）*

因此，只需从视频中采样图像帧并逐帧提取嵌入向量，即可像处理文本一样将其按序拼接送入 LLM。在此架构下，连接器既可额外注入时序信息，也可仅负责将图像嵌入转换至 LLM 所需的输入空间（图 9-34）。

![LLM 可将视频视作图像嵌入序列加以处理，与处理文本嵌入序列的方式如出一辙](../site/assets/agai_0934.png)

***图 9-34.** LLM 可将视频视作图像嵌入序列加以处理，与处理文本嵌入序列的方式如出一辙*

此类视频“Token”既可按整帧图像构造，也可细化至单个图像块粒度。[VideoMamba 论文](https://arxiv.org/pdf/2403.06977)便是典型代表，通过引入位置嵌入对图像嵌入进行“增强”（图 9-35）[^10]。

具体来说，它先向嵌入向量注入*空间信息*（*该嵌入向量属于画面中的哪个位置？*），再注入*时间信息*（*这些视频帧按什么顺序排列？*）。

![VideoMamba 利用位置嵌入向量为图像嵌入向量补充空间与时间信息](../site/assets/agai_0935.png)

***图 9-35.** VideoMamba 利用位置嵌入向量为图像嵌入向量补充空间与时间信息*

关于视频编码器技术的系统梳理，可参考综述论文[《Video Understanding with Large Language Models: A Survey》](https://arxiv.org/pdf/2312.17432)。

### 多模态联合（Many-Modality）

在前面的方案中，不同模态通常是单独编码或两两配对编码的。这种做法的弊端在于每种模态都需要各自独立的模型，而且不同模型生成的嵌入向量无法直接横向比较（图 9-36）。

![不同编码器生成的嵌入向量具有不同的数值分布，维度也往往各异](../site/assets/agai_0936.png)

***图 9-36.** 不同编码器生成的嵌入向量具有不同的数值分布，维度也往往各异*

[ImageBind](https://oreil.ly/8pnIi)[^11] 是构建跨模态统一嵌入空间的代表性方案。该方法将对比学习与一项精妙洞察相结合：单张图像即可充当锚点，将多种异构模态绑定到同一空间。好比看到一张雨天海滩的照片，脑海中便会自然联想到海浪的*声音*、水雾拂面的冰凉*触感*，乃至唤起宁静的*心境*。

正如前文所见，许多模态本身就是借由“图像”这一媒介来处理的。例如，不少视频编码器和音频编码器都直接以图像编码器作为核心骨干（图 9-37）。

![音频和视频都可以转换成类似图像的形式来处理，从而生成同类型的嵌入向量，便于直接比较](../site/assets/agai_0937.png)

***图 9-37.** 音频和视频都可以转换成类似图像的形式来处理，从而生成同类型的嵌入向量，便于直接比较*

ImageBind 项目的核心思路，就是以图像为桥梁开展对比学习。如前所述，对比学习通常在成对数据上进行训练；而在 ImageBind 中，每一对模态里总有一个属于视觉模态（图像或视频）。

对于每一对模态，模型都会先对原始嵌入向量执行线性投影，确保不同模态对的嵌入向量在空间中实现*对齐*（图 9-38）。

![ImageBind 如何利用对比学习进行训练，并以图像为纽带将所有模态连接起来](../site/assets/agai_0938.png)

***图 9-38.** ImageBind 如何利用对比学习进行训练，并以图像为纽带将所有模态连接起来*

训练阶段使用了以下几组配对模态：

- （图像，文本）
- （图像，深度传感器数据）
- （图像，热成像数据）
- （视频，惯性测量单元 [IMU，如加速度计数据]）
- （视频，音频）

值得注意的是，尽管许多模态组合（如“音频-文本”）在训练阶段从未成对出现，其嵌入向量却依然在共享表征空间中实现了自发对齐（见图 9-39）。

![ImageBind 展现出模态间的涌现对齐能力：即便两种模态未曾联合训练，也能自动对齐](../site/assets/agai_0939.png)

***图 9-39.** ImageBind 展现出模态间的涌现对齐能力：即便两种模态未曾联合训练，也能自动对齐*

这种未见模态对之间的*涌现对齐（Emergent Alignment）*现象，充分展现了图像作为跨模态“粘合剂”的强大威力。

## 连接不同模态

前文介绍了各类模态的表征提取方法。但在将这些嵌入向量接入 LLM 以构建多模态能力之前，还必须解决异构嵌入不兼容的关键障碍。

如前所述，各模态编码器输出的嵌入在序列长度、向量维度及表征空间分布上，往往与 LLM 的输入要求大相径庭，且位置编码与分词机制也存在差异。为此，需引入*连接器（Connector）*，将异构模态嵌入转换至与 LLM 原生 Token 嵌入一致的特征空间（见图 9-40）。

![需要借助连接器将不同类型的编码器输出对齐到 LLM 期望的输入格式](../site/assets/agai_0940.png)

***图 9-40.** 需要借助连接器将不同类型的编码器输出对齐到 LLM 期望的输入格式*

连接器大致可分为三种类型（图 9-41）[^12]<sup>,</sup>[^13]：

- **投影式（Projection-Based）**：使用多层感知机（MLP）将多模态嵌入向量投影到与 LLM 兼容的嵌入维度
- **查询式（Query-Based）**：利用一组可学习的查询 Token，以查询方式从多模态输入中提取关键信息
- **融合式（Fusion-Based）**：在 LLM 内部新增（交叉注意力）层，使其能够同时处理文本与其他多模态嵌入向量

![三种类型的连接器：投影式、查询式与融合式连接器](../site/assets/agai_0941.png)

***图 9-41.** 三种类型的连接器：投影式、查询式与融合式连接器*

下文依次剖析这三类连接器的架构原理。

### 投影式连接器

将多模态嵌入对齐至 LLM 文本嵌入空间最直接的方式是线性投影，通常仅需单个线性层即可将非文本嵌入映射为 Token 嵌入（图 9-42）。

![线性投影将各输入图像块映射为输出嵌入向量的示例](../site/assets/agai_0942.png)

***图 9-42.** 线性投影将各输入图像块映射为输出嵌入向量的示例*

视非文本嵌入与 LLM 目标 Token 嵌入的维度大小关系而定，该投影既可以是升维（低维映射至高维），也可以是降维（高维映射至低维）。完成投影后，非文本嵌入直接与文本 Token 嵌入沿序列维度拼接，LLM 会将所有输入无差别地视作常规 Token 嵌入统一处理（图 9-43）。

![投影式连接器将图像编码器的每个输出嵌入向量映射为 LLM 期望的格式（在数量、维度和数据分布上保持一致）](../site/assets/agai_0943.png)

***图 9-43.** 投影式连接器将图像编码器的每个输出嵌入向量映射为 LLM 期望的格式（在数量、维度和数据分布上保持一致）*

大型语言与视觉助手（LLaVA）正是采用投影式连接器的经典代表[^14]。作为一款支持图文联合推理的 MLLM，LLaVA 在纯文本基座 Vicuna（基于 Llama 2 微调的变体）之上扩展了视觉理解能力[^15]——之所以选用 Vicuna，是因为它在发布当年（2023 年）具备开源模型中最出色的指令遵循能力。

LLaVA 采用前文介绍的投影方案，分两步构建而成（图 9-44）：

- **第 1 步：特征对齐预训练**：仅训练投影层，冻结 ViT 与 LLM（Vicuna）的权重。
- **第 2 步：端到端微调**：同时训练投影层与 LLM，仅冻结 ViT 的权重。

![LLaVA 的两步训练流程](../site/assets/agai_0944.png)

***图 9-44.** LLaVA 的两步训练流程*

与其他类型的连接器一样，投影式连接器也必须经过专门训练，才能将视觉编码器输出的初始嵌入准确映射至特定基座 LLM（此处为 Vicuna）的特征空间。

整套流程基于图文对数据分阶段训练多层感知机（MLP）与 LLM：第一阶段负责特征对齐，将视觉嵌入映射至 Vicuna 期望的表示空间；第二阶段开展端到端微调，赋予 LLM 跨模态图文推理能力。LLaVA 在当时一举刷新了开源多模态对话的最高水平（SOTA），也验证了一条简洁高效的 MLLM 构建路径。正因如此，投影式连接器虽结构简单，至今仍被 Qwen2.5-VL[^16]、Phi-4-multimodal[^17] 与 Janus[^18] 等新一代架构广泛沿用，且可无缝推广至图像以外的任意模态。

### 查询式连接器

相比直接线性映射，查询式连接器采用了更精细的特征提炼机制：在将非文本输入送入 LLM 之前，先从中检索并浓缩与任务相关的核心特征（图 9-45）。这类连接器通常称为 Q-Former（查询式 Transformer），通过一组可学习的“查询向量（Query）”来提取关键模态信息。

![Q-Former 将输入映射为固定数量的嵌入向量，先完成信息压缩，再送入投影式连接器](../site/assets/agai_0945.png)

***图 9-45.** Q-Former 将输入映射为固定数量的嵌入向量，先完成信息压缩，再送入投影式连接器*

投影式连接器会将 ViT 输出的全部图像块特征悉数映射给 LLM，而 Q-Former 则将其压缩为固定数量的特征向量。这一设计的显著优势在于能够过滤冗余背景，仅保留最关键的视觉信息。

Q-Former 最早随多模态模型 BLIP-2 提出，其核心是复用同一个 Transformer 模块协同处理图像与文本特征[^19]。训练时，该模块接收一组可学习的查询嵌入向量，并在注意力交互过程中不断融合相关的视觉与文本信息以完成表征“更新”。

这个 Transformer 模型具备两种工作模式：一种带有交叉注意力层，用于处理图像；另一种不含交叉注意力层，用于处理文本（图 9-46）。

![Q-Former 的两种工作模式：左侧用于处理图像，右侧用于处理文本](../site/assets/agai_0946.png)

***图 9-46.** Q-Former 的两种工作模式：左侧用于处理图像，右侧用于处理文本*

依托这种双模式设计，Q-Former 即可直接基于图文对数据开展对比学习训练。

模型的输出嵌入向量就是*学到的查询向量*，其中浓缩了图像嵌入向量中最关键的信息。本质上，这是一种将大量视觉 Token 压缩为少量表征向量的机制。

整套训练流程分为两个阶段。在第 1 阶段，Q-Former 会在以下三项任务上进行联合训练，促使查询向量学会提取对文本最具信息量的视觉表征：

- **图文对比学习（Image-Text Contrastive Learning）**：通过最大化互信息来对齐图像与文本表征
- **基于图像的文本生成（Image-Grounded Text Generation）**：训练 Q-Former 以图像为条件生成文本
- **图文匹配（Image-Text Matching）**：通过二分类任务预测图像与文本对是否匹配

进入第 2 阶段后，预训练好的 Q-Former 被接入基座 LLM（如 OPT）[^20]以驱动多模态文本生成：Q-Former 输出的查询嵌入经 MLP 投影至 LLM 的输入维度，训练期间仅更新 Q-Former 与 MLP 的参数，而图像编码器与 LLM 的权重全程冻结（图 9-47）。

![Q-Former 的两阶段训练流程](../site/assets/agai_0947.png)

***图 9-47.** Q-Former 的两阶段训练流程*

Qwen 的初代多模态大模型 Qwen-VL 就采用了这项技术[^21]。与投影式连接器一样，查询式连接器同样适用于任意模态。

### 融合式连接器

前两类连接器均在保持 LLM 内部结构不变的前提下实现多模态接入；融合式连接器则直接在 LLM 主干网络中嵌入专用模块，使文本特征与非文本特征在模型深层实现细粒度交互与融合。

Flamingo 是这一路线的早期代表作[^22]，它以预训练 LLM 为基座，在网络层间插入可训练的交叉注意力层以融合视觉信息。具体而言，输入图像先经视觉编码器提取特征，再送入感知重采样器（Perceiver Resampler）。该重采样器与 Q-Former 类似，本质上也是一个 Transformer 模块，负责将变长的图像嵌入压缩为固定长度的特征序列，随后输入嵌入在 LLM 主干中的交叉注意力层（图 9-48）。

![Flamingo 的融合式连接器架构](../site/assets/agai_0948.png)

***图 9-48.** Flamingo 的融合式连接器架构*

训练过程中只更新新增的交叉注意力层和感知重采样器，预训练视觉编码器与 LLM 的权重则全程保持冻结（图 9-49）。

具体拆解这两个可训练模块，首先看感知重采样器：其设计目标与 Q-Former 如出一辙，即从视觉编码输出中提炼核心特征，并压缩为固定长度的向量序列。

![在 Flamingo 中，ViT/CLIP 模块保持冻结，而感知重采样器参与训练](../site/assets/agai_0949.png)

***图 9-49.** 在 Flamingo 中，ViT/CLIP 模块保持冻结，而感知重采样器参与训练*

这些学到的查询向量与 LLM 期望的输入形状一致，同时固定的序列长度让模型得以聚焦于最核心的视觉特征，从而显著降低计算开销。

重采样器输出的特征向量随后进入新增的交叉注意力块——这些模块与 LLM 原有的解码器块交替穿插，使模型在逐层前向传播时能够同时关注图像与文本特征。

这类模块被称为“门控（Gated）”交叉注意力，核心在于引入了零初始化门控机制，确保接入视觉条件后的模型在训练起点与原始基座 LLM 的输出完全一致。具体实现上，每层交叉注意力的输出都会乘以门控系数 *tanh(α)*，其中 *α* 为该层独立的可学习标量，初始化为 0。由于 *tanh(0) = 0*，新增层在初始阶段输出为零，完整保留了预训练 LLM 的原有能力；随着训练推进，*α* 逐步偏离零点以“打开”门控引入视觉信息，从而显著提升了训练稳定性与最终收敛性能（图 9-50）。

![Flamingo 的解码器块结构](../site/assets/agai_0950.png)

***图 9-50.** Flamingo 的解码器块结构*

这种融合式连接器需要修改原始 LLM 的网络架构，因此灵活性不如前两种方案；但把注意力融合机制直接嵌入架构内部，也有望换来更出色的性能上限。

### 优缺点对比

在本章收尾之际，不妨横向对比上述三类连接器的核心优劣与工程取舍（表 9-1）。

**表 9-1. 各类连接器的优缺点**

| 连接器 | 优点 | 缺点 |
| --- | --- | --- |
| 投影式 | *简单：*实现轻量。
*计算效率高：*延迟低，参数量少。 | *可扩展性受限：*可能产生大量 Token，迅速占满 LLM 的上下文窗口。
*性能上限较低：*与 LLM 解耦且模块自身规模较小，表达能力有限。 |
| 查询式 | *可扩展性好：*查询向量数量固定，能够从容应对大规模多模态输入（如视频）。
*性能较好：*表达能力强于投影式连接器。 | *复杂度较高：*训练流程相对复杂。
*计算效率较低：*由于模块体积更大，引入的延迟高于投影式连接器。 |
| 融合式 | *深度集成：*直接融入 LLM 内部，使模型在每一层都能“看见”多模态特征，而非仅将其作为前缀输入。
*性能最佳：*表达能力强于投影式和查询式连接器。 | *复杂度高：*需要改动 LLM 的模型架构。
*计算开销大：*需要对 LLM 进行大规模微调，训练成本远高于另外两类连接器。 |

这三类连接器的优劣可从性能、计算效率与可扩展性三个维度加以权衡。总体而言，投影式连接器结构轻量、易于训练，胜在简洁高效；但由于未对输入特征做长度压缩，生成的大量视觉 Token 极易占满 LLM 的上下文窗口。查询式连接器兼顾推理效率与可扩展性，无论输入图像或视频的分辨率多高，都能将输出序列维持在固定长度；代价是压缩过程损失了投影式方案的细粒度表征，容易遗漏局部细节。融合式连接器的综合性能上限往往最高，因为多模态交互贯穿模型各层，而非仅停留在输入端的 Token 嵌入拼接；但其实现最为复杂（需侵入式改动 LLM 架构），训练开销也最大。

## TinyAgent

本章前文梳理了通过监督微调（SFT）、强化学习（RL）等手段构建多模态模型的方法。所得模型突破了纯文本限制，通常具备视觉或音频理解能力。前几章沿用至今的 Gemma 4 E4B 便同时支持这两类模态，内置独立的视觉编码器与音频编码器分别解析图像和声音。有关 Gemma 4 E4B 双模态编码器的更多架构细节，可参阅[《A Visual Guide to Gemma 4》](https://oreil.ly/snqhu)：

```python
from illustrated_agents.chapters.ch2 import LLM
 
 
# Gemma 4 E4B（原生支持思考与工具调用）
llm = LLM(model="gemma4:e4b", think=True)
```

Gemma 4 E4B 中的视觉编码器会生成一组可供 LLM 使用的嵌入向量（也称为视觉 Token 或图像 Token）。在底层对话模板（Chat Template）中，它们通常呈现为如下形式：

```python
<|image> <|image|><|image|><|image|><|image|><|image|> … <|image|> <image|>
```

这些特殊图像 Token 用于标识对应位置的嵌入向量源自图像：<|image> 与 <image|> 分别标记图像 Token 序列的起止边界，中间的 <|image|> 则为具体的视觉 Token 占位符。Gemma 4 E4B 支持的视觉 Token 数量档位通常为 70、140、280、560 或 1,120 个，Token 预算越高，输入图像的等效处理分辨率就越高。其他多模态模型的对话模板与特殊 Token 命名或有不同，但底层机制大同小异。

如第 5 章所述，对话模板的渲染与展开几乎均由推理引擎自动接管，开发者无需手动拼接包含上千个视觉 Token 的原始模板。前文沿用的 OpenAI 兼容接口接收如下请求格式：

```python
[
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://raw.githubusercontent.com/HandsOnLLM/
                    Hands-On-Large-Language-Models/main/images/book_cover.png"
                },
            },
            {"type": "text", "text": "What’s in this image?"},
        ],
    }
]
```

此时 `content` 列表包含两个元素，分别承载图像与文本输入，二者交由模型的对话模板统一组装。具体接入时，`url` 字段支持远程图片链接还是必须传入 Base64 编码的图像数据，取决于推理引擎的实现：部分引擎会自动拉取并编码远程图片，另一些引擎则仅接收 Base64 内联数据。

上述消息结构正是第 4 章剖析记忆机制时介绍过的标准格式。消息列表既是模型的上下文记忆载体，也是外部与模型交互的通信接口；因此，扩展图像输入最顺理成章的切入点便是 `Memory` 类。

为此，我们只需对 `Memory` 类做一处极小的改动：当存在输入图像时，将 `image_url` 加入消息内容中；其余逻辑保持原样即可：

```python
from illustrated_agents.chapters.ch4 import Memory
 
 
class MultimodalMemory(Memory):
    """用于存储对话历史的简易记忆模块。"""
 
    def add(
        self,
        role: str,
        content: str,
        tool_call: dict = None,
        image_data: str = None,
    ):
        """向记忆中添加一条消息。"""
        # 图像
        if image_data:
            is_url = image_data.startswith(("http://", "https://"))
            url = image_data if is_url else f"data:image/png;base64,{image_data}"
            content = [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": content},
            ]
 
        # 主体消息
        message = {"role": role, "content": content}
 
        # 工具调用
        if tool_call:
            message["tool_calls"] = [tool_call]
 
        # 将消息追加到记忆中
        self.messages.append(message)
```

注意，我们同时支持传入图片 URL 或 Base64 编码的图像数据，以便兼容不同的推理引擎。

为了把图像传递给新建的 `MultimodalMemory`，我们还需要更新 `TinyAgent` 的 `run` 方法。修改后的代码如下：

```python
from illustrated_agents.chapters import ch6
 
 
class TinyAgent(ch6.TinyAgent):
    def run(self, task: str, image_data: str = None) -> str:
        """在给定任务上运行 Agent。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)
 
        # *自主性*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result
 
        return "Max steps reached without completion."
```

我们所做的改动仅有两处：

- 为 `run` 方法新增 `image_data` 参数。
- 在调用 `self.memory.add` 时传入 `image_data` 参数。

完成这两步配置后，即可直接调用模型的图像理解能力。下面通过一个简单实验验证效果：先在不传入图片的情况下，直接询问 Agent 指定技术图书（*Hands-On Large Language Models*）封面上是什么动物：

```python
from illustrated_agents.chapters.ch5 import NativeTools
from illustrated_agents.chapters.ch6 import NativeReAct
 
# 多模态 Agent
agent = TinyAgent(
    llm=llm, 
    tools=NativeTools(), 
    memory=MultimodalMemory(),
    planner=NativeReAct()
)
 
# 运行 Agent
agent.run("Which animal is on the cover of 'Hands-On Large Language Models'?")
```

输出结果如下：

```python
"I do not have the ability to view specific commercial book covers or know 
which edition you are referring to, as covers can sometimes change!\n\n
If you can provide an image of the book cover, I would be happy to tell you 
what animal is featured.\n\nOtherwise, if the cover is highly abstract or 
doesn't feature an animal, please let me know!"
```

未提供图片时，模型无从知晓封面上的动物。接下来传入封面图像再次测试：

```python
import base64
import httpx
 
# 下载并编码图像
image_url = "https://raw.githubusercontent.com/HandsOnLLM/
Hands-On-Large-Language-Models/main/images/book_cover.png"
image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")
 
# 传入图像数据运行 Agent
agent.run(
  "Which animal is on the cover of 'Hands-On Large Language Models'?", 
  image_data=image_data
)
```

输出结果如下：

```python
"The animal on the cover of 'Hands-On Large Language Models' is a **kangaroo**."
```

识别准确。可见在工程接入层面，调用模型的多模态能力只需按对话模板规范传入图像字段，底层的视觉 Token 展开与拼接均由推理引擎自动完成。

> **专栏：本章构建成果**
>
> ```text
> TinyAgent/ 
> ├── agent.py ← 已更新（Agent 支持处理图像）
> ├── evaluator.py                                                       
> ├── llm.py                                                             
> ├── memory.py ← 已更新（在消息中记录图像）
> ├── planning.py                                                        
> ├── toolbox.py                                                         
> ├── tools.py                                                           
> └── trajectory.py
> ```

## 本章小结

本章系统探讨了赋予 LLM 多模态理解能力的技术路径。首先梳理了各模态的主流编码方案，涵盖图像（ViT/CLIP）、音频（wav2vec 2.0、Whisper、CLAP）以及视频（ViViT、TimeSformer、直接复用 CLIP）。上述方案大多构建于 Transformer 架构之上，充分印证了该基础架构的通用性与生命力。此外还介绍了跨模态统一编码技术 ImageBind，它以图像为锚点，将图像、音频、视频、热成像、IMU 与深度感知等多种异构模态一并对齐至同一共享表征空间。

接着，我们探讨了如何将这些多模态编码技术接入预训练 LLM：投影式连接器利用 MLP 将编码器的输出直接投影给 LLM；查询式连接器结合 Transformer 模型与 MLP 对编码器输出做深度提炼与压缩；融合式连接器则在预训练 LLM 内部新增可训练的交叉注意力块来实现深层交互。

在下一章（也是全书最后一章）中，我们将探讨如何构建一类备受瞩目的专用 Agent——编程 Agent。

[^1]: Dosovitskiy, Alexey. 2020. “An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale,” *arXiv*, 2010.11929.
[^2]: Radford, Alec et al. 2021. “Learning Transferable Visual Models from Natural Language Supervision,” *Proceedings of the 38th International Conference on Machine Learning*, 139.
[^3]: Baevski, Alexei et al. 2020. “wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations,” *Advances in Neural Information Processing Systems,* 33: 12449-12460.
[^4]: Hsu, Wei-Ning et al. 2021. “HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units,” *IEEE/ACM Transactions on Audio, Speech, and Language Processing,* 29: 3451-3460.
[^5]: Radford, Alec et al. 2023. “Robust Speech Recognition via Large-Scale Weak Supervision,” *International Conference on Machine Learning*. PMLR.
[^6]: Wu, Yusong et al. 2023. “Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation,” *ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, IEEE.
[^7]: Chen, Ke et al. 2022. “HTS-AT: A Hierarchical Token-Semantic Audio Transformer for Sound Classification and Detection,” *ICASSP 2022-2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, IEEE.
[^8]: Arnab, Anurag et al. 2021. “ViViT: A Video Vision Transformer,” *Proceedings of the IEEE/CVF International Conference on Computer Vision*.
[^9]: Bertasius, Gedas et al. 2021. “Is Space-Time Attention All You Need for Video Understanding?” *ICML,* 2:(3).
[^10]: Li, Kunchang et al. 2024. “VideoMamba: State Space Model for Efficient Video Understanding,” *European Conference on Computer Vision*.
[^11]: Girdhar, Rohit et al. 2023. “Imagebind: One Embedding Space to Bind Them All,” *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*.
[^12]: Cui, Can et al. 2024. “A Survey on Multimodal Large Language Models for Autonomous Driving,” *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*.
[^13]: Caffagni, Davide et al. 2024. “The Revolution of Multimodal Large Language Models: a Survey,” *arXiv,* 2402.12451.
[^14]: Liu, Haotian et al. 2023. “Visual Instruction Tuning,” *Advances in Neural Information Processing Systems,* 36: 34892-34916.
[^15]: Chiang, Wei-Lin et al. 2023. “Vicuna: An Open-Source Chatbot Impressing GPT-4 with 90%* Chat GPT Quality,” Blog post, *https://lmsys.org/blog/2023-03-30-vicuna*.
[^16]: Bai, Shuai et al. 2025. “Qwen2.5-VL Technical Report,” *arXiv,* 2502.13923.
[^17]: Abouelenin, Abdelrahman et al. 2025. “Phi-4-mini Technical Report: Compact Yet Powerful Multimodal Language Models via Mixture-of-loras,” *arXiv,* 2503.01743.
[^18]: Wu, Chengyue et al. 2025. “Janus: Decoupling Visual Encoding for Unified Multimodal Understanding and Generation,” *Proceedings of the Computer Vision and Pattern Recognition Conference*.
[^19]: Li, Junnan et al. 2023. “BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models,” *International Conference on Machine Learning*, PMLR.
[^20]: Zhang, Susan et al. 2022. “OPT: Open Pre-trained Transformer Language Models,” *arXiv,* 2205.01068.
[^21]: Bai, Jinze et al. 2023. “Qwen-VL: A Frontier large Vision-Language Model with Versatile Abilities,” *arXiv,* 2308.12966.
[^22]: Alayrac, Jean-Baptiste et al. 2022. “Flamingo: A Visual Language Model for Few-Shot Learning,” *Advances in Neural Information Processing Systems,* 35: 23716-23736.

---

## 配套代码与实战 Notebook

### `TinyAgent` 模块化源码（`illustrated_agents`）

#### `ch9.py`（[查看中文注释源码](../code/src/illustrated_agents/chapters/ch9.py) | [GitHub 源码](https://github.com/xiongxuechun/ai-agent-book/blob/main/code/src/illustrated_agents/chapters/ch9.py)）

```python
from illustrated_agents.chapters import ch4, ch6
from illustrated_agents.chapters.ch2 import LLM, Response, Trajectory
from illustrated_agents.chapters.ch4 import Memory
from illustrated_agents.chapters.ch5 import Tools
from illustrated_agents.chapters.ch6 import ReAct
from illustrated_agents.utils import DiffViewer, ChapterOverview


class TinyAgent:
    """一个极简、模块化且面向教学的 Agent 框架。"""

    def __init__(self, llm: LLM, memory: Memory, tools: Tools, planner: ReAct):
        self.llm = llm
        self.memory = memory
        self.tools = tools
        self.planner = planner

        self.trajectory = Trajectory()

        # 整合各组件构建 System Prompt
        system_prompt = "You are a helpful assistant.\n\n"
        system_prompt += self.planner.prompt
        system_prompt += self.tools.prompt
        self.memory.add("system", system_prompt)

    def run(self, task: str, image_data: str = None) -> str:
        """在给定任务上运行 Agent。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)

        # *自主性*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."

    def _step(self) -> str | None:
        """执行单步操作。"""
        # 思考（THOUGHT）：生成响应并写入记忆
        response = self.llm.generate(
            self.memory.get_messages(), tools=self.tools.schemas
        )
        self.memory.add(
            "assistant", response.content, tool_call=response.tool_call
        )

        # 工具解析
        response = self.planner.parse(response)
        response = self.tools.parse(response)

        # 回答（ANSWER）：终止机制
        if self.tools.is_done(response):
            self.trajectory.add(response)
            return response.content

        return self._execute_action(response)

    def _execute_action(self, response: Response) -> None:
        """执行工具行动。"""

        # 行动（ACTION）：执行工具
        result = self.tools.execute(response)

        # 观察结果（OBSERVATION）：将工具执行结果写入记忆并展示
        role, observation = self.tools.observation(result)
        self.memory.add(role, observation)
        self.trajectory.add(response, observation)

        return None


class MultimodalMemory(Memory):
    """用于存储对话历史的简易记忆模块。"""

    def add(
        self,
        role: str,
        content: str,
        tool_call: dict = None,
        image_data: str = None,
    ):
        """向记忆中添加一条消息。"""
        # 图像
        if image_data:
            is_url = image_data.startswith(("http://", "https://"))
            url = image_data if is_url else f"data:image/jpeg;base64,{image_data}"
            content = [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": content},
            ]

        # 主体消息
        message = {"role": role, "content": content}

        # 工具调用
        if tool_call:
            message["tool_calls"] = [tool_call]

        # 将消息追加到记忆中
        self.messages.append(message)


tinyagents_diff = DiffViewer(
    ch6.TinyAgent, TinyAgent, "ch6.TinyAgent", "ch9.TinyAgent"
)
memory_diff = DiffViewer(
    ch4.Memory, MultimodalMemory, "ch4.Memory", "ch9.MultimodalMemory"
)


what_we_built = ChapterOverview(
    [
        (
            "agent.py",
            "updated",
            "Allow the agent to process images in addition to text.",
        ),
        ("evaluator.py", None, ""),
        ("llm.py", None, ""),
        (
            "memory.py",
            "updated",
            "Track images in the conversation history for the Agent to access.",
        ),
        ("planning.py", None, ""),
        ("toolbox.py", None, ""),
        ("tools.py", None, ""),
        ("trajectory.py", None, ""),
    ]
)
```

### 配套 Jupyter Notebooks

#### `chapter09.ipynb`（[查看中文注释 Notebook](../code/chapter09/chapter09.ipynb) | [在 Colab 中运行](https://colab.research.google.com/github/xiongxuechun/ai-agent-book/blob/main/code/chapter09/chapter09.ipynb)）

#### 第 9 章 · 多模态理解

> 让 Agent 具备图像分析能力。

###### **[可选]** - 在 Google Colab 上安装依赖包 <img src="https://upload.wikimedia.org/wikipedia/commons/d/d0/Google_Colaboratory_SVG_Logo.svg" width=100>

在 Google Colab（或其他云端环境）中运行本 Notebook 时，需**取消注释并运行**下方对应的代码块以安装本章依赖。若调用云端模型 API，仅需运行以下代码块：

```python
# %%capture
# !pip install "git+https://github.com/xiongxuechun/ai-agent-book.git#subdirectory=code"
```

---

💡 **注**：如果你想在运行 `ollama` 时使用 GPU，需要先分配 GPU 资源。在 Google Colab 中，依次点击
**Runtime > Change runtime type > Hardware accelerator > GPU > GPU type > T4**（代码执行程序 > 更改运行时类型 > 硬件加速器 > GPU > T4）。

随后，**取消注释**并运行以下代码块：

---

```python
## 这里使用 gemma4:e4b-it-qat，因为 Ollama 的视觉处理存在一个问题（预计将由 https://github.com/ollama/ollama/pull/16879 修复）
# !apt-get install -y zstd > /dev/null 2>&1 && curl -fsSL https://ollama.com/install.sh | sh
# !nohup ollama serve > /dev/null 2>&1 & sleep 3 && ollama pull gemma4:e4b-it-qat &
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

##### 1 - 选择 LLM

与前几章一样，首先选定本章使用的基座 LLM。

> 注：受限于 Ollama 当前的一个视觉处理已知问题（预计随[该 PR](https://github.com/ollama/ollama/pull/16879) 修复），此处暂选用 `gemma4:e4b-it-qat`；待修复合入后，本 Notebook 将同步更新。

```python
from illustrated_agents.chapters.ch2 import LLM

# Gemma 4 E4B（原生支持思考与工具调用）
llm = LLM(model="gemma4:e4b-it-qat", think=True)
```

如需换用其他 LLM，可参考以下本地部署与云端 API 备选方案：

```python
# # llama.cpp
# llm = LLM(model="gemma-4-e4B-it-Q4_K_M", base_url="http://127.0.0.1:8080")

# # LM Studio
# llm = LLM(model="gemma-4-e4b-it", base_url="http://127.0.0.1:1234/v1")

# # OpenRouter
# import os
# llm = LLM(model="google/gemma-4-31b-it", base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
```

##### 2 - 添加多模态理解能力

我们一直在使用的 `Gemma 4 E4B` 是一款多模态模型，除了文本之外，还能处理图像、音频和视频。如果直接使用底层原始对话模板（Chat Template），它会呈现为如下形式：


原始对话模板会为每个像素图像块生成一个特殊 Token：

<pre style="background:#1e1e1e; color:#d4d4d4; padding:16px; border-radius:8px; overflow-x:auto; font-size:13px; line-height:1.6;">
<span style="color:#b392f0;">&lt;bos&gt;</span><span style="color:#f97583;">&lt;|turn&gt;system</span>
You are a helpful assistant.<span style="color:#f97583;">&lt;turn|&gt;</span>
<span style="color:#f97583;">&lt;|turn&gt;user</span>
<span style="color:#79b8ff;">&lt;|image&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;|image|&gt;&lt;image|&gt;</span>Which animal is on the cover of 'Hands-On Large Language Models'?<span style="color:#f97583;">&lt;turn|&gt;</span>
<span style="color:#f97583;">&lt;|turn&gt;model</span>
</pre>

不过在 `Ollama` 中，推理引擎会根据我们一直使用的 `messages` 结构自动完成解析，格式如下：

```json
[
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://www.oreilly.com/covers/urn:orm:book:9798341662681/300w/"
                },
            },
            {"type": "text", "text": "What’s in this image?"},
        ],
    }
]
```

需要注意，部分 LLM 推理引擎不支持直接使用 URL，此时必须改用 Base64 编码的图像数据：

```json
[
    {
        "role": "user",
        "content": [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,..."},
            },
            {"type": "text", "text": "What’s in this image?"},
        ],
    }
]
```


可以看到，`content` 键现在接收包含两个独立字典的列表，一个存放 `text`，另一个存放 `image_url`。这样 `Ollama` 就能处理图像并将其传给 LLM。这意味着我们需要微调消息结构的使用方式，共涉及两处改动：

* `memory.py` - 新增参数以支持添加 `"image_url"`
* `agent.py` - 仅在用户提供图像时，才将 `"image_url"` 写入记忆

下面我们先从 `memory.py` 开始看起：

```python
from illustrated_agents.chapters.ch4 import Memory

class MultimodalMemory(Memory):
    """用于存储对话历史的简易记忆模块。"""

    def add(
        self,
        role: str,
        content: str,
        tool_call: dict = None,
        image_data: str = None,
    ):
        """向记忆中添加一条消息。"""
        # 图像
        if image_data:
            is_url = image_data.startswith(("http://", "https://"))
            url = image_data if is_url else f"data:image/png;base64,{image_data}"
            content = [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": content},
            ]

        # 主体消息
        message = {"role": role, "content": content}

        # 工具调用
        if tool_call:
            message["tool_calls"] = [tool_call]

        # 将消息追加到记忆中
        self.messages.append(message)
```

改动十分简洁，仅需扩展 `.add` 方法以组装 `image_url` 字段：

```python
from illustrated_agents.chapters.ch9 import memory_diff; memory_diff
```

##### 3 - 更新 `TinyAgent`

`TinyAgent` 侧的改动同样极小。为避免重复贴出 `TinyAgent` 的完整实现，此处直接派生一个子类继承其全部能力，仅在首次将用户任务写入 `Memory` 时额外透传图像参数：

```python
from illustrated_agents.chapters import ch6


class TinyAgent(ch6.TinyAgent):
    def run(self, task: str, image_data: str = None) -> str:
        """在给定任务上运行 Agent。"""
        self.memory.add("user", task, image_data=image_data)
        self.trajectory.initialize(task)

        # *自主性*循环
        for step in range(self.planner.max_steps):
            result = self._step()
            if result is not None:
                return result

        return "Max steps reached without completion."
```

仅需改动两行代码，即可为 `TinyAgent` 接入多模态理解能力：

```python
from illustrated_agents.chapters.ch9 import tinyagents_diff; tinyagents_diff
```

##### 3 - 运行多模态 Agent

备齐上述组件后，即可实例化 `TinyAgent` 并传入图像进行测试。

```python
from illustrated_agents.chapters.ch5 import NativeTools
from illustrated_agents.chapters.ch6 import NativeReAct

# 多模态 Agent
agent = TinyAgent(
    llm=llm, 
    tools=NativeTools(), 
    memory=MultimodalMemory(),
    planner=NativeReAct()
)
```

接下来，我们下载《图解 AI Agent》封面图片并将其编码为 Base64 格式，以便 OpenAI 兼容接口能够正确处理该图像：

```python
import base64
import httpx

# 下载并编码图像
image_url = "https://raw.githubusercontent.com/HandsOnLLM/Hands-On-Large-Language-Models/main/images/book_cover.png"
image_data = base64.b64encode(httpx.get(image_url).content).decode("utf-8")
```

最后直接向 Agent 提问封面上的动物种类；若图像解析正常，模型应能准确作答：

```python
agent.run("Which animal is on the cover of 'Hands-On Large Language Models'?", image_data=image_data)
```

识别结果准确。下面查看模型得出该结论的推理过程：

```python
from illustrated_agents.utils import TrajectoryViewer
TrajectoryViewer(agent.trajectory)
```

尽管执行轨迹（Trajectory）中未单独记录图像输入，仍可直接从 Agent 的记忆对象中查看到该图像数据：

```python
from rich.pretty import pprint

pprint(agent.memory.get_messages(), max_string=150)
```

<hr style="height: 5px; border: none; border-radius: 5px; background: linear-gradient(to right, #000000, #7D7D7D);" />

#### 本章构建成果

本章为 `TinyAgent` 扩展了图文协同处理能力。整个改造过程之所以如此轻量简洁，得益于底层基座模型 Gemma 4 原生支持多模态理解。

```python
from illustrated_agents.chapters.ch9 import what_we_built; what_we_built
```

#### 下一步展望

下一章将探讨如何把通用的 `TinyAgent` 演进为专用的 `CodingAgent`（编程 Agent），深入剖析向 Agent 开放更高宿主环境访问权限的工程机制及其核心安全边界。

---

> [← 第 8 章 多 Agent 系统](./08-multi-agent-systems.md) · [全书总目录](../README.md) · [章节索引](./README.md) · [在线双语交互精读 ↗](https://xiongxuechun.github.io/ai-agent-book/#09-multi-modal-understanding) · [术语表](../glossary.md) · [第 10 章 编程 Agent 与代码大模型 →](./10-code-agents-and-code-llms.md)
