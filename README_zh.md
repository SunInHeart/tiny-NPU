# tiny-npu

一个极简的神经网络处理单元（SystemVerilog 实现），专为从零学习 NPU 工作原理而优化。

本项目包含完整注释的 SystemVerilog RTL 设计、两种执行模式（用于 Transformer 推理的 LLM Mode 和用于 ONNX 模型的 Graph Mode）、一套完整的 128 位微码 ISA、在真实 HuggingFace 权重上运行的 GPT-2/LLaMA/Mistral/Qwen2 推理、KV-Cache 优化、支持 Gemm/Conv/Reduce/Exp/Log/Sqrt/Gather/Slice/Concat/BatchNorm/AvgPool/MaxPool/Pad/Resize/Cast 等算子的 ONNX 编译器、FP16 算术（MAC、数学 LUT、softmax、layernorm）、异步调度（DMA+GEMM 重叠）与性能计数器、50 模型模糊测试，以及带周期精确验证的完整 Verilator 仿真。

### 目录

- [概述](#概述)
- [架构](#架构)
  - [NPU](#npu)
  - [内存](#内存)
  - [引擎](#引擎)
- [执行模式](#执行模式)
  - [LLM 模式](#llm-模式)
  - [Graph 模式（ONNX）](#graph-模式onnx)
- [LLM 模式 ISA](#llm-模式-isa)
- [LLM 模式执行](#llm-模式执行)
  - [微码控制器](#微码控制器)
  - [Transformer Block](#transformer-block)
  - [KV-Cache 解码](#kv-cache-解码)
- [Graph 模式 ISA](#graph-模式-isa)
- [Graph 模式执行](#graph-模式执行)
  - [Graph Pipeline](#graph-pipeline)
  - [张量描述符表](#张量描述符表)
  - [ONNX 编译器](#onnx-编译器)
- [推理演示](#推理演示)
- [仿真](#仿真)
- [高级功能](#高级功能)
- [后续计划](#后续计划)

# 概述

如果你想在硬件层面理解 CPU 或 GPU 的工作原理，市面上有很多优秀的资源——从教科书到开源实现（例如 [tiny-gpu](https://github.com/adam-maj/tiny-gpu)）。

但 NPU 就完全不同了。

AI 硬件是当前行业竞争最激烈的领域之一。NVIDIA（Tensor Cores）、Google（TPU）、Apple（Neural Engine）等厂商的量产 NPU 内部架构至今仍是闭源的。虽然通过 PyTorch 和 TensorFlow 等框架*使用*这些加速器的资料很多，但几乎没有什么能帮你在 RTL 层面真正理解它们的运作方式。

最好的办法是研读研究论文并尝试反推其中原理，或者去啃那些追求完备性多于可读性的复杂开源实现。

这就是我构建 `tiny-npu` 的原因。

## tiny-npu 是什么？

> [!IMPORTANT]
>
> **tiny-npu** 是一个极简、完全可综合的神经网络处理单元（SystemVerilog 实现），专为从零学习 NPU 工作原理而设计。
>
> 它支持两种执行模式：**LLM Mode**——使用 128 位微码 ISA 运行真实的 Transformer 模型（GPT-2、LLaMA、Mistral、Qwen2）；**Graph Mode**——使用专用的图 ISA、张量描述符表和 13 个硬件引擎（支持 INT8+FP16 双 MAC 的 GEMM、Softmax、Reduce、Math LUT、Gather、Slice、Concat、AvgPool、MaxPool、Pad、Resize Nearest、Cast，以及内联逐元素操作）运行 ONNX 模型。Graph Mode 包含基于记分板的异步 DMA+GEMM 重叠调度、硬件性能计数器和全流水线 FP16 支持。两种模式共享相同的计算核心和片上 SRAM。

基于这样的目标，我们可以去掉量产级加速器中的复杂性（多芯片互连、HBM 控制器、稀疏引擎），聚焦于让神经网络推理在硬件中运行的核心要素：

1. **脉动阵列**——一个 16x16 的乘累加单元网格如何完成矩阵乘法？
2. **定点算术**——没有浮点单元，如何计算 softmax、层归一化和 GELU？
3. **微码排序**——控制器如何编排数十个操作来完成一个完整的 Transformer Block？
4. **内存管理**——如何在有限的片上 SRAM 中容纳权重、激活值和中间结果？
5. **KV-Cache 优化**——缓存 Key/Value 向量如何加速自回归解码？
6. **图执行**——硬件 FSM 如何遍历 ONNX 计算图，自动下发 DMA、GEMM 和逐元素操作？
7. **专用引擎**——专为 reduce、gather、slice、concat、pooling、padding 和 resize 设计的硬件引擎如何加速图执行？
8. **混合精度**——INT8 和 FP16 数据通路如何在双 MAC 处理单元中共存，并支持自动 dtype 推断与 cast 插入？
9. **异步调度**——张量记分板如何实现 DMA+GEMM 重叠以提高利用率？

最终成果：一块芯片，能够从 HuggingFace 加载真实的 GPT-2、LLaMA、Mistral 和 Qwen2 权重，通过 INT8 量化推理完成多头注意力计算；同时也能端到端编译并执行任意 ONNX 模型，支持 INT8 和 FP16、异步 DMA+GEMM 重叠以及 13 个专用硬件引擎（在 50 个模糊生成的随机图上验证通过）——所有结果均与 Python/C++ 黄金模型周期精确一致。

# 架构

```
                           AXI4-Lite 主机接口
                          （控制寄存器 + 启动）
                                     |
                              REG_EXEC_MODE
                             /             \
                    LLM Mode               Graph Mode
                    ========               ==========
    +----------------v-----------------+   +-----------v-----------+
    |        微码控制器                 |   |     Graph Pipeline     |
    |   取指 -> 译码 -> 分发            |   | 取指->译码->分发        |
    |   + 记分板（6 个引擎槽位）        |   | + 张量描述符表          |
    |   + Barrier 同步                 |   | + DMA Shim + EW 循环   |
    +--+----+----+----+----+----+------+   +---+----+----+---------+
       |    |    |    |    |    |               |    |    |
       +----+----+----+----+----+-------+------+----+----+
            |    |    |    |    |        |
    +-------v------+ +------v--+ | +--v------+  +---------v--------+
    |  DMA Engine  | |  GEMM   | | | Softmax |  |   Vec Engine     |
    |  AXI4 Master | | 16x16   | | | 3-pass  |  |  (Add/Mul/Scale)|
    |  Read + Write| | 脉动阵列 | | | 基于    |  +------------------+
    +--------------+ | 256 MACs| | | LUT     |
                     +---------+ | +---------+
                         +-------v-------+  +----------+  +----------+
                         |  LayerNorm /  |  |   GELU / |  |   RoPE   |
                         |  RMSNorm     |  |   SiLU   |  |  Engine  |
                         |  Engines     |  |  Engines |  | (旋转)   |
                         +---------------+  +----------+  +----------+

                    Graph Mode 引擎（13 个专用硬件单元）
                    =================================
    +-----------+ +-----------+ +-----------+ +-----------+ +-----------+
    |  Reduce   | |   Math    | |  Gather   | |Slice/Concat| | AvgPool2D|
    | Sum/Max/  | | Exp/Log/  | | 轴-0     | | 最后一维  | | 滑动窗口  |
    |  Mean     | | Sqrt/Rsqrt| | 行拷贝    | | 操作      | | INT32 累加|
    | INT32 累加| | INT8+FP16 | |           | |           | |           |
    +-----------+ |  LUT      | +-----------+ +-----------+ +-----------+
                  +-----------+
    +-----------+ +-----------+ +-----------+ +-----------+
    | MaxPool2D | |    Pad    | |  Resize   | |   Cast    |
    | 滑动窗口  | | 常数-0    | | 最近邻    | | INT8<->   |
    | 最大值    | | 填充      | | 上采样    | | FP16      |
    +-----------+ +-----------+ +-----------+ +-----------+
                                  |
                    +-------------v--------------+
                    |       片上 SRAM Bank        |
                    | SRAM0 (64KB) | SRAM1 (8KB) |
                    |  权重 +     |  LN Beta +  |
                    |  激活值    |  残差       |
                    +-----------------------------+
```

NPU 通过 `REG_EXEC_MODE` 寄存器选择两种执行模式：

- **LLM Mode**（`EXEC_MODE=0`，默认）——微码控制器从 SRAM 中取出 128 位指令，译码后通过记分板分发到 6 个独立引擎。用于 Transformer 推理（GPT-2、LLaMA、Mistral、Qwen2）。

- **Graph Mode**（`EXEC_MODE=1`）——Graph Pipeline 从专用的程序 SRAM 中取出 128 位图 ISA 指令，从 256 条目的张量描述符表查找张量信息，并以异步调度方式分发到 13 个硬件引擎（OVERLAP 模式下基于记分板的 DMA+GEMM 重叠，或 SERIAL 模式下串行执行）。支持 INT8 和 FP16 数据类型，带自动 cast 插入。引擎包括：GEMM（双 INT8/FP16 MAC）、Softmax、Reduce（Sum/Max/Mean）、Math（通过 INT8 和 FP16 LUT 实现 Exp/Log/Sqrt/Rsqrt）、Gather、Slice、Concat、AvgPool2D、MaxPool2D、Pad、Resize Nearest、Cast，以及内联逐元素操作。用于 ONNX 模型推理。

两种模式共享所有计算引擎（GEMM、Softmax 等）和 SRAM。它们完全隔离——切换模式无需复位，只需写入 `REG_EXEC_MODE` 寄存器即可。

## NPU

tiny-npu 被设计为逐层执行神经网络推理。

在 **LLM Mode** 中，主机 CPU 按以下流程编排推理：

1. 将量化的 INT8 权重加载到外部 DDR 内存中
2. 将一个 Block 的微码程序写入 SRAM
3. 通过 DMA 将每层的权重从 DDR 加载到片上 SRAM
4. 启动微码控制器，自主运行该 Block
5. 读取输出激活值，重复以上步骤处理下一层

在 **Graph Mode** 中，ONNX 编译器负责所有编排工作：

1. 将 ONNX 模型编译为图 ISA 指令、张量描述符和 DDR 镜像
2. 将程序、描述符和 DDR 镜像加载到 NPU
3. 启动 Graph Pipeline，自主执行整个模型
4. 从 DDR 读取输出

NPU 本身由以下单元组成：

### 控制寄存器（AXI4-Lite）

AXI4-Lite 从机接口暴露配置寄存器，主机通过它们来设置执行参数。包括：

| 寄存器 | 地址 | 描述 |
|----------|---------|-------------|
| `CTRL` | 0x00 | 启动位 + 软复位 |
| `STATUS` | 0x04 | 完成 / 忙 / 错误标志 |
| `UCODE_BASE` | 0x08 | 微码程序在 DDR 中的基地址 |
| `UCODE_LEN` | 0x0C | 微码指令数量 |
| `DDR_BASE_WGT` | 0x14 | 权重在 DDR 中的基地址 |
| `MODEL_HIDDEN` | 0x20 | 隐藏维度 |
| `SEQ_LEN` | 0x2C | 当前序列长度 |
| `EXEC_MODE` | 0x38 | 执行模式：0=LLM，1=Graph |
| `GRAPH_STATUS` | 0x3C | Graph 模式状态（只读） |
| `GRAPH_PC` | 0x40 | Graph 模式程序计数器（只读） |
| `GRAPH_LAST_OP` | 0x44 | Graph 模式最后操作码（只读） |

### 微码控制器（LLM Mode）

LLM 模式下的 NPU 排序大脑。它从 SRAM 中取出 128 位微码指令，译码为各引擎专用命令，并分发到相应的硬件引擎。

**记分板**（Scoreboard）跟踪 6 个引擎中哪些当前处于忙碌状态，确保仅当目标引擎空闲时才分发指令。**Barrier** 指令强制控制器暂停直到所有引擎完成——这在相互依赖的操作之间是必需的（例如，在启动 Softmax 之前等待 GEMM 完成）。

### Graph Pipeline（Graph Mode）

一个 3 级 FSM，串行执行图 ISA 指令：

1. **取指（Fetch）**——从程序 SRAM 顺序读取 128 位指令，检测 `OP_G_END`
2. **译码（Decode）**——组合逻辑译码为 `graph_instr_t` 结构体（操作码、张量 ID、标志、立即数）
3. **分发（Dispatch）**——查找张量描述符，编程引擎（GEMM、DMA）或执行内部循环（逐元素加法、ReLU）

分发 FSM 处理每种操作类型：
- **DMA_LOAD/STORE**——使用描述符中的 DDR 地址、SRAM 地址和长度驱动 DMA Shim
- **GEMM**——使用描述符中的 SRAM 地址和形状编程 `gemm_ctrl`，支持 `TRANSPOSE_B`
- **EW_ADD/MUL/SUB**——内部 3 周期/元素循环：从 SRAM 读取 A、从 SRAM 读取 B、计算并写入
- **RELU**——内部 2 周期/元素循环：从 SRAM 读取，写入 `max(0, val)`
- **SOFTMAX**——使用描述符中的源/目标地址编程 softmax 引擎
- **REDUCE_SUM/MAX/MEAN**——使用轴维度和外部计数编程 reduce 引擎
- **EXP/LOG/SQRT/RSQRT**——编程 math 引擎（逐元素 LUT，5 周期/元素）
- **GATHER**——使用行大小和索引张量编程 gather 引擎
- **SLICE/CONCAT**——使用行几何参数编程 slice 或 concat 引擎
- **AVGPOOL2D**——使用核/步幅和通道维度编程 pooling 引擎

### 分发器（Dispatcher）

与 GPU 中分发器将线程分配到多个核心不同，NPU 的分发器将译码后的指令路由到正确的引擎。每条指令的操作码决定哪个引擎接收任务。在 LLM Mode 中，记分板防止分发冲突，Barrier 指令提供显式同步。在 Graph Mode 中，执行是完全串行化的（每次一个操作）。

## 内存

### 片上 SRAM

tiny-npu 使用两个片上 SRAM Bank 完成所有计算：

**SRAM0（64KB）**——主工作空间。在 LLM Mode 中，它容纳一个 Transformer Block 的全部权重（48KB）加上所有中间激活值（约 14KB）。在 Graph Mode 中，ONNX 编译器使用 bump 分配器为所有张量分配 SRAM0 空间。内存映射经过精心设计，使得权重和激活值能够同时容纳。

在 LLM Mode 中，QKV 权重使用**按头分块布局**：Wq、Wk、Wv 各自存储 4 个连续的 `[64,16]` 每头切片，而不是单个 `[64,64]` 矩阵。这使得微码可以直接按头寻址权重而不需要重塑。

每头注意力缓冲区（Q_H、K_H、V_H、S、P、ATTN_H）仅为 256 字节，**在不同头之间复用**。每个头计算完注意力输出后，`COPY2D` 指令将结果散布到全宽 ATTN 拼接缓冲区的对应列中。

```
SRAM0 内存映射（LLM Mode——一个 Transformer Block，4 头注意力）
======================================================================
0x0000 +-----------+
       |  Wq       |  4096B  4x[64,16]  Query 权重（按头分块）
0x1000 +-----------+
       |  Wk       |  4096B  4x[64,16]  Key 权重（按头分块）
0x2000 +-----------+
       |  Wv       |  4096B  4x[64,16]  Value 权重（按头分块）
0x3000 +-----------+
       |  Wo       |  4096B  [64][64]   输出投影
0x4000 +-----------+
       |  W1       | 16384B  [64][256]  FFN 上投影
0x8000 +-----------+
       |  W2       | 16384B  [256][64]  FFN 下投影
0xC000 +-----------+
       |  X        |  1024B  [16][64]   输入激活值
0xC400 |  LN1_OUT  |  1024B             LayerNorm 输出
0xC800 |  Q_H      |   256B  [16][16]   每头 Query（复用）
0xC900 |  K_H      |   256B  [16][16]   每头 Key（复用）
0xCA00 |  V_H      |   256B  [16][16]   每头 Value（复用）
0xCB00 |  S        |   256B  [16][16]   注意力分数（复用）
0xCC00 |  P        |   256B  [16][16]   Softmax 输出（复用）
0xCD00 |  ATTN_H   |   256B  [16][16]   每头上下文（复用）
0xCE00 |  ATTN     |  1024B  [16][64]   拼接注意力（散布目标）
0xD200 |  WO_OUT   |  1024B             输出投影结果
0xD600 |  X2       |  1024B             第一个残差
0xDA00 |  LN2_OUT  |  1024B             第二个 LayerNorm
0xDE00 |  FFN1     |  4096B  [16][256]  FFN 上投影输出
0xEE00 |  FFN2     |  1024B             FFN 下投影输出
0xF200 |  X_OUT    |  1024B             Block 输出
0xF600 +-----------+
       总计：约 61.5KB（64KB 中已使用）
```

按头分块的 QKV 布局保持总权重大小不变（QKV 共 3 x 4096B = 12KB），同时支持直接按头寻址：头 h 的 Query 权重位于 `Wq + h * 1024`。

在 **Graph Mode** 中，SRAM0 由 ONNX 编译器通过首次适配内存规划器动态分配，复用已释放的缓冲区。SRAM0 多路复用器使用 `rd_en`/`wr_en` 信号（而非 `busy`）进行仲裁，使得 DMA 在 GEMM 计算阶段（GEMM 引擎忙碌但不读写 SRAM 时）能够访问 SRAM。优先级顺序：`ew > gemm > softmax > reduce > math > gather > slice > concat > avgpool > maxpool > pad > resize > cast > testbench`。

**SRAM1（8KB）**——辅助存储，用于 LayerNorm beta 参数和残差连接（仅限 LLM Mode）。与 SRAM0 分离，因为 Vec Engine 需要同时从 SRAM0 和 SRAM1 读取以完成残差加法。

### 外部内存（DDR）

**LLM Mode**：所有层的权重存储在外部 DDR 内存中，通过 DMA 每次加载一个 Block。权重文件（`weights.bin`）约 226KB。

| 区域 | 偏移 | 大小 | 描述 |
|---------|--------|------|-------------|
| WTE | 0 | 16KB | Token 嵌入表 [256][64] |
| WPE | 16384 | 1KB | 位置嵌入表 [16][64] |
| Block 0 | 17408 | 48KB | 第 0 层权重（LN beta + 6 个矩阵） |
| Block 1 | 66688 | 48KB | 第 1 层权重 |
| Block 2 | 115968 | 48KB | 第 2 层权重 |
| Block 3 | 165248 | 48KB | 第 3 层权重 |
| LN_F beta | 214528 | 64B | 最终 LayerNorm beta |
| LM head | 214592 | 16KB | 语言模型头 [256][64] |

**Graph Mode**：ONNX 编译器将所有数据打包到单个 `ddr_image.bin` 中：

| 区域 | 基地址 | 最大大小 | 描述 |
|--------|-------------|----------|-------------|
| Program | 0x00100000 | 64KB | 图 ISA 指令 |
| Descriptors | 0x00200000 | 8KB | 张量描述符表（256 x 32B） |
| Data | 0x00300000 | 1MB | 量化权重、偏置、im2col |
| IO | 0x00400000 | 64KB | 模型输入/输出张量 |
| Scratch | 0x00500000 | - | 暂存空间 |

## 引擎

每个引擎都是一个针对某一类操作优化的专用硬件单元。所有引擎共享对 SRAM0/SRAM1 的访问，并向记分板（LLM Mode）或图分发 FSM（Graph Mode）报告完成状态。

### GEMM 引擎（引擎 0）

核心计算单元。一个 **16x16 权重驻留脉动阵列**（可参数化为 24x24），每个处理单元配备**双 MAC 单元**，同时支持 INT8 和 FP16 数据类型。

```
权重驻留脉动阵列（16x16，双 MAC）
====================================================

  激活值向下流动（每周期一行）
         |     |     |     |           |
         v     v     v     v           v
       +-----+-----+-----+-----   +-----+
  -->  | MAC | MAC | MAC | MAC ... | MAC |  --> 部分和向右流动
       +-----+-----+-----+-----   +-----+
  -->  | MAC | MAC | MAC | MAC ... | MAC |  -->
       +-----+-----+-----+-----   +-----+
  -->  | MAC | MAC | MAC | MAC ... | MAC |  -->
       +-----+-----+-----+-----   +-----+
         :     :     :     :           :
       +-----+-----+-----+-----   +-----+
  -->  | MAC | MAC | MAC | MAC ... | MAC |  -->  输出
       +-----+-----+-----+-----   +-----+

  每个 PE 包含：mac_int8 + mac_fp16，由 dtype_fp16 信号选择
  INT8 模式：每周期 256 次 INT8 乘法，INT32 累加
  FP16 模式：每周期 256 次 FP16 乘法，FP32 累加 -> FP16 输出
```

对于大于 16x16 的矩阵，**GEMM 控制器**自动分块计算。一个 `[16][64] * [64][256]` 的 GEMM 被分解为 `(1)(4)(16) = 64` 个 16x16 的分块，部分和沿 K 维度累加。

累加完成后，**后处理单元**应用反量化：`result_i8 = clamp(round((acc * scale) >> shift))`。这使得所有中间激活值保持在 INT8 格式，最小化 SRAM 带宽需求。

在 Graph Mode 中，图分发 FSM 直接使用描述符中的 SRAM 地址和形状编程 `gemm_ctrl`。`TRANSPOSE_B` 标志支持以 `[N, K]` 布局存储的权重矩阵。

### Softmax 引擎（引擎 1）

3 遍定点 softmax：

1. **第 1 遍——最大值**：找到行中的最大值（用于数值稳定性）
2. **第 2 遍——Exp + 求和**：使用 256 条目 LUT 计算 `exp(x - max)`，累加求和
3. **第 3 遍——归一化**：使用倒数 LUT 将每个 exp 值乘以 `1/sum`

支持可选的 **causal mask** 标志，为自回归注意力屏蔽未来位置。

### LayerNorm 引擎（引擎 2）

两遍层归一化：

1. **第 1 遍**：使用专用 `mean_var_engine` 沿隐藏维度计算均值和方差
2. **第 2 遍**：归一化每个元素：`(x - mean) * rsqrt(var + eps) + beta`，使用逆平方根 LUT

beta（偏置）参数从 SRAM1 读取，输入从 SRAM0 读取，实现同时访问。

### GELU 引擎（引擎 3）

GELU 激活函数通过 256 条目查找表近似计算，将 INT8 输入映射到 INT8 输出。逐元素应用于 FFN 中间激活值。

### Vec 引擎（引擎 4）

通用向量单元，用于逐元素操作和数据搬移：

- **VEC_ADD**——饱和 INT8 加法（用于残差连接：`x + sublayer_output`）
- **VEC_MUL**——逐元素乘法
- **VEC_SCALE_SHIFT**——缩放和平移
- **VEC_CLAMP**——范围截断
- **VEC_COPY2D**——SRAM0 内的 2D 跨步散布/收集。用于将每头注意力输出（`[S,16]`，步幅 16）散布到拼接注意力缓冲区（`[S,64]`，步幅 64）。M 字段设置行数，K 设置源步幅，imm 设置目标步幅。

### DMA 引擎（引擎 5）

通过 AXI4 突发传输在外部 DDR 内存和片上 SRAM 之间传输数据。DMA 引擎支持读（DDR->SRAM）和写（SRAM->DDR）两个方向，具有可配置的突发长度。

在仿真中，DMA 传输由 C++ 软件 Shim 拦截，建模 DDR 内存，无需实际的 AXI 互连。

# 执行模式

## LLM 模式

LLM Mode 是原始执行路径，专为 Transformer 模型推理设计。主机 CPU 生成微码程序，编排 4 层 Transformer 的多头注意力、FFN、LayerNorm 和残差连接。支持的模型：

| 模型 | 架构 | 特殊特性 |
|-------|-------------|-----------------|
| GPT-2 | LayerNorm, MHA, GELU FFN | 标准 Transformer |
| LLaMA (MicroLlama) | RMSNorm, GQA, RoPE, SwiGLU | 分组查询注意力，旋转位置编码 |
| Mistral-300M | 同 LLaMA | 相同的张量命名 |
| Qwen2-0.5B | 同 LLaMA + QKV bias | 权重绑定，通过 VEC_ADD 应用 bias |

所有模型使用 INT8 量化，与 C++ 黄金模型相比产生**比特精确**的 logits。

## Graph 模式（ONNX）

Graph Mode 是新的执行路径，运行编译后的 ONNX 模型。与手工编写微码不同，**ONNX 编译器**自动将模型图降低（lower）为带有张量描述符的图 ISA 指令序列。

Graph Pipeline 流程：
1. 从专用程序 SRAM 中取出 128 位图 ISA 指令
2. 译码为操作码 + 张量 ID
3. 从 256 条目的表中查找张量描述符（DDR 地址、SRAM 地址、形状、大小）
4. 分发到 9 个硬件引擎之一，或执行内联逐元素循环

支持的 ONNX 操作：

| ONNX 算子 | 图 ISA 降低方式 |
|---------|-------------------|
| `Gemm` | DMA_LOAD 权重 + 输入，GEMM，EW_ADD bias |
| `Relu` | RELU（原地 2 周期/元素循环） |
| `Conv` | im2col（在 DDR 中预物化）+ GEMM + EW_ADD bias |
| `Reshape` / `Flatten` | SRAM 别名（无硬件操作） |
| `Softmax` | SOFTMAX 引擎 |
| `ReduceSum` / `ReduceMax` / `ReduceMean` | REDUCE 引擎（INT32 累加器） |
| `Exp` / `Log` / `Sqrt` | MATH 引擎（256 条目 LUT，5 周期/元素） |
| `Gather` | GATHER 引擎（轴-0 行拷贝，带边界检查） |
| `Slice` | SLICE 引擎（物化 N-D 切片） |
| `Concat` | CONCAT 引擎（最后一维交织） |
| `Add` / `Sub` / `Mul` | EW_ADD / EW_SUB / EW_MUL（内联 3 周期/元素循环） |
| `BatchNormalization` | 编译器降低为 EW_MUL + EW_ADD（预计算 scale/offset） |
| `AveragePool` | AVGPOOL2D 引擎（滑动窗口，INT32 累加器） |
| `MaxPool` | MAXPOOL2D 引擎（滑动窗口最大值） |
| `Pad` | PAD 引擎（NCHW 张量的常数-0 填充） |
| `Resize`（最近邻） | RESIZE_NEAREST 引擎（最近邻上采样） |
| `Cast` | CAST 引擎（INT8 <-> FP16 转换，编译器自动插入） |
| `Clip` | 编译器降低为 EW_MAX + EW_MIN 序列 |

已验证的模型：
- **MLP**：`[1,32] -> Gemm -> ReLU -> Gemm -> [1,8]`（精确字节匹配）
- **CNN**：`[1,1,8,8] -> Conv(3x3,4 filters) -> ReLU -> Flatten -> Gemm -> [1,4]`（精确字节匹配）
- **Reduce**：`[1,8,4] -> ReduceSum(axis=2) -> ReduceMax(axis=1) -> [1]`（精确字节匹配）
- **Math**：`[1,16] -> Exp -> Log -> Sqrt -> [1,16]`（精确字节匹配）
- **Gather**：`[4,8] + indices -> Gather(axis=0) -> [2,8]`（精确字节匹配）
- **Slice+Concat**：`[1,8] -> Slice -> [1,4]`，然后 Concat -> `[1,12]`（精确字节匹配）
- **BatchNorm+Pool**：`[1,4,6,6] -> BN -> ReLU -> AvgPool(2x2) -> [1,4,3,3]`（精确字节匹配）
- **Overlap Perf**：`[1,64] -> Gemm(64,64) -> ReLU -> Gemm(64,64) -> ReLU -> Gemm(64,32) -> [1,32]`，大型分块 GEMM（精确字节匹配，异步分发带性能计数器）
- **FP16 Smoke**：`[1,16] -> Gemm(FP16) -> ReLU -> Gemm(FP16) -> [1,4]`（精确字节匹配）
- **混合精度 CNN**：`[1,2,8,8] -> Conv(INT8) -> ReLU -> MaxPool(2x2) -> [1,4,4,4]`，带 dtype 转换（精确字节匹配）
- **Fuzz**：50 个随机生成的图（5-15 个节点，随机形状）——所有支持的操作全部通过
- **Stress**：56 节点深度图，测试所有引擎类型（精确字节匹配）

# LLM 模式 ISA

tiny-npu 的 LLM Mode 实现了一套 128 位定长微码 ISA。每条指令具有相同的大小和格式，简化了硬件译码器，代价是牺牲了一些编码效率。

```
128 位微码指令格式
======================================

  127        112 111         96 95          80 79          64
  +-----------+--------------+--------------+--------------+
  |    imm    |      K       |      N       |      M       |
  | (16 bits) |  (16 bits)   |  (16 bits)   |  (16 bits)   |
  +-----------+--------------+--------------+--------------+

  63          48 47          32 31          16 15    8 7    0
  +-----------+--------------+--------------+-------+------+
  |   src1    |    src0      |     dst      | flags |opcode|
  | (16 bits) |  (16 bits)   |  (16 bits)   |(8 bit)|(8bit)|
  +-----------+--------------+--------------+-------+------+
```

各字段根据操作码有不同的用途：

| 字段 | GEMM | Softmax/LN/GELU | VEC | DMA | KV_APPEND/READ |
|-------|------|-----------------|-----|-----|----------------|
| `dst` | 输出地址 | 输出地址 | 输出地址 | SRAM 地址 | SRAM 地址 |
| `src0` | 激活值地址 | 输入地址 | 输入 A 地址 | DDR 地址 | Cache 地址 |
| `src1` | 权重地址 | Beta（SRAM1） | 输入 B 地址 | - | - |
| `M` | 行数 | 行数 | 行数 / COPY2D 行数 | 字节数 | 层 ID |
| `N` | 列数 | 隐藏维度 | 长度 / COPY2D 列数 | - | 向量长度 |
| `K` | 内维度 | - | COPY2D 源步幅 | - | 时间位置 |
| `imm` | scale\|shift | - | COPY2D 目标步幅 | - | 头 ID |
| `flags` | transpose, requant | causal mask | 子操作（bit2=COPY2D） | 方向 | is_v（bit0） |

### 操作码

| 码 | 助记符 | 引擎 | 描述 |
|------|----------|--------|-------------|
| 0 | `NOP` | - | 无操作 |
| 1 | `DMA_LOAD` | DMA | 从 DDR 复制数据到 SRAM |
| 2 | `DMA_STORE` | DMA | 从 SRAM 存储数据到 DDR |
| 3 | `GEMM` | GEMM | 通过脉动阵列进行矩阵乘法 |
| 4 | `VEC` | Vec | 向量逐元素操作 |
| 5 | `SOFTMAX` | Softmax | 行方向 softmax，可选 causal mask |
| 6 | `LAYERNORM` | LayerNorm | 带可学习 beta 的层归一化 |
| 7 | `GELU` | GELU | 通过 LUT 计算 GELU 激活 |
| 8 | `KV_APPEND` | DMA* | 将 K 或 V 向量写入 KV cache |
| 9 | `KV_READ` | DMA* | 将缓存的 K/V 向量读入 SRAM |
| 10 | `BARRIER` | 全部 | 等待所有引擎完成 |
| 255 | `END` | - | 程序结束 |

*KV 指令与 DMA 共享记分板槽位，互斥访问。

### GEMM 标志

| 位 | 名称 | 描述 |
|-----|------|-------------|
| 0 | `TRANSPOSE_B` | 乘法前转置权重矩阵 |
| 1 | `BIAS_EN` | 乘法后加上偏置向量 |
| 2 | `REQUANT` | 应用反量化：`clamp((acc * scale + round) >> shift)` |
| 3 | `RELU` | 反量化后应用 ReLU |
| 4 | `CAUSAL_MASK` | 应用因果（下三角）掩码 |
| 5 | `ACCUMULATE` | 与输出缓冲区中已有值累加 |

# LLM 模式执行

### 微码控制器

微码控制器遵循简单的 3 级流水线：

```
  取指（FETCH） ------> 译码（DECODE） ------> 分发（DISPATCH）
  从 SRAM 中读取       提取操作码、标志、     检查记分板，
  PC 处的 128 位指令   地址、维度             若引擎空闲则分发
       |                                      |
       +------<--- PC++（或暂停） ---<--------+
```

控制器在以下情况暂停（保持 PC 不变）：
- 目标引擎的记分板槽位处于忙碌状态
- 遇到 `BARRIER` 指令且仍有引擎在运行

当引擎完成其操作时，发出 `done` 脉冲信号，清除其记分板槽位，允许下一条针对该引擎的指令分发。

### Transformer Block

以下是执行一个带 4 头注意力的 GPT-2 Transformer Block 的完整微码程序。这是 tiny-npu 运行的实际指令序列：

```asm
; =============================================
; GPT-2 Transformer Block 微码（4 头）
; 输入：X[S, 64] 位于 SRAM0 @ 0xC000
; 输出：X_OUT[S, 64] 位于 SRAM0 @ 0xF200
; =============================================

; --- Pre-Attention LayerNorm ---
LAYERNORM  dst=0xC400  src0=0xC000  src1=0x0000   M=S  N=64       ; LN1(X) -> LN1_OUT

BARRIER

; --- 多头注意力（4 头，顺序执行） ---
; 每头：QKV 投影 -> 分数 -> softmax -> 上下文 -> 散布
; 每头缓冲区（Q_H, K_H, V_H, S, P, ATTN_H）在每次迭代中复用

; Head 0：Wq_h0 @ 0x0000, Wk_h0 @ 0x1000, Wv_h0 @ 0x2000
GEMM       dst=0xC800  src0=0xC400  src1=0x0000   M=S  N=16 K=64  ; LN1 * Wq_h0 -> Q_H
BARRIER
GEMM       dst=0xC900  src0=0xC400  src1=0x1000   M=S  N=16 K=64  ; LN1 * Wk_h0 -> K_H
BARRIER
GEMM       dst=0xCA00  src0=0xC400  src1=0x2000   M=S  N=16 K=64  ; LN1 * Wv_h0 -> V_H
BARRIER
GEMM       dst=0xCB00  src0=0xC800  src1=0xC900   M=S  N=S  K=16  ; Q_H * K_H^T -> S
           flags=TRANSPOSE_B  imm=0x0701                            ; K=16 时 shift=7
BARRIER
SOFTMAX    dst=0xCC00  src0=0xCB00                 M=S  N=S         ; softmax(S) -> P
           flags=CAUSAL_MASK
BARRIER
GEMM       dst=0xCD00  src0=0xCC00  src1=0xCA00   M=S  N=16 K=S   ; P * V_H -> ATTN_H
           imm=0x0701                                                ; K=S 时 shift=7
BARRIER
VEC        dst=0xCE00  src0=0xCD00  M=S  K=16  imm=64              ; COPY2D：散布 ATTN_H
           flags=VEC_COPY2D  N=16                                    ; -> ATTN[:, 0:16]

BARRIER

; Head 1：Wq_h1 @ 0x0400, Wk_h1 @ 0x1400, Wv_h1 @ 0x2400
;   （相同模式，COPY2D 散布目标基址 = ATTN+16）
; Head 2：Wq_h2 @ 0x0800, Wk_h2 @ 0x1800, Wv_h2 @ 0x2800
; Head 3：Wq_h3 @ 0x0C00, Wk_h3 @ 0x1C00, Wv_h3 @ 0x2C00

; ...（头 1-3 遵循相同模式，权重/散布地址偏移不同） ...

; --- 输出投影 ---
GEMM       dst=0xD200  src0=0xCE00  src1=0x3000   M=S  N=64 K=64  ; ATTN * Wo -> WO_OUT

BARRIER

; --- 第一个残差加法 ---
VEC        dst=0xD600  src0=0xD200  src1=0x0100   M=S  N=64        ; WO_OUT + X -> X2
           flags=VEC_ADD                                             ; （X 来自 SRAM1 残差）

BARRIER

; --- Pre-FFN LayerNorm ---
LAYERNORM  dst=0xDA00  src0=0xD600  src1=0x0040   M=S  N=64       ; LN2(X2) -> LN2_OUT

BARRIER

; --- FFN 上投影 ---
GEMM       dst=0xDE00  src0=0xDA00  src1=0x4000   M=S  N=256 K=64  ; LN2_OUT * W1 -> FFN1

BARRIER

; --- GELU 激活 ---
GELU       dst=0xDE00  src0=0xDE00                 M=S  N=256       ; gelu(FFN1) -> FFN1
                                                                     ; （原地）

BARRIER

; --- FFN 下投影 ---
GEMM       dst=0xEE00  src0=0xDE00  src1=0x8000   M=S  N=64  K=256 ; FFN1 * W2 -> FFN2

BARRIER

; --- 第二个残差加法 ---
VEC        dst=0xF200  src0=0xEE00  src1=0x0100   M=S  N=64        ; FFN2 + X2 -> X_OUT
           flags=VEC_ADD

END
```

该序列执行 23 次 GEMM 操作（每头 5 次 x 4 + Wo + FFN1 + FFN2）、2 次 LayerNorm、4 次 Softmax、1 次 GELU、4 次 COPY2D 散布和 2 次残差加法（共约 113 条指令）。C++ 测试平台根据当前序列长度和模型维度程序化地生成此微码，并将其送入 RTL。

### KV-Cache 解码

在标准的自回归生成中，每个新 token 都需要对整个序列重新计算注意力。对于长度为 S 的序列，每步需要 O(S^2) 的计算量。

KV-Cache 将推理分为两个阶段：

**Prefill 阶段**（对初始提示词执行一次）：
```
对每一层：
  1. 运行完整的 Transformer Block，4 头注意力（同上）
  2. 计算每个头的 K_H 和 V_H 后，执行 KV_APPEND：
     For h = 0..3:
       KV_APPEND  src=K_H  M=layer  K=0  N=16  imm=h  ; 缓存 K_h[0..S-1]
       KV_APPEND  src=V_H  M=layer  K=0  N=16  imm=h  ; 缓存 V_h[0..S-1]
```

**Decode 阶段**（对每个新 token 运行）：
```
对每一层：
  For h = 0..3:
    1. 仅对新 token 计算 Q_H、K_H、V_H（M=1, N=16）
    2. 将新的 K_H、V_H 追加到每头缓存：
       KV_APPEND  src=K_H  M=layer  K=T  N=16  imm=h  ; 缓存 K_h[T]
       KV_APPEND  src=V_H  M=layer  K=T  N=16  imm=h  ; 缓存 V_h[T]
    3. 读取该头的所有缓存 K_H、V_H 向量：
       KV_READ    dst=K_cache  M=layer  K=T+1  N=16  imm=h  ; 读取 K_h[0..T]
       KV_READ    dst=V_cache  M=layer  K=T+1  N=16  imm=h  ; 读取 V_h[0..T]
    4. 计算注意力：Q_H[1,16] * K_cache[T+1,16]^T -> S[1,T+1]
    5. Softmax、上下文、COPY2D 散布到 ATTN 拼接缓冲区
  输出投影、残差、LN2、FFN（均以 M=1 运行）
```

Decode 阶段每步计算 O(S) 而非 O(S^2)，带来显著加速：

| 模式 | NPU 周期 | 加速比 |
|------|-----------|---------|
| 完全重计算 | 9,811,450 | 1.0x |
| KV-cache | 5,453,250 | **1.8x** |

*（以 5 个提示词 token + 10 个生成 token 测量）*

两种模式在每一步产生**比特精确一致的 logits**——KV cache 是纯性能优化，不影响精度。

在 tiny-npu 中，KV cache 完全由硬件实现。一个专用的 **KV cache 控制器**（`kv_ctrl.sv`）桥接 8 位 SRAM0 接口和 128 位 `kv_cache_bank.sv` 存储模块。当微码译码器分发 `KV_APPEND` 或 `KV_READ` 指令时，控制器 FSM 自主地在 SRAM0 和缓存 bank 之间传输数据——追加时将字节打包为 128 位向量，读取时将向量解包为字节。该控制器与 DMA 共享记分板槽位（引擎 5），具有互斥保护，并使用单向量读取以避免对窄 SRAM0 端口产生背压。

# Graph 模式 ISA

Graph Mode 使用独立的 128 位指令格式，针对张量操作优化，采用 8 位张量 ID（引用张量描述符表中的条目）：

```
128 位图 ISA 指令格式
======================================

  127             96 95              64 63     48 47   40 39   32
  +----------------+------------------+---------+------+------+
  |     imm2       |       imm1       |  imm0   | src2 | src1 |
  |   (32 bits)    |    (32 bits)     |(16 bits)|(8bit)|(8bit)|
  +----------------+------------------+---------+------+------+

  31   24 23   16 15    8 7       0
  +------+------+-------+---------+
  | src0 |  dst | flags | opcode  |
  |(8bit)|(8bit)|(8 bit)| (8 bit) |
  +------+------+-------+---------+
```

### 图操作码

| 码 | 助记符 | 引擎 | 描述 |
|------|----------|--------|-------------|
| 0x00 | `OP_G_END` | - | 程序结束（零值 = END，安全设计） |
| 0x01 | `OP_G_BARRIER` | - | 串行模式下的空操作 |
| 0x10 | `OP_G_DMA_LOAD` | DMA | 从 DDR 加载张量到 SRAM（src0 = 张量 ID） |
| 0x11 | `OP_G_DMA_STORE` | DMA | 从 SRAM 存储张量到 DDR（src0 = 张量 ID） |
| 0x12 | `OP_G_DMA_STRIDED` | DMA | 跨步 DMA（用于 im2col 模式） |
| 0x20 | `OP_G_GEMM` | GEMM | 矩阵乘法（src0=A, src1=B, dst=C 张量 ID） |
| 0x30 | `OP_G_EW_ADD` | 内联 | 带饱和的逐元素加法 |
| 0x31 | `OP_G_EW_MUL` | 内联 | 逐元素乘法（Q7 定点） |
| 0x32 | `OP_G_EW_SUB` | 内联 | 带饱和的逐元素减法 |
| 0x38 | `OP_G_RELU` | 内联 | ReLU 激活（支持原地） |
| 0x40 | `OP_G_SOFTMAX` | Softmax | 通过 softmax 引擎进行 Softmax |
| 0x50 | `OP_G_REDUCE_SUM` | Reduce | 沿轴求和归约 |
| 0x51 | `OP_G_REDUCE_MAX` | Reduce | 沿轴最大值归约 |
| 0x52 | `OP_G_REDUCE_MEAN` | Reduce | 沿轴均值归约 |
| 0x58 | `OP_G_EXP` | Math | 通过 256 条目 LUT 逐元素 exp |
| 0x59 | `OP_G_LOG` | Math | 通过 256 条目 LUT 逐元素 log |
| 0x5A | `OP_G_SQRT` | Math | 通过 256 条目 LUT 逐元素 sqrt |
| 0x5B | `OP_G_RSQRT` | Math | 通过 256 条目 LUT 逐元素 rsqrt |
| 0x60 | `OP_G_GATHER` | Gather | 轴-0 收集（按索引行拷贝） |
| 0x68 | `OP_G_SLICE` | Slice | 物化 N-D 切片 |
| 0x69 | `OP_G_CONCAT` | Concat | 最后维度拼接 |
| 0x70 | `OP_G_AVGPOOL2D` | AvgPool | 2D 平均池化（滑动窗口） |
| 0x71 | `OP_G_MAXPOOL2D` | MaxPool | 2D 最大池化（滑动窗口） |
| 0x72 | `OP_G_RESIZE_NEAREST` | Resize | 最近邻上采样 |
| 0x78 | `OP_G_PREFETCH` | DMA | 尽力而为的 DMA 预取提示 |
| 0x7A | `OP_G_CAST` | Cast | INT8 <-> FP16 dtype 转换 |

### GEMM 标志（Graph Mode）

| 位 | 名称 | 描述 |
|-----|------|-------------|
| 0 | `TRANSPOSE_B` | 权重以 [N,K] 存储，乘法时转置 |
| 2 | `REQUANT` | 应用反量化：imm0 编码 scale（低字节）和 shift（高字节） |

# Graph 模式执行

## Graph Pipeline

Graph Pipeline 是 3 模块层次结构：

```
  graph_top
  +-- graph_fetch     从程序 SRAM 顺序取指
  +-- graph_decode    组合逻辑 128 位 -> graph_instr_t 译码
  +-- graph_dispatch  主 FSM：描述符查找 -> 引擎控制 -> EW 循环
```

分发 FSM 对每条指令遵循以下流程：

```
GD_IDLE -> GD_FETCH_WAIT -> GD_DECODE -> GD_TDESC0 -> GD_TDESC1 -> GD_TDESC2
  -> GD_EXEC_xxx -> (GD_WAIT_DONE 或 EW 循环) -> GD_NEXT -> GD_FETCH_WAIT ...
  -> GD_DONE（遇到 OP_G_END 时）
```

花费三个周期从组合逻辑张量表中查找张量描述符（src0、src1、dst）。然后 FSM 根据操作码分支：

- **DMA**：使用描述符中的地址/长度驱动 DMA Shim，等待 `dma_done`
- **GEMM**：使用描述符中的 SRAM 地址和 M/N/K 编程 `gemm_ctrl`，等待 `gm_done`
- **EW_ADD/MUL/SUB**：对每个元素运行内部 3 状态循环（RD_A -> RD_B -> COMPUTE）
- **RELU**：对每个元素运行内部 2 状态循环（RD -> WR）
- **SOFTMAX**：编程 softmax 引擎，等待 `sm_done`
- **REDUCE**：使用 `reduce_dim`（来自 `imm0`）和 `outer_count`（来自 `imm1`）编程 reduce 引擎，等待 `re_done`
- **MATH（EXP/LOG/SQRT/RSQRT）**：使用操作码和长度编程 math 引擎，等待 `me_done`
- **GATHER**：使用源数据/索引/目标地址和行几何参数编程 gather 引擎，等待 `ga_done`
- **SLICE**：使用源/目标行长度和起始偏移编程 slice 引擎，等待 `sl_done`
- **CONCAT**：使用两个源基址和行长度编程 concat 引擎，等待 `ct_done`
- **AVGPOOL2D**：使用 C/H/W 和核/步幅参数编程 pooling 引擎，等待 `ap_done`
- **MAXPOOL2D**：类似 AvgPool 编程 max pooling 引擎，等待 `mp_done`
- **PAD**：使用 C/H/W 和填充量编程 pad 引擎，等待 `pd_done`
- **RESIZE_NEAREST**：使用输入/输出维度编程 resize 引擎，等待 `rn_done`
- **CAST**：使用源/目标 dtype 和长度编程 cast 引擎，等待 `ca_done`

分发器通过 `scheduler_mode` 支持两种调度模式：
- **SERIAL**（模式 0）：每次执行一条指令（完全串行化，安全的默认值）
- **OVERLAP**（模式 1）：带张量记分板的异步分发——当张量依赖满足时，允许 DMA 与一个计算引擎并发运行

硬件性能计数器跟踪每个引擎类型花费的周期，以及 `perf_overlap_cycles`（DMA+GEMM 并发）和 `perf_stall_cycles`（分发器因依赖阻塞）。可配置的超时（默认每操作 1M 周期）在任何引擎挂起时触发 `GERR_TIMEOUT`。

错误检测在遇到非法操作码、GEMM 形状不匹配或引擎超时时暂停 FSM。

## 张量描述符表

一个 256 条目的寄存器阵列，每个条目 256 位（32 字节）：

```
张量描述符（256 位 = 32 字节）
=======================================
Bits [31:0]     ddr_addr     DDR 字节地址
Bits [47:32]    sram_addr    SRAM0 字节地址
Bits [63:48]    size_bytes   张量总大小（字节）
Bits [79:64]    shape0       维度 0（例如 M 或 batch）
Bits [95:80]    shape1       维度 1（例如 N 或通道数）
Bits [111:96]   shape2       维度 2
Bits [127:112]  shape3       维度 3
Bits [135:128]  rank         维度数量
Bits [143:136]  dtype        数据类型（0 = INT8）
Bits [151:144]  flags        张量标志
Bits [255:152]  reserved     填充
```

描述符表支持 3 路同时组合逻辑读取（用于 src0、src1、dst）和 1 路时钟写入（用于从测试平台/主机加载描述符）。

## ONNX 编译器

ONNX 编译器（`python/onnx_compiler/compile.py`）将 ONNX 模型转换为 NPU 可用的工件：

```
  ONNX 模型 (.onnx)
        |
   形状推断
        |
   INT8 量化（逐张量对称量化）
        |
   DDR 分配（64B 对齐，权重 + 偏置 + im2col）
        |
   SRAM0 分配（带首次适配复用的内存规划器）
        |
   张量描述符表（256 条目 x 32B）
        |
   算子降低（Gemm, Conv, Reduce, Math, Gather, Slice, Concat, BN, Pool, ...）
        |
   黄金计算（INT8 配 INT32 累加，精确匹配 RTL）
        |
   输出：program.bin, tdesc.bin, ddr_image.bin, golden.bin, manifest.json
```

关键编译器决策：
- **反量化**：`shift = ceil(log2(K))`，`scale = 1`。舍入方式：`(acc + (1 << (shift-1))) >> shift`
- **偏置处理**：偏置在反量化*之后*通过单独的 `EW_ADD` 指令加上（与 RTL 流水线顺序匹配）
- **Conv 降低**：im2col 由编译器在 DDR 中预物化，然后加载到 SRAM 并通过 GEMM 进行乘法
- **BatchNorm 降低**：预计算 `scale/sqrt(var+eps)` 和 `bias - mean*multiplier`，然后发出 EW_MUL + EW_ADD（无需新增 RTL）
- **Clip 降低**：发出 EW_MAX(x, min) 然后 EW_MIN(result, max) 序列
- **MaxPool/Pad/Resize 降低**：直接 1:1 映射到专用引擎操作码
- **dtype 传播**：通过图推断张量 dtype（GEMM 输出使用 INT8，Softmax/LayerNorm 内部使用 FP16）
- **Cast 插入**：当生产者 dtype ≠ 消费者期望 dtype 时自动插入 OP_G_CAST 指令
- **内存规划器**：首次适配分配器，带活跃性分析。张量在最后一次使用后被释放，内存被回收用于后续分配。原地操作（如 ReLU）将分配从输入转移到输出，以防过早复用。`--no-reuse` 标志可禁用复用以便调试。
- **SRAM 跟踪**：编译器跟踪哪些张量在 SRAM 中处于"活跃"状态，以避免冗余的 DMA 加载

# 推理演示

tiny-npu 运行的是真实的 GPT-2 推理，而非示例玩具。以下是端到端的流程：

### 模型配置

| 参数 | 值 | 说明 |
|-----------|-------|-------|
| 隐藏维度 | 64 | GPT-2 768 维的前 64 维 |
| 层数 | 4 | 12 层的前 4 层 |
| 注意力头数 | 4 | 4 头 x 16 head_dim = 64 hidden |
| 头维度 | 16 | 头顺序处理，缓冲区复用 |
| FFN 维度 | 256 | 4x hidden |
| 词汇表大小 | 256 | 字节级（GPT-2 前 256 个 token） |
| 最大序列长度 | 16 | 含所有权重可容纳于 64KB SRAM |
| 量化 | INT8 | 逐张量对称量化，shift=9（K=64），shift=7（K=16） |

### LLaMA 模型配置

| 参数 | 值 | 说明 |
|-----------|-------|-------|
| 隐藏维度 | 64 | MicroLlama 1024 维的前 64 维 |
| 层数 | 4 | MicroLlama 22 层的前 4 层 |
| Q 注意力头数 | 4 | 4 头 x 16 head_dim = 64 hidden |
| KV 注意力头数 | 2 | 分组查询注意力（GQA ratio = 2） |
| 头维度 | 16 | 带 RoPE 位置编码 |
| FFN 维度 | 128 | SwiGLU（gate + up + down 投影） |
| 词汇表大小 | 256 | 字节级（LLaMA 前 256 个 token） |
| 最大序列长度 | 16 | 含所有权重可容纳于 64KB SRAM |
| 量化 | INT8 | 逐张量对称量化，shift=2（K=64），shift=7（K=16），shift=2（K=128） |

### Qwen2 模型配置

| 参数 | 值 | 说明 |
|-----------|-------|-------|
| 隐藏维度 | 64 | Qwen2-0.5B 896 维的前 64 维 |
| 层数 | 4 | Qwen2-0.5B 24 层的前 4 层 |
| Q 注意力头数 | 4 | 4 头 x 16 head_dim = 64 hidden |
| KV 注意力头数 | 2 | 分组查询注意力（GQA ratio = 2） |
| 头维度 | 16 | 带 RoPE 位置编码 |
| FFN 维度 | 128 | SwiGLU（gate + up + down 投影） |
| 词汇表大小 | 256 | 字节级（Qwen2 前 256 个 token） |
| QKV bias | 是 | 在每次 Q/K/V GEMM 后通过 VEC_ADD 应用 |
| 权重绑定（Tied embeddings） | 是 | lm_head 复用 embed_tokens 权重 |
| 量化 | INT8 | 与 LLaMA 相同 |

Qwen2 使用与 LLaMA 相同的流水线（RMSNorm、RoPE、GQA、SwiGLU），外加两项补充：每次 Q/K/V 投影后通过 `VEC_ADD` 指令添加 **QKV bias** 向量，以及语言模型头复用 token 嵌入权重的**权重绑定**。bias 支持无需修改 RTL——现有 `VEC_ADD` 引擎通过在 SRAM1 中复制 bias 向量来处理。

#### LLaMA 专用硬件

LLaMA 流水线在 GPT-2 基础上新增了三个引擎：

- **RMSNorm 引擎**——两遍 RMSNorm：第 1 遍使用带符号平方累加 sum(x^2)，并通过 rsqrt LUT 计算 inv_rms。第 2 遍应用融合的 `(x * gamma) * inv_rms >> 16` 以保持完整动态范围。
- **RoPE 引擎**——应用于 Q 和 K 投影的旋转位置编码。使用 Q1.7 格式的预计算 sin/cos 表。在每头维度内对元素对进行操作。
- **SiLU 引擎**——通过 256 条目 LUT 计算 SiLU（Swish）激活，用于 SwiGLU FFN 的 gate 路径。

### 流水线

```
  HuggingFace GPT-2         Python 量化器           NPU 硬件
  ================         ================         =============
  FP32 权重        ---->   INT8 weights.bin  ---->   通过 DMA 加载
  （124M 参数）             （226KB 子集）             到 SRAM0
                                |
                           黄金推理          ---->   比对 logits
                           （Python 参考）            （必须比特精确）
```

1. **导出**——从 HuggingFace 下载真实的 GPT-2 权重，按模型维度切片
2. **量化**——逐张量对称 INT8 量化，打包为 `weights.bin`
3. **黄金模型**——运行 Python 参考推理以生成期望的 token 序列
4. **NPU 仿真**——使用相同的权重和提示词运行 Verilator RTL 仿真
5. **验证**——将 NPU logits 与黄金模型对比（比特精确，max_err=0）
6. **解码**——将生成的 token 转换回文本

### 验证策略

所有验证使用**跟随实际**（follow-actual）的黄金模型对比。我们不是在每一层将 NPU 输出与预计算的黄金值对比（这会累积舍入差异），而是：

1. 让 NPU 自主计算所有 Transformer Block
2. 从 SRAM 读取 NPU 的实际输出
3. 将该实际输出送入 C++ 黄金模型进行最终的 LN + lm_head GEMM
4. 将 NPU 的 logits 与该黄金模型对比——必须**比特精确**（max_err=0）

这种方法容忍 C++ 和 RTL 之间约 1-2 个值的微小 LayerNorm 舍入差异，同时证明每个 GEMM、Softmax、GELU 和 Vec 操作都是周期精确的。

# 仿真

### 前置条件

```bash
# WSL2 Ubuntu 22.04（或任意 Linux）
sudo apt update
sudo apt install -y build-essential cmake python3 python3-pip verilator

# Python 依赖（仅推理演示需要）
pip3 install numpy transformers huggingface_hub safetensors

# ONNX Graph Mode 额外依赖
pip3 install onnx
```

### 构建

```bash
cd npu/sim/verilator
mkdir -p build && cd build
cmake ..
cmake --build . -j$(nproc)
```

这将构建 21 个仿真目标：

| # | 目标 | 模式 | 描述 |
|---|--------|------|-------------|
| 1 | `npu_sim` | LLM | 控制平面冒烟测试（AXI 寄存器，复位） |
| 2 | `engine_sim` | LLM | 各引擎计算测试（6 个测试） |
| 3 | `integration_sim` | LLM | 注意力头集成测试 |
| 4 | `gpt2_block_sim` | LLM | 完整 Transformer Block（23 次 HW GEMM，4 头注意力） |
| 5 | `demo_infer` | LLM | 端到端 GPT-2 推理演示 |
| 6 | `kv_cache_sim` | LLM | KV cache 正确性测试（vs 完全重计算，比特精确） |
| 7 | `llama_block_sim` | LLM | 完整 LLaMA Transformer Block（GQA, RoPE, SwiGLU） |
| 8 | `llama_demo_infer` | LLM | 端到端 LLaMA 推理演示 |
| 9 | `onnx_smoke_sim` | Graph | MLP 冒烟测试（Gemm -> ReLU -> Gemm） |
| 10 | `onnx_cnn_smoke_sim` | Graph | CNN 冒烟测试（Conv -> ReLU -> Flatten -> Gemm） |
| 11 | `onnx_reduce_sim` | Graph | Reduce 引擎测试（ReduceSum + ReduceMax） |
| 12 | `onnx_math_sim` | Graph | Math 引擎测试（Exp -> Log -> Sqrt） |
| 13 | `onnx_gather_sim` | Graph | Gather 引擎测试（轴-0 行收集） |
| 14 | `onnx_slice_concat_sim` | Graph | Slice + Concat 引擎测试 |
| 15 | `onnx_batchnorm_pool_sim` | Graph | BatchNorm 降低 + AvgPool2D 引擎测试 |
| 16 | `onnx_fuzz_sim` | Graph | 50 个随机模糊模型（全算子，随机形状） |
| 17 | `onnx_stress_sim` | Graph | 56 节点压力测试，带性能计数器 |
| 18 | `onnx_overlap_perf_sim` | Graph | DMA+GEMM 重叠性能测试（SERIAL vs OVERLAP） |
| 19 | `onnx_fp16_smoke_sim` | Graph | FP16 GEMM + math 流水线冒烟测试 |
| 20 | `mixed_precision_cnn_sim` | Graph | 混合 INT8/FP16 CNN，带 dtype 转换 |
| 21 | `onnx_resize_pad_sim` | Graph | Pad + Resize nearest 引擎测试 |

### 运行单元测试（LLM Mode）

目标 1-4 使用内置测试向量，无需外部数据：

```bash
cd npu/sim/verilator/build

./npu_sim             # 控制平面冒烟测试
./engine_sim          # 引擎计算测试（GEMM, Softmax, LN, GELU, Vec, DMA）
./integration_sim     # 注意力头集成测试
./gpt2_block_sim      # 完整 Transformer Block（23 次 HW GEMM，4 头）
```

### 运行 GPT-2 推理演示

完整演示流水线导出真实的 GPT-2 权重、量化并运行 NPU 推理。

**方案 A：自动化**（推荐）

```bash
cd npu/sim/verilator

# 贪心解码
./run_demo.sh --prompt "Hello" --max-tokens 10

# Temperature 采样
./run_demo.sh --prompt "Hello" --max-tokens 10 --temperature 0.8 --seed 42

# KV-cache 模式（1.8 倍加速）
./run_demo.sh --prompt "Hello" --max-tokens 10 --temperature 0.8 --kv-cache

# 跳过 Python 步骤（复用已有 weights.bin）
./run_demo.sh --prompt "Hello" --max-tokens 10 --skip-python
```

**方案 B：逐步执行**

```bash
cd npu

# 1. 从 HuggingFace 导出 FP32 权重
DEMO_OUTDIR=sim/verilator/build/demo_data python3 python/tools/export_gpt2_weights.py

# 2. 量化为 INT8 并打包 weights.bin
DEMO_OUTDIR=sim/verilator/build/demo_data python3 python/tools/quantize_pack.py

# 3. 运行 Python 黄金推理
DEMO_OUTDIR=sim/verilator/build/demo_data python3 python/golden/gpt2_infer_golden.py \
    --prompt "Hello" --max-tokens 10 --temperature 0.8 --seed 42 \
    --outdir sim/verilator/build/demo_data

# 4. 构建并运行 NPU 仿真
cd sim/verilator/build
cmake --build . --target demo_infer -j$(nproc)

# 完全重计算模式
./demo_infer --datadir demo_data --max-tokens 10 --temperature 0.8 --seed 42

# KV-cache 模式
./demo_infer --datadir demo_data --max-tokens 10 --temperature 0.8 --seed 42 --kv-cache
```

### 运行 LLaMA 推理演示

LLaMA 演示支持随机权重和来自 HuggingFace 的真实 MicroLlama 权重。

**随机权重**（仅需 numpy，无其他依赖）：

```bash
cd npu/python/tools
python3 llama_gen_weights.py --outdir ../../sim/verilator/build/llama_demo_data

cd ../../sim/verilator/build
./llama_demo_infer --datadir llama_demo_data
```

**HuggingFace MicroLlama 权重**（需要 `huggingface_hub`、`safetensors`）：

```bash
cd npu/python/tools
python3 llama_gen_weights_hf.py --outdir ../../sim/verilator/build/llama_demo_data_hf

cd ../../sim/verilator/build
./llama_demo_infer --datadir llama_demo_data_hf
```

**HuggingFace Mistral-300M 权重**（需要 `huggingface_hub`、`safetensors`）：

Mistral 采用与 LLaMA 完全相同的架构（RMSNorm、RoPE、GQA、SwiGLU），张量命名也相同，因此直接复用同一个 `llama_demo_infer` 测试平台，无需修改。

```bash
cd npu/python/tools
python3 mistral_gen_weights_hf.py --outdir ../../sim/verilator/build/mistral_demo_data

cd ../../sim/verilator/build
./llama_demo_infer --datadir mistral_demo_data
```

**HuggingFace Qwen2-0.5B 权重**（需要 `huggingface_hub`、`safetensors`）：

Qwen2 使用与 LLaMA 相同的 RMSNorm + RoPE + GQA + SwiGLU 架构，但增加了 **QKV bias**（`q_proj.bias`、`k_proj.bias`、`v_proj.bias`）并使用**权重绑定**（无独立 `lm_head.weight`）。bias 在每次 Q/K/V GEMM 后通过 `VEC_ADD` 指令应用，无需修改 RTL。

```bash
cd npu/python/tools
python3 qwen_gen_weights_hf.py --outdir ../../sim/verilator/build/qwen_demo_data

cd ../../sim/verilator/build
./llama_demo_infer --datadir qwen_demo_data
```

预期输出：
```
  Step  0: npu_tok=160 gold_tok=160 logit_max_err=0 EXACT
  Step  1: npu_tok=172 gold_tok=172 logit_max_err=0 EXACT
  Step  2: npu_tok=  2 gold_tok=  2 logit_max_err=0 EXACT
  Step  3: npu_tok=141 gold_tok=141 logit_max_err=0 EXACT

  LLAMA DEMO: PASS
```

NPU 硬件产生与 C++ 黄金模型**比特精确**一致的 logits（`logit_max_err=0`）。

### 运行 ONNX Graph Mode 测试

Graph Mode 测试需要先生成 ONNX 模型并编译：

**MLP 冒烟测试**（Gemm -> ReLU -> Gemm）：

```bash
cd npu

# 生成 MLP ONNX 模型
python3 python/onnx_compiler/gen_mlp_onnx.py

# 编译为图工件
python3 python/onnx_compiler/compile.py \
    --model models/mlp_32_16_8.onnx \
    --outdir sim/verilator/build/graph

# 运行冒烟测试
cd sim/verilator/build
./onnx_smoke_sim --datadir graph
```

**CNN 冒烟测试**（Conv -> ReLU -> Flatten -> Gemm）：

```bash
cd npu
python3 python/onnx_compiler/gen_cnn_onnx.py
python3 python/onnx_compiler/compile.py \
    --model models/conv1x_mini.onnx \
    --outdir sim/verilator/build/graph_cnn
cd sim/verilator/build
./onnx_cnn_smoke_sim --datadir graph_cnn
```

**Phase 3 引擎测试**（Reduce、Math、Gather、Slice/Concat、BatchNorm+Pool）：

```bash
cd npu

# 生成并编译所有 Phase 3 测试模型
python3 python/onnx_compiler/gen_reduce_onnx.py
python3 python/onnx_compiler/compile.py --model models/reduce_test.onnx --outdir sim/verilator/build/graph_reduce

python3 python/onnx_compiler/gen_math_onnx.py
python3 python/onnx_compiler/compile.py --model models/math_test.onnx --outdir sim/verilator/build/graph_math

python3 python/onnx_compiler/gen_gather_onnx.py
python3 python/onnx_compiler/compile.py --model models/gather_test.onnx --outdir sim/verilator/build/graph_gather

python3 python/onnx_compiler/gen_slice_concat_onnx.py
python3 python/onnx_compiler/compile.py --model models/slice_concat_test.onnx --outdir sim/verilator/build/graph_slice_concat

python3 python/onnx_compiler/gen_batchnorm_pool_onnx.py
python3 python/onnx_compiler/compile.py --model models/batchnorm_pool_test.onnx --outdir sim/verilator/build/graph_bn_pool

# 运行所有 Phase 3 测试
cd sim/verilator/build
./onnx_reduce_sim --datadir graph_reduce
./onnx_math_sim --datadir graph_math
./onnx_gather_sim --datadir graph_gather
./onnx_slice_concat_sim --datadir graph_slice_concat
./onnx_batchnorm_pool_sim --datadir graph_bn_pool
```

**模糊测试**（50 个随机图）：

```bash
cd npu

# 生成 50 个随机 ONNX 模型
python3 python/onnx_compiler/gen_fuzz_onnx.py

# 编译所有 50 个用例
for i in $(seq 0 49); do
    python3 python/onnx_compiler/compile.py \
        --model models/fuzz/case_${i}.onnx \
        --outdir sim/verilator/build/graph_fuzz/case_${i}
done

# 运行模糊测试（遍历所有 50 个用例）
cd sim/verilator/build
./onnx_fuzz_sim --datadir graph_fuzz
```

**压力测试**（56 节点深度图，带性能计数器）：

```bash
cd npu
python3 python/onnx_compiler/gen_stress_onnx.py
python3 python/onnx_compiler/compile.py --model models/stress_test.onnx --outdir sim/verilator/build/graph_stress
cd sim/verilator/build
./onnx_stress_sim --datadir graph_stress
```

**Phase 4 测试**（Overlap 性能、FP16、混合精度）：

```bash
cd npu

# Overlap 性能测试（大型分块 GEMM，异步分发）
python3 python/onnx_compiler/gen_overlap_perf_onnx.py
python3 python/onnx_compiler/compile.py --model models/overlap_perf_test.onnx --outdir sim/verilator/build/graph_overlap_perf
cd sim/verilator/build && ./onnx_overlap_perf_sim --datadir graph_overlap_perf && cd ../../..

# FP16 冒烟测试（FP16 GEMM 流水线）
python3 python/onnx_compiler/gen_fp16_smoke_onnx.py
python3 python/onnx_compiler/compile.py --model models/fp16_smoke_test.onnx --outdir sim/verilator/build/graph_fp16_smoke
cd sim/verilator/build && ./onnx_fp16_smoke_sim --datadir graph_fp16_smoke && cd ../../..

# 混合精度 CNN（INT8 Conv + ReLU + MaxPool，带 dtype 转换）
python3 python/onnx_compiler/gen_mixed_precision_cnn_onnx.py
python3 python/onnx_compiler/compile.py --model models/mixed_precision_cnn_test.onnx --outdir sim/verilator/build/graph_mixed_cnn
cd sim/verilator/build && ./mixed_precision_cnn_sim --datadir graph_mixed_cnn && cd ../../..
```

### 运行 KV Cache 正确性测试

验证 KV-cache 解码与完全重计算产生比特精确一致的结果：

```bash
cd npu/sim/verilator/build
./kv_cache_sim --datadir demo_data
```

预期输出：
```
--- TEST 1: Prefill vs Full-recompute (S=5) ---
  Block output comparison: max_err=0 mismatches=0/320 PASS
  Logit comparison: max_err=0 tok_full=0 tok_kv=0 PASS

--- TEST 2: Decode vs Full-recompute (S=6) ---
  Logit comparison: max_err=0 tok_full=0 tok_kv=0 PASS

  KV CACHE TEST: PASS
```

### 运行完整回归测试

```bash
cd npu/sim/verilator/build

# LLM Mode 单元测试
./npu_sim && ./engine_sim && ./integration_sim && ./gpt2_block_sim

# KV cache + 推理演示（需要 Python 流水线生成的 weights.bin）
./kv_cache_sim --datadir demo_data
./demo_infer --datadir demo_data --max-tokens 10
./demo_infer --datadir demo_data --max-tokens 10 --kv-cache

# Graph Mode Phase 2（需要 ONNX 模型编译）
./onnx_smoke_sim --datadir graph
./onnx_cnn_smoke_sim --datadir graph_cnn

# Graph Mode Phase 3（需要 Phase 3 模型编译）
./onnx_reduce_sim --datadir graph_reduce
./onnx_math_sim --datadir graph_math
./onnx_gather_sim --datadir graph_gather
./onnx_slice_concat_sim --datadir graph_slice_concat
./onnx_batchnorm_pool_sim --datadir graph_batchnorm_pool
./onnx_fuzz_sim --datadir graph_fuzz
./onnx_stress_sim --datadir graph_stress

# Graph Mode Phase 4（需要 Phase 4 模型编译）
./onnx_overlap_perf_sim --datadir graph_overlap_perf
./onnx_fp16_smoke_sim --datadir graph_fp16_smoke
./mixed_precision_cnn_sim --datadir graph_mixed_cnn
./onnx_resize_pad_sim --datadir graph_resize_pad
```

### 使用波形调试

```bash
# 启用 VCD 追踪
NPU_DUMP=1 ./demo_infer --datadir demo_data --max-tokens 1

# 查看波形
gtkwave demo_infer.vcd &
```

# 高级功能

为保持清晰性和可学习性，tiny-npu 省略了许多量产 NPU 中的优化。以下是一些最重要的省略项：

### 浮点 / 混合精度

tiny-npu 通过每个处理单元中的双 MAC 单元同时支持 **INT8**（配 INT32 累加器）和 **FP16**（IEEE 754 半精度，配 FP32 累加器）。ONNX 编译器自动推断 dtype 并在需要时插入 `OP_G_CAST` 指令。FP16 用于 Softmax/LayerNorm 内部计算（更好的动态范围），而 INT8 处理大多数 GEMM 和逐元素操作。量产 NPU 通常还会额外支持：
- **BF16**（Brain Floating Point，比 FP16 更宽的动态范围）
- **INT4** 配合动态量化
- **逐块混合精度**（不同层使用不同精度）

### 硬件 KV Cache

tiny-npu 包含一个完全集成的硬件 KV cache。`kv_cache_bank.sv` 模块提供专用 SRAM 支持的 Key/Value 向量存储（4 层 x 4 头 x 512 序列位置 x 16 元素向量），`kv_ctrl.sv` FSM 控制器自主处理所有 SRAM0 到缓存的数据传输。量产设计还会额外包括 HBM 支持的更长序列存储和面向流式读取的硬件预取。

### 流水线与双缓冲

tiny-npu 的 Graph Mode 支持带张量记分板的**异步分发**，实现 DMA+GEMM 重叠（可配置 SERIAL 与 OVERLAP 调度模式）。`tile_buffer.sv` 双 bank 暂存缓冲区可用于未来的 GEMM 权重预取。量产 NPU 通常还会使用：
- **完全双缓冲**——所有引擎输入配备专用乒乓缓冲区
- **深度指令流水线**——多条指令同时在执行中
- **引擎流水线**——在 GEMM 完成最后一块之前启动 LayerNorm

### 内存合并与分块

tiny-npu 在计算前将整个权重矩阵加载到 SRAM 中。更先进的方案包括：
- **权重流式传输**——将权重分块并通过脉动阵列流式传输
- **激活值复用**——重排计算顺序以最大化数据局部性
- **融合**——将 GEMM + bias + 激活合并为单个分块传递

### 稀疏性

量产 NPU 越来越多地利用权重和激活值中的稀疏性：
- **结构化剪枝**（2:4 稀疏）——在脉动阵列中跳过零值乘法
- **动态稀疏**——跳过激活值为零的注意力头或 FFN 神经元

# 后续计划

我希望对设计做出的改进：

- [x] 将硬件 KV cache（`kv_cache_bank.sv` + `kv_ctrl.sv`）集成到数据通路
- [x] 添加带 DMA+GEMM 重叠的异步分发（基于记分板，SERIAL/OVERLAP 模式）
- [x] 添加 FP16 算术（每 PE 双 MAC，FP16 LUT，FP16 softmax/layernorm 路径）
- [x] Graph Mode：通过带张量记分板的异步分发实现并行引擎执行
- [x] Graph Mode v3：13 引擎（+MaxPool、Pad、Resize、Cast），FP16 流水线，异步分发，dtype 推断 + cast 插入，性能计数器（重叠/暂停周期）
- [ ] 为 GEMM 权重预取添加双缓冲分块暂存
- [ ] 扩展到完整 GPT-2 维度（hidden=768），配合权重流式传输
- [ ] FPGA 综合和板级演示（Xilinx Zynq / Artix-7）
- [ ] Graph Mode：对超过 64KB 的模型自动进行 SRAM 分块
- [ ] Graph Mode：二元逐元素操作（两个运行时张量之间的 Add/Sub/Mul）
- [x] 支持更多模型架构（LLaMA、Mistral、Qwen2，含 GQA、RoPE、QKV bias）
- [x] Graph Mode v1：ONNX 编译与执行（MLP、CNN 配 im2col）
- [x] Graph Mode v2：9 个专用引擎（Reduce、Math LUT、Gather、Slice、Concat、AvgPool2D），BatchNorm 降低，带复用的内存规划器，性能计数器，50 模型模糊测试

# 仓库结构

```
npu/
  rtl/
    pkg/                     SystemVerilog 包
      npu_pkg.sv               引擎 ID、数据宽度、执行模式常量
      isa_pkg.sv               128 位指令格式、操作码（LLM Mode）
      fixed_pkg.sv             定点算术辅助函数
      kv_pkg.sv                KV cache 指令字段文档
    top.sv                   完整顶层（AXI 总线 + DMA + 控制 + 模式多路复用器）
    bus/                     AXI4 / AXI4-Lite 接口
      axi_types.sv             类型定义
      axi_lite_regs.sv         主机控制寄存器文件（含 EXEC_MODE、graph 状态）
      axi_dma_rd.sv            AXI DMA 读引擎
      axi_dma_wr.sv            AXI DMA 写引擎
    ctrl/                    微码控制器（LLM Mode）
      ucode_fetch.sv           指令取指单元
      ucode_decode.sv          译码 + 分发到引擎
      scoreboard.sv            6 引擎忙碌跟踪
      barrier.sv               Barrier 同步
      addr_gen.sv              地址生成
      kv_ctrl.sv               KV cache 控制器 FSM（SRAM0 <-> kv_cache_bank 桥接）
    graph/                   Graph Pipeline（Graph Mode）
      graph_isa_pkg.sv         图 ISA 操作码（28 个操作码），指令/描述符结构体
      graph_fetch.sv           从程序 SRAM 顺序取指
      graph_decode.sv          组合逻辑 128 位 -> graph_instr_t 译码
      graph_dispatch.sv        主 FSM：记分板、异步调度、引擎控制、EW 循环、性能计数器
      graph_top.sv             封装：取指 + 译码 + 分发 + scheduler_mode + 新引擎端口
      tensor_table.sv          256 条目张量描述符寄存器阵列
      reduce_engine.sv         Reduce 引擎：Sum/Max/Mean，INT32 累加器
      math_engine.sv           Math 引擎：通过 INT8+FP16 LUT 实现 Exp/Log/Sqrt/Rsqrt
      fp16_utils.sv            FP16 组合逻辑算术（加/乘/比较/转换）
      graph_exp_lut.sv         INT8 -> INT8 指数查找表
      graph_log_lut.sv         INT8 -> INT8 对数查找表
      graph_sqrt_lut.sv        INT8 -> INT8 平方根查找表
      graph_rsqrt_lut.sv       INT8 -> INT8 逆平方根查找表
      graph_exp_lut_fp16.sv    FP16 指数查找表
      graph_log_lut_fp16.sv    FP16 对数查找表
      graph_sqrt_lut_fp16.sv   FP16 平方根查找表
      graph_rsqrt_lut_fp16.sv  FP16 逆平方根查找表
      gather_engine.sv         Gather 引擎：轴-0 行拷贝，带边界检查
      slice_engine.sv          Slice 引擎：物化 N-D 切片
      concat_engine.sv         Concat 引擎：最后维度交织
      avgpool2d_engine.sv      AvgPool2D 引擎：滑动窗口，INT32 累加器
      maxpool2d_engine.sv      MaxPool2D 引擎：滑动窗口最大值
      pad_engine.sv            Pad 引擎：常数-0 NCHW 填充
      resize_nearest_engine.sv Resize 引擎：最近邻上采样
      cast_engine.sv           Cast 引擎：INT8 <-> FP16 转换
    mem/                     内存子系统
      sram_dp.sv               双端口 SRAM 原语
      banked_sram.sv           多 Bank SRAM 封装
      kv_cache_bank.sv         硬件 KV cache（SRAM 支持）
      tile_buffer.sv           双 Bank 乒乓分块暂存缓冲区
    gemm/                    GEMM 引擎
      mac_int8.sv              INT8 乘累加单元
      mac_fp16.sv              FP16 乘累加单元（2 级流水线）
      pe.sv                    双 MAC 处理单元（INT8 + FP16，dtype 多路选择）
      systolic_array.sv        16x16 权重驻留脉动阵列（可参数化为 24x24）
      gemm_ctrl.sv             GEMM 分块控制器（INT8 + FP16 寻址）
      gemm_post.sv             后处理（INT8 反量化，FP16 直通）
    ops/                     计算引擎
      softmax_engine.sv        3 遍 softmax（max、exp+sum、归一化）
      layernorm_engine.sv      LayerNorm（均值、方差、归一化）
      gelu_engine.sv           通过 LUT 计算 GELU 激活
      rmsnorm_engine.sv        RMSNorm（2 遍，融合 x*gamma*inv_rms）
      rope_engine.sv           旋转位置编码
      silu_lut.sv              通过 LUT 计算 SiLU 激活
      vec_engine.sv            向量逐元素操作
      exp_lut.sv               指数查找表
      recip_lut.sv             倒数查找表
      rsqrt_lut.sv             逆平方根查找表
      gelu_lut.sv              GELU 查找表
      reduce_max.sv            基于树的 max 归约
      reduce_sum.sv            基于树的 sum 归约
      mean_var_engine.sv       均值和方差计算
  include/                   共享 C++ 头文件
    graph_isa.h                graph_isa_pkg 的 C++ 镜像（编码、解码、结构体）
    ddr_graph.h                Graph Mode 的 DDR 内存映射常量
  sim/
    verilator/               Verilator 仿真环境
      CMakeLists.txt           构建系统（21 个目标，共享 Verilator 库）
      gpt2_block_top.sv        GPT-2 测试平台顶层（SRAM + 微码 + 引擎）
      llama_block_top.sv       LLaMA 测试平台顶层（SRAM + 微码 + 引擎）
      onnx_sim_top.sv          Graph Mode 测试平台顶层（SRAM + Graph Pipeline + 13 引擎）
      engine_tb_top.sv         引擎级测试平台封装
      integration_top.sv       集成测试平台封装
      tb_top.cpp               目标 1：控制平面冒烟测试
      tb_engines.cpp           目标 2：引擎计算测试
      tb_integration.cpp       目标 3：注意力头集成测试
      tb_gpt2_block.cpp        目标 4：完整 GPT-2 Transformer Block 测试
      tb_demo_infer.cpp        目标 5：GPT-2 推理演示
      tb_kv_cache_sim.cpp      目标 6：KV cache 正确性测试
      tb_llama_block.cpp       目标 7：完整 LLaMA Transformer Block 测试
      tb_llama_demo_infer.cpp  目标 8：LLaMA 推理演示
      tb_onnx_smoke.cpp        目标 9：MLP 冒烟测试（Graph Mode）
      tb_onnx_cnn_smoke.cpp    目标 10：CNN 冒烟测试（Graph Mode）
      tb_onnx_reduce.cpp       目标 11：Reduce 引擎测试
      tb_onnx_math.cpp         目标 12：Math 引擎测试
      tb_onnx_gather.cpp       目标 13：Gather 引擎测试
      tb_onnx_slice_concat.cpp 目标 14：Slice + Concat 引擎测试
      tb_onnx_batchnorm_pool.cpp 目标 15：BatchNorm + AvgPool2D 测试
      tb_onnx_fuzz.cpp         目标 16：50 模型模糊测试
      tb_onnx_stress.cpp       目标 17：带性能计数器的压力测试
      tb_onnx_overlap_perf.cpp 目标 18：DMA+GEMM 重叠性能测试
      tb_onnx_fp16_smoke.cpp   目标 19：FP16 流水线冒烟测试
      tb_mixed_precision_cnn.cpp 目标 20：混合 INT8/FP16 CNN 测试
      tb_onnx_resize_pad.cpp   目标 21：Pad + Resize nearest 测试
      run_demo.sh              自动化演示运行脚本
  python/
    golden/                  Python 黄金参考模型
      gemm_ref.py              INT8 GEMM（与 RTL 比特精确一致）
      softmax_ref.py           定点 softmax，带 LUT
      layernorm_ref.py         定点 LayerNorm
      gelu_ref.py              通过 LUT 计算 GELU
      rmsnorm_ref.py           RMSNorm（融合定点实现）
      rope_ref.py              旋转位置编码
      silu_ref.py              通过 LUT 计算 SiLU 激活
      llama_infer_golden.py    LLaMA 多步推理黄金模型
      quant.py                 量化工具
      attention_head_ref.py    完整注意力头黄金模型
      gpt2_block_ref.py        完整 Transformer Block 黄金模型
      gpt2_infer_golden.py     多步推理黄金模型
    tools/                   构建与调试工具
      ddr_map.py               GPT-2 模型配置、SRAM 布局、权重偏移
      llama_map.py             LLaMA 模型配置、SRAM 布局、量化参数
      kv_map.py                KV cache 常量、解码模式地址
      export_gpt2_weights.py   从 HuggingFace GPT-2 导出权重
      quantize_pack.py         INT8 量化 + weights.bin 打包
      llama_gen_weights.py     生成随机 LLaMA 权重 + 黄金模型
      llama_gen_weights_hf.py  从 HuggingFace MicroLlama 生成 LLaMA 权重
      mistral_gen_weights_hf.py 从 HuggingFace Mistral-300M 生成 LLaMA 权重
      qwen_gen_weights_hf.py   从 HuggingFace Qwen2-0.5B 生成 LLaMA 权重（QKV bias）
      make_lut.py              LUT 初始化文件生成器
      ucode_asm.py             微码汇编器
    onnx_compiler/           ONNX -> Graph Mode 编译器
      __init__.py              包初始化
      compile.py               主编译器：ONNX -> program.bin + tdesc.bin + ddr_image.bin
      gen_mlp_onnx.py          生成 MLP 测试模型（32 -> 16 -> 8）
      gen_cnn_onnx.py          生成 CNN 测试模型（Conv3x3 -> ReLU -> FC）
      gen_reduce_onnx.py       生成 Reduce 测试模型（ReduceSum + ReduceMax）
      gen_math_onnx.py         生成 Math 测试模型（Exp -> Log -> Sqrt）
      gen_gather_onnx.py       生成 Gather 测试模型（轴-0 行收集）
      gen_slice_concat_onnx.py 生成 Slice + Concat 测试模型
      gen_batchnorm_pool_onnx.py 生成 BatchNorm + AvgPool 测试模型
      gen_fuzz_onnx.py         生成 50 个随机模糊模型
      gen_stress_onnx.py       生成 56 节点压力模型
      gen_overlap_perf_onnx.py 生成 3 层 MLP 用于 Overlap 性能测试
      gen_fp16_smoke_onnx.py   生成 FP16 GEMM 流水线测试
      gen_mixed_precision_cnn_onnx.py 生成混合 INT8/FP16 CNN 测试
      gen_resize_pad_onnx.py   生成 Pad + Resize nearest 测试
    tests/
      test_end2end.py          Python 级端到端测试
    requirements.txt           Python 依赖
  models/                    生成的 ONNX 模型（由 gen_*.py 脚本生成）
    mlp_32_16_8.onnx           MLP 测试模型
    conv1x_mini.onnx           CNN 测试模型
    reduce_test.onnx           Reduce 测试模型
    math_test.onnx             Math 测试模型
    gather_test.onnx           Gather 测试模型
    slice_concat_test.onnx     Slice + Concat 测试模型
    batchnorm_pool_test.onnx   BatchNorm + AvgPool 测试模型
    stress_test.onnx           压力测试模型
    overlap_perf_test.onnx     Overlap 性能测试模型（3 层 MLP，64x64 GEMM）
    fp16_smoke_test.onnx       FP16 流水线冒烟测试模型
    mixed_precision_cnn_test.onnx 混合 INT8/FP16 CNN 测试模型
    fuzz/                      50 个随机模糊模型（case_0.onnx .. case_49.onnx）
  README.md                  本文件
```

## FPGA 综合（Vivado）

1. 创建一个新的 Vivado 工程，目标器件选择你的 FPGA（例如 Artix-7、Kintex-7、Zynq）

2. 添加所有 RTL 源文件：
   ```tcl
   add_files -fileset sources_1 [glob rtl/pkg/*.sv]
   add_files -fileset sources_1 [glob rtl/bus/*.sv]
   add_files -fileset sources_1 [glob rtl/mem/*.sv]
   add_files -fileset sources_1 [glob rtl/ctrl/*.sv]
   add_files -fileset sources_1 [glob rtl/gemm/*.sv]
   add_files -fileset sources_1 [glob rtl/ops/*.sv]
   add_files -fileset sources_1 [glob rtl/graph/*.sv]
   add_files -fileset sources_1 rtl/top.sv
   ```

3. 将 `top` 设为顶层模块

4. 运行综合：
   ```tcl
   launch_runs synth_1 -jobs 8
   wait_on_run synth_1
   launch_runs impl_1 -to_step write_bitstream -jobs 8
   wait_on_run impl_1
   ```

### 预估 FPGA 资源（16x16 脉动阵列）

| 资源 | 预估 |
|----------|----------|
| LUT | ~30K-50K |
| FF | ~20K-40K |
| BRAM | ~80-120（36Kb） |
| DSP | 256（每个 MAC 一个） |

## 许可证

本项目仅用于教育和研究目的。
