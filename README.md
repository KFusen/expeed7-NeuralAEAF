# Nikon Z 8 Neural AF & Active Neural PDAF (`C 5.13`)

> **基于 Nikon Z 8 EXPEED 7 硬件的双骨架 NPU 主体识别 + 全主动 16 窗 Batch-8 NEON 神经相位对焦（Neural PDAF）与多镜头自动标定系统**
>
> **Hardware-Native Dual-Skeleton NPU Subject Detection + Full Active 16-Window (`4×4`) Batch-8 ARM64 NEON Neural PDAF & Live Multi-Lens Calibration for Nikon Z 8 (EXPEED 7)**

[![Target](https://img.shields.io/badge/Target-Nikon%20Z%208%20(EXPEED%207)-FFCC00?style=flat-square&logoColor=black)](#)
[![Lineage](https://img.shields.io/badge/Lineage-C%204.52%20%E2%86%92%20C%205.13-0078D4?style=flat-square)](docs/CHANGELOG.md)
[![Tags](https://img.shields.io/badge/Archived%20Versions-34%20Tags%20(v4.55..v5.13--silent)-6f42c1?style=flat-square)](#)
[![NEON Parity](https://img.shields.io/badge/ARM64%20NEON%20Parity-max__abs__diff%20%3D%200-2EA043?style=flat-square)](#)
[![QEMU Part C](https://img.shields.io/badge/Real--RTOS%20QEMU%20Part%20C-73%2F73%20PASS-2EA043?style=flat-square)](#)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

---

## 概览 / Overview

本项目记录并开源了围绕 **Nikon Z 8（EXPEED 7 / 4× Cortex-A57 + 专用 NeuPro-S NPU + IPU）** 从 **`C 4.52`** 起步、历经 **`C 4.64`–`C 4.83`**（双骨架 NPU 并行 + H20 连拍追焦 + `R19/L2/P0/P1/R21/R22` 伺服稳态）一直演进至 **`C 5.12` (`05.12.00`)**（全主动 16 窗 Batch-8 NEON Neural PDAF + 实时多镜头自动标定 + `D == 1` 全速红框救援）的完整源码、训练/量化管线、静态与指令级审计工具、真实 RTOS QEMU 验收框架及遥测解析器（完整演进见 [docs/CHANGELOG.md](docs/CHANGELOG.md)）。

This repository spans the full engineering evolution on **Nikon Z 8 (EXPEED 7)** from **`C 4.52`** through **`C 4.83`** (hardware-native dual-skeleton NPU 60 Hz parallelism, H20 burst tracking, `R19/L2/P0/P1/R21/R22` AF servo control) to **`C 5.12` (`05.12.00`)** (**Full Active 16-Window (`4×4`) Batch-8 NEON Neural PDAF**, **live multi-lens auto-calibration**, and **`D == 1` full-speed red-box rescue**) — see [docs/CHANGELOG.md](docs/CHANGELOG.md) for the complete milestone breakdown.

> **⚠️ Legal & Safety Disclaimer / 法律与安全声明**
> 本仓库**不包含**任何尼康官方固件二进制镜像（如 `Z_8_0311.bin` 或打包后的 `99 MB` 固件 `.bin` 文件），仅包含自主编写的 C/ARM64 汇编源码、Python 训练/审计/验证/打包脚本、轻量级自训 INT8 权重头文件与开源文档。所有研究仅用于技术学习与个人设备实验。
> This repository contains **NO proprietary Nikon firmware binaries**. It includes only original C/AArch64 source code, Python training/auditing/packing/QEMU verification scripts, self-trained INT8 weight headers, and technical documentation.

---

## 系统架构 / System Architecture

```mermaid
flowchart LR
    subgraph NPU["EXPEED 7 Hardware NPU + IPU (Zero CPU Vision Load)"]
        S1["Stock Stage-1 Subject Det"]
        SK1F["0x1F People Skeleton\n(NeuPro-S NPU, 60 Hz Parallel)"]
        SK20["0x20 Bird Skeleton\n(NeuPro-S NPU, 60 Hz Parallel)"]
        UPIN["UPIN + FUS1\n(Tree-Peek / Occlusion / H20 Fast Re-acq)"]
        S1 --> UPIN
        SK1F --> UPIN
        SK20 --> UPIN
    end

    subgraph PDAF["Hook #14: Full Active 16-Window (4x4) Neural PDAF (CPU0, 120 Hz)"]
        RAW["Live Nikon PDAF Grid\n16 x (L[65], R[65]) SAD Curves"]
        NORM["1-Div Exact Reciprocal Norm\n+ 64/32-bit Word Copy"]
        NEON["Z8-NPDNet-v1 Batch-8 NEON\n(0 FP, 0 DOT, 0 Stack Spill, ~0.47 ms)"]
        MASK["mode==2 Non-Zero Support Mask\n+ Disjoint Guard"]
        LENS["Live Multi-Lens Auto-Router\n(LensModel + F_Q8 + Z-Root)"]
        ACT["Scheme-B Active Writeback\n(rec + Grid A/B/D/E + Linearizer)"]
        RAW --> NORM --> NEON --> MASK --> LENS --> ACT
    end

    subgraph TELEM["CPU1 Lock-Free Telemetry (4 s Flush)"]
        SHD["Z8NPDSHD.BIN (NSH1 v4, 62,472 B)\nScorecard + 320-Frame Ring + Live Lens Probe"]
    end

    UPIN -->|"60 Hz Box/Eye Tracking"| AF["Nikon Z 8 120 Hz AF Servo"]
    ACT -->|"120 Hz Calibrated Defocus"| AF
    LENS -.->|"Seqlock Snapshot"| SHD
```

---

## 从 `C 4.52` 到 `C 5.12` 的完整演进 / Full Evolution (`C 4.52` → `C 5.12`)

### Stage 1 · `C 4.52` → `C 4.63`：探针基座、伺服防抖与区域投票 (`R19 / R20 / R21 / R22 / L2 / P0 / P1`)
* **EXPEED 7 双核架构与 128 KiB 第一洞探针**：确立 `0x40BA0000` 零浮点、零 `.data/.bss`、严格 DDR 边界保护的 EL1 探针与 CPU1 低优先级常驻服务。
* **`L2` 自适应齿轮与 `R19` 投票/滑行**：实现 Gear 0/1/2 自适应切换（`56×104` 采样窗）、升序网格投票、目标丢失惯性滑行及动物/人像防串扰保护。
* **静态 AF 微死区、反向制动与候选池救援**：引入 `R21` 静态微死区抑制抽风、`R22` 反向制动、`P0` 自动休眠保护、`P1` 裁剪锚点与 `b2p` 26 槽候选池（`cand26`）救援；同步完成初级 CPU 端 Slim / VetoNet / Land5 / NanoBird 视觉推理与格式验证。

### Stage 2 · `C 4.64` → `C 4.76`：双骨架硬件 NPU 接入与 60 Hz 真并行 (`NP2K / UPIN / FUS1`)
* **EXPEED 7 NeuPro-S `qdata` 编译器（`npu_compiler/`）**：逆向并打通尼康 NeuPro-S NPU 的 `qdata` 权重编解码协议与 `ELF3` 外置后处理标定表。
* **双骨架 NPU 模型自训与替换**：在 `training/skeleton_npu/` 自训 **`0x1F` 人像骨架**（`1,083,248 B`，16 层卷积）与 **`0x20` 鸟类骨架**（`1,042,864 B`，15 层卷积），通过 `H1 / H2 / H3` Hook 替换原厂闲置槽位并接入 `FUS1` 融合与 `UPIN` 上游框注入。
* **彻底退役 CPU AI Blob，释放 60 Hz 真并行**：移除全部 CPU 端视觉模型（`0 B` CPU 视觉负载），让 `0x1F` / `0x20` 与原厂 Stage-1 在硬件 NPU 上实现 **60 Hz 真并行**，攻克人物树后遮挡与 `H13` 精眼协同。

### Stage 3 · `C 4.77` → `C 4.83`：H20 20fps 连拍追焦与日常稳定化
* **H20 高压帧自稳阀与 `d0_0` 跨帧接力**：加入 H20 总线压力保护阀（高负载自适应 `1-on/1-off`，常规负载 100% 全速 `0x1F`），修复 H20 下骨架丢弃问题并引入同帧接力与 `Tier3 / Tier4` 极速回锁。
* **清障与去阻尼闭环**：恢复 `H4/H7/H9` 原厂精眼健康时的无损旁路，关闭第 4 处“呆鸟”阻尼提升转头瞬态响应，清除鸟类 `H3`（`0x40FEEDF4`）虚假车辆合并，定型零写卡开销的 **`C 4.83`** 日常版。

### Stage 4 · `C 4.84` → `C 5.12`：全主动 16 窗 Batch-8 NEON Neural PDAF、多镜头自动标定与 `D==1` 全速红框救援
* **`C 4.84` 原始波形采集与一期逆向**：新增 Hook #14（`0x40E2C1A4`）采集 `4×4` 16 窗原始 `L[65]/R[65]` SAD 曲线（`Z8NPD00..23.BIN`），完整逆向尼康 `0x40DF9538` / `0x40DF9938` 离焦线性化整数公式。
* **`C 4.85` Shadow Mode**：训练 `1.2 KB` 纯整数 INT8 `Z8-NPDNet-v1` 与 ARM64 NEON Batch-8 核（`max_abs_diff = 0`），建立 CPU1 无锁 `Z8NPDSHD.BIN` 实机记分卡。
* **`C 5.00` Fast Kernel v2 + Scheme-B 全主动写回**：单除法位精确倒数归一化 + 零栈溢出无分支 NEON 卷积将 16 窗推理提速 **`4.14×`（`1,930 us → 467 us`）**，全链路写回每窗 `rec` 与 493 窗全局网格 `A/B/D/E`。
* **`C 5.10` 多镜头自动标定 + 唯卓仕 135/1.8 LAB Z 优化**：新增 `mode=2` 非零支撑掩码与分离保护（彻底根除 `-35.8 px` 边缘假峰）、实时多镜头自动路由（`F_Q8` / `Z-Root` / `LensModel`）、大光圈浅景深稀疏红框救援、64/32-bit 字拷贝提速及 `NSH1 v3` 镜头识别探针。
* **`C 5.11` 副厂通信延迟 Lead-Lag A/B 实机实验**：新增 `NSH1 v4` 遥测与 2 帧 Lead-Lag / Tier B/C 红框实验；真机数据反向证实上游 `BRAKE/LEAD` 会与尼康伺服速度预测器及唯卓仕内部 VCM 闭环产生双重补偿打架。
* **`C 5.12` 纯净 `1.0×` 光学真值 + `D == 1` 全速红框救援**：通过反汇编尼康主 AF 投票循环（`0x40E1F300` / `0x40E1F4DC`：`cmp #2, D; b.ls SKIP`），发现原厂主投票器仅接收 `D < 2`（静默跳过 `D == 2`）；随即将全部红框救援与 `D == 3` 补窗升级为 **`D == 1` + `1.0×` 全速拉回**，并恢复纯净无失真 `1.0×` 光学输出，实机唯卓仕 135/1.8 达成 **`0.2056 px` MAE / `<0.5 px = 92.9%` / `D==3 = 89.9%`** 及 **`3×` 红框回拉提速**。
* **`C 5.13` 零写卡静默日常版（`05.13.00`）**：新增 `Z8P_NPD_CARD_LOG_ENABLED=0` 开关，完整保留 `C 5.12` 全部实时对焦与 Active Neural PDAF 算法，同时将 `Z8NPDSHD.BIN`、`z8p_card_emit` 与所有写卡路径彻底裁为 `0 B`（`probe = 85,336 B`，128 KB 洞余 `45,736 B`），QEMU Part C 实测存储卡 `0` 探针文件写入。

*(逐版本完整明细与指标见 [docs/CHANGELOG.md](docs/CHANGELOG.md))*

---

## 核心特性 / Key Features (`C 5.12`)

### 1. 全主动 16 窗（`4×4`）Batch-8 NEON Neural PDAF
* **极速纯整数 NEON 内核（Fast Kernel v2）**：1 次除法位精确 `2^40/rng` 倒数归一化 + 8-lag 零填充无分支特化卷积，**零浮点（`0 FP`）、零 `SDOT`、零寄存器栈溢出（`0 B` 卷积栈帧）**。
* **实机推理速度**：在 Z 8 Cortex-A57 上 16 窗纯推理仅 **`0.467 ms`**（相较初代标量/基础 NEON 提速 **`4.14×`**），H20 20fps 连拍下完整 Hook #14 耗时 **`~0.55–0.76 ms`**，轻松维持 **120 Hz AF 周期（6–9 ms）**。
* **Scheme-B 全链路主动写回**：通过精确逆向的 `0x40DF9538` 定点公式与 `0x40DF9938` 大离焦非线性压缩表，将神经视差无损换算回尼康原生离焦单位，同步更新每窗 `rec` 与 493 窗全局网格 `A / B / D / E`。
* **安全保护链**：`0.25 px` 合焦微死区（保护原厂 `D==0` 零点不微颤）、`> 24 px` 跳变共识门限、双峰枝叶遮挡抑制与全红框共识救援。

### 2. `mode=2` 非零支撑掩码与分离保护（彻底根治 `-35.8 px` 边缘假峰）
* 在唯卓仕 135/1.8 与尼康 24-70/2.8 实拍中捕获的 `mode=2` 零填充边缘假峰（如 `Z8NPD11 fr1 w00` 真值 `+0.68 px` 却在零填充区跳出 `-35.11 px` / `q=240`），通过 `(maskL[l] | maskR[l]) != 0` 支撑掩码与 `> 7 lag` 分离拒判彻底根除：
  * `Z8NPD11 fr1 w00` 误差从 **`35.79 px → 0.04 px`**（大跳变 `1 → 0`）；
  * 全部 `2,527` 个原厂干净 `mode=2` 窗口 **`max_diff = 0.0000 px`**（零回退）。

### 3. 实时多镜头自动识别与分镜头标定（Live Multi-Lens Auto-Router）
直接从已字节级反汇编确认的机身 DDR 地址读取实时镜头身份（全部经过 DDR 边界与对齐校验）：

| 数据源 | Z 8 `C 3.11` 实时 DDR 地址 | 用途 |
|---|---|---|
| EXIF `LensModel` | `0xA0456AADE` (ASCII) | 精确区分 `NIKKOR Z ...` 与 `Viltrox AF 135/1.8 LAB Z` 等副厂镜头 |
| EXIF `LensMake` | `0xA0456AAD8` (ASCII) | 厂商确认（如 `NIKON`） |
| AF 实时光圈 `F_Q8` | `*(u64 *)(0xA037DBA50 + 0x30) + 0x02` | 实时光圈（如 `f/1.8 = 0x1CD`, `f/2.8 = 0x2D4`） |
| Z 口镜头通讯根对象 | `*(u64 *)0xA03751398` | Z 口底层标定对象特征指纹（前 16 B） |

| Profile | 路由条件 | 光学相心偏置标定 | 浅景深稀疏红框救援 |
|---|---|---|---|
| **0 · NIKKOR Z / Default** | 匹配 `"NIKKOR"` / `"NIKON"` | `-32 Q8 (-0.125 px)` | 标准（`>=4` 窗一致） |
| **1 · Viltrox AF 135/1.8 LAB Z** | 匹配 `"Viltrox" + "135"` 或非尼康 `"135/1.8"` | **`-48 Q8 (-0.188 px)`** | **开启**（`gated>=10`, `>=2` 窗 `q>=190`, `spread<=2.0 px`） |
| **2 · 3rd-Party Fast Prime** | 其他副厂品牌或空 EXIF 且 `f/1.6~f/2.0` | `-48 Q8 (-0.188 px)` | **严格版**（`q>=195`, `spread<=1.5 px`） |

### 4. 双骨架硬件 NPU 主体识别（继承自 `C 4.83`）
* **零 CPU 视觉负载**：`0x1F` 人像骨架 + `0x20` 鸟类骨架全程在 EXPEED 7 NeuPro-S NPU 硬件上与原厂 Stage-1 **60 Hz 真并行**；
* **树后遮挡 / 极速回锁**：UPIN 上游注入 + H20 压力自稳阀 + 跨帧隔离 + H2/H3 虚假合并清除。

---

## 实机测试数据 / Real Z 8 Hardware Benchmarks

| 镜头 / 测试集 | 帧数 / 窗口数 | 16 窗纯推理 | H20 Hook 总耗时 | 干净窗 MAE | `<0.5 px` / `<1.0 px` / `<2.0 px` | 偏置 Bias | `clamped_skip` |
|---|---|---|---|---|---|---|---|
| **NIKKOR Z 24-70mm f/2.8 S** (`C 5.00` 实机) | 2,286 帧 / 36,576 窗 | **467 us** | 760 us (120 Hz) | 0.200 px | 92.6% / 98.3% / 99.8% | +0.128 px | 4 |
| **NIKKOR Z 24-70mm f/2.8 S** (`C 5.10` 标定验证) | 同上实机数据验证 | **467 us** | ~550–650 us | **0.171 px** | **94.7%** / 98.3% / **100%** | **+0.003 px** | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.00` 实机) | 915 帧 / 14,640 窗 | 568 us | 734 us (120 Hz) | 0.484 px | 79.2% / 97.5% / 99.3% | +0.218 px | 25 |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.10` 实机 Run 1) | 2,022 帧 / 32,352 窗 | **454 us min** | **735 us** (492 帧 120 Hz) | 0.304 / 0.374 px | 73.9% / 95.5% / **99.67%** | **+0.064 px** | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.10` 实机 Run 2) | 1,674 帧 / **15,809 干净窗** | **456 us min** | **722 us** (171 帧 120 Hz) | **0.222 / 0.236 px** | **89.2% / 98.8% / 99.97%** | — | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.12` 实机) | 1,155 帧 / **7,862 干净窗** | **454 us min** | **712 us** (423 帧 120 Hz) | **0.206 / 0.207 px** | **92.9% / 98.7% / 99.92%** | — | **0** |
| **Viltrox 135/1.8 重度焦外硬负样本** (`Z8NPD00..23`) | 192 帧重度虚化 | — | — | — | — | — | **0/192 误触发** |

> **`C 5.12` 实机突破**：在唯卓仕 135/1.8 LAB Z 上刷新全项目最佳光学精度（`single_MAE = 0.2056 px`、`fused_MAE = 0.2074 px`、`<0.5 px = 92.9%`、`D==3` 救援准确率 **`89.9%`**、`clamped_skip = 0`）；升级 `D == 1` 全速红框救援后，大离焦红框回拉速度提升 **`3×`（`-2.00 px/帧`，2 帧 `-3.66 px`）**，连续剧烈前后往复（`+16.4 ↔ -18.7 px`）全程 0 红框且落焦零过冲。

---

## 仓库结构 / Repository Layout (`C 4.52` → `C 5.12` Full Codebase)

```text
expeed7-NeuralAEAF/
├── README.md                         # 本说明文档（中英双语）
├── LICENSE                           # MIT License
├── .gitignore                        # 严格屏蔽固件 .bin / 构建产物 / 原始采样
├── docs/
│   ├── CHANGELOG.md                  # C 4.52 -> C 5.12 完整演进日志
│   ├── ARCHITECTURE.md               # 架构详解：14-Hook 管线、Neural PDAF 与多镜头路由
│   ├── neural_pdaf_re_spec.md        # Nikon Z 8 EXPEED 7 PDAF 一期逆向规格书
│   └── audits/                       # ELF3 亚像素审计与原生追踪器 Tier-3 审计报告
├── firmware/
│   ├── src/                          # C 5.12 完整探针（含 C 4.52..4.83 全部模块）、NEON 核与 10 组单测
│   ├── capture_0484/                 # C 4.84 原始 PDAF 波形采集版（Z8NPD00..23.BIN）源码
│   └── scripts/                      # 编译、ASM/Link 审计、打包、qdata_codec 与 QEMU Part C
├── npu_compiler/                     # EXPEED 7 NeuPro-S qdata 编译器、协议规格书与闭环单测
├── training/
│   ├── skeleton_npu/                 # 0x1F 人像骨架 & 0x20 鸟类骨架 PyTorch 训练与 YUV420 增强
│   ├── vision_legacy/                # C 4.52..4.63 Slim / VetoNet / Land5 视觉训练脚本
│   ├── z8ai_format/                  # Z8AI 模型二进制格式规范
│   └── c_engine_legacy/              # 初代 Z8AI C/ARM64 推理引擎与校验单测
├── neural_pdaf/
│   ├── train/                        # Z8-NPDNet-v1 数据集增强、QAT 量化训练与评估报告
│   └── parity/                       # parity_vectors.bin（16 帧实机盲测位精确校验向量）
├── research/
│   ├── r18_nanobird/                 # Stage R18 NanoBird 基准与泄漏审计
│   ├── r20_npu_smallbird/            # Stage R20 NPU 小鸟检测训练与锚点研究
│   ├── cascade_bench/                # 多级联识别速度与精度对比基准
│   ├── z8_live_af_re/                # Stage 3a 实时 AF 调用图与 MMU 逆向研究
│   └── z8_fw_module/                 # Stage 2a 固件模块与 QEMU 运行时验证
└── tools/
    ├── parse_z8npdshd.py             # Z8NPDSHD.BIN (NSH1 v1/v2/v3/v4) 遥测与镜头探针解析器
    ├── parse_z8npd.py                # Z8NPD00..23.BIN 原始 PDAF 波形与线性化校验解析器
    ├── parse_z8brnp2k_v2.py          # Z8BRNP2K.BIN v2 双骨架主体识别遥测解析器
    └── dataset_tools/                # 人脸对齐、关键点与鸟头裁剪数据集工具
```

---

## 验证与使用指南 / Verification & Quickstart

### 1. 解析实机回传的 `Z8NPDSHD.BIN`（支持 v1 / v2 / v3 / v4）
```bash
python tools/parse_z8npdshd.py path/to/Z8NPDSHD.BIN --json report.json
```
输出包含：
* `idle / halfpress / h20_burst` 分模式推理与 Hook 耗时直方图及 120 Hz AF 周期统计；
* 干净窗 MAE、`<0.5 px / <1.0 px / <2.0 px` 命中率、`D==3` 救援率、双峰枝叶压缩率与全红框救援；
* **`v3` 镜头识别探针**：实机读出的 `LensModel`、`LensMake`、实时光圈 `F_Q8`、命中的 `profile_id`、生效偏置、`detect_flags` 与 Z 口 `root_sig`。

### 2. 一键构建任意版本固件（自备官方 `Z_8_0311.bin`）
本仓库已内置**不含任何尼康专有字节的纯自训权重**（`training/skeleton_npu/weights/*.npz` + `firmware/src/z8_npd_weights_int8.h`）与独立打包器 [scripts/build_firmware.py](scripts/build_firmware.py)，在 Linux / WSL（安装 `gcc`、`aarch64-linux-gnu-gcc`、`python3`、`numpy`）下只需传入你合法获取的官方 `Z_8_0311.bin`，即可一键编译出任意版本逻辑：

```bash
# 例 1：构建最新无探针零写卡日常主力版 (C 5.13, Active Neural PDAF + 双骨架 NPU, 0 写卡)
python3 scripts/build_firmware.py --base-fw /path/to/Z_8_0311.bin --profile c513-silent --out-dir ./dist

# 例 2：构建带 Z8NPDSHD.BIN 实机遥测版 (C 5.12)
python3 scripts/build_firmware.py --base-fw /path/to/Z_8_0311.bin --profile c512 --out-dir ./dist

# 例 3：构建纯双骨架 NPU 日常版 (C 4.83, 无 Hook #14 PDAF) / 原始波形采集版 (C 4.84) / 只读 Shadow 版 (C 4.85)
python3 scripts/build_firmware.py --base-fw /path/to/Z_8_0311.bin --profile c483 --out-dir ./dist
python3 scripts/build_firmware.py --base-fw /path/to/Z_8_0311.bin --profile c484 --out-dir ./dist
python3 scripts/build_firmware.py --base-fw /path/to/Z_8_0311.bin --profile c485 --out-dir ./dist
```

### 3. 浏览或检出全部 34 个历史中间版本（`v4.55` → `v5.13-silent`）
所有从 `C 4.55` 到 `C 5.13` 的 34 个完整中间版本源码（严格 0 尼康二进制 / 0 构建垃圾）已按时间顺序归档在 **`releases-archive`** 分支并全部打上 Git Tag：
```bash
git tag -l                             # 查看全部 34 个里程碑 Tag (v4.55 .. v5.13-silent)
git diff v5.10..v5.12                  # 直接对比任意两个中间版本的完整源码差异
git checkout v4.83                     # 检出任意历史版本的完整独立源码与脚本
```

### 4. 编译、单测与 ARM64 NEON 位精确校验（WSL / Linux `aarch64-linux-gnu-gcc` + `qemu-aarch64`）
```bash
# 运行 ARM64 NEON Batch-8 位精确校验（对比 Python 整数参考与标量 C）
aarch64-linux-gnu-gcc -O3 -static -I firmware/src \
    firmware/src/test_z8_npd_parity.c \
    firmware/src/z8_npd_infer_scalar.c \
    firmware/src/z8_npd_infer_neon.c \
    -o /tmp/test_npd_parity_a64
qemu-aarch64 -cpu max /tmp/test_npd_parity_a64 neural_pdaf/parity/parity_vectors.bin
# 期望输出: RESULT: PASS  max_abs_diff = 0  total_mismatches = 0
```

### 5. `C 5.13` (`05.13.00`) 静默日常版门禁验收摘要
* **Host ASan + UBSan + LSan 全部 10 组单测**：`0` 失败（含 `R0512 NPD clean rescue PASS`）
* **ARM64 实机指令级 NEON Batch-8 校验**：`max_abs_diff = 0, total_mismatches = 0`
* **ASM / Link 审计**：`probe = 85,336 B`（128 KB 主洞余 `45,736 B`，`second_cave = 0 B`），**`0` 个 `.BIN` 路径字符串，`z8p_card_emit` 彻底裁除**，`nonworker_simd_fp = 0`, `neon_fp = 0`, `neon_dot = 0`, `npd_div = 0`
* **独立固件校验（`verify_r20_clean_fw.py`）**：`109 / 109 PASS`
* **终检（含字节级可复现重打包）**：`94 / 94 PASS`
* **真实 RTOS QEMU Part C（开机 + LCD + 菜单 + AF + Hook #14 NEON + 存储卡 0 探针文件）**：`73 / 73 PASS`
