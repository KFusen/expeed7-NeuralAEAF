# Nikon Z 8 Neural AF & Active Neural PDAF (`C 4.52` → `C 5.24`)

> **基于 Nikon Z 8 EXPEED 7 硬件的双骨架 NeuPro-S NPU 60 Hz 真并行主体识别 + 120 Hz 全主动 16 窗（`4×4`）Batch-8 ARM64 NEON 多镜头神经相位对焦（`Z8-NPDNet-v3`）+ Hook #15 副厂 HyperVCM 四区伺服护栏与通用 `NPD1 v2` 编码器真值采集系统**
>
> **Hardware-Native Dual-Skeleton NeuPro-S NPU (60 Hz Parallel) + Full Active 16-Window (`4×4`) Batch-8 ARM64 NEON Multi-Lens Encoder-Truth Neural PDAF (`Z8-NPDNet-v3`, 120 Hz) + Hook #15 HyperVCM 4-Zone Servo Guard & Universal `NPD1 v2` Capture for Nikon Z 8 (EXPEED 7)**

[![Target](https://img.shields.io/badge/Target-Nikon%20Z%208%20(EXPEED%207)-FFCC00?style=flat-square&logoColor=black)](#)
[![Lineage](https://img.shields.io/badge/Lineage-C%204.52%20%E2%86%92%20C%205.24-0078D4?style=flat-square)](#从-c-452-到-c-524-逐版本完整演进--complete-chronological-changelog)
[![Tags](https://img.shields.io/badge/Archived%20Versions-45%20Tags%20(v4.55..v5.24)-6f42c1?style=flat-square)](#2-浏览或检出全部-45-个历史中间版本v455--v524)
[![NEON Parity](https://img.shields.io/badge/ARM64%20NEON%20Parity-max__abs__diff%20%3D%200-2EA043?style=flat-square)](#实机测试基准数据--real-z-8-hardware-benchmarks)
[![QEMU Part C](https://img.shields.io/badge/Real--RTOS%20QEMU%20Part%20C-73%2F73%20PASS-2EA043?style=flat-square)](#c-523--c-524-门禁验收摘要)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

---

## 目录 / Table of Contents

- [概览与版本对比 / Overview & Highlights](#概览与版本对比--overview--highlights)
- [系统总体架构与 15-Hook 注入点总表 / System Architecture & 15-Hook Map](#系统总体架构与-15-hook-注入点总表--system-architecture--15-hook-map)
- [从 `C 4.52` 到 `C 5.24` 逐版本完整演进 / Complete Chronological Changelog](#从-c-452-到-c-524-逐版本完整演进--complete-chronological-changelog)
  - [阶段一：`C 4.52` → `C 4.64`（EL1 探针基座、休眠修复、5–7 Hz 呆鸟伺服防抖与反向制动）](#阶段一c-452--c-464el1-探针基座休眠修复57-hz-呆鸟伺服防抖与反向制动)
  - [阶段二：`C 4.66` → `C 4.76`（硬件 NeuPro-S NPU 编译器、双骨架 60 Hz 真并行与零 CPU 视觉负载）](#阶段二c-466--c-476硬件-neupro-s-npu-编译器双骨架-60-hz-真并行与零-cpu-视觉负载)
  - [阶段三：`C 4.77` → `C 4.83`（H20 20fps 高压连拍自稳态、清障去阻尼与纯 NPU 静默日常版）](#阶段三c-477--c-483h20-20fps-高压连拍自稳态清障去阻尼与纯-npu-静默日常版)
  - [阶段四：`C 4.84` → `C 5.13`（16 窗 Batch-8 NEON Neural PDAF、多镜头自动标定与 `D == 1` 全速红框救援）](#阶段四c-484--c-51316-窗-batch-8-neon-neural-pdaf多镜头自动标定与-d--1-全速红框救援)
  - [阶段五：`C 5.14` → `C 5.24`（Hook #15 副厂 HyperVCM 四区伺服护栏、`NPD1 v2` 物理编码器真值采集与 `Z8-NPDNet-v3`）](#阶段五c-514--c-524hook-15-副厂-hypervcm-四区伺服护栏npd1-v2-物理编码器真值采集与-z8-npdnet-v3)
- [核心技术专题深度解析 / Key Engineering Deep Dives](#核心技术专题深度解析--key-engineering-deep-dives)
- [实机测试基准数据 / Real Z 8 Hardware Benchmarks](#实机测试基准数据--real-z-8-hardware-benchmarks)
- [仓库目录结构 / Repository Layout](#仓库目录结构--repository-layout)
- [验证与工具使用指南 / Verification & Tools](#验证与工具使用指南--verification--tools)

---

## 概览与版本对比 / Overview & Highlights

本项目完整记录并开源了围绕 **Nikon Z 8（EXPEED 7：4× Cortex-A57 + 专用 NeuPro-S NPU + IPU）** 从官方 `C 3.11` 固件基线出发，自 **`C 4.52`** 起步、历经 **45 个实机验证** 持续演进至 **`C 5.24` (`05.24.00`)** 的全栈工程成果——涵盖裸机 EL1 C/ARM64 汇编探针源码、EXPEED 7 NeuPro-S `qdata` 编译器、自训双骨架 NPU 与纯整数 INT8 多镜头编码器真值 Neural PDAF（`Z8-NPDNet-v3`）训练量化管线、Hook #15 副厂 HyperVCM 马达伺服护栏、静态与指令级审计套件、真实 RTOS QEMU Part C 验收框架，以及各代遥测/波形解析工具。

This repository documents and open-sources the complete engineering lineage on **Nikon Z 8 (EXPEED 7)** from **`C 4.52`** through **`C 5.24` (`05.24.00`)**, spanning bare-metal AArch64 EL1 hooks, the NeuPro-S NPU `qdata` codec/compiler, self-trained dual-skeleton NPU models, the pure-integer **16-window (`4×4`) Batch-8 ARM64 NEON Multi-Lens Encoder-Truth Neural PDAF (`Z8-NPDNet-v3`)** engine, **Hook #15** HyperVCM 4-zone servo guard, **universal `NPD1 v2` physical encoder capture**, static/assembly/QEMU verification suites, and telemetry parsers.

### 关键代际能力对比（Official `C 3.11` vs `C 4.83` vs `C 5.13` vs `C 5.23` vs `C 5.24`）

| 维度 | Official `C 3.11` | `C 4.83`（双骨架 NPU 静默版） | `C 5.13`（`v1` 静默版） | `C 5.23`（**`Z8-NPDNet-v3` + Hook #15 四区护栏**） | `C 5.24`（**通用 `NPD1 v2` 采集版**） |
|---|---|---|---|---|---|
| **主体识别架构** | 原厂 9 大网络 | 原厂 + `0x1F` 人像 + `0x20` 鸟类骨架 **60 Hz NPU 真并行**（`C 5.14` 实证原厂通用识别共存） | 同 `C 4.83` | 同 `C 4.83` | 同 `C 4.83` |
| **5–7 Hz 呆鸟抽风 / 过冲** | 存在典型 5–7 Hz 微幅拉风箱 | Hook #4 光圈死区（`5.0×F μm`）+ Hook #9 反向制动；人像模式自动旁路 | 同 `C 4.83` | 同 `C 4.83` | 同 `C 4.83` |
| **相位对焦（PDAF）引擎** | 原厂传统互相关 SAD | 原厂传统互相关 SAD | Hook #14 `Z8-NPDNet-v1`（`0.467 ms` / 120 Hz） | **Hook #14 `Z8-NPDNet-v3` 多镜头编码器真值模型（`1.16 KB` INT8，`max_abs_diff = 0`）** | 100% 只读采集（96 槽 `Z8NPD00..95.BIN` + 实时编码器/光圈） |
| **副厂 HyperVCM 伺服护栏** | 无（唯卓仕 135/1.8 反向幽灵 `op=3` 占比 `75%`） | 无 | 无 | **Hook #15（`0x40E0FCA0`）4 区间前馈 + 350 ms 换向冷却**（仅 `Profile 1`，NIKKOR `Profile 0` `0/0/0` 旁路） | 未启用（纯只读采集） |
| **实机光学精度 / 动态追焦** | 唯卓仕动态滞后 `12.09 px` | — | 唯卓仕 `0.206 px` MAE | **NIKKOR 24-70/2.8 S：`0.1924 / 0.2006 px` MAE，`<0.5 px = 95.46%`**；**唯卓仕 135/1.8：`<1.0 px = 99.72%`，`<2.0 px = 99.99%`，动态滞后 `2.88 px`（`-37.3%`），`0` 反向 `op=3`** | 拟合编码器真值中位误差 `0.12–0.36 px` |
| **重度 `f/1.8` 焦外抗误锁** | 原厂拒判 | — | 192 帧 `0` 误触发 | **远焦 `f/1.8` 虚化硬负样本误锁 `98.9% → 0.2%`（近距 `0.0%`）**；现场 `-30 px` 全红框平稳救回 | — |
| **Hook 数量 / 128 KiB 主洞占用** | `0` / `0 B` | `13` / `60,807 B`（余 `70,265 B`） | `14` / `85,336 B`（余 `45,736 B`） | **`15` / `92,360 B`（余 `38,712 B`）** | `14` / `65,271 B`（余 `65,801 B`） |

> **⚠️ Legal & Safety Disclaimer / 法律与安全声明**
> 本仓库**不包含**任何尼康官方固件二进制镜像（如官方 `Z_8_0311.bin` 或打包后的 `99 MB` 固件 `.bin` 文件），也不包含任何从原厂提取的私有模型权重；仓库中仅包含自主编写的 C/ARM64 汇编源码、Python 训练/审计/验证脚本、纯自训轻量级 INT8 权重与开源技术文档。所有研究仅用于技术交流、嵌入式视觉/对焦算法学习与个人设备实验。
>
> This repository contains **NO proprietary Nikon firmware binaries or extracted vendor weights**. It includes only original C/AArch64 source code, Python training/auditing/verification scripts, self-trained INT8 weights, and technical documentation.

---

## 系统总体架构与 15-Hook 注入点总表 / System Architecture & 15-Hook Map

### 整体数据流与双核/NPU 协同架构

```mermaid
flowchart LR
    subgraph NPU["EXPEED 7 Hardware NPU + IPU (Zero CPU Vision Load)"]
        S1["Stock Stage-1 Subject Det\n(All 9 Stock Subject Models Intact)"]
        SK1F["0x1F People 10-pt Skeleton\n(NeuPro-S NPU, 60 Hz Parallel)"]
        SK20["0x20 Bird 7-pt Skeleton\n(NeuPro-S NPU, 60 Hz Parallel)"]
        UPIN["H1/H2/H3 + H13 Stage-2\nUPIN Injection & FUS1 Fusion\n(Tree-Peek / H20 Pressure Guard)"]
        S1 --> UPIN
        SK1F --> UPIN
        SK20 --> UPIN
    end

    subgraph PDAF["Hook #14: Full Active 16-Window (4x4) Neural PDAF (CPU0, 120 Hz)"]
        RAW["Live Nikon PDAF Grid\n16 x (L[65], R[65]) Raw SAD Curves"]
        NORM["64/32-bit Word Copy +\n1-Div Bit-Exact Reciprocal Norm"]
        NEON["Z8-NPDNet-v3 Batch-8 NEON\n(Multi-Lens Encoder Truth, 0 FP, ~0.47 ms)"]
        MASK["mode==2 Non-Zero Support Mask\n+ Disjoint Guard (>7 lag)"]
        LENS["Live Multi-Lens Auto-Router\n(LensModel + F_Q8 + Z-Root)"]
        ACT["Scheme-B Active Writeback\n(Pure 1.0x + D==1 Motor Vote\nrec + 493-Win Grid A/B/D/E)"]
        RAW --> NORM --> NEON --> MASK --> LENS --> ACT
    end

    subgraph SERVO["Nikon Z 8 120 Hz AF Servo + Hook #15 HyperVCM Guard"]
        AF["Nikon Main AF Voter (D < 2)\n+ H4 Static Deadband (5.0xF um)\n+ H7/H8 Spatial Vote & Coast\n+ H9 Overshoot Reverse Brake"]
        H15["Hook #15: Servo op=3 Guard (0x40E0FCA0)\nProfile 1 (Viltrox 135/1.8) 4-Zone + 350ms Cooldown\nProfile 0 (NIKKOR) 100% Bypass"]
        AF --> H15
    end

    subgraph TELEM["CPU1 Lock-Free Telemetry (Disabled in Silent Builds)"]
        SHD["Z8NPDSHD.BIN (NSH1 v5+, 62,472 B)\nScorecard + 320-Frame Ring + Encoder + Lens Probe"]
    end

    UPIN -->|"60 Hz Box & Eye Tracking"| AF
    ACT -->|"120 Hz Calibrated Defocus (D==0/1)"| AF
    LENS -.->|"Seqlock Snapshot"| SHD
```

### EXPEED 7 裸机 EL1 内存与代码洞预算

| 内存区域 | 虚拟地址 / 固件偏移 | 总容量 | 占用与用途说明 |
|---|---|---|---|
| **第一代码洞（First Cave）** | `0x40BA0000 .. 0x40BBFFFF` | `128 KiB` (`131,072 B`) | 15 个 Hook Trampoline、`UPIN/FUS1/L2/R19/R20/R21/R22` 全套逻辑、`Z8-NPDNet-v3` Batch-8 NEON 内核（`1.16 KB` INT8 权重）与 Hook #15 四区护栏。**`C 5.23` 占 `92,360 B`（余 `38,712 B`）；`C 5.24` 采集版占 `65,271 B`（余 `65,801 B`）；`C 5.13` 静默版占 `85,336 B`（余 `45,736 B`）** |
| **第二代码洞（Second Cave）** | `0x40BC0000 .. 0x40BDFFFF` | `128 KiB` (`131,072 B`) | **`0 B` 使用**（全程保持干净未触碰） |
| **私有 RW 演算/遥测窗** | `0xA101C0000 .. 0xA101D3FFF` | `80 KiB` | `0x00000..0x03FFF` `z8_npd_workspace_t`（16 KiB，CPU0 独占零锁）；`0x04000..0x13407` 原子 `Z8NPDSHD.BIN` 镜像（`62,472 B`）；`0x13C00..0x13FFF` `z8p_npd_shadow_state_t`（`<=1 KiB`） |
| **安全 RAM 三窗边界** | `0x40000000..0x80000000`<br>`0x840000000..0xB00000000`<br>`0xC40000000..0xF00000000` | — | 所有指针解引用均做对齐与三窗 DDR 边界检查，严格拒访 MMIO（`0x10000000`、`0xB80000000`），禁用 `AT S1E1R` / `PAR_EL1` |
| **NPU `0x1F` 人像骨架槽** | EG `0x1CAF7E0` | `1,083,248 B` | 16 层卷积自训 NeuPro-S 人像 10 点骨架，复用闲置动物槽 |
| **NPU `0x20` 鸟类骨架槽** | EG `0x1BB0E30` | `1,042,864 B` | 15 层卷积自训 NeuPro-S 鸟类 7 点骨架，复用闲置车辆槽 |

### 全部 15 个字节级校验 Hook 注入点总表（基线：Nikon Z 8 `C 3.11`）

| # | 名称 | 虚拟地址 (VA) | EG 偏移 | 原指令字节 / 跳转 | Trampoline 符号 | 引入版本 | 核心职责 |
|---|---|---|---|---|---|---|---|
| **1** | Result | `0x40DFF680` | `0x00C9F680` | `e00314aa` / `b` | `z8_probe_result_trampoline` | `C 4.52` | AF 结果汇聚、帧号心跳与私有控制窗观测 |
| **2** | Publish | `0x40DB56E0` | `0x00C556E0` | `ff0302d1` / `b` | `z8_probe_publish_trampoline` | `C 4.52` | 主体框发布、`vis.(cx,cy)` 全主体同步与 `UPIN` 上游框注入 |
| **3** | Spawn | `0x403805BC` | `0x002205BC` | `fa0f1bf8` / `b` | `z8_probe_spawn_trampoline` | `C 4.52` | CPU1 低优先级常驻服务拉起、休眠门控与 `epoch` 守卫 |
| **4** | Static Servo | `0x40E0E810` | `0x00CAE810` | `3f510b71` / `b` | `z8_probe_static_servo_trampoline` | `C 4.55` | 100 Hz 真 AF-C 静态光圈联动死区（`5.0×F μm`），根治 5–7 Hz 呆鸟抽风；`C 4.78` 起人像模式自动旁路 |
| **5** | Mode Tap | `0x40DFF66C` | `0x00C9F66C` | `880240b9` / `b` | `z8_probe_mode_tap_trampoline` | `C 4.52` | AF 模式、主体模式（`mode_2c94`）与实时状态采集 |
| **6** | Cand Tap | `0x410F2F38` | `0x00F92F38` | `08658352` / `b` | `z8_probe_cand_tap_trampoline` | `C 4.52` | `b2p` 26 槽候选池（`cand26`）读取与远距小目标救援 |
| **7** | R19 Vote | `0x40E1F854` | `0x00CBF854` | `e5b8ff97` / `b` | `z8_probe_r19_vote_trampoline` | `C 4.52` | `R19` 真实 3×3 空间深度一致性投票（`T = 12,800`）与中心眼加权 |
| **8** | R19 Err | `0x40DFFC78` | `0x00C9FC78` | `400f00b9` / `b` | `z8_probe_r19_err_trampoline` | `C 4.52` | `R19` `2·T` 原始误差遮挡惯性滑行（coasting）；`C 4.79` 起人像无条件旁路 |
| **9** | Rev Brake | `0x40E0EB30` | `0x00CAEB30` | `6a010094` / `bl` | `z8_probe_rev_brake_trampoline` | `C 4.56` | `R22` 远到近过冲反向制动（`350 ms` 窗、`≥12` counts）；人像模式自动旁路 |
| **10** | H2 (`0x1F`) | `0x40FE76A8` | `0x00E876A8` | `ff8302d1` / `b` | `z8_probe_h2_trampoline` | `C 4.66` | 读取 NeuPro-S `0x1F` 人像 10 点骨架输出；`skip[2]` 清零防虚假动物框合并 |
| **11** | H3 (`0x20`) | `0x40FE7E68` | `0x00E87E68` | `ffc302d1` / `b` | `z8_probe_h3_trampoline` | `C 4.66` | 读取 NeuPro-S `0x20` 鸟类 7 点骨架输出；`C 4.82` 无条件 `skip[3]=1` 防 `0x40FEEDF4` 虚假车辆合并 |
| **12** | H1 Launch | `0x40FEBA20` | `0x00E8BA20` | `682a40b9` / `b` | `z8_probe_h1_trampoline` | `C 4.66` | 在 384×256 YUV420 注册后置位 `0x10`（人像）/`0x04`（鸟类），零 Nikon 函数调用原生拉起硬件 NPU 并行推理 |
| **13** | S2 Eye | `0x40FEA1E0` | `0x00E8A1E0` | `04f3ff97` / `bl` | `z8_probe_s2_trampoline` | `C 4.74` | Stage-2 精眼协同、`d0_0` 同帧接力、跨帧隔离与极速回锁 |
| **14** | Neural PDAF | `0x40E2C1A4` | `0x00CCC1A4` | `3005fc97` / `bl` | `z8_probe_npd_trampoline` | `C 4.84` | `4×4` 16 窗原始波形采集（`C 4.84 / 5.22 / 5.24`）→ Shadow（`C 4.85`）→ 120 Hz 全主动 NEON Neural PDAF 写回（`C 5.00..5.23`） |
| **15** | Servo op=3 Guard | `0x40E0FCA0` | `0x00CAFCA0` | `0efdff97` / `bl` | `z8_probe_servo_op3_trampoline` | `C 5.20` | 拦截 `op=3` 连续速度前馈指令，仅对 `Profile 1`（唯卓仕 135/1.8 HyperVCM）启用 4 区间前馈与 350 ms 换向冷却；原厂 NIKKOR `Profile 0` 100% 无损旁路 |

---

## 从 `C 4.52` 到 `C 5.24` 逐版本完整演进 / Complete Chronological Changelog

> 下方完整梳理了从 `C 4.52` 到 `C 5.24` 的全部工程里程碑与子版本，所有 45 个可独立回溯的中间版本均已归档至 `releases-archive` 分支与 Git Tag（`v4.55` .. `v5.24`）。

---

### 阶段一：`C 4.52` → `C 4.64`（EL1 探针基座、休眠修复、5–7 Hz 呆鸟伺服防抖与反向制动）

#### `C 4.52` (`04.52.v3 / 04.52.r6 / 04.52.rJ`) — EXPEED 7 双核裸机探针基座与 `R19` / `L2`
* **128 KiB 第一代码洞工程纪律**：确立 `0x40BA0000` 裸机 EL1 探针安全红线——非 worker 路径零浮点/零 NEON、零 `.data/.bss` 静态写段、全部外部指针经过 DDR 边界校验，并由 Hook #3 拉起 CPU1 低优先级常驻服务。
* **`R19` 空间深度一致性投票与遮挡惯性滑行**：
  * Hook #7（`0x40E1F854`）实现真实 `3×3` 空间深度一致性投票（沿用原厂阈值 `T = 12,800`），抑制单窗前景杂草/树枝穿插干扰；
  * Hook #8（`0x40DFFC78`）实现 `2·T` 原始误差遮挡惯性滑行（coasting），目标瞬时遮挡时不盲目冲向背景。
* **`L2` 自适应齿轮与早期 CPU 视觉验证**：实现 Gear 0/1/2 自适应切换（`56×104` 采样窗）、Hook #6 `b2p` 26 槽候选池（`cand26`），并在 CPU 端完成初代 Slim / VetoNet / Land5 / NanoBird NEON 推理链路与 `Z8AI` 二进制格式验证。

#### `C 4.53` (`04.53.00 / 04.53.01 / 04.53.02-DIAG`) — P0 自动休眠死机根治与超安全诊断探针
* **`04.53.00`**：固化 `04.52.rJ`（Run #31）经过实机验证的 AF / AI / PDAF 与 Hook #7/#8 算法基线。
* **`04.53.01`（P0 自动休眠热修复）**：彻底定位并根治真机自动休眠/待机切换时的死机根因，落地 F1–F6 六项系统级加固：
  * 严格 LiveView/待机门控（`lv_active_cv` `1000 ms` 超时自动静默）；
  * 全面禁止在 EL1 探针中使用 `AT S1E1R` / `PAR_EL1` 地址翻译指令；
  * 加固 spawn/veto 生命周期守卫并引入 `epoch` 世代号追踪。
* **`04.53.02-DIAG`**：打造仅 `4 KiB` 的超轻量只读睡眠/启动/TCB/钩子诊断探针（`0x200..0x2FF` 计数器），在实机上验证全待机-唤醒循环零异常。

#### `C 4.54` (`04.54.00 / 04.54.01 / 04.54.02-AFPROBE / 04.54.03-AFPROBE2`) — Phase R20 全主体同步与 CONTAF 实机测绘
* **`04.54.00 / 04.54.01`（Phase R20 干净隔离版）**：
  * 全主体 `vis.(cx, cy)` 坐标同步覆盖人像/动物/鸟类/车辆/飞机五大类（`vis_class = 1..5`，统一映射至 `1024×680`）；
  * 引入 Gear 2 分主体类别上限、人眼 Land5 精修与 `1:1` `96×64` 远距小鸟救援。
* **`04.54.02-AFPROBE` & `04.54.03-AFPROBE2`**：保持 8 个 Hook 不变，先后将只读观测 Hook #4 迁移至 `0x40DFBDB0` 与真 AF-C 合流点 `0x40DFC2D0`，完成 4 档光圈实拍差分采样，彻底摸清尼康 100 Hz CONTAF 马达/死区状态机。

#### `C 4.55` (`04.55.00`) — Phase R21 静态 AF-C 零速伺服（永久根治 5–7 Hz 呆鸟抽风）
* 将 Hook #4 正式迁移定型到静态照片 100 Hz AF-C 核心决策点 **`0x40E0E810`**（`z8_probe_static_af.c` / `stage_r21_servo.S`）。
* 引入与实时光圈联动的连续死区 **`5.0 × F μm`**（钳位在 `10–32 μm` 区间），配合 2 帧同号 `≤ 80 ms` 微步确认（FTZ 转接镜头 `3/8` 阻尼、原生 Z 口 `5/8` 阻尼），并在离焦超过死区 `2.5×` 时立刻 **`1.0×` 零延迟全速直通**。
* **实机效果**：彻底终结尼康 Z 8 在枝头呆鸟、静态人像等微颤场景下经典的 **5–7 Hz 周期性微幅拉风箱抽风**。

#### `C 4.56`–`C 4.57` (`04.56.00 / 04.57.00`) — Phase R22 远到近过冲反向制动
* 新增 **Hook #9（`0x40E0EB30`）**（`z8_probe_rev.c` / `stage_r22_rev.S`，总计 9 个 Hook）：
  * 在 `350 ms` 时间窗内监测马达方向反转，设定编码器微反向门槛 `≥ 12 counts`；
  * 第 1 次反向施加 `0.50×` 制动，第 2 次及以上施加 `0.375×` 制动，反转瞬间清零 `op==3` 速度预测器的超前量；
  * 与 Hook #4 严格互斥，单向追焦移动全程 `1.0×` 零介入。

#### `C 4.58`–`C 4.62` (`04.58.00`–`04.62.00`) — People-Eye 抗树干偷窥与类型无关修复
* **Hook #7 中心眼 `3×` 权重**：当 `vis_class == 1`（人像）时对精确眼部中心窗施加 `3×` 空间权重，避免贴近树干/门框露头时被前景树干抢焦。
* **同帧 17×29 网格对齐**：引入 `z8p_b2_vis_any()` 让 Hook #7 的 17×29 网格在当帧立即对准新眼位；`C 4.62` 完成人眼识别的类型无关性修复。

#### `C 4.63`–`C 4.64` (`04.63.00 / 04.64.00`) — 20 fps 原生眼优先让位与 NP2K 原型孵化
* **`C 4.63`（Native-Eye Yield）**：在生产版中彻底停用导致 `1.24× P0` 头颈框漂移的 `REFINE_P4`，确立「原生眼绝对优先让位」策略——仅在树干遮挡或剧烈甩头丢失原生眼时，才由 P0/P1 upper-head 合成接管。
* **`C 4.64`**：确立 `RB_MIN_DELTA = 12` 反向制动微步下限，并启动 EXPEED 7 硬件 NeuPro-S NPU（`NP2K`）首批原型验证。

---

### 阶段二：`C 4.66` → `C 4.76`（硬件 NeuPro-S NPU 编译器、双骨架 60 Hz 真并行与零 CPU 视觉负载）

#### `C 4.66` (`04.66.00`) — 双骨架硬件 NPU 首版接入（Hooks `9 → 12`，probe `124,872 B`）
* **EXPEED 7 NeuPro-S `qdata` 编译器（`npu_compiler/`）**：逆向打通尼康 NeuPro-S NPU 权重的 `qdata` 压缩编解码协议并建立闭环单测。
* **双骨架 NPU 自训与零侵入槽位替换**：
  * 自训 **`0x1F` 人像 10 点骨架模型**（`1,083,248 B`，16 层卷积，写入 EG `0x1CAF7E0`），复用人像模式下闲置的动物槽；
  * 自训 **`0x20` 鸟类 7 点骨架模型**（`1,042,864 B`，15 层卷积，写入 EG `0x1BB0E30`），复用鸟类模式下闲置的车辆槽。
* **新增 `H1 / H2 / H3` 三处 NPU 钩子**：
  * `H1`（`0x40FEBA20`）：零 Nikon 函数调用，仅在 `384×256` YUV420 注册后向 `*(u32*)(ctx + 0x28)` 置位 `0x10`（人像）或 `0x04`（鸟类），由尼康原生管线 `0x40FEBC24` / `0x40FE9F8C` 自动完成 DSP 会话启动、`0x1D` 权重加载、并行执行与待机回收；
  * `H2`（`0x40FE76A8`）与 `H3`（`0x40FE7E68`）：读取 `12 B` 步长骨架检测框并将原槽计数清零，杜绝界面误画动物/车辆框。

#### `C 4.67` (`04.67.00`) — `ELF3` 外置后处理标定（probe `125,688 B`）
* 基于 `C 4.66` 实机回传的 `Z8BRNP2K.BIN` 日志，重写 `ELF3` 后处理标定表（`ClassEffectiveTh`、`ClassReferenceTh`、`Threshold`、单调线性映射 `Cv[m] = m / 1000.0f` 与 `CvIndex`），解决首版骨架输出分数标定失配问题。

#### `C 4.68` (`04.68.00`) — `FUS1` 融合、`UPIN` 上游框注入与三窗 RAM 边界（probe `127,416 B`）
* 根据 `C 4.66` 实机内存转储中捕获的高地址缓存别名 `0xE19421800`，确立 EXPEED 7 完整的三窗安全 DDR 边界检查（`0x40000000..0x80000000`、`0x840000000..0xB00000000`、`0xC40000000..0xF00000000`）。
* 落地 `FUS1` 多路融合与 `UPIN` 上游框注入协议，使骨架头部/眼部推理结果能够直接喂给尼康原厂跟踪器。

#### `C 4.70`–`C 4.71` (`04.70.00 / 04.71.00`) — 彻底退役 CPU 视觉模型，60 Hz 硬件真并行（probe `127,416 B → 49,332 B`！）
* **`C 4.70`（Skeleton Master）**：确立硬件骨架作为全系统主体识别主控中枢。
* **`C 4.71`（里程碑减重与 60 Hz 真并行）**：
  * **彻底退役全部 CPU 端视觉 AI Blob（`0 B` CPU 视觉运算负载）**，探针占用从 `127,416 B`（仅余 `3,656 B`）骤降至 **`49,332 B`**，一次性释放 **`81,740 B`** 第一代码洞空间与 100% Cortex-A57 / CPU2 算力（为后续 `C 4.85+` Neural PDAF 腾出关键跑道）；
  * `0x1F` / `0x20` 双骨架与原厂 Stage-1 在硬件 NeuPro-S NPU 上实现 **60 Hz 满帧真并行**。

#### `C 4.72`–`C 4.73` (`04.72.00 / 04.73.00`) — 树后遮挡人物追焦与干净交接（probe `54,016 B → 57,424 B`）
* 针对人物藏身树干后露半张脸/侧身穿梭等高难遮挡场景，优化 `UPIN` 头部锚点与遮挡恢复交接逻辑，显著降低丢框与背景抢焦。

#### `C 4.74`–`C 4.76` (`04.74.00`–`04.76.00`) — 新增 Hook #13 `S2` 精眼协同与原生极速锁焦（Hooks `12 → 13`，probe `60,699 B → 62,595 B`）
* **`C 4.74`**：新增 **Hook #13 `S2`（`0x40FEA1E0`）** 接入 Stage-2 精眼阶段，让 `0x1F` 骨架先验与原生精眼形成低延迟智能协同；
* **`C 4.75`–`C 4.76`**：打通快速主体交接（fast-track）与原生快速锁焦（native fast-lock）链路。

---

### 阶段三：`C 4.77` → `C 4.83`（H20 20fps 高压连拍自稳态、清障去阻尼与纯 NPU 静默日常版）

#### `C 4.77` (`04.77.00`) — H20 20fps 极速锁焦（probe `62,963 B`）
* 解除 `0x1F` 连续启动限制，移除 `H13` 冗余限流规则 `rule2`，打通 `FUS1` H20 Case-2 桥接，让 `UPIN` 将头/眼/身体框直注尼康原生 Bucket `0 / 1 / 2 / 4 / 5`。

#### `C 4.78` (`04.78.00`) — 人像模式干净无阻尼 AF（probe `62,987 B`）
* 在人像模式（`mode_2c94 == 2`）下自动旁路 Hook #4 / #7 / #9 呆鸟阻尼器，恢复 `1.0×` 尼康原厂高速转头/迎面跑动瞬态响应；而在鸟类/动物/自动模式下完整保留全部 5–7 Hz 防抽风与反向制动机制。

#### `C 4.79` (`04.79.00`) — 干净合并与零延迟 `H13`（probe `63,091 B`）
* `H8` 在人像模式下无条件旁路、`H2` 无条件置位 `skip[2]`（同时保持 `UPIN` 完整注入）、`FUS1` Case-2 `mode0` 精确无超前输出、`H13` 实现零额外帧延迟。

#### `C 4.80` (`04.80.00`) — H20 总线压力自稳阀与第 4 处呆鸟阻尼收口（probe `63,323 B`）
* **H20 总线压力保护阀**：常规负载下 100% 全速发射 `0x1F`，在极端总线高压（标志 `0x713 / 0x703`）下自动切换为 `1-on / 1-off` 自稳节流；一旦检测到遮挡瞬间强制零跳帧，总线压力回落后自动恢复满速。
* 彻底关闭人像模式下残余的第 4 处呆鸟阻尼，进一步提升人像快速转头与进出画面的合焦干脆度。

#### `C 4.81` (`04.81.00`) — H20 `d0_0` 同帧接力与 `Tier3 / Tier4` 极速回锁（probe `63,507 B`）
* 修复 H20 高速连拍下 `d0_0` 骨架结果被丢弃的问题：在 Hook #13 引入 `d0_0` 同帧接力与严格跨帧隔离，新增 `up_lock` `350 ms` 自动释放机制，以及 `Tier3 Face880` 与 `Tier4`（`40 px` 确认 / `60 px` 拒绝）极速回锁策略。

#### `C 4.82` (`04.82.00`) — 鸟类 `H3` 干净合并修复（probe `63,555 B`）
* 定位并根治鸟类模式下 `H3`（`0x40FEEDF4` / `frame_ctx + 0x2733`）残留触发虚假车辆合并的隐患，统一改为无条件 `skip[3] = 1`。

#### `C 4.83` (`04.83.00`) — 纯双骨架 NPU 静默日常版（probe `60,807 B`，洞余 `70,265 B`）
* 引入 `Z8P_NP2K_CARD_LOG_ENABLED = 0` 开关裁除 `Z8BRNP2K.BIN` 写卡开销，定型稳定可靠、零存储卡探针写入的纯双骨架 NPU 日常主力版本。

---

### 阶段四：`C 4.84` → `C 5.13`（16 窗 Batch-8 NEON Neural PDAF、多镜头自动标定与 `D == 1` 全速红框救援）

#### `C 4.84` (`04.84.00`) — 原始 `4×4` 16 窗硬件 SAD 波形采集与一期逆向（Hooks `13 → 14`，probe `64,931 B`）
* **新增 Hook #14（`0x40E2C1A4`，替换原厂 `bl 0x40d2d664`）**：在尼康 `0x40DF2E18` PDAF 行循环刚完成时，以零侵入只读方式抓取围绕活跃对焦区域的 `4×4` 16 窗原始 `2 × 65`（`L[65] / R[65]`）硬件相位 SAD 波形、帧元数据与每窗状态，打包写入 `Z8NPD00..23.BIN`。
* **字节级逆向尼康离焦线性化链**：完整反汇编并验证 `0x40DF9538` 定点离焦换算公式与 `0x40DF9938` 大离焦非线性分段压缩表（详见 [docs/neural_pdaf_re_spec.md](docs/neural_pdaf_re_spec.md)），并完成尼康原厂 `24-70mm f/2.8 S` 与唯卓仕 `AF 135/1.8 LAB Z` 多组实拍原始波形采集。

#### `C 4.85` (`04.85.00`) — `Z8-NPDNet-v1` 训练与 ARM64 NEON Batch-8 Shadow Mode（probe `75,324 B`）
* **纯整数轻量化神经相位网络 `Z8-NPDNet-v1`**：基于实机原始波形与物理光学数据增强（含枝叶双峰干扰、低反差、大离焦、截断边缘）完成 QAT 量化训练，全部 INT8 权重仅 **`1.2 KB`**（`firmware/src/z8_npd_weights_int8.h`）。
* **ARM64 NEON Batch-8 推理核**：实现 8 窗并行整数 NEON 卷积与空间融合（`z8_npd_infer_neon.c`），在 16 帧盲测校验向量（`neural_pdaf/parity/parity_vectors.bin`）上与 Python 整数参考 / 标量 C 达成 **`max_abs_diff = 0`（位精确一致）**。
* **CPU1 无锁遥测记分卡 `Z8NPDSHD.BIN` (`NSH1 v1`, `62,472 B`)**：通过 seqlock + `dmb ish` 实现 CPU0 计算与 CPU1 定期刷盘完全解耦；实机只读 Shadow Mode 验证 1,746 帧达 `0.449 px` MAE，初代 16 窗推理耗时 `1.93 ms`。

#### `C 5.00` (`05.00.00`) — Fast Kernel v2（`4.14×` 提速）+ Scheme-B 全主动写回（probe `85,144 B`）
* **Fast Kernel v2 内核重构（`1,930 us → 467 us`，提速 `4.14×`）**：
  * 将逐点除法替换为位精确 **`2^40 / rng` 单除法倒数乘法归一化** + 1 步误差修正；
  * 手写 8-lag 零填充无分支特化层卷积，实现 **`0` 浮点、`0` `SDOT`、`0 B` 卷积寄存器栈溢出**；
  * 16 窗实机纯推理压降至 **`0.467 ms`**，轻松稳守 Z 8 **120 Hz AF 周期（6–9 ms）**。
* **Scheme-B 全主动写回闭环**：
  * 将神经视差通过精确逆向的 `0x40DF9538` / `0x40DF9938` 无损转回尼康原生离焦单位，同步写回每窗记录 `rec`（`+0x004/0x014/0x018/0x088/0x08C/0x0C0/0x340/0x3AA/0x3B4`）与 493 窗全局网格 `A / B / D / E`；
  * 建立完整安全护栏：`0.25 px` 合焦微死区（保护原厂 `D == 0` 稳态零点）、`> 24 px` 跳变共识门限、`D == 3` 弱置信补窗与全红框共识救援。
* **实机成绩（NIKKOR Z 24-70mm f/2.8 S，2,286 帧 / 36,576 窗）**：干净窗 `0.200 px` MAE（整集 `0.275 px`）、`<0.5 px = 92.6%`、165 帧 120 Hz、成功救援 601 帧红框。

#### `C 5.10` (`05.10.00`) — `mode=2` 支撑掩码 + 实时多镜头自动标定 + 唯卓仕 135/1.8 优化（probe `88,280 B`）
* **彻底根治 `mode=2` 边缘 `-35.8 px` 假峰**：
  * 定位并修复在实拍中捕获的 `mode=2` 零填充边界假峰（例如 `Z8NPD11 fr1 w00` 真值 `+0.68 px` 却在零填充边缘跳出 `-35.11 px` / `q=240`）；
  * 新增 `(maskL[l] | maskR[l]) != 0` 非零支撑掩码读出与 `> 7 lag` 分离窗口拒判：`Z8NPD11 fr1 w00` 误差从 **`35.79 px → 0.04 px`**，全部 2,527 个原厂干净 `mode=2` 窗口 **`max_diff = 0.0000 px`**（零回退），唯卓仕 3,696 帧实拍 **`clamped_skip = 0`**。
* **实时多镜头自动路由（Live Multi-Lens Auto-Router）与 `NSH1 v3` 探针**：
  * 字节级定位并读取机身实时 DDR 中的 `LensModel`、`LensMake`、实时光圈 `F_Q8`、`mount_prop` 与 Z 口通讯根对象指纹，自动切换光学相心偏置（NIKKOR `-32 Q8` / 唯卓仕 135/1.8 与副厂大光圈 `-48 Q8`）并启用大光圈浅景深稀疏红框救援（192 帧重度虚化硬负样本 `0/192` 误触发）。
* **64/32-bit 字拷贝提速与实机表现**：唯卓仕 135/1.8 LAB Z Run 2（1,674 帧 / 15,809 干净窗）达成 `0.2224 / 0.2360 px` MAE、`<2.0 px = 99.97%`、`D == 3` 救援准确率 `86.5%`、双峰枝叶压缩胜率 `75.3%`。

#### `C 5.11` (`05.11.00`) — 副厂 2 帧通信延迟 Lead-Lag A/B 实机实验（probe `90,152 B`）
* 新增 `NSH1 v4` 遥测字段（`ll_lead / ll_brake / ll_damp / tierbc_redbox`），针对副厂镜头通信延迟开展 2 帧 Lead-Lag 补偿与 Tier B/C 红框救援实机实验。
* **重要实证工程发现（1,023 帧真机 A/B）**：在 Hook #14 上游施加 `BRAKE (0.75×)` / `LEAD (+0.25·Δ)` 反而导致收敛速度从 `-3.07 px/帧` 骤降至 `-0.03 px/帧`——反向证实上游人为畸变会污染尼康 `0x40E0E530` 内部速度估计器，并与唯卓仕内部 HyperVCM MCU 自身的闭环控制产生双重补偿冲突。

#### `C 5.12` (`05.12.00`) — 反汇编破解 `D < 2` 主投票门槛、纯净 `1.0×` 光学输出与 `D == 1` 全速红框救援（probe `89,432 B`，洞余 `41,640 B`）
* **决定性反汇编发现（`0x40E1F300` & `0x40E1F4DC`）**：
  * 完整反汇编尼康主 AF 投票循环发现核心过滤指令：`cmp w8 (#2), D[idx]; b.ls SKIP`——**原厂主投票器会静默丢弃所有 `D >= 2`（含 `D == 2`）的窗口，唯有 `D == 0` 或 `D == 1` 才能真正进入主投票池驱动马达！**
* **架构级双重修正**：
  * 彻底移除 `C 5.11` 的 Lead/Brake 上游畸变，恢复 **纯净 `1.0×` 光学真值**，让尼康原厂 `op==3` 速度预测器与镜头内部 MCU 闭环自然协同；
  * 将全部红框救援档位（收紧 Tier B 至 `≤ 2.0 px`、`max_q ≥ 112`）与 `D == 3` 补窗统一升级为 **`D == 1`（`sub = 0`）+ `1.0×` 全速驱动**。
* **唯卓仕 135/1.8 LAB Z 实机 1,155 帧（7,862 干净窗）刷新全项目历史最佳纪录**：
  * 光学精度：**`single_MAE = 0.2056 px`、`fused_MAE = 0.2074 px`**、**`<0.5 px = 92.9%`（`7,305 / 7,862`）**、`<1.0 px = 98.7%`、`<2.0 px = 99.92%`、`D == 3` 救援准确率 **`89.9%`（`1,263 / 1,405`）**、`clamped_skip = 0`；
  * 动态性能：423 帧稳跑 120 Hz，H20 `hook_avg = 712 us`；`D == 1` 大离焦红框回拉速度较 `C 5.11` 提升 **`3×`（`-2.00 px/帧`，2 帧拉回 `-3.66 px`）**，连续剧烈前后往复（`+16.4 ↔ -18.7 px`）全程 0 红框且落焦零过冲。

#### `C 5.13` (`05.13.00`) — 零写卡静默日常毕业版（probe `85,336 B`，洞余 `45,736 B`）
* 新增独立编译开关 `Z8P_NPD_CARD_LOG_ENABLED = 0`（完全隔离于 `Z8P_NPD_CAP_ENABLED` 与 `Z8P_NPD_ACTIVE_ENABLED`）。
* **100% 完整保留 `C 5.12` 的全部实时对焦、双骨架 NPU 与全主动 16 窗 Neural PDAF 算法**，同时在编译与链接阶段彻底裁除 `Z8NPDSHD.BIN`、`z8p_card_emit` 及全部 `.BIN` 路径字符串（`0` 个 `.BIN` 字符串，探针再缩减 `4,096 B` 至 `85,336 B`）。
* 全项门禁全绿通过：`109 / 109` 固件独立校验、`94 / 94` 终检、`73 / 73` 真实 RTOS QEMU Part C（确认存储卡仅存官方 `DCIM/` 与 `NIKON/`，**0 探针文件写入**）。

---

### 阶段五：`C 5.14` → `C 5.24`（Hook #15 副厂 HyperVCM 四区伺服护栏、`NPD1 v2` 物理编码器真值采集与 `Z8-NPDNet-v3`）

#### `C 5.14` (`05.14.00`) — NeuPro-S 原厂通用主体识别共存实证探针（probe `90,184 B`）
* 针对「替换 NeuPro-S 槽位是否影响原厂人/动物/鸟/车辆/飞机通用识别」的关键疑问，构建专用实机验证探针，在实机上直接证实 EXPEED 7 原厂 9 大主体识别网络与自训 `0x1F` / `0x20` 双骨架槽位**完整共存、零互斥、零退化**。

#### `C 5.15` (`05.15.00`) — 唯卓仕 135/1.8 反散景红框共识闸门与近距合焦微死区（probe `91,176 B`）
* 面向 `Profile 1`（唯卓仕 135/1.8）增加反散景红框共识闸门、2 帧同号确认与大光圈近距合焦微死区，进一步收紧近距大光圈单窗虚化抖动。

#### `C 5.16`–`C 5.19` (`05.16.00`–`05.19.00`) — 机身侧黑盒阶跃响应测绘、实时编码器与伺服命令口根因捕猎
* **`C 5.16`（机身侧黑盒阶跃响应测绘）**：在不解密第三方镜头加密固件的前提下，直接从 Z 8 机身侧对唯卓仕 135/1.8 Lab Z 的 HyperVCM 音圈马达做黑盒阶跃响应测绘。
* **`C 5.17`（实时镜头编码器与伺服遥测）**：字节级定位并直读 Z 8 机身实时镜头物理编码器 **`0xA037D1F20`** 与伺服目标位置 **`0xA037DB944`**，首次实现毫秒级闭环跟踪真实镜组位置。
* **`C 5.18`–`C 5.19`（AF-Service 与伺服命令口 `op=3/4` 根因捕猎）**：完整抓取尼康伺服命令分发路径，**彻底揪出唯卓仕 135/1.8 近距抽搐与过冲的真正元凶**——原厂伺服在近合焦或刚换向时频繁下发与真实相位离焦方向相反的 `op=3` 连续速度前馈指令（实机原厂固件中反向幽灵 `op=3` 占比高达 **`12 / 16 = 75.0%`**，直接引发 HyperVCM 马达剧烈符号翻转猛砸）。

#### `C 5.20` (`05.20.00`) — 新增 Hook #15（`0x40E0FCA0`）HyperVCM `op=3` 速度护栏（Hooks `14 → 15`，probe `92,200 B`）
* 在伺服指令分发点新增 **Hook #15（`z8_probe_servo_op3_trampoline`，VA `0x40E0FCA0` / EG `0x00CAFCA0`）**，仅在检测到 `Profile 1`（唯卓仕 135/1.8 Lab Z）时介入，拦截与 Neural PDAF 离焦方向相反或临近合焦的危险 `op=3` 速度前馈；**原厂 NIKKOR 镜头（`Profile 0`）100% 旁路不触碰**。
* **实机对比原厂固件（详见 [docs/benchmarks/c520_vs_stock_135lab_report.md](docs/benchmarks/c520_vs_stock_135lab_report.md)）**：反向幽灵 `op=3` 从 `12/16 (75%)` 彻底清零至 **`0/5 (0%)`**，符号翻转猛砸从 `4` 次降至 **`0` 次**，动态追焦中位误差从 `12.09 px` 骤降至 **`4.59 px`**。

#### `C 5.21` (`05.21.00`) — Hook #15 升级 4 区间速度前馈 + 350 ms 换向冷却（probe `92,360 B`）
* 结合尼康原厂 SSVCM 镜头控制策略，将 Hook #15 `z8p_servo_op3_guard_hook` 升级为精确的 **4 区间速度前馈 + 350 ms 换向冷却机制**：
  * `|disp| < 4 px` 或换向冷却 `350 ms` 内 `< 12 px` → 转精确位置指令 `op=4, vel=0`；
  * `4..12 px` 持续同向追焦 → 释放 **`3/8` 前馈**（`((int64_t)vel * 3) >> 3`），兼顾紧跟移动目标与零过冲；
  * `>= 12 px` 大离焦同向 → `0.5×` 高速追击；
  * 反号速度指令 → 一律转 `op=4, vel=0` 绝不反向猛砸。
* **两轮实机验证（唯卓仕 135/1.8 LAB Z）**：动态追焦中位滞后从 `C 5.20` 的 `4.59 px` 进一步降至 **`2.88 px`（两轮一致，再降 `-37.3%`）**，`<4.0 px` 占比翻倍（`35.7% → 68.7%–74.1%`），`<2.0 px` 跃升至 `31.3%`，全程 `0` 反向 `op=3`。

![Stock vs C 5.20 vs C 5.21 Real-Silicon Comparison on Viltrox 135/1.8 LAB Z](docs/benchmarks/c521_vs_c520_vs_stock_135lab.png)

#### `C 5.22` & `C 5.24` (`05.22.00 / 05.24.00`) — 通用多镜头 `NPD1 v2` 物理编码器真值自监督采集固件（probe `65,271 B`）
* 在纯只读 Hook #14 采集固件基础上升级为 **`NPD1 v2`** 协议：支持单次最多 **`96` 组文件（`Z8NPD00..95.BIN`）**，每帧同步写入实时物理编码器位置（`0xA037D1F20`）与伺服目标（`0xA037DB944`），文件头字节 `56..63` 同步记录实时光圈 `f_num_q8` 与 `mount_prop`，无需针对单镜头硬编码即可采集任意 Z 口/转接镜头的真实编码器物理真值！
* 实采并审计通过 3 组零泄漏编码器物理真值集（总计 171 文件 / 1,368 帧 100% CRC32 OK）：
  * 唯卓仕 `135/1.8 LAB Z` 中距（66 文件 / 528 帧，拟合中位误差 `0.36 px`，含 303 帧远焦 `f/1.8` 虚化硬负样本）与近距（66 文件 / 528 帧，3 分段编码器标定）；
  * NIKKOR `24-70mm f/2.8 S` 24mm 广角端（39 文件 / 312 帧，编码器斜率 `303.66 counts/px`）。

#### `C 5.23` (`05.23.00`) — `Z8-NPDNet-v3` 多镜头编码器真值神经相位模型（probe `92,360 B`，洞余 `38,712 B`）
* **全镜头联合物理编码器真值训练（`neural_pdaf/train/`）**：在 CUDA GPU 上联合训练 NIKKOR 24-70/2.8 S（`50mm` + `24mm`）+ 唯卓仕 135/1.8（中距 + 近距 + `f/1.8` 重度焦外硬负样本），总参数量仅 **`1,159 B`（`1.16 KB`）INT8**，ARM64 NEON Batch-8 校验 **`max_abs_diff = 0`**！
* **零泄漏盲测大跃升**：
  * NIKKOR `Suite1` 干净窗 MAE：**`0.695 / 0.721 → 0.244 / 0.276 px`**；
  * 未见全红框诊断集 `Z8NPD16` 救援窗数：**`5 → 10`（`10/10`）**；
  * 唯卓仕远焦 `f/1.8` 重度虚化误锁率：**`98.9% → 0.2%`（近距 `0.0%`）**！
* **实机双镜头全项验证**：
  * **唯卓仕 `AF 135/1.8 LAB Z`**：`<1.0 px = 99.72% (9,813/9,841)`、`<2.0 px = 99.99% (9,840/9,841)`、`<0.5 px = 91.73%`，实况 `-30 px` 全红框平稳救回（`seq 1030..1047`），纯 `f/1.8` 焦外 `nn_hc = 0` 干净拒判，`0` 反向 `op=3`，动态追焦 `<2.0 px = 33.3%`；
  * **NIKKOR `Z 24-70mm f/2.8 S`**：自动识别 `Profile 0` 且 Hook #15 `0/0/0` 完全旁路，刷新原厂镜头全项目最佳精度——**`single_MAE = 0.1924 px`、`fused_MAE = 0.2006 px`、`<0.5 px = 95.46%`、`<1.0 px = 99.42%`**、`D==3` 救援准确率 `88.3%`、`clamped_skip = 0`！

---

## 核心技术专题深度解析 / Key Engineering Deep Dives

### 1. 全主动 16 窗（`4×4`）Batch-8 NEON Neural PDAF 与 `D < 2` 主动写回机制
* **零栈溢出极速 NEON 内核（Fast Kernel v2）**：`z8_probe_npd_trampoline` 保存全部 `x0..x7, x30, q0..q31, fpsr, fpcr`（`0x260 B` 对齐栈帧），随后分两批 Batch-8 执行纯整数 INT8/INT16 卷积（`conv1 -> conv2 -> conv3 -> score + quality`）+ Stage-B 质量加权全局共识 + `3×3` 空间融合。全程 `0` 浮点、`0` `SDOT`、`0` 卷积栈溢出，实机 16 窗纯推理低至 **`454–467 us`**。
* **`mode=2` 非零支撑掩码 + 分离保护**：仅在 `(maskL[l] | maskR[l]) != 0` 支撑区间内做 5-tap 二次质心读出，并对物理不可能的分离窗口（`l0 > r1 + 7 || r0 > l1 + 7`）直接拒判，根除所有边缘零填充假峰。
* **纯净 `1.0×` 光学真值 + `D == 1` 马达主投票注入**：遵循 `0x40E1F300` / `0x40E1F4DC` 的 `D < 2` 主投票门槛，所有通过共识检验的红框救援与 `D == 3` 补窗直接以 `D = 1`（`sub = 0`）+ 纯净 `1.0×` 线性化离焦写入 `rec` 与全局网格 `A / B / D / E`，同时保留 `0.25 px` 合焦微死区与 `> 24 px` 异常跳变保护。

### 2. 实时多镜头自动识别与分镜头光学标定（Live Multi-Lens Auto-Router）
直接从字节级反汇编确认的机身 DDR 地址读取实时镜头身份（所有访问均受三窗 DDR 边界与对齐校验保护）：

| 数据源 | Z 8 `C 3.11` 实时 DDR 地址 | 用途 |
|---|---|---|
| EXIF `LensModel` | `0xA0456AADE` (ASCII) | 精确区分 `NIKKOR Z ...` 与 `Viltrox AF 135/1.8 LAB Z` 等副厂镜头 |
| EXIF `LensMake` | `0xA0456AAD8` (ASCII) | 厂商确认（如 `NIKON`） |
| AF 实时光圈 `F_Q8` | `*(u64 *)(0xA037DBA50 + 0x30) + 0x02` | 实时光圈（如 `f/1.8 = 0x1CD`, `f/2.8 = 0x2D4`） |
| 镜头卡口属性 `mount_prop` | `*(u64 *)(0xA037DBA50 + 0x28)` | 卡口与镜头属性字段（`mount_2c \| prop_44 << 16`） |
| Z 口镜头通讯根对象 | `*(u64 *)0xA03751398` | Z 口底层标定对象特征指纹（前 16 B） |

| Profile | 路由条件 | 光学相心偏置标定 | 浅景深稀疏红框救援策略 |
|---|---|---|---|
| **0 · NIKKOR Z / Default** | 匹配 `"NIKKOR"` / `"NIKON"` | `-32 Q8 (-0.125 px)` | 标准共识（`>= 4` 窗一致） |
| **1 · Viltrox AF 135/1.8 LAB Z** | 匹配 `"Viltrox" + "135"` 或非尼康 `"135/1.8"` | **`-48 Q8 (-0.188 px)`** | **开启**（`gated >= 10`, `>= 2` 窗 `q >= 190`, `spread <= 2.0 px`）+ `D == 1` 全速拉回 |
| **2 · 3rd-Party Fast Prime** | 其他副厂品牌或空 EXIF 且 `f/1.6~f/2.0` | `-48 Q8 (-0.188 px)` | **严格版**（`q >= 195`, `spread <= 1.5 px`）+ `D == 1` 全速拉回 |

### 3. 双骨架硬件 NeuPro-S NPU 60 Hz 真并行 & H20 连拍自稳态
* **零 CPU 视觉开销**：`0x1F` 人像 10 点骨架 + `0x20` 鸟类 7 点骨架全权运行在 EXPEED 7 NeuPro-S NPU 硬件上，与原厂 Stage-1 **60 Hz 真并行**；
* **干净合并与高压稳态**：`H2` (`skip[2]`) 与 `H3` (`skip[3]=1`) 彻底杜绝动物/车辆虚假合并；`H1` 总线压力阀在高压帧平滑自稳、遮挡帧零跳帧；`H13` 完成 `d0_0` 同帧接力与跨帧隔离。

### 4. 5–7 Hz 呆鸟抽风抑制与人像模式智能旁路
* **鸟类 / 动物 / 自动模式（`mode_2c94 != 2`）**：Hook #4（`5.0 × F μm` 光圈联动死区 + 2 帧微步确认）与 Hook #9（`350 ms` 远到近过冲反向制动）全程生效，叠加 Hook #14 Neural PDAF，永久消除 5–7 Hz 呆鸟拉风箱抽风。
* **人像模式（`mode_2c94 == 2`）**：自 `C 4.78`–`C 4.80` 起自动旁路全部 4 处呆鸟阻尼器，保持 `1.0×` 零延迟瞬态响应，专为 H20 高速人像转头、迎面跑动与树后探头场景优化。

---

## 实机测试基准数据 / Real Z 8 Hardware Benchmarks

| 镜头 / 测试集 | 帧数 / 窗口数 | 16 窗纯推理 | H20 Hook 总耗时 | 干净窗 MAE | `<0.5 px` / `<1.0 px` / `<2.0 px` | 偏置 Bias | `clamped_skip` |
|---|---|---|---|---|---|---|---|
| **NIKKOR Z 24-70mm f/2.8 S** (`C 5.00` 实机) | 2,286 帧 / 36,576 窗 | **467 us** | 760 us (120 Hz) | 0.200 px | 92.6% / 98.3% / 99.8% | +0.128 px | 4 |
| **NIKKOR Z 24-70mm f/2.8 S** (`C 5.10` 标定验证) | 同上实机数据验证 | **467 us** | ~550–650 us | **0.171 px** | **94.7%** / 98.3% / **100%** | **+0.003 px** | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.00` 实机) | 915 帧 / 14,640 窗 | 568 us | 734 us (120 Hz) | 0.484 px | 79.2% / 97.5% / 99.3% | +0.218 px | 25 |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.10` 实机 Run 1) | 2,022 帧 / 32,352 窗 | **454 us min** | **735 us** (492 帧 120 Hz) | 0.304 / 0.374 px | 73.9% / 95.5% / **99.67%** | **+0.064 px** | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.10` 实机 Run 2) | 1,674 帧 / **15,809 干净窗** | **456 us min** | **722 us** (171 帧 120 Hz) | 0.222 / 0.236 px | 89.2% / 98.8% / **99.97%** | — | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.11` Lead-Lag A/B) | 1,023 帧 | — | — | A/B 证伪上游畸变 | 收敛速度跌至 `-0.03 px/帧`（已于 `C 5.12` 彻底移除） | — | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.12` 实机) | 1,155 帧 / **7,862 干净窗** | **454 us min** | **712 us** (423 帧 120 Hz) | **0.206 / 0.207 px** | **92.9% / 98.7% / 99.92%** | — | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.20` Hook #15 首版) | 1,805 帧 / 5,717 干净窗 | 632 us avg | 881 us | 0.258 / 0.282 px | 84.7% / 97.8% / 99.90% | 动态滞后 `4.59 px` / `0` 反向 `op=3` | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.21` 4 区间前馈) | 1,523 帧 / 8,421 干净窗 | 601 us avg | 865 us | 0.252 / 0.264 px | 87.1% / 98.8% / 99.93% | **动态滞后 `2.88 px` (`-37.3%`) / `<4 px = 74.1%`** | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.23` `Z8-NPDNet-v3`) | **9,841 干净窗** + 实况 `-30 px` 救回 | **~460–600 us** | ~710–865 us | — | **91.73% / 99.72% / 99.99%** | 远焦 `f/1.8` 误锁 `0.2%` / `0` 反向 `op=3` | **0** |
| **NIKKOR Z 24-70mm f/2.8 S** (`C 5.23` `Z8-NPDNet-v3`) | 实机 `Profile 0`（Hook #15 `0/0/0` 旁路） | **~467 us** | ~710 us | **0.1924 / 0.2006 px** | **95.46% / 99.42%** / — | `D==3` 一致率 `88.3%` | **0** |
| **Viltrox 135/1.8 重度焦外硬负样本** (`Z8NPD00..23`) | 192 帧重度虚化 | — | — | — | — | — | **0 / 192 误触发** |

### `C 5.23` / `C 5.24` 门禁验收摘要
* **Host ASan + UBSan + LSan 全部单测**：`C 5.23` `417 / 417` NPD host PASS；`C 5.24` `1,287 / 1,287` NPD host PASS
* **ARM64 实机指令级 NEON Batch-8 校验**：`Z8-NPDNet-v3` **`max_abs_diff = 0, total_mismatches = 0`**
* **ASM / Link 审计**：`C 5.23` `probe = 92,360 B`（128 KiB 主洞余 `38,712 B`，15 Hooks）；`C 5.24` `probe = 65,271 B`（128 KiB 主洞余 `65,801 B`，14 Hooks）；`second_cave = 0 B`，`nonworker_simd_fp = 0`, `neon_fp = 0`, `neon_dot = 0`, `npd_div = 0`
* **独立固件校验（`verify_r20_clean_fw.py`）**：`C 5.23` `109 / 109 PASS`；`C 5.24` `105 / 105 PASS`
* **终检（含字节级可复现重打包）**：`C 5.23` `94 / 94 PASS`；`C 5.24` `88 / 88 PASS`
* **真实 RTOS QEMU Part C**：`73 / 73 PASS`（全系列均通过）

---

## 仓库目录结构 / Repository Layout

```text
expeed7-NeuralAEAF/
├── README.md                         # 项目主文档（C 4.52 -> C 5.24 完整技术详解）
├── LICENSE                           # MIT License
├── .gitignore                        # 严格屏蔽固件 .bin / 构建产物 / 原始大体积采样
├── docs/
│   ├── CHANGELOG.md                  # 里程碑速查日志（C 4.52 -> C 5.24）
│   ├── ARCHITECTURE.md               # 架构与 NSH1 二进制遥测字段说明
│   ├── neural_pdaf_re_spec.md        # Nikon Z 8 EXPEED 7 PDAF 一期逆向规格书
│   ├── benchmarks/                   # 唯卓仕 135/1.8 原厂 vs C 5.20 vs C 5.21 实拍对比报告与图表
│   └── audits/                       # ELF3 亚像素审计与原生追踪器 Tier-3 审计报告
├── firmware/
│   ├── src/                          # C 5.23 全量探针源码（15 Hooks + Z8-NPDNet-v3 权重 + NEON 核与单测）
│   ├── capture_0484/                 # C 4.84 初代 NPD1 v1 原始波形采集版源码
│   ├── capture_0524/                 # C 5.24 通用多镜头 NPD1 v2 物理编码器真值采集版（96 槽位）源码
│   └── scripts/                      # 编译、ASM/Link 审计、qdata_codec、z8prores 与 QEMU Part C
├── scripts/
│   └── build_firmware.py             # 多档位（c483..c513-silent/c523/c523-silent/c524-cap）独立编排脚本
├── npu_compiler/                     # EXPEED 7 NeuPro-S qdata 编译器、纯自训权重重建脚本与闭环单测
├── training/
│   ├── skeleton_npu/                 # 0x1F 人像 & 0x20 鸟类骨架 PyTorch 训练、YUV420 增强与纯自训 .npz 权重
│   ├── vision_legacy/                # C 4.52..4.63 Slim / VetoNet / Land5 早期视觉训练脚本
│   ├── z8ai_format/                  # Z8AI 模型二进制格式规范
│   └── c_engine_legacy/              # 初代 Z8AI C/ARM64 推理引擎与校验单测
├── neural_pdaf/
│   ├── train/                        # Z8-NPDNet-v3 多镜头物理编码器真值数据池、QAT 训练与 6 套件盲测报告
│   └── parity/                       # parity_vectors.bin（16 帧实机盲测位精确校验向量）
├── research/
│   ├── r18_nanobird/                 # Stage R18 NanoBird 基准与泄漏审计
│   ├── r20_npu_smallbird/            # Stage R20 NPU 小鸟检测训练与锚点研究
│   ├── cascade_bench/                # 多级联识别速度与精度对比基准
│   ├── z8_live_af_re/                # Stage 3a 实时 AF 调用图与 MMU 逆向研究
│   └── z8_fw_module/                 # Stage 2a 固件模块与 QEMU 运行时验证
└── tools/
    ├── parse_z8npdshd.py             # Z8NPDSHD.BIN (NSH1 v1..v5+) 遥测、Hook #15 伺服与镜头探针解析器
    ├── parse_z8npd.py                # Z8NPD00..95.BIN (NPD1 v1/v2) 原始波形与编码器真值校验解析器
    ├── parse_z8brnp2k_v2.py          # Z8BRNP2K.BIN v2 双骨架主体识别遥测解析器
    └── dataset_tools/                # 人脸对齐、关键点与鸟头裁剪数据集工具
```

---

## 验证与工具使用指南 / Verification & Tools

### 1. 解析实机回传的 `Z8NPDSHD.BIN`（支持 `NSH1` v1..v5+）
```bash
python tools/parse_z8npdshd.py path/to/Z8NPDSHD.BIN --json report.json
```
输出涵盖：
* `idle / halfpress / h20_burst` 分模式 16 窗推理与 Hook 总耗时直方图及 120 Hz AF 周期统计；
* 干净窗 MAE、`<0.5 px / <1.0 px / <2.0 px` 命中率、`D == 3` 救援准确率、双峰枝叶压缩胜率与红框救援计数；
* **镜头识别探针 & Hook #15 伺服遥测**：实机读出的 `LensModel`、`LensMake`、实时光圈 `F_Q8`、命中的 `profile_id`、实时编码器/伺服目标以及 Hook #15 四区前馈统计。

### 2. 浏览或检出全部 45 个历史中间版本（`v4.55` → `v5.24`）
从 `C 4.55` 到 `C 5.24` 的全部 45 个完整独立中间版本源码（严格 0 尼康二进制 / 0 构建垃圾）已按时间顺序归档在 **`releases-archive`** 分支并全部打上 Git Tag：

| 阶段 | 归档 Git Tags |
|---|---|
| **阶段一 · 伺服防抖与人眼让位** | `v4.55` `v4.56` `v4.57` `v4.58` `v4.59` `v4.60` `v4.61` `v4.62` `v4.63` `v4.64` |
| **阶段二 · 双骨架硬件 NPU 与 60 Hz 真并行** | `v4.66` `v4.67` `v4.68` `v4.70` `v4.71` `v4.72` `v4.73` `v4.74` `v4.75` `v4.76` |
| **阶段三 · H20 高压稳态与纯 NPU 静默版** | `v4.77` `v4.78` `v4.79` `v4.80` `v4.81` `v4.82` `v4.83` |
| **阶段四 · 16 窗 NEON Neural PDAF** | `v4.84` `v4.85` `v5.00` `v5.10` `v5.11` `v5.12` `v5.13-silent` |
| **阶段五 · Hook #15 四区伺服护栏 & `Z8-NPDNet-v3`** | `v5.14` `v5.15` `v5.16` `v5.17` `v5.18` `v5.19` `v5.20` `v5.21` `v5.22` `v5.23` `v5.24` |

```bash
git tag -l                             # 查看全部 45 个里程碑 Tag (v4.55 .. v5.24)
git diff v5.20..v5.23                  # 直接对比任意两个中间版本的完整源码差异
git checkout v5.21                     # 检出任意历史版本的完整独立源码与脚本
```

### 3. ARM64 NEON Batch-8 位精确校验（WSL / Linux `aarch64-linux-gnu-gcc` + `qemu-aarch64`）
```bash
aarch64-linux-gnu-gcc -O3 -static -I firmware/src \
    firmware/src/test_z8_npd_parity.c \
    firmware/src/z8_npd_infer_scalar.c \
    firmware/src/z8_npd_infer_neon.c \
    -o /tmp/test_npd_parity_a64
qemu-aarch64 -cpu max /tmp/test_npd_parity_a64 neural_pdaf/parity/parity_vectors.bin
# 期望输出: RESULT: PASS  max_abs_diff = 0  total_mismatches = 0
```
