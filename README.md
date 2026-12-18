# Nikon Z 8 Neural AF & Active Neural PDAF (`C 4.52` → `C 5.29 / C 5.30`)

> **基于 Nikon Z 8 EXPEED 7 硬件的双 `v4` 全身解剖骨架 NeuPro-S NPU 60 Hz 真并行主体识别（`0x1F v4` 10 类刚性脊柱人像骨架 + `0x20 v4_acro` 8 类全身解剖/倒挂鸟类骨架 + 协同同帧 Bird UPIN + 索尼式 `FoundStatus` / `AF_ALIGN` / 3D 追踪 `SLAVE` 防跳锁与短暂遮挡 `LH` 持锁）+ Hook #16 `S1-W` 眼心距离加权多格融合 + 120 Hz 全主动 16 窗（`4×4`）Batch-8 ARM64 NEON 跨窗自注意力神经相位对焦（`Z8-NPDNet-v4.1`）+ Hook #15 副厂 HyperVCM 四区伺服护栏**
>
> **Hardware-Native Dual-`v4` Full-Anatomy NeuPro-S NPU (60 Hz Parallel `0x1F v4` 10-Class Rigid-Spine People + `0x20 v4_acro` 8-Class Acrobatic Bird + Cooperative Same-Frame Bird UPIN + Sony-Style `FoundStatus` / `AF_ALIGN` / 3D-Tracking `SLAVE` Anti-Hijack & Brief-Occlusion `LH` Hold) + Hook #16 `S1-W` Eye-Distance Multi-Cell Fusion + Full Active 16-Window (`4×4`) Batch-8 ARM64 NEON Neural PDAF (`Z8-NPDNet-v4.1`, 120 Hz) + Hook #15 HyperVCM 4-Zone Servo Guard for Nikon Z 8 (EXPEED 7)**

[![Target](https://img.shields.io/badge/Target-Nikon%20Z%208%20(EXPEED%207)-FFCC00?style=flat-square&logoColor=black)](#)
[![Lineage](https://img.shields.io/badge/Lineage-C%204.52%20%E2%86%92%20C%205.29%20Rev15-0078D4?style=flat-square)](#从-c-452-到-c-529-rev15-逐版本完整演进--complete-chronological-changelog)
[![Tags](https://img.shields.io/badge/Archived%20Versions-50%20Tags%20(v4.55..v5.29)-6f42c1?style=flat-square)](#2-浏览或检出全部-50-个历史中间版本v455--v529)
[![NEON Parity](https://img.shields.io/badge/ARM64%20NEON%20Parity-max__abs__diff%20%3D%200-2EA043?style=flat-square)](#实机测试基准数据--real-z-8-hardware-benchmarks)
[![QEMU Part C](https://img.shields.io/badge/Real--RTOS%20QEMU%20Part%20C-73%2F73%20PASS-2EA043?style=flat-square)](#c-529-rev15-门禁验收摘要)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

---

## 目录 / Table of Contents

- [概览与版本对比 / Overview & Highlights](#概览与版本对比--overview--highlights)
- [系统总体架构与 16-Hook 注入点总表 / System Architecture & 16-Hook Map](#系统总体架构与-16-hook-注入点总表--system-architecture--16-hook-map)
- [从 `C 4.52` 到 `C 5.29` Rev15 逐版本完整演进 / Complete Chronological Changelog](#从-c-452-到-c-529-rev15-逐版本完整演进--complete-chronological-changelog)
  - [阶段一：`C 4.52` → `C 4.64`（EL1 探针基座、休眠修复、5–7 Hz 呆鸟伺服防抖与反向制动）](#阶段一c-452--c-464el1-探针基座休眠修复57-hz-呆鸟伺服防抖与反向制动)
  - [阶段二：`C 4.66` → `C 4.76`（硬件 NeuPro-S NPU 编译器、双骨架 60 Hz 真并行与零 CPU 视觉负载）](#阶段二c-466--c-476硬件-neupro-s-npu-编译器双骨架-60-hz-真并行与零-cpu-视觉负载)
  - [阶段三：`C 4.77` → `C 4.83`（H20 20fps 高压连拍自稳态、清障去阻尼与纯 NPU 静默日常版）](#阶段三c-477--c-483h20-20fps-高压连拍自稳态清障去阻尼与纯-npu-静默日常版)
  - [阶段四：`C 4.84` → `C 5.13`（16 窗 Batch-8 NEON Neural PDAF、多镜头自动标定与 `D == 1` 全速红框救援）](#阶段四c-484--c-51316-窗-batch-8-neon-neural-pdaf多镜头自动标定与-d--1-全速红框救援)
  - [阶段五：`C 5.14` → `C 5.24`（Hook #15 副厂 HyperVCM 四区伺服护栏、`NPD1 v2` 物理编码器真值采集与 `Z8-NPDNet-v3`）](#阶段五c-514--c-524hook-15-副厂-hypervcm-四区伺服护栏npd1-v2-物理编码器真值采集与-z8-npdnet-v3)
  - [阶段六：`C 5.25` → `C 5.28`（22 组多镜头 `Z8-NPDNet-v4` 跨窗自注意力、人像冷启动防误框、`0x1F v2` 骨架重训与纯净日常版）](#阶段六c-525--c-52822-组多镜头-z8-npdnet-v4-跨窗自注意力人像冷启动防误框0x1f-v2-骨架重训与纯净日常版)
  - [阶段七：`C 5.29` (Rev1–Rev15) & `C 5.30`（Hook #16 `S1-W`、`Z8-NPDNet-v4.1`、双 `v4` 全身解剖骨架、协同同帧 Bird UPIN 与 3D 追踪防跳锁/短遮挡持锁）](#阶段七c-529-rev1rev15--c-530hook-16-s1-wz8-npdnet-v41双-v4-全身解剖骨架协同同帧-bird-upin-与-3d-追踪防跳锁短遮挡持锁)
- [核心技术专题深度解析 / Key Engineering Deep Dives](#核心技术专题深度解析--key-engineering-deep-dives)
- [实机测试基准数据 / Real Z 8 Hardware Benchmarks](#实机测试基准数据--real-z-8-hardware-benchmarks)
- [仓库目录结构 / Repository Layout](#仓库目录结构--repository-layout)
- [验证与工具使用指南 / Verification & Tools](#验证与工具使用指南--verification--tools)

---

## 概览与版本对比 / Overview & Highlights

本项目完整记录并开源了围绕 **Nikon Z 8（EXPEED 7：4× Cortex-A57 + 专用 NeuPro-S NPU + IPU）** 从官方 `C 3.11` 固件基线出发，自 **`C 4.52`** 起步、历经 **50 个里程碑版本** 持续演进至 **`C 5.29` Rev15 (`05.29.00`)** 的全栈工程成果——涵盖裸机 EL1 C/ARM64 汇编探针源码（16 Hooks）、EXPEED 7 NeuPro-S `qdata` 编译器、自训双 **`v4`** 全身解剖骨架 NPU（`0x1F v4` 10 类刚性脊柱人像 + `0x20 v4_acro` 8 类全身解剖/倒挂鸟类）与协同同帧 UPIN / 索尼式 3D 追踪防跳锁/短暂遮挡 `LH` 状态机、Hook #16 `S1-W` 眼心距离加权融合、纯整数 INT8 跨窗自注意力 Neural PDAF（**`Z8-NPDNet-v4.1`**，仅 `691` 个 INT8 权重 / `821 B`）、Hook #15 副厂 HyperVCM 马达伺服护栏、静态与指令级审计套件、真实 RTOS QEMU Part C 验收框架，以及各代遥测/波形解析工具。

This repository documents and open-sources the complete engineering lineage on **Nikon Z 8 (EXPEED 7)** from **`C 4.52`** through **`C 5.29` Rev15 (`05.29.00`)**, spanning 16 bare-metal AArch64 EL1 hooks, the NeuPro-S NPU `qdata` codec/compiler, self-trained dual-**`v4`** full-anatomy skeleton NPU models (`0x1F v4` 10-class rigid-spine people + `0x20 v4_acro` 8-class acrobatic bird) with cooperative same-frame Bird UPIN and Sony-style `FoundStatus` / `AF_ALIGN` / 3D-Tracking `SLAVE` anti-hijack + brief-occlusion `LH` hold, **Hook #16** `S1-W` eye-distance multi-cell fusion, pure-integer **16-window (`4×4`) Batch-8 ARM64 NEON Neural PDAF (`Z8-NPDNet-v4.1`, `821 B` INT8 weights, 120 Hz)**, **Hook #15** HyperVCM 4-zone servo guard, static/assembly/QEMU verification suites, and telemetry parsers.

### 关键代际能力对比（Official `C 3.11` vs `C 4.83` vs `C 5.13` vs `C 5.28` vs `C 5.29` Rev15）

| 维度 | Official `C 3.11` | `C 4.83`（双骨架静默版） | `C 5.13`（`v1` 静默版） | `C 5.27 / C 5.28`（`v4` + `0x1F v2`） | **`C 5.29` Rev15（最新诊断版）** |
|---|---|---|---|---|---|
| **主体识别架构** | 原厂 9 大网络 | 原厂 + `0x1F v1` + `0x20 v1` **60 Hz 真并行** | 同 `C 4.83` | 原厂 + `0x1F v2` + 冷启动闸门 + `0x20 v1` | 原厂 + **`0x1F v4` 10 类刚性脊柱人像**（侧脸眼 `+12.05 pp`、树干误眼 `0%`）+ **`0x20 v4_acro` 8 类全身/倒挂鸟**（倒挂眼 `18.1% → 75.1%`）+ **协同同帧 Bird UPIN** + **索尼式 `FoundStatus` / `AF_ALIGN` / 3D `SLAVE` 防跳锁与短遮挡 `LH` 持锁** |
| **眼心选格 & PDAF 引擎** | 原厂 SAD + 无权重 MIN | 原厂 SAD | `Z8-NPDNet-v1`（`1.2 KB`） | `Z8-NPDNet-v4` 跨窗自注意力（`821 B`） | **Hook #16 `S1-W` 眼心距离加权多格融合** + **`Z8-NPDNet-v4.1`**（眼部引导权重 + 时间先验 + 双 `v4` 骨架眼先验直连） |
| **副厂 HyperVCM 伺服护栏** | 无（反向 `op=3` 占 `75%`） | 无 | 无 | Hook #15 四区前馈 + 350 ms 冷却 | 同 `C 5.28`（仅 `Profile 1` 唯卓仕 135/1.8 介入，原厂 NIKKOR `Profile 0` `0/0/0` 旁路） |
| **实机表现摘要** | 唯卓仕动态滞后 `12.09 px` | — | 唯卓仕 `0.206 px` | 6 次 `8,391` 帧 `<1.0 px = 99.66%`、`0.158/0.168 px` | **自动区域鸟类（Rev14）**：`S1EY applied_eye` `61.4% → 66.6%`、`temp_reset` 近乎减半（`20.8% → 11.9%`）、`damp` 降 `65%`；<br>**3D 追踪人像（Rev15，`1,821` 帧）**：`3DPR` 实跟 `D[0]`（`idle/act` 全程不回弹中心）、`our_1f = 996/996`、半按 `623.9 us` / H20 `615.3 us`、`<1.0 px = 99.68%`、单位帧 `damp` 降 `80%` |
| **写卡与 128 KiB 主洞占用** | `0` / `0 B` | `13` Hooks / `60,807 B` | `14` Hooks / `85,336 B` | `15` Hooks / `94,776 B` (`C 5.28` 静默 `90,200 B`) | **`16` Hooks / `109,976 B`（余 `21,096 B`）**，写 `Z8NPDSHD.BIN`（含 `S1EY`/`P23P`/`3DPR`/`IPU1`）；Bird UPIN `H2/H3` 栈链 **`976/976 B < 1,024 B`** |

> **⚠️ Legal & Safety Disclaimer / 法律与安全声明**
> 本仓库**不包含**任何尼康官方固件二进制镜像（如官方 `Z_8_0311.bin` 或打包后的 `99 MB` 固件 `.bin` 文件），也不包含任何从原厂提取的私有模型权重；仓库中仅包含自主编写的 C/ARM64 汇编源码、Python 训练/审计/验证脚本、纯自训轻量级 INT8 权重与开源技术文档。所有研究仅用于技术交流、嵌入式视觉/对焦算法学习与个人设备实验。
>
> This repository contains **NO proprietary Nikon firmware binaries or extracted vendor weights**. It includes only original C/AArch64 source code, Python training/auditing/verification scripts, self-trained INT8 weights, and technical documentation.

---

## 系统总体架构与 16-Hook 注入点总表 / System Architecture & 16-Hook Map

### 整体数据流与双核/NPU 协同架构

```mermaid
flowchart LR
    subgraph NPU["EXPEED 7 Hardware NPU + IPU (Zero CPU Vision Load)"]
        S1["Stock Stage-1 Subject Det\n(All 9 Stock Subject Models Intact)"]
        SK1F["0x1F People v4 10-Class Spine\n(NeuPro-S NPU, 60 Hz Parallel)"]
        SK20["0x20 Bird v4_acro 8-Class Anatomy\n(NeuPro-S NPU, 60 Hz Parallel)"]
        UPIN["H1/H2/H3 + H13 Same-Frame UPIN\nSony FoundStatus / AF_ALIGN / 3D SLAVE\nAnti-Hijack Prune & Occlusion LH Hold"]
        S1 --> UPIN
        SK1F --> UPIN
        SK20 --> UPIN
    end

    subgraph PDAF["Hook #14 + #16: Active Neural PDAF v4.1 & S1-W Eye Fusion (CPU0, 120 Hz)"]
        RAW["Live Nikon PDAF Grid\n16 x (L[65], R[65]) Raw SAD Curves"]
        NORM["64/32-bit Word Copy +\n1-Div Bit-Exact Reciprocal Norm"]
        NEON["Z8-NPDNet-v4.1 Batch-8 NEON\n(4x4 Attention + Eye Weight + Temp Prior\n821 B INT8, 0 FP, ~0.62 ms)"]
        MASK["mode==2 Non-Zero Support Mask\n+ Disjoint Guard (>7 lag)"]
        LENS["Live Multi-Lens Auto-Router\n(LensModel + F_Q8 + Z-Root)"]
        ACT["Scheme-B Active Writeback\n+ Hook #16 S1-W Eye-Distance Fusion\n(rec + 493-Win Grid A/B/D/E)"]
        RAW --> NORM --> NEON --> MASK --> LENS --> ACT
    end

    subgraph SERVO["Nikon Z 8 120 Hz AF Servo + Hook #15 HyperVCM Guard"]
        AF["Nikon Main AF Voter (D < 2)\n+ H4 Static Deadband (5.0xF um)\n+ H7/H8 Spatial Vote & Coast\n+ H9 Overshoot Reverse Brake"]
        H15["Hook #15: Servo op=3 Guard (0x40E0FCA0)\nProfile 1 (Viltrox 135/1.8) 4-Zone + 350ms Cooldown\nProfile 0 (NIKKOR) 100% Bypass"]
        AF --> H15
    end

    subgraph TELEM["CPU1 Lock-Free Telemetry (Disabled in Silent Builds)"]
        SHD["Z8NPDSHD.BIN (NSH1 v6, 62,472 B)\nScorecard + 320-Frame Ring + S1EY + P23P + 3DPR + IPU1"]
    end

    UPIN -->|"60 Hz Box, Eye & 3D ROI"| AF
    UPIN -.->|"Eye XY Prior"| NEON
    ACT -->|"120 Hz Calibrated Defocus (D==0/1)"| AF
    LENS -.->|"Seqlock Snapshot"| SHD
```

### EXPEED 7 裸机 EL1 内存与代码洞预算

| 内存区域 | 虚拟地址 / 固件偏移 | 总容量 | 占用与用途说明 |
|---|---|---|---|
| **第一代码洞（First Cave）** | `0x40BA0000 .. 0x40BBFFFF` | `128 KiB` (`131,072 B`) | **16 个 Hook Trampoline**、`UPIN/FUS1/L2/R19/R20/R21/R22` 全套逻辑（含双 `v4` 解剖求解器、协同同帧 Bird UPIN、索尼式 `FoundStatus`/`AF_ALIGN`/3D `SLAVE` 防跳人与短遮挡 `LH`）、Hook #16 `S1-W` 眼心距离加权融合、`Z8-NPDNet-v4.1` Batch-8 NEON 跨窗自注意力内核（`821 B` INT8 权重）与 Hook #15 四区护栏。**`C 5.29` Rev15 诊断版占 `109,976 B`（余 `21,096 B`）** |
| **第二代码洞（Second Cave）** | `0x40BC0000 .. 0x40BDFFFF` | `128 KiB` (`131,072 B`) | **`0 B` 使用**（全程保持干净未触碰） |
| **私有 RW 演算/遥测窗** | `0xA101C0000 .. 0xA101D3FFF` | `80 KiB` | `0x00000..0x03FFF` `z8_npd_workspace_t`（16 KiB，CPU0 独占零锁）；`0x04000..0x13407` 原子 `Z8NPDSHD.BIN` 镜像（`62,472 B`）；`0x13C00..0x13FFF` `z8p_npd_shadow_state_t`；`DMA+0x7840` 8B 对齐原子 `af_roi_pack` |
| **安全 RAM 三窗边界** | `0x40000000..0x80000000`<br>`0x840000000..0xB00000000`<br>`0xC40000000..0xF00000000` | — | 所有指针解引用均做对齐与三窗 DDR 边界检查，严格拒访 MMIO（`0x10000000`、`0xB80000000`），禁用 `AT S1E1R` / `PAR_EL1` |
| **NPU `0x1F` 人像骨架槽** | EG `0x1CAF7E0` | `1,083,248 B` | 16 层卷积自训 NeuPro-S **`People v4` 10 类刚性脊柱骨架**，复用闲置动物槽 |
| **NPU `0x20` 鸟类骨架槽** | EG `0x1BB0E30` | `1,042,864 B` | 15 层卷积自训 NeuPro-S **`Bird v4_acro` 8 类全身解剖/倒挂骨架**，复用闲置车辆槽 |

### 全部 16 个字节级校验 Hook 注入点总表（基线：Nikon Z 8 `C 3.11`）

| # | 名称 | 虚拟地址 (VA) | EG 偏移 | 原指令字节 / 跳转 | Trampoline 符号 | 引入版本 | 核心职责 |
|---|---|---|---|---|---|---|---|
| **1** | Result | `0x40DFF680` | `0x00C9F680` | `e00314aa` / `b` | `z8_probe_result_trampoline` | `C 4.52` | AF 结果汇聚、帧号心跳与私有控制窗观测 |
| **2** | Publish | `0x40DB56E0` | `0x00C556E0` | `ff0302d1` / `b` | `z8_probe_publish_trampoline` | `C 4.52` | 主体框发布、`vis.(cx,cy)` 全主体同步与 `UPIN` 上游框注入 |
| **3** | Spawn | `0x403805BC` | `0x002205BC` | `fa0f1bf8` / `b` | `z8_probe_spawn_trampoline` | `C 4.52` | CPU1 低优先级常驻服务拉起、休眠门控与 `epoch` 守卫 |
| **4** | Static Servo | `0x40E0E810` | `0x00CAE810` | `3f510b71` / `b` | `z8_probe_static_servo_trampoline` | `C 4.55` | 100 Hz 真 AF-C 静态光圈联动死区（`5.0×F μm`），抑制 5–7 Hz 静态拉风箱；`C 4.78` 起人像模式自动旁路 |
| **5** | Mode Tap | `0x40DFF66C` | `0x00C9F66C` | `880240b9` / `b` | `z8_probe_mode_tap_trampoline` | `C 4.52` | AF 模式、主体模式（`mode_2c94`）与实时状态采集 |
| **6** | Cand Tap | `0x410F2F38` | `0x00F92F38` | `08658352` / `b` | `z8_probe_cand_tap_trampoline` | `C 4.52` | `b2p` 26 槽候选池（`cand26`）读取与远距小目标救援 |
| **7** | R19 Vote | `0x40E1F854` | `0x00CBF854` | `e5b8ff97` / `b` | `z8_probe_r19_vote_trampoline` | `C 4.52` | `R19` 真实 3×3 空间深度一致性投票（`T = 12,800`）与中心眼加权 |
| **8** | R19 Err | `0x40DFFC78` | `0x00C9FC78` | `400f00b9` / `b` | `z8_probe_r19_err_trampoline` | `C 4.52` | `R19` `2·T` 原始误差遮挡惯性滑行（coasting）；`C 4.79` 起人像无条件旁路 |
| **9** | Rev Brake | `0x40E0EB30` | `0x00CAEB30` | `6a010094` / `bl` | `z8_probe_rev_brake_trampoline` | `C 4.56` | `R22` 远到近过冲反向制动（`350 ms` 窗、`≥12` counts）；人像模式自动旁路 |
| **10** | H2 (`0x1F`) | `0x40FE76A8` | `0x00E876A8` | `ff8302d1` / `b` | `z8_probe_h2_trampoline` | `C 4.66` | 读取 NeuPro-S `0x1F` 人像 10 点骨架输出；`skip[2]` 清零防虚假动物框合并 |
| **11** | H3 (`0x20`) | `0x40FE7E68` | `0x00E87E68` | `ffc302d1` / `b` | `z8_probe_h3_trampoline` | `C 4.66` | 读取 NeuPro-S `0x20` 鸟类 7 点骨架输出；`C 4.82` 无条件 `skip[3]=1` 防 `0x40FEEDF4` 虚假车辆合并 |
| **12** | H1 Launch | `0x40FEBA20` | `0x00E8BA20` | `682a40b9` / `b` | `z8_probe_h1_trampoline` | `C 4.66` | 在 384×256 YUV420 注册后置位 `0x10`（人像）/`0x04`（鸟类），零 Nikon 函数调用原生拉起硬件 NPU 并行推理 |
| **13** | S2 Eye | `0x40FEA1E0` | `0x00E8A1E0` | `04f3ff97` / `bl` | `z8_probe_s2_trampoline` | `C 4.74` | Stage-2 精眼协同、`d0_0` 同帧接力、跨帧隔离与快速回锁 |
| **14** | Neural PDAF | `0x40E2C1A4` | `0x00CCC1A4` | `3005fc97` / `bl` | `z8_probe_npd_trampoline` | `C 4.84` | `4×4` 16 窗原始波形采集（`C 4.84 / 5.22 / 5.24`）→ Shadow（`C 4.85`）→ 120 Hz 全主动 NEON Neural PDAF 写回（`C 5.00..5.23`） |
| **15** | Servo op=3 Guard | `0x40E0FCA0` | `0x00CAFCA0` | `0efdff97` / `bl` | `z8_probe_servo_op3_trampoline` | `C 5.20` | 拦截 `op=3` 连续速度前馈指令，仅对 `Profile 1`（唯卓仕 135/1.8 HyperVCM）启用 4 区间前馈与 350 ms 换向冷却；原厂 NIKKOR `Profile 0` 100% 无损旁路 |
| **16** | S1-W Eye Fusion | `0x40E15FBC` | `0x00CB5FBC` | `20008052` / `b` | `z8_probe_s1_trampoline` | `C 5.29` | 接入 `S1-W` `T_raw` 完成点（挂钩点与未池化 `29×17` Grid A 眼心选格研究参考自 [Tony-Liu217/Nikon-Z8-Expeed7-AF-Research-and-Optimization](https://github.com/Tony-Liu217/Nikon-Z8-Expeed7-AF-Research-and-Optimization)），在此基础上扩展为人眼/鸟眼/动物眼心距离加权 `3×3` 多格融合，并向 Neural PDAF `v4.1` 推送精确眼部格坐标 |

---

## 从 `C 4.52` 到 `C 5.29` Rev15 逐版本完整演进 / Complete Chronological Changelog

> 下方完整梳理了从 `C 4.52` 到 `C 5.29` Rev15 的全部工程里程碑与子版本，历史中间版本均已归档至 `releases-archive` 分支与 Git Tag（`v4.55` .. `v5.29`）。

---

### 阶段一：`C 4.52` → `C 4.64`（EL1 探针基座、休眠修复、5–7 Hz 呆鸟伺服防抖与反向制动）

#### `C 4.52` (`04.52.v3 / 04.52.r6 / 04.52.rJ`) — EXPEED 7 双核裸机探针基座与 `R19` / `L2`
* **128 KiB 第一代码洞工程纪律**：确立 `0x40BA0000` 裸机 EL1 探针安全红线——非 worker 路径零浮点/零 NEON、零 `.data/.bss` 静态写段、全部外部指针经过 DDR 边界校验，并由 Hook #3 拉起 CPU1 低优先级常驻服务。
* **`R19` 空间深度一致性投票与遮挡惯性滑行**：
  * Hook #7（`0x40E1F854`）实现真实 `3×3` 空间深度一致性投票（沿用原厂阈值 `T = 12,800`），抑制单窗前景杂草/树枝穿插干扰；
  * Hook #8（`0x40DFFC78`）实现 `2·T` 原始误差遮挡惯性滑行（coasting），目标瞬时遮挡时不盲目冲向背景。
* **`L2` 自适应齿轮与早期 CPU 视觉验证**：实现 Gear 0/1/2 自适应切换（`56×104` 采样窗）、Hook #6 `b2p` 26 槽候选池（`cand26`），并在 CPU 端完成初代 Slim / VetoNet / Land5 / NanoBird NEON 推理链路与 `Z8AI` 二进制格式验证。

#### `C 4.53` (`04.53.00 / 04.53.01 / 04.53.02-DIAG`) — P0 自动休眠死机修复与只读诊断探针
* **`04.53.00`**：固化 `04.52.rJ`（Run #31）经过实机验证的 AF / AI / PDAF 与 Hook #7/#8 算法基线。
* **`04.53.01`（P0 自动休眠修复）**：定位并修复真机自动休眠/待机切换时的死机问题，落地 F1–F6 六项系统级加固：
  * 严格 LiveView/待机门控（`lv_active_cv` `1000 ms` 超时自动静默）；
  * 禁用 EL1 探针中的 `AT S1E1R` / `PAR_EL1` 地址翻译指令；
  * 加固 spawn/veto 生命周期守卫并引入 `epoch` 世代号追踪。
* **`04.53.02-DIAG`**：构建 `4 KiB` 只读睡眠/启动/TCB/钩子诊断探针（`0x200..0x2FF` 计数器），在实机上验证待机-唤醒循环无异常。

#### `C 4.54` (`04.54.00 / 04.54.01 / 04.54.02-AFPROBE / 04.54.03-AFPROBE2`) — Phase R20 全主体同步与 CONTAF 实机测绘
* **`04.54.00 / 04.54.01`（Phase R20 干净隔离版）**：
  * 全主体 `vis.(cx, cy)` 坐标同步覆盖人像/动物/鸟类/车辆/飞机五大类（`vis_class = 1..5`，统一映射至 `1024×680`）；
  * 引入 Gear 2 分主体类别上限、人眼 Land5 精修与 `1:1` `96×64` 远距小鸟救援。
* **`04.54.02-AFPROBE` & `04.54.03-AFPROBE2`**：保持 8 个 Hook 不变，先后将只读观测 Hook #4 迁移至 `0x40DFBDB0` 与真 AF-C 合流点 `0x40DFC2D0`，完成 4 档光圈实拍差分采样，明确了尼康 100 Hz CONTAF 马达与死区状态机的运行机制。

#### `C 4.55` (`04.55.00`) — Phase R21 静态 AF-C 零速伺服（抑制 5–7 Hz 静态拉风箱）
* 将 Hook #4 正式迁移定型到静态照片 100 Hz AF-C 核心决策点 **`0x40E0E810`**（`z8_probe_static_af.c` / `stage_r21_servo.S`）。
* 引入与实时光圈联动的连续死区 **`5.0 × F μm`**（钳位在 `10–32 μm` 区间），配合 2 帧同号 `≤ 80 ms` 微步确认（FTZ 转接镜头 `3/8` 阻尼、原生 Z 口 `5/8` 阻尼），并在离焦超过死区 `2.5×` 时直接恢复 **`1.0×` 零延迟直通**。
* **实机效果**：消除了尼康 Z 8 在枝头静止鸟类、静态人像等轻微抖动场景下常见的 **5–7 Hz 周期性微幅拉风箱**。

#### `C 4.56`–`C 4.57` (`04.56.00 / 04.57.00`) — Phase R22 远到近过冲反向制动
* 新增 **Hook #9（`0x40E0EB30`）**（`z8_probe_rev.c` / `stage_r22_rev.S`，总计 9 个 Hook）：
  * 在 `350 ms` 时间窗内监测马达方向反转，设定编码器微反向门槛 `≥ 12 counts`；
  * 第 1 次反向施加 `0.50×` 制动，第 2 次及以上施加 `0.375×` 制动，反转瞬间清零 `op==3` 速度预测器的超前量；
  * 与 Hook #4 严格互斥，单向追焦移动全程 `1.0×` 零介入。

#### `C 4.58`–`C 4.62` (`04.58.00`–`04.62.00`) — People-Eye 抗树干偷窥与类型无关修复
* **Hook #7 中心眼 `3×` 权重**：当 `vis_class == 1`（人像）时对精确眼部中心窗施加 `3×` 空间权重，避免贴近树干/门框露头时被前景树干抢焦。
* **同帧 17×29 网格对齐**：引入 `z8p_b2_vis_any()` 让 Hook #7 的 17×29 网格在当帧立即对准新眼位；`C 4.62` 完成人眼识别的类型无关性修复。

#### `C 4.63`–`C 4.64` (`04.63.00 / 04.64.00`) — 20 fps 原生眼优先让位与 NP2K 原型孵化
* **`C 4.63`（Native-Eye Yield）**：在生产版中停用导致 `1.24× P0` 头颈框漂移的 `REFINE_P4`，改为原生眼优先让位策略——仅在树干遮挡或大幅转头丢失原生眼时，才由 P0/P1 upper-head 合成接管。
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

#### `C 4.70`–`C 4.71` (`04.70.00 / 04.71.00`) — 移除 CPU 视觉模型，实现 60 Hz 硬件并行（probe `127,416 B → 49,332 B`）
* **`C 4.70`（Skeleton Master）**：确立硬件骨架作为系统主体识别的协同来源。
* **`C 4.71`（减重与 60 Hz 硬件并行）**：
  * **移除全部 CPU 端视觉 AI Blob（`0 B` CPU 视觉运算负载）**，探针占用从 `127,416 B`（余 `3,656 B`）降至 **`49,332 B`**，释放 **`81,740 B`** 第一代码洞空间与 Cortex-A57 / CPU2 算力（为后续 `C 4.85+` Neural PDAF 预留空间）；
  * `0x1F` / `0x20` 双骨架与原厂 Stage-1 在硬件 NeuPro-S NPU 上实现 **60 Hz 满帧并行**。

#### `C 4.72`–`C 4.73` (`04.72.00 / 04.73.00`) — 树后遮挡人物追焦与交接优化（probe `54,016 B → 57,424 B`）
* 针对人物藏身树干后露半张脸/侧身穿梭等遮挡场景，优化 `UPIN` 头部锚点与遮挡恢复交接逻辑，减少丢框与背景抢焦。

#### `C 4.74`–`C 4.76` (`04.74.00`–`04.76.00`) — 新增 Hook #13 `S2` 精眼协同与快速锁焦（Hooks `12 → 13`，probe `60,699 B → 62,595 B`）
* **`C 4.74`**：新增 **Hook #13 `S2`（`0x40FEA1E0`）** 接入 Stage-2 精眼阶段，使 `0x1F` 骨架先验与原生精眼协同工作；
* **`C 4.75`–`C 4.76`**：打通快速主体交接（fast-track）与原生快速锁焦（native fast-lock）链路。

---

### 阶段三：`C 4.77` → `C 4.83`（H20 20fps 高压连拍自稳态、清障去阻尼与纯 NPU 静默日常版）

#### `C 4.77` (`04.77.00`) — H20 20fps 快速锁焦（probe `62,963 B`）
* 解除 `0x1F` 连续启动限制，移除 `H13` 冗余限流规则 `rule2`，打通 `FUS1` H20 Case-2 桥接，让 `UPIN` 将头/眼/身体框直注尼康原生 Bucket `0 / 1 / 2 / 4 / 5`。

#### `C 4.78` (`04.78.00`) — 人像模式干净无阻尼 AF（probe `62,987 B`）
* 在人像模式（`mode_2c94 == 2`）下自动旁路 Hook #4 / #7 / #9 静态阻尼器，恢复 `1.0×` 尼康原厂高速转头/迎面跑动瞬态响应；而在鸟类/动物/自动模式下完整保留全部 5–7 Hz 防拉风箱与反向制动机制。

#### `C 4.79` (`04.79.00`) — 干净合并与零延迟 `H13`（probe `63,091 B`）
* `H8` 在人像模式下无条件旁路、`H2` 无条件置位 `skip[2]`（同时保持 `UPIN` 完整注入）、`FUS1` Case-2 `mode0` 精确无超前输出、`H13` 实现零额外帧延迟。

#### `C 4.80` (`04.80.00`) — H20 总线压力自稳阀与第 4 处静态阻尼收口（probe `63,323 B`）
* **H20 总线压力保护阀**：常规负载下 100% 全速发射 `0x1F`，在总线高压（标志 `0x713 / 0x703`）下自动切换为 `1-on / 1-off` 自稳节流；检测到遮挡瞬间不跳帧，总线压力回落后自动恢复满速。
* 关闭人像模式下残余的第 4 处静态阻尼，改善人像快速转头与进出画面的合焦响应。

#### `C 4.81` (`04.81.00`) — H20 `d0_0` 同帧接力与 `Tier3 / Tier4` 快速回锁（probe `63,507 B`）
* 修复 H20 高速连拍下 `d0_0` 骨架结果被丢弃的问题：在 Hook #13 引入 `d0_0` 同帧接力与严格跨帧隔离，新增 `up_lock` `350 ms` 自动释放机制，以及 `Tier3 Face880` 与 `Tier4`（`40 px` 确认 / `60 px` 拒绝）快速回锁策略。

#### `C 4.82` (`04.82.00`) — 鸟类 `H3` 干净合并修复（probe `63,555 B`）
* 定位并修复鸟类模式下 `H3`（`0x40FEEDF4` / `frame_ctx + 0x2733`）残留触发虚假车辆合并的问题，统一改为无条件 `skip[3] = 1`。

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
  * 16 窗实机纯推理降至 **`0.467 ms`**，满足 Z 8 **120 Hz AF 周期（6–9 ms）**要求。
* **Scheme-B 全主动写回闭环**：
  * 将神经视差通过逆向得到的 `0x40DF9538` / `0x40DF9938` 换算回尼康原生离焦单位，同步写回每窗记录 `rec`（`+0x004/0x014/0x018/0x088/0x08C/0x0C0/0x340/0x3AA/0x3B4`）与 493 窗全局网格 `A / B / D / E`；
  * 建立安全护栏：`0.25 px` 合焦微死区（保护原厂 `D == 0` 稳态零点）、`> 24 px` 跳变共识门限、`D == 3` 弱置信补窗与全红框共识救援。
* **实机成绩（NIKKOR Z 24-70mm f/2.8 S，2,286 帧 / 36,576 窗）**：干净窗 `0.200 px` MAE（整集 `0.275 px`）、`<0.5 px = 92.6%`、165 帧 120 Hz、救援 601 帧红框。

#### `C 5.10` (`05.10.00`) — `mode=2` 支撑掩码 + 实时多镜头自动标定 + 唯卓仕 135/1.8 优化（probe `88,280 B`）
* **修复 `mode=2` 边缘 `-35.8 px` 假峰**：
  * 定位并修复在实拍中捕获的 `mode=2` 零填充边界假峰（例如 `Z8NPD11 fr1 w00` 真值 `+0.68 px` 但在零填充边缘出现 `-35.11 px` / `q=240`）；
  * 新增 `(maskL[l] | maskR[l]) != 0` 非零支撑掩码读出与 `> 7 lag` 分离窗口拒判：`Z8NPD11 fr1 w00` 误差从 **`35.79 px → 0.04 px`**，全部 2,527 个原厂干净 `mode=2` 窗口 **`max_diff = 0.0000 px`**（无回退），唯卓仕 3,696 帧实拍 **`clamped_skip = 0`**。
* **实时多镜头自动路由（Live Multi-Lens Auto-Router）与 `NSH1 v3` 探针**：
  * 定位并读取机身实时 DDR 中的 `LensModel`、`LensMake`、实时光圈 `F_Q8`、`mount_prop` 与 Z 口通讯根对象指纹，自动切换光学相心偏置（NIKKOR `-32 Q8` / 唯卓仕 135/1.8 与副厂大光圈 `-48 Q8`）并启用大光圈浅景深稀疏红框救援（192 帧重度虚化硬负样本 `0/192` 误触发）。
* **64/32-bit 字拷贝提速与实机表现**：唯卓仕 135/1.8 LAB Z Run 2（1,674 帧 / 15,809 干净窗）达成 `0.2224 / 0.2360 px` MAE、`<2.0 px = 99.97%`、`D == 3` 救援准确率 `86.5%`、双峰枝叶压缩胜率 `75.3%`。

#### `C 5.11` (`05.11.00`) — 副厂 2 帧通信延迟 Lead-Lag A/B 实机实验（probe `90,152 B`）
* 新增 `NSH1 v4` 遥测字段（`ll_lead / ll_brake / ll_damp / tierbc_redbox`），针对副厂镜头通信延迟开展 2 帧 Lead-Lag 补偿与 Tier B/C 红框救援实机实验。
* **实证发现（1,023 帧真机 A/B）**：在 Hook #14 上游施加 `BRAKE (0.75×)` / `LEAD (+0.25·Δ)` 反而导致收敛速度从 `-3.07 px/帧` 降至 `-0.03 px/帧`——表明上游畸变会干扰尼康 `0x40E0E530` 内部速度估计器，并与唯卓仕内部 HyperVCM MCU 自身的闭环控制产生双重补偿冲突。

#### `C 5.12` (`05.12.00`) — 反汇编确认 `D < 2` 主投票门槛、纯净 `1.0×` 光学输出与 `D == 1` 全速红框救援（probe `89,432 B`，洞余 `41,640 B`）
* **反汇编确认（`0x40E1F300` & `0x40E1F4DC`）**：
  * 反汇编尼康主 AF 投票循环确认核心过滤指令为 `cmp w8 (#2), D[idx]; b.ls SKIP`——**原厂主投票器会静默丢弃所有 `D >= 2`（含 `D == 2`）的窗口，只有 `D == 0` 或 `D == 1` 会进入主投票池驱动马达。**
* **两项对应调整**：
  * 移除 `C 5.11` 的 Lead/Brake 上游畸变，恢复 **纯净 `1.0×` 光学输出**，让尼康原厂 `op==3` 速度预测器与镜头内部 MCU 闭环自然协同；
  * 将全部红框救援档位（收紧 Tier B 至 `≤ 2.0 px`、`max_q ≥ 112`）与 `D == 3` 补窗统一改为 **`D == 1`（`sub = 0`）+ `1.0×` 输出**。
* **唯卓仕 135/1.8 LAB Z 实机 1,155 帧（7,862 干净窗）实测结果**：
  * 光学精度：**`single_MAE = 0.2056 px`、`fused_MAE = 0.2074 px`**、**`<0.5 px = 92.9%`（`7,305 / 7,862`）**、`<1.0 px = 98.7%`、`<2.0 px = 99.92%`、`D == 3` 救援准确率 **`89.9%`（`1,263 / 1,405`）**、`clamped_skip = 0`；
  * 动态性能：423 帧运行于 120 Hz，H20 `hook_avg = 712 us`；`D == 1` 大离焦红框回拉速度较 `C 5.11` 提升 **`3×`（`-2.00 px/帧`，2 帧拉回 `-3.66 px`）**，连续大幅前后往复（`+16.4 ↔ -18.7 px`）过程无红框且落焦无过冲。

#### `C 5.13` (`05.13.00`) — 零写卡静默日常版（probe `85,336 B`，洞余 `45,736 B`）
* 新增独立编译开关 `Z8P_NPD_CARD_LOG_ENABLED = 0`（隔离于 `Z8P_NPD_CAP_ENABLED` 与 `Z8P_NPD_ACTIVE_ENABLED`）。
* **完整保留 `C 5.12` 的全部实时对焦、双骨架 NPU 与全主动 16 窗 Neural PDAF 算法**，在编译与链接阶段移除 `Z8NPDSHD.BIN`、`z8p_card_emit` 及全部 `.BIN` 路径字符串（`0` 个 `.BIN` 字符串，探针缩减 `4,096 B` 至 `85,336 B`）。
* 门禁检验通过：`109 / 109` 固件独立校验、`94 / 94` 终检、`73 / 73` 真实 RTOS QEMU Part C（确认存储卡仅存官方 `DCIM/` 与 `NIKON/`，**0 探针文件写入**）。

---

### 阶段五：`C 5.14` → `C 5.24`（Hook #15 副厂 HyperVCM 四区伺服护栏、`NPD1 v2` 物理编码器真值采集与 `Z8-NPDNet-v3`）

#### `C 5.14` (`05.14.00`) — NeuPro-S 原厂通用主体识别共存验证探针（probe `90,184 B`）
* 针对替换 NeuPro-S 槽位是否影响原厂人/动物/鸟/车辆/飞机通用识别的问题，构建验证探针，在实机上确认 EXPEED 7 原厂 9 大主体识别网络与自训 `0x1F` / `0x20` 双骨架槽位**共存运行，无互斥与功能退化**。

#### `C 5.15` (`05.15.00`) — 唯卓仕 135/1.8 反散景红框共识闸门与近距合焦微死区（probe `91,176 B`）
* 面向 `Profile 1`（唯卓仕 135/1.8）增加反散景红框共识闸门、2 帧同号确认与大光圈近距合焦微死区，减少近距大光圈单窗虚化抖动。

#### `C 5.16`–`C 5.19` (`05.16.00`–`05.19.00`) — 机身侧黑盒阶跃响应测绘、实时编码器与伺服命令口分析
* **`C 5.16`（机身侧黑盒阶跃响应测绘）**：在不解密第三方镜头加密固件的前提下，从 Z 8 机身侧对唯卓仕 135/1.8 Lab Z 的 HyperVCM 音圈马达进行黑盒阶跃响应测绘。
* **`C 5.17`（实时镜头编码器与伺服遥测）**：定位并直读 Z 8 机身实时镜头物理编码器 **`0xA037D1F20`** 与伺服目标位置 **`0xA037DB944`**，实现毫秒级闭环观测镜组实际位置。
* **`C 5.18`–`C 5.19`（AF-Service 与伺服命令口 `op=3/4` 根因分析）**：抓取尼康伺服命令分发路径，**确认唯卓仕 135/1.8 近距振荡与过冲的原因**——原厂伺服在近合焦或刚换向时频繁下发与真实相位离焦方向相反的 `op=3` 连续速度前馈指令（实机原厂基线中反向 `op=3` 占比为 **`12 / 16 = 75.0%`**，导致 HyperVCM 马达出现反向过冲与振荡）。

#### `C 5.20` (`05.20.00`) — 新增 Hook #15（`0x40E0FCA0`）HyperVCM `op=3` 速度护栏（Hooks `14 → 15`，probe `92,200 B`）
* 在伺服指令分发点新增 **Hook #15（`z8_probe_servo_op3_trampoline`，VA `0x40E0FCA0` / EG `0x00CAFCA0`）**，仅在检测到 `Profile 1`（唯卓仕 135/1.8 Lab Z）时介入，拦截与 Neural PDAF 离焦方向相反或临近合焦的 `op=3` 速度前馈；**原厂 NIKKOR 镜头（`Profile 0`）100% 旁路**。
* **实机对比原厂基线（详见 [docs/benchmarks/c520_vs_stock_135lab_report.md](docs/benchmarks/c520_vs_stock_135lab_report.md)）**：反向 `op=3` 从 `12/16 (75%)` 降至 **`0/5 (0%)`**，30 Hz 反向振荡事件从 `4` 次降至 **`0` 次**，动态追焦中位误差从 `12.09 px` 降至 **`4.59 px`**。

#### `C 5.21` (`05.21.00`) — Hook #15 升级 4 区间速度前馈 + 350 ms 换向冷却（probe `92,360 B`）
* 参考尼康原厂 SSVCM 镜头控制策略，将 Hook #15 `z8p_servo_op3_guard_hook` 调整为 **4 区间速度前馈 + 350 ms 换向冷却机制**：
  * `|disp| < 4 px` 或换向冷却 `350 ms` 内 `< 12 px` → 转精确位置指令 `op=4, vel=0`；
  * `4..12 px` 持续同向追焦 → 释放 **`3/8` 前馈**（`((int64_t)vel * 3) >> 3`），在跟随速度与防过冲间取得平衡；
  * `>= 12 px` 大离焦同向 → `0.5×` 追焦；
  * 反号速度指令 → 统一转 `op=4, vel=0`，避免反向驱动。
* **两轮实机验证（唯卓仕 135/1.8 LAB Z）**：动态追焦中位滞后从 `C 5.20` 的 `4.59 px` 降至 **`2.88 px`（两轮一致，降低 `-37.3%`）**，`<4.0 px` 占比提升至 **`68.7%–74.1%`**（对比 `35.7%`），`<2.0 px` 为 `31.3%`，全程 `0` 反向 `op=3`。

![Stock vs C 5.20 vs C 5.21 Real-Silicon Comparison on Viltrox 135/1.8 LAB Z](docs/benchmarks/c521_vs_c520_vs_stock_135lab.png)

> **图注（四面板说明）**：
> - **左上（原厂基线 `C 5.19`）**：橙线为光学相位离焦 `nn_px`（第 `282` 帧起升至 `+9.5 px`），柱状为原厂 `op=3` 速度指令；深红柱显示有 `12` 帧在正向离焦时输出了反向速度（峰值 `-604`），为近距振荡的成因。
> - **右上（`C 5.20` vs `C 5.21` 追焦滞后分布）**：统计移动帧的 `|nn_px|` 误差分布；`C 5.21` 在 `4..12 px` 同向区间放行 `3/8` 速度前馈后，分布整体左移，中位滞后由 `4.59 px` 降至 `2.88 px`（均值 `4.97 → 3.57 px`）。
> - **左下（`C 5.21` 120 Hz 编码器实测轨迹）**：红实线（镜组物理编码器位置）与蓝虚线（伺服目标位置）在约 `2.65 s` 折返行程中基本重合；底部橙点（`op=3` 前馈）仅在起步追击段介入，拐点及稳态由绿点（`op=4` 位置模式）接管，反号 `op=3` 为 `0`。
> - **右下（三版本指标汇总）**：横向对比原厂 `5.17/5.19`、`C 5.20` 与 `C 5.21` 的反号 `op=3` 帧数（`12 → 0 → 0`）、30 Hz 反向冲击次数（`5/4 → 0 → 1`）及移动帧中位滞后（`12.09 / 4.23 → 4.59 → 2.88 px`）；右侧灰框为同批 `C 5.21` 的光学相位统计（`<1.0 px = 98.8%`、融合 MAE `0.26 px`、双峰收紧 `86.0%`）。

#### `C 5.22` & `C 5.24` (`05.22.00 / 05.24.00`) — 通用多镜头 `NPD1 v2` 物理编码器真值自监督采集固件（probe `65,271 B`）
* 在纯只读 Hook #14 采集固件基础上升级为 **`NPD1 v2`** 协议：支持单次最多 **`96` 组文件（`Z8NPD00..95.BIN`）**，每帧同步写入实时物理编码器位置（`0xA037D1F20`）与伺服目标（`0xA037DB944`），文件头字节 `56..63` 同步记录实时光圈 `f_num_q8` 与 `mount_prop`，无需针对单镜头硬编码即可采集任意 Z 口/转接镜头的编码器物理真值。
* 实采并审计通过 3 组零泄漏编码器物理真值集（总计 171 文件 / 1,368 帧 100% CRC32 OK）：
  * 唯卓仕 `135/1.8 LAB Z` 中距（66 文件 / 528 帧，拟合中位误差 `0.36 px`，含 303 帧远焦 `f/1.8` 虚化硬负样本）与近距（66 文件 / 528 帧，3 分段编码器标定）；
  * NIKKOR `24-70mm f/2.8 S` 24mm 广角端（39 文件 / 312 帧，编码器斜率 `303.66 counts/px`）。

#### `C 5.23` (`05.23.00`) — `Z8-NPDNet-v3` 多镜头编码器真值神经相位模型（probe `92,360 B`，洞余 `38,712 B`）
* **多镜头联合物理编码器真值训练（`neural_pdaf/train/`）**：在 CUDA GPU 上联合训练 NIKKOR 24-70/2.8 S（`50mm` + `24mm`）+ 唯卓仕 135/1.8（中距 + 近距 + `f/1.8` 重度焦外硬负样本），总参数量为 **`1,159 B`（`1.16 KB`）INT8**，ARM64 NEON Batch-8 校验 **`max_abs_diff = 0`**。
* **零泄漏盲测结果**：
  * NIKKOR `Suite1` 干净窗 MAE：**`0.695 / 0.721 → 0.244 / 0.276 px`**；
  * 未见全红框诊断集 `Z8NPD16` 救援窗数：**`5 → 10`（`10/10`）**；
  * 唯卓仕远焦 `f/1.8` 重度虚化误锁率：**`98.9% → 0.2%`（近距 `0.0%`）**。
* **实机双镜头验证**：
  * **唯卓仕 `AF 135/1.8 LAB Z`**：`<1.0 px = 99.72% (9,813/9,841)`、`<2.0 px = 99.99% (9,840/9,841)`、`<0.5 px = 91.73%`，实况 `-30 px` 全红框平稳拉回（`seq 1030..1047`），纯 `f/1.8` 焦外 `nn_hc = 0` 拒绝，`0` 反向 `op=3`，动态追焦 `<2.0 px = 33.3%`；
  * **NIKKOR `Z 24-70mm f/2.8 S`**：自动识别 `Profile 0` 且 Hook #15 `0/0/0` 旁路，实测 **`single_MAE = 0.1924 px`、`fused_MAE = 0.2006 px`、`<0.5 px = 95.46%`、`<1.0 px = 99.42%`**、`D==3` 救援准确率 `88.3%`、`clamped_skip = 0`。

---

### 阶段六：`C 5.25` → `C 5.28`（22 组多镜头 `Z8-NPDNet-v4` 跨窗自注意力、人像冷启动防误框、`0x1F v2` 骨架重训与纯净日常版）

#### `C 5.25` & `C 5.26` (`05.25.00` 探针版 / `05.26.00` 纯净版) — `Z8-NPDNet-v4`（4×4 跨窗自注意力 + 质量保护残差闸门）与人像冷启动防误框
* **22 组多焦段/多光圈多镜头物理编码器真值数据集（5 支镜头家族、全部 5 档实机实时 AF 光圈）**：
  * 新增并审计通过 18 组 `NPD1 v2` 真机物理编码器数据集（100% CRC32 OK），累计覆盖 **5 支镜头家族**（Viltrox 135/1.8 Lab Z `HyperVCM`、NIKKOR Z 24-70/2.8 S、NIKKOR Z 600/6.3 VR S、NIKKOR Z 50/1.8 S、NIKKOR Z 24-120/4 S）与 Z 8 实时对焦全部 5 档工作光圈（`f/1.8`、`f/2.8`、`f/4.0`、`f/5.6`、`f/6.3`），共 `42,573` 干净窗、`19,130` 编码器真值帧、`5,018` 散景困难负样本帧。
* **`Z8-NPDNet-v4` 模型结构（`691` 个 INT8 权重 / `821 B`，较 v3 的 `1,159 B` 更小）**：
  * **Stage B-v4 4×4 跨窗自注意力（Cross-Window Self-Attention）+ 可学习非线性联合代价体精修（`fuse1`）**，全链路原地复用工作区，无额外 RAM 占用，ARM64 NEON Batch-8 位精确校验 **`max_abs_diff = 0`（`0/256` 误差）**，栈深 `224 B`；
  * **质量保护残差闸门 `gate = clamp((224 - Q) * 2, 0, 255)`**：基于实测 3D 前景干净窗（`Q = 205..255`）与树枝遮挡窗（`Q = 115..142`）之间的 60 分分离区间，保护清晰前景边缘不被邻窗拉偏，同时保留遮挡窗口的跨窗共识恢复能力。
* **零泄漏盲测结果**：
  * NIKKOR 留出干净集 `Suite1`：`single MAE = 0.1757 px`、`fused MAE = 0.2009 px`（`batch2`：`0.1357 / 0.1493 px`，消除了 3D 前景边缘拉偏）；
  * **`Suite3` 4×4 合成树枝遮挡压力测试（301 遮挡窗，真实曲线叠加合成前景树枝曲线）**：经典相位 `28.562 px` → 单窗 `4.958 px` → 跨窗融合 **`0.109 px`**，**恢复率 `100.0%`（`301 / 301`，v3 为 `9.0%`）**；
  * **`Suite6` 5 镜头全光圈编码器真值盲测**：`[0,4) px` 中位 `0.16 px`、`[4,12) px` `0.56 px / 方向 99.7%`、`[12,25) px` `2.01 px / 方向 99.5%`；远散景困难负样本（`[80,999)`，`n = 4,063`）误锁率 **`0.1%`**（`600/6.3`、`50/1.8`、`24-120/4` 均为 **`0.0%`**）。
* **人像 `0x1F` 冷启动防误出框状态机（`firmware/src/z8_probe_np2k.c`）**：
  * 新增 `cold_start` 判定（无有效追踪锁 `lock_fresh == 0` 且原厂 IPU 未检出人像时激活）：关闭孤立单部件/肢体冷起框（禁用 `Tier 1b / 2b / 3b / 4`），抬高多部件联合冷启动门槛（`Tier 1: 320/260`、`Tier 2: 330` + 面部鼻/耳佐证 `>= 260`、`Tier 3a: 320/320` + 第三部件 `>= 260`）；进入热追踪锁（`lock_fresh != 0`）后恢复原有树后露眼与 H20 快速回锁灵敏度。
* **双版本构建**：`C 5.25`（探针版，`probe = 94,776 B`，写 `NSH1 v6`）与 `C 5.26`（纯净版，`probe = 90,200 B`，`-DZ8P_NPD_CARD_LOG_ENABLED=0`，无 `.BIN` 字符串、无写卡）。

#### `C 5.27` & `C 5.28` (`05.27.00` 探针版 / `05.28.00` 纯净日常版) — 新版 `0x1F v2` 困难负样本+背影/侧脸强化人像骨架模型
* **抑制人像误出框的 `0x1F v2` 重训（`training/skeleton_npu/scripts/train_people_skeleton_v2.py`）**：
  * **无泄漏困难负样本池（`30%` 负样本占比）**：基于 COCO `instances_train2017.json`（严格 `category_id != 1`）构建 `54,172` 张纯非人像复杂场景 + `7,248` 张纯树影自然背景（留出最后 `300` 张用于无泄漏验证），排除旧管线中未标注人像混入负样本池的污染；
  * **背影/侧脸纳训 + 2× 过采样**：移除旧管线丢弃 `num_keypoints < 3` 的限制，为纯背影/单眼侧脸合成 `head_box` 与双肩监督并加倍采样，收窄树干遮挡条宽度（`0.06–0.15`）避免双眼同时被完全遮挡；
  * **匹配 ELF3 解码公式的损失函数 `compute_loss_v2`**：直接对全部负样本格监督 `p_joint = sigmoid(obj) * sigmoid(cls)` + 每图 Top-16 在线困难负样本挖掘（OHEM）+ 背景 `cls_logit` 软压低 + `head_box` GIoU 回归 + 含空景 FP 惩罚的选模指标。
* **NeuPro-S INT16 真机硅片同场对照（`v1` vs `v2`，`wraps = 0`，量化余弦 `0.999777`）**：
  * **空景误框率降低**：COCO 纯非人像复杂场景（`300` 张）`@0.25 / @0.30 / @0.35` 误框率 **`51.0% → 21.7%` / `32.7% → 8.7%` / `19.0% → 4.0%`**（每图假框降至 `0.08`）；纯树影（`300` 张留出）误框率 **`22.3% → 5.3%` / `14.7% → 2.7%` / `6.0% → 0.67%`**（`@0.35` 下 **`0/300` 误眼**）；
  * **面部 5 点、头框、背影与树后露眼指标变化**：左/右眼召回 `68.6/59.3% → 70.1/63.6%`（误差缩至 `3.67/3.85 px`），头框 `IoU@0.5` **`34.8% → 41.4%`（`+6.6pp`）**，纯背影头框 **`5.4% → 9.8%`（`+80%`）**，树皮遮挡压力测试 **`4.0% → 12.0%`（3×）**；
  * **524 帧真实树后露头 + 快速晃头视频实测**：树后露眼置信度中位数 **`0.49 → 0.71`（`+45%`）**，消除了树冠高处假眼误报与单眼重影叠框，快速晃头段 `94.5%` 锁眼/锁头保持不变。
* **双版本门禁验证**：`C 5.27`（探针版，`94,776 B`）与 `C 5.28`（纯净零写卡日常版，`90,200 B`），均通过 `109/109` 固件校验、`73/73` QEMU Part C 与 `94/94` 确定性复打终检。

---

### 阶段七：`C 5.29` (Rev1–Rev15) & `C 5.30`（Hook #16 `S1-W`、`Z8-NPDNet-v4.1`、双 `v4` 全身解剖骨架、协同同帧 Bird UPIN 与 3D 追踪防跳锁/短遮挡持锁）

#### `C 5.29` (Rev1–Rev3) & `C 5.30` — Hook #16 `S1-W` 眼心距离加权、`Z8-NPDNet-v4.1` 与双 `v4` 全身解剖骨架
* **新增 Hook #16（`z8_probe_s1_trampoline`，VA `0x40E15FBC`，`firmware/src/z8_probe_s1.c`）**：挂钩点 `0x40E15FBC`（`T_raw` 完成点）与未池化 `29×17` Grid A 眼心选格（`Shadow-S1`）机理参考自 [Tony-Liu217/Nikon-Z8-Expeed7-AF-Research-and-Optimization](https://github.com/Tony-Liu217/Nikon-Z8-Expeed7-AF-Research-and-Optimization)，本仓在此基础上进一步实现纯整数 GPR 的 **眼心距离加权 `3×3` 多格融合（`S1-W`）**（覆盖人眼/鸟眼/动物眼，记录 `S1EY` 遥测），避免尼康横向 `2.74×` 扩窗后被前景鼻尖、眼镜框或细枝一票否决；同步向 `Z8-NPDNet-v4.1` 推送眼部权重格坐标。
* **`Z8-NPDNet-v4.1`（`z8_probe_npd.c` / `z8_npd_infer_neon.c`）**：在 `Z8-NPDNet-v4` 跨窗自注意力之上叠加眼部引导加权与时间先验（`P23P` 遥测，突变瞬态立即重置），且在 `S1-W` 暂无眼格时直接读取 `<= 120 ms` 新鲜的双 `v4` 骨架眼坐标（`bird_last_eye_xy` / `ppl_last_eye_xy`）。
* **双 `v4` 硬件 NeuPro-S NPU 全身解剖骨架模型（RepVGG 重参数化 + 教师蒸馏 + YUV420 增强，INT16 真机硅片 `wraps = 0`）**：
  * **`People v4` (`0x1F`，10 类刚性脊柱中线)**（[docs/benchmarks/people_0x1f_v3_vs_v4_silicon_eval.md](docs/benchmarks/people_0x1f_v3_vs_v4_silicon_eval.md)）：类别升级为 `eye / nose / ear / head_box / neck_base / chest_mid / pelvis_mid / shoulder / elbow / body_box` 并同步更新 EXPEED 7 ELF3 `ANI_CVIDX_NEW` 映射表；新增 **Tier 3s 刚性 3 点脊柱中线外推**（纯移位无除法，仅出头框不造假眼）；COCO 500 侧脸眼召回 **`45.78% → 57.83%`（`+12.05 pp`）**，背身头心中位误差 `64.72 → 51.04 px`，树干遮挡误眼 **`12.00% → 0.00%`**，纯树影误报 `0.0% / 0.0%`。
  * **`Bird v4_acro` (`0x20`，8 类全身解剖 + 倒挂/特化精调)**（[docs/benchmarks/bird_0x20_v3_vs_v4_acro_silicon_eval.md](docs/benchmarks/bird_0x20_v3_vs_v4_acro_silicon_eval.md)）：类别升级为 `eye / head_box / beak / crown_nape / wing / legs_feet / tail / bird_body`，局部头部团簇联合打分、禁止 `wing` 单独佐证眼点；240 张 Z8 实拍 `eye_recall_15px` **`72.46% → 76.81%`**（误差 `2.16 px`），200 张倒挂/旋转鸟 `eye_recall_15px` **`18.13% → 75.13%`（`+57.00 pp`, `4.14×`）**，CUB 正立几何纠偏 `92.37%`。

![People v3 vs v4 INT16 Silicon Evaluation](docs/benchmarks/people_v3_vs_v4_silicon_vis.png)

![Bird v3 vs v4_acro White-Eyes & Dense Foliage Silicon Comparison](docs/benchmarks/bird_v3_vs_v4_white_eyes_acro.png)

#### `C 5.29` (Rev4–Rev13) — 协同同帧 `H2 <-> H3` 双向握手 Bird UPIN、去 ReID 绕眼与 `3DPR` 只读探针
* **修复尼康鸟眼桶两处反汇编级细节**：`*(u16*)(bkt + 0x144)` 为消费端最低分数门槛（Bird 默认 `800`，钳制避免误杀原厂真眼）；鸟眼桶 `bkt 10/11` 必须写入非零眼框（`8×8` -> 映射 `40×40`）。
* **人眼同款协同同帧 Bird UPIN**：只读扫描原厂 IPU-744（原厂有眼 100% 礼让、原厂仅体/头单补匹配眼、原厂全丢走冷确认/暖态钉死锚点），`H2` 与 `H3` 无论谁先到达均严格按同帧 `frame_ctx` 汇合，彻底消除 1 帧滞后导致的追焦粘手；移除导致绕眼的多目标 ReID 路径与 L2AF 半按缩窗，保留 `R19` 3×3 深度投票防树枝抢焦；新增 `3DPR` 只读探针定位 3D 追踪内存结构。

#### `C 5.29` (Rev14–Rev15) — 下游同帧门控、索尼 α1 II 第一/三层 (`FoundStatus` / `AF_ALIGN` / 3D `SLAVE`)、3D 防跳锁与短暂遮挡 `LH` 持锁（probe `109,976 B`，余 `21,096 B`）
* **下游同帧新鲜度与 seqlock 门控（Rev14）**：`z8p_np2k_bird_fuse` / `z8p_np2k_people_fuse` 常规收紧至 `40 ms` 且禁止跨 `result_seq` 复用旧骨架帧；Auto / H20 缓压 / `0x80` IPU-760 帧放宽至 `65 ms` 允许 1 次复用防闪烁。
* **索尼 α1 II 第一层 `FoundStatus` + 第三层 `AF_ALIGN` / 3D `SLAVE`（Rev14）**：冷启动高门槛（Auto 3 帧 / 紧 ROI 2 帧 `VERIFY` + 持锁）；单 `uint64_t` 8B 对齐原子词 `af_roi_pack`（`DMA+0x7840`，`60 ms` 自动失效）；Bird/People 头体 AABB 相交过滤 + Bird State 0 原厂头永不拦截 + 3 帧逃生舱；Bird UPIN 全调用链栈深由 `1,728 B` 压缩至 **`H2 976 B / H3 976 B`（`< 1,024 B`）**。
* **3D 追踪 `d2_act == 0` 实跟 `D[0]`、People 旁人可逆裁剪与短暂遮挡 `LH` 持锁（Rev15）**：
  * 实机 `3DPR` 证实 `d0_mode == 5 && cfg_mode == 5` 下 `D[0]` 在待机/半按切换期（`d2_act == 0`）也实时随目标移动而 `cfg` 停在中心起始框；Rev15 改为只要 `D[0]` 有效就始终以实动 `D[0]` 建窗（`d2_act != 0` 为 `SLAVE`，`d2_act == 0` 为 `AF_ALIGN`），仅 `D[0]` 全零时回退 `cfg`，消除半按松放与切换瞬间的断锁跳锁。
  * **两态自适应 `SLAVE` 窗 + People 3D 防跳人**：锁定态收紧（`hx 26..52`, `hy 26..48`，下游 `+8 px`，关闭宽躯干擦边），遮挡态自动扩窗 `+16 px`（下游 `+20 px`）；People State 0 遍历 `bkt 0/2` 全部槽位（`SLAVE` 严格仅绑 ROI 内槽位，`AF_ALIGN` 优先绑 ROI 内槽位），并在活动 3D 下对 `SLAVE + 20 px` 保护框外旁人桶执行可逆裁剪（含 4 帧逃生舱，松开快门 `d2_act == 0` 立即解除）。
  * **短暂遮挡 `LH` 持锁**：People `lock_fresh` 由 `350 ms → 700 ms`；Bird 暖态门控由 `18 → 32` 帧（~`530 ms`）、双半径防漂移重入（强佐证 Tier 1/2a `60 px` / 弱信号 `44 px`，锚点钉死原厂 `h1_pad78`），冷启动 `VERIFY` 后持锁容忍连续 `3` 帧漏检。

---

## 核心技术专题深度解析 / Key Engineering Deep Dives

### 1. 全主动 16 窗（`4×4`）Batch-8 NEON Neural PDAF 与 `D < 2` 主动写回机制
* **零栈溢出 NEON 内核（Fast Kernel v2）**：`z8_probe_npd_trampoline` 保存全部 `x0..x7, x30, q0..q31, fpsr, fpcr`（`0x260 B` 对齐栈帧），随后分两批 Batch-8 执行纯整数 INT8/INT16 卷积（`conv1 -> conv2 -> conv3 -> score + quality`）+ Stage-B 质量加权全局共识 + `3×3` 空间融合。全程 `0` 浮点、`0` `SDOT`、`0` 卷积栈溢出，实机 16 窗纯推理耗时 **`454–467 us`**。
* **`mode=2` 非零支撑掩码 + 分离保护**：仅在 `(maskL[l] | maskR[l]) != 0` 支撑区间内做 5-tap 二次质心读出，并对物理不可能的分离窗口（`l0 > r1 + 7 || r0 > l1 + 7`）直接拒判，消除边缘零填充假峰。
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
* **零 CPU 视觉开销**：`0x1F` 人像 10 点骨架 + `0x20` 鸟类 7 点骨架直接运行在 EXPEED 7 NeuPro-S NPU 硬件上，与原厂 Stage-1 **60 Hz 并行**；
* **干净合并与高压稳态**：`H2` (`skip[2]`) 与 `H3` (`skip[3]=1`) 屏蔽动物/车辆虚假合并；`H1` 总线压力阀在高压帧平滑节流、遮挡帧不跳帧；`H13` 完成 `d0_0` 同帧接力与跨帧隔离。

### 4. 5–7 Hz 静态拉风箱抑制与人像模式旁路
* **鸟类 / 动物 / 自动模式（`mode_2c94 != 2`）**：Hook #4（`5.0 × F μm` 光圈联动死区 + 2 帧微步确认）与 Hook #9（`350 ms` 远到近过冲反向制动）全程生效，叠加 Hook #14 Neural PDAF，抑制 5–7 Hz 静态拉风箱。
* **人像模式（`mode_2c94 == 2`）**：自 `C 4.78`–`C 4.80` 起自动旁路全部 4 处静态阻尼器，保持 `1.0×` 瞬态响应，适配 H20 高速人像转头、迎面跑动与树后探头场景。

---

## 实机测试基准数据 / Real Z 8 Hardware Benchmarks

> **评测口径说明**：
> - **实机在线记分卡（`Z8NPDSHD.BIN`）**：下表中的“相对原厂 `D==0` 一致性 MAE”以尼康原厂传统 SAD 在有效干净窗（`D == 0`）的输出作为参照，用于验证无系统偏置、无精度回退；并非外部测距仪的绝对焦点真值。
> - **独立物理真值与合成压力测试**：下方对照表分别给出（1）不依赖尼康原厂相位输出的 21 组纯物理镜头编码器留出集对照（数据文件 [docs/benchmarks/npdnet_v4_vs_stock_pure_encoder_eval.json](docs/benchmarks/npdnet_v4_vs_stock_pure_encoder_eval.json)，复现脚本 [neural_pdaf/train/eval_pure_encoder_vs_stock.py](neural_pdaf/train/eval_pure_encoder_vs_stock.py)），以及（2）`Suite3` 4×4 合成树枝遮挡压力测试（将合成树枝 SAD 曲线叠加到真实硬件曲线上，数据见 [neural_pdaf/train/eval_report.json](neural_pdaf/train/eval_report.json)）。

| 镜头 / 测试集 | 帧数 / 窗口数 | 16 窗纯推理 | H20 Hook 总耗时 | 相对原厂 `D==0` 一致性 MAE | `<0.5 px` / `<1.0 px` / `<2.0 px` | 偏置 / 备注 | `clamped_skip` |
|---|---|---|---|---|---|---|---|
| **NIKKOR Z 24-70mm f/2.8 S** (`C 5.00` 实机) | 2,286 帧 / 36,576 窗 | **467 us** | 760 us (120 Hz) | 0.200 px | 92.6% / 98.3% / 99.8% | +0.128 px | 4 |
| **NIKKOR Z 24-70mm f/2.8 S** (`C 5.10` 标定验证) | 同上实机数据验证 | **467 us** | ~550–650 us | **0.171 px** | **94.7%** / 98.3% / **100%** | **+0.003 px** | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.00` 实机) | 915 帧 / 14,640 窗 | 568 us | 734 us (120 Hz) | 0.484 px | 79.2% / 97.5% / 99.3% | +0.218 px | 25 |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.10` 实机 Run 1) | 2,022 帧 / 32,352 窗 | **454 us min** | **735 us** (492 帧 120 Hz) | 0.304 / 0.374 px | 73.9% / 95.5% / **99.67%** | **+0.064 px** | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.10` 实机 Run 2) | 1,674 帧 / **15,809 干净窗** | **456 us min** | **722 us** (171 帧 120 Hz) | 0.222 / 0.236 px | 89.2% / 98.8% / **99.97%** | — | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.11` Lead-Lag A/B) | 1,023 帧 | — | — | A/B 证伪上游畸变 | 收敛速度降至 `-0.03 px/帧`（已于 `C 5.12` 移除） | — | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.12` 实机) | 1,155 帧 / **7,862 干净窗** | **454 us min** | **712 us** (423 帧 120 Hz) | **0.206 / 0.207 px** | **92.9% / 98.7% / 99.92%** | — | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.20` Hook #15 首版) | 1,805 帧 / 5,717 干净窗 | 632 us avg | 881 us | 0.258 / 0.282 px | 84.7% / 97.8% / 99.90% | 动态滞后 `4.59 px` / `0` 反向 `op=3` | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.21` 4 区间前馈) | 1,523 帧 / 8,421 干净窗 | 601 us avg | 865 us | 0.252 / 0.264 px | 87.1% / 98.8% / 99.93% | **动态滞后 `2.88 px` (`-37.3%`) / `<4 px = 74.1%`** | **0** |
| **Viltrox AF 135/1.8 LAB Z** (`C 5.23` `Z8-NPDNet-v3`) | **9,841 干净窗** + 实况 `-30 px` 救回 | **~460–600 us** | ~710–865 us | — | **91.73% / 99.72% / 99.99%** | 远焦 `f/1.8` 误锁 `0.2%` / `0` 反向 `op=3` | **0** |
| **NIKKOR Z 24-70mm f/2.8 S** (`C 5.23` `Z8-NPDNet-v3`) | 实机 `Profile 0`（Hook #15 `0/0/0` 旁路） | **~467 us** | ~710 us | **0.1924 / 0.2006 px** | **95.46% / 99.42%** / — | `D==3` 一致率 `88.3%` | **0** |
| **Viltrox 135/1.8 重度焦外硬负样本** (`Z8NPD00..23`) | 192 帧重度虚化 | — | — | — | — | — | **0 / 192 误触发** |
| **`C 5.25` / `C 5.27` `Z8-NPDNet-v4` 六次真机合计** | **8,391 帧 / 54,114 干净窗** | **~620 us** (`H20` `601 us`) | **~753–808 us** | **0.1584 / 0.1678 px** | **97.13% / 99.66% / 99.91%** | **`D==3` 最高 `88.5%` / 双峰收紧 `51.1%` / 救回 `101` 帧全红框** | **0** |
| **`C 5.29` Rev14 自动区域鸟类**（`d0=6, subj=5`） | `1,863` 帧 `S1EY` | — | `753.7 us` (半按) | `med_err 0.172 px` | `S1EY applied_eye 66.6%` (`+5.2 pp`) | `temp_reset 20.8% → 11.9%` / `damp 202 → 70` / `h2:h3 = 1,133:1,133` | **0** |
| **`C 5.29` Rev15 3D 追踪人像**（`Viltrox 135/1.8`, `d0=5`） | **1,821 帧 / 13,659 干净窗** (`549` 半按 / `51` H20) | **623.9 us** (`H20` **`615.3 us`**) | **885.0 / 872.9 us** | **0.2097 / 0.2305 px** | **95.45% / 99.68% / 99.87%** | **`3DPR 1,096` / `our_1f 996/996` / `sm=0x206 16.8 ms (60 fps)` / 单位帧 `damp -80%`** | **0** |

#### `Z8-NPDNet-v4` 六次真机实拍分批明细（`C 5.25` #1–#4 + `C 5.27` #5–#6，在线记分卡 vs 原厂 `D==0`）

| 批次 | 固件 | 总帧数 | 干净窗 (`n`) | 相对原厂 `D==0` 一致性 MAE（单窗/融合） | `< 0.5 px` | `< 1.0 px` | `< 2.0 px` | `D==3` 救回一致率 | 主动救回 `D==3` / 全红框 | 双峰收紧率 | 半按 / `H20` 推理耗时 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1** | `C 5.25` | `2,327` | `11,140` | `0.1602 / 0.1760 px` | `96.32%` | `99.64%` | `99.94%` | `58.6%` (`2,290/3,905`) | `2,741` 窗 / `28` 帧 (`163` 窗) | `47.4%` (`233/492`) | `0.662 / 0.677 ms` |
| **#2** | `C 5.25` | `1,356` | `6,715` | `0.1641 / 0.1797 px` | `96.96%` | `99.79%` | `99.97%` | `76.1%` (`1,253/1,646`) | `1,357` 窗 / `21` 帧 (`127` 窗) | `52.2%` (`152/291`) | `0.617 / 0.604 ms` |
| **#3** | `C 5.25` | `1,531` | `13,979` | `0.1574 / 0.1532 px` | **`97.95%`** | **`99.84%`** | `99.96%` | `86.1%` (`2,721/3,162`) | `2,803` 窗 / `19` 帧 (`125` 窗) | `56.1%` (`78/139`) | `0.691 / 0.618 ms` |
| **#4** | `C 5.25` | `743` | `6,665` | `0.1567 / 0.1618 px` | `97.46%` | `99.64%` | `99.88%` | `86.3%` (`1,654/1,917`) | `1,703` 窗 / `0` 帧 | `49.2%` (`29/59`) | `0.691 / 0.614 ms` |
| **#5** | `C 5.27` | `870` | `8,168` | **`0.1544`** `/ 0.1593 px` | `97.33%` | `99.64%` | `99.90%` | **`88.5%`** (`1,985/2,244`) | `2,037` 窗 / `9` 帧 (`54` 窗) | `47.6%` (`39/82`) | `0.636 / 0.635 ms` |
| **#6** | `C 5.27` | `1,564` | `7,447` | `0.1581 / 0.1868 px` | `96.44%` | `99.25%` | `99.79%` | `74.9%` (`1,094/1,460`) | `1,189` 窗 / `24` 帧 (`134` 窗) | **`57.7%`** (`101/175`) | **`0.612 / 0.601 ms`** |
| **合计** | **6 次** | **`8,391`** | **`54,114`** | **`0.1584 / 0.1678 px`** | **`97.13%`** | **`99.66%`** | **`99.91%`** | **`76.7%`** (`10,997/14,334`) | **`11,830` 窗 / `101` 帧 (`603` 窗)** | **`51.1%`** (`632/1,238`) | **`~0.62 ms`** |

#### `Z8-NPDNet-v4` vs 原厂 SAD：100% 纯物理编码器真值对照与合成遮挡压力测试

数据来源：[docs/benchmarks/npdnet_v4_vs_stock_pure_encoder_eval.json](docs/benchmarks/npdnet_v4_vs_stock_pure_encoder_eval.json)（由 [neural_pdaf/train/eval_pure_encoder_vs_stock.py](neural_pdaf/train/eval_pure_encoder_vs_stock.py) 生成）。与 `neural_pdaf/train/eval_report.json` 中的 `suite6`（`1,360` 帧 / `20,632` 窗，含 32 帧无编码器的 `NPD1 v1` `v135_b2` 且在原厂 `D<3` 窗使用原厂真值）不同，本对照严格剔除无编码器的 `v135_b2`，仅使用 21 组 `NPD1 v2` 留出集（**`1,328` 帧 / `20,417` 窗**），全程 100% 以镜头编码器 `0xA037D1F20` 换算的物理离焦为真值，不使用任何原厂相位输出，并完整列出含 `[40, 58)` 与 `[58, 80)`（超出硬件 65-lag `-32..+32 px` 窗口范围）在内的全部区间。

**1. 窗级对比（全部 7 个连续区间合计 `20,417` 窗）**

| 物理编码器真值区间 | 窗数 `N` | 原厂有效率 (`D<3`) | 原厂中位 / MAE（`D<3` 窗） | `NPDNet-v4` 在同一 `D<3` 窗中位 / MAE | `NPDNet-v4` 高置信有效率 | `NPDNet-v4` 全窗中位 / MAE / 方向率（含未采纳窗） | `NPDNet-v4` 救回原厂判死 `D==3` 窗（数量 / 中位 / MAE / 方向率） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`[0, 4) px`** | `4,239` | `56.7%` (`n=2,403`) | `0.43 / 0.75 px` | **`0.40 / 0.73 px`** | **`72.5%`** | `0.38 / 0.80 px` · `85.0%` | `670` 窗 · `0.45 / 1.05 px` · `83.4%` |
| **`[4, 12) px`** | `4,837` | `29.6%` (`n=1,432`) | `1.04 / 1.39 px` | **`1.01 / 1.35 px`** | **`59.2%`** | `1.00 / 1.53 px` · `99.7%` | `1,432` 窗 · `1.08 / 1.49 px` · **`99.9%`** |
| **`[12, 25) px`** | `4,021` | `9.0%` (`n=362`) | `1.71 / 2.31 px` | **`1.62 / 2.10 px`** | **`36.6%`** | `2.28 / 3.27 px` · `99.5%` | `1,117` 窗 · `1.87 / 2.82 px` · **`99.7%`** |
| **`[25, 40) px`** | `1,567` | `0.1%` (`n=1`) | `2.67 / 2.67 px` (`n=1`) | `3.41 / 3.41 px` (`n=1`) | **`6.6%`** | `9.84 / 15.53 px` · `88.6%` | `103` 窗 · `6.25 / 11.12 px` · **`96.1%`** |
| **`[40, 58) px`** *(超硬件 ±32 窗)* | `925` | `0.0%` (`n=0`) | — | — | `3.0%` *(97% 主动拒判)* | `21.11 / 28.92 px` · `82.6%` | `28` 窗 · `8.52 / 16.71 px` · `100.0%` |
| **`[58, 80) px`** *(超硬件 ±32 窗)* | `765` | `0.0%` (`n=0`) | — | — | `0.1%` *(99.9% 拒判)* | `56.59 / 63.38 px` · `58.7%` | `1` 窗 · `41.73 / 41.73 px` · `100.0%` |
| **`[80, ∞) px`** *(纯焦外散景)* | `4,063` | `0.0%` (`n=1`) | `430.62 px` (`n=1`) | `429.22 px` (`n=1`) | **`0.1%` 误锁** | `152.43 / 166.10 px` · `53.5%` | `4 / 4,063` 窗（`600/6.3`、`50/1.8`、`24-120/4` 为 `0.0%`） |

**2. 帧级中位对比（全部 7 个连续区间合计 `1,328` 帧）与 `Suite3` 4×4 合成树枝遮挡压力测试**

| 基准 / 物理离焦区间 | 样本量 | 原厂有效帧率 / 基线 | 原厂帧级中位 / MAE | `NPDNet-v4` 有效帧率 | `NPDNet-v4` 帧级中位 / MAE | 在原厂全红框帧中的恢复情况（帧数 / 中位 / MAE / 方向率） |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`[0, 4) px`** | `266` 帧 | `99.2%` (`n=264`) | `0.22 / 0.50 px` | **`100.0%`** | `0.23 / 0.56 px` | `2 / 2` · `6.17 / 6.17 px` · `0.0%` |
| **`[4, 12) px`** | `310` 帧 | `94.8%` (`n=294`) | `0.86 / 1.11 px` | **`99.4%`** | `0.88 / 1.23 px` | **`14 / 16`** · `3.35 / 4.34 px` · **`100.0%`** |
| **`[12, 25) px`** | `258` 帧 | `58.1%` (`n=150`) | `1.56 / 2.25 px` | **`84.1%`** | `1.80 / 2.38 px` | **`69 / 108` (`63.9%`)** · `2.51 / 3.54 px` · **`98.6%`** |
| **`[25, 40) px`** | `111` 帧 | `0.9%` (`n=1`) | `2.67 / 2.67 px` (`n=1`) | **`28.8%`** | `6.35 / 12.01 px` | **`31 / 110` (`28.2%`)** · `7.15 / 12.28 px` · **`90.3%`** |
| **`[40, 58) px`** *(超 ±32 窗)* | `60` 帧 | `0.0%` (`n=0`) | — | `18.3%` (`n=11`) | `17.72 / 17.77 px` | `11 / 60` · `17.72 / 17.77 px` · `100.0%` |
| **`[58, 80) px`** *(超 ±32 窗)* | `55` 帧 | `0.0%` (`n=0`) | — | `1.8%` (`n=1`) | `41.73 / 41.73 px` (`n=1`) | `1 / 55` · `41.73 / 41.73 px` · `100.0%` |
| **`[80, ∞) px`** *(纯焦外)* | `268` 帧 | `0.4%` (`n=1`) | `430.62 px` (`n=1`) | `1.5%` (`n=4`) | `285.07 / 285.68 px` | `3 / 267` 帧（窗级 `4 / 4,063 = 0.1%`） |
| **`Suite3` 4×4 合成树枝遮挡压力测试** | `301` 窗 | 经典相位 `28.562 px` | `v3` 恢复 `9.0%` | **`100.0%`** (`301/301`) | 单窗 `4.958 px` → 融合 **`0.109 px`** | 真实硬件曲线叠加合成树枝曲线（`eval_report.json`） |

### `C 5.29` Rev15 门禁验收摘要
* **Gate 1 · Host ASan + UBSan + LSan 全套单测（含 Rev14 7 组 + Rev15 5 组新不变量）**：`stage5a2_host 2210/2210 PASS`、`rel_host 1287/1287 PASS`、`dual_host 1034/1034 PASS`、`af 231/231 PASS`、`npd 583/583 PASS`、`r20 53691/53691 PASS`、`p0 143/143 PASS`、`rev 119/119 PASS`
* **Gate 2 · ARM64 NEON Batch-8 位精确对齐 + ASM / Link 严格审计**：`Z8-NPDNet-v4.1` **`max_abs_diff = 0, total_mismatches = 0`**；`probe = 109,976 B`（余 `21,096 B`，16 Hooks，`second_cave = 0 B`）；`fp_anywhere = 0`, `nonworker_simd_fp = 0`, `neon_fp = 0`, `neon_dot = 0`, `np2k_div = 0`, `npd_div = 0`, `stack_hook = 672 B`, `stack_neon = 224 B`, Bird UPIN **`H2/H3` 栈链均为 `976 B < 1,024 B`**
* **NeuPro-S INT16 硅片校验**：`People v4` (`0x1F`) 与 `Bird v4_acro` (`0x20`) 全部对照集 **`wraps = 0`**（详细 JSON 见 [docs/benchmarks/people_0x1f_v3_vs_v4_silicon_eval.json](docs/benchmarks/people_0x1f_v3_vs_v4_silicon_eval.json) 与 [docs/benchmarks/bird_0x20_v3_vs_v4_acro_silicon_eval.json](docs/benchmarks/bird_0x20_v3_vs_v4_acro_silicon_eval.json)）
* **Gate 3 · 独立固件静态校验（`verify_r20_clean_fw.py`）**：**`117 / 117 PASS`**
* **Gate 4 · 真实 RTOS QEMU Part C + 终检（含字节级确定性重打包）**：Part C **`73 / 73 PASS`**、Final Checks **`103 / 103 PASS`**

---

## 仓库目录结构 / Repository Layout

```text
expeed7-NeuralAEAF/
├── README.md                         # 项目主文档（C 4.52 -> C 5.29 Rev15 完整技术详解）
├── LICENSE                           # MIT License
├── .gitignore                        # 严格屏蔽固件 .bin / 构建产物 / 原始大体积采样
├── docs/
│   ├── CHANGELOG.md                  # 里程碑速查日志（C 4.52 -> C 5.29 Rev15）
│   ├── ARCHITECTURE.md               # 架构与 NSH1 二进制遥测字段说明
│   ├── neural_pdaf_re_spec.md        # Nikon Z 8 EXPEED 7 PDAF 一期逆向规格书
│   ├── benchmarks/                   # 实拍对比报告、图表与 People/Bird v1..v4 INT16 硅片评测 JSON & 可视化
│   └── audits/                       # ELF3 亚像素审计与原生追踪器 Tier-3 审计报告
├── firmware/
│   ├── src/                          # C 5.29 Rev15 全量探针源码（16 Hooks + S1-W + NPDNet-v4.1 + 双 v4 解剖求解器 + 3D SLAVE 防跳人/短遮挡 LH）
│   ├── capture_0484/                 # C 4.84 初代 NPD1 v1 原始波形采集版源码
│   ├── capture_0524/                 # C 5.24 通用多镜头 NPD1 v2 物理编码器真值采集版（96 槽位）源码
│   └── scripts/                      # 编译、ASM/Link 审计（含 Bird 栈链检查）、qdata_codec、z8prores 与 QEMU Part C
├── scripts/
│   └── build_firmware.py             # 多档位独立编排脚本
├── models/                           # 全版本自训模型归档（Z8-NPDNet v1..v4、0x1F v1..v4 & 0x20 v1..v4_acro 骨架、初代 Z8AI）
├── npu_compiler/                     # EXPEED 7 NeuPro-S qdata 编译器、纯自训权重重建脚本与闭环单测
├── training/
│   ├── skeleton_npu/                 # 0x1F v1..v4 人像 & 0x20 v1..v4_acro 鸟类骨架 PyTorch 训练、INT16 评测与纯自训 .npz 权重
│   ├── vision_legacy/                # C 4.52..4.63 Slim / VetoNet / Land5 早期视觉训练脚本
│   ├── z8ai_format/                  # Z8AI 模型二进制格式规范
│   └── c_engine_legacy/              # 初代 Z8AI C/ARM64 推理引擎与校验单测
├── neural_pdaf/
│   ├── train/                        # Z8-NPDNet-v4 22 组多镜头物理编码器真值数据池、跨窗注意力 QAT 训练与盲测报告
│   └── parity/                       # parity_vectors.bin（16 帧实机盲测位精确校验向量）
├── research/
│   ├── r18_nanobird/                 # Stage R18 NanoBird 基准与泄漏审计
│   ├── r20_npu_smallbird/            # Stage R20 NPU 小鸟检测训练与锚点研究
│   ├── cascade_bench/                # 多级联识别速度与精度对比基准
│   ├── z8_live_af_re/                # Stage 3a 实时 AF 调用图与 MMU 逆向研究
│   └── z8_fw_module/                 # Stage 2a 固件模块与 QEMU 运行时验证
└── tools/
    ├── parse_z8npdshd.py             # Z8NPDSHD.BIN (NSH1 v1..v6) 遥测、S1EY/P23P/3DPR/IPU1、Hook #15 伺服与镜头探针解析器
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

### 2. 浏览或检出全部 50 个历史中间版本（`v4.55` → `v5.29`）
从 `C 4.55` 到 `C 5.29` Rev15 的全部 50 个完整独立中间版本源码（严格 0 尼康二进制 / 0 构建垃圾）均已打上 Git Tag（历史归档分支 `releases-archive` + 主线 `main`）：

| 阶段 | 归档 Git Tags |
|---|---|
| **阶段一 · 伺服防抖与人眼让位** | `v4.55` `v4.56` `v4.57` `v4.58` `v4.59` `v4.60` `v4.61` `v4.62` `v4.63` `v4.64` |
| **阶段二 · 双骨架硬件 NPU 与 60 Hz 真并行** | `v4.66` `v4.67` `v4.68` `v4.70` `v4.71` `v4.72` `v4.73` `v4.74` `v4.75` `v4.76` |
| **阶段三 · H20 高压稳态与纯 NPU 静默版** | `v4.77` `v4.78` `v4.79` `v4.80` `v4.81` `v4.82` `v4.83` |
| **阶段四 · 16 窗 NEON Neural PDAF** | `v4.84` `v4.85` `v5.00` `v5.10` `v5.11` `v5.12` `v5.13-silent` |
| **阶段五 · Hook #15 四区伺服护栏 & `Z8-NPDNet-v3`** | `v5.14` `v5.15` `v5.16` `v5.17` `v5.18` `v5.19` `v5.20` `v5.21` `v5.22` `v5.23` `v5.24` |
| **阶段六 · `Z8-NPDNet-v4` 跨窗注意力 & `0x1F v2`** | `v5.25` `v5.26-silent` `v5.27` `v5.28-silent` |
| **阶段七 · Hook #16 `S1-W`、`v4.1`、双 `v4` 骨架与 3D `SLAVE` 防跳锁/短遮挡** | `v5.29` |

```bash
git tag -l                             # 查看全部 50 个里程碑 Tag (v4.55 .. v5.29)
git diff v5.28-silent..v5.29           # 直接对比任意两个中间版本的完整源码差异
git checkout v5.29                     # 检出任意历史版本的完整独立源码与脚本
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

---

## 致谢与参考项目 / Acknowledgements & References

* **[Tony-Liu217/Nikon-Z8-Expeed7-AF-Research-and-Optimization](https://github.com/Tony-Liu217/Nikon-Z8-Expeed7-AF-Research-and-Optimization)**：`S1-W` Eye（Hook #16，`0x40E15FBC`）的挂钩点、未池化 `29×17` Grid A 眼心选格分析（`Shadow-S1`）以及原厂 `0x40E0A2C0` 横向 `2.74×` 扩窗 + 无权重 `MIN` 抢焦机理研究参考自该仓库；本仓在此基础上扩展实现了覆盖人眼/鸟眼/动物眼的纯整数 GPR 眼心距离加权 `3×3` 多格融合并与 `Z8-NPDNet-v4.1` 联动。
