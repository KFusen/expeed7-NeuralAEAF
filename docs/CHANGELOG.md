# Complete Evolution & Changelog (`C 4.52` → `C 5.10`)

> 本文档完整记录从 **`C 4.52`** 起步一直演进到 **`C 5.10` (`05.10.00`)** 的全部核心里程碑与技术演进（对应仓库 `firmware/src/` 中的全部保留模块）。  
> Complete engineering lineage from **`C 4.52`** through **`C 5.10` (`05.10.00`)**.

---

## Stage 1 · `C 4.52` → `C 4.63`：底层探针框架、伺服防抖与区域投票（`R19 / R20 / R21 / R22 / L2 / P0 / P1`）

| Release | Core Focus | Key Technical Contributions (Present in `firmware/src/`) |
|---|---|---|
| **`C 4.52` (`04.52.v3 / r6 / rJ`)** | **EXPEED 7 双核框架与探针基座** | • 建立 128 KiB 第一洞（`0x40BA0000`）零浮点/零 `.data/.bss` 探针基座、CPU1 低优先级常驻服务与私有控制窗。<br>• 实现 `R19` 网格投票 / 惯性滑行（`z8_probe_r19.c`）、`P0` 休眠状态保护。 |
| **`C 4.54`–`C 4.63`** | **自适应齿轮 `L2`、伺服防抖与候选池救援** | • `L2` 自适应档位切换（Gear 0/1/2、`56×104` 采样窗口、`z8_probe_l2af.c`）。<br>• 静态 AF 微死区与反向制动（`z8_probe_static_af.c`、`z8_probe_rev.c`、`stage_r21_servo.S`、`stage_r22_rev.S`）。<br>• `b2p` 26 槽候选池（`cand26`）与 `P1` 裁剪锚点救援（`z8_probe_b2p.c`、`z8_probe_crop.c`）。 |

---

## Stage 2 · `C 4.64` → `C 4.76`：双骨架硬件 NPU 接入与 60 Hz 真并行（`NP2K / UPIN / FUS1`）

| Release | Core Focus | Key Technical Contributions |
|---|---|---|
| **`C 4.64`–`C 4.68`** | **双骨架 `NP2K` 硬件 NPU 与 `ELF3` 标定** | • 将闲置的 `0x1F`（动物槽）与 `0x20`（车辆槽）替换为自训 NeuPro-S **人像骨架（`1,083,248 B`）** 与 **鸟类骨架（`1,042,864 B`）**，通过 `H1/H2/H3` Hook 与 `ELF3` 后处理标定表接入原厂管线（`z8_probe_np2k.c`）。<br>• 建立 `FUS1` 融合与 `UPIN` 上游框注入协议。 |
| **`C 4.70`–`C 4.76`** | **零 CPU 视觉负载、60 Hz 并行与树后遮挡** | • 彻底退役所有 CPU 端 AI Blob（`0 B` CPU 视觉运算），100% 释放 Cortex-A57。<br>• 实现 `0x1F` / `0x20` 与原厂 Stage-1 **60 Hz 硬件真并行**，攻克人物树后遮挡识别、`H13` 精眼协同与原生快速合焦。 |

---

## Stage 3 · `C 4.77` → `C 4.83`：H20 20fps 连拍追焦与日常稳定化

| Release | Core Focus | Key Technical Changes |
|---|---|---|
| **`C 4.77`–`C 4.79`** | **H20 极速锁焦与原厂精眼协同** | • 确立 `UPIN` 上游头/眼/身体框直注尼康 Bucket `0/1/2/4/5`；恢复 `H4/H7/H9` 原厂精眼健康时的无损旁路与 `H2/H8` 干净合并。 |
| **`C 4.80`–`C 4.81`** | **H20 压力自稳阀、`d0_0` 跨帧接力与闭环去阻尼** | • 新增 H20 高压帧自稳阀（高负载 `1-on/1-off`、正常负载 100% `0x1F`）；修复 H20 下 `d0_0` 骨架丢弃问题（同帧接力 + 跨帧隔离 + `Tier3/Tier4` 极速回锁）；彻底关闭第 4 处“呆鸟”阻尼，提升转头瞬态响应。 |
| **`C 4.82`–`C 4.83`** | **鸟类干净合并与静默卡日常版** | • 清除鸟类 `H3` (`0x40FEEDF4`, `frame_ctx + 0x2733`) 虚假车辆合并；定型 `C 4.83` 静默卡日常版（`Z8P_NP2K_CARD_LOG_ENABLED=0`）。 |

---

## Stage 4 · `C 4.84` → `C 5.10`：全主动 16 窗 NEON Neural PDAF 与多镜头自动标定

| Release | Core Focus | Key Technical Changes & Real Z 8 Benchmarks |
|---|---|---|
| **`C 4.84` (`04.84.00`)** | **原始 PDAF 波形采集** | • 新增 Hook #14（`0x40E2C1A4`）只读 `4×4` 16 窗 `L[65]/R[65]` 曲线采集（`Z8NPD00..23.BIN`），完成 `0x40DF9538` / `0x40DF9938` 离焦线性化一期逆向（`docs/neural_pdaf_re_spec.md`）。 |
| **`C 4.85` (`04.85.00`)** | **16 窗 Batch-8 NEON Shadow Mode** | • 训练纯整数 `Z8-NPDNet-v1`（`1.2 KB` 权重）并实现 ARM64 NEON Batch-8 内核（`max_abs_diff = 0`）与 `Z8NPDSHD.BIN` (`NSH1 v1`)；实机 1,746 帧验证 `0.449 px` MAE、`1.93 ms` 推理。 |
| **`C 5.00` (`05.00.00`)** | **Fast Kernel v2 + Scheme-B 全主动写回** | • `2^40/rng` 单除法归一化 + 无分支 8-lag NEON 卷积（`0` FP、`0` DOT、`0 B` 栈溢出），将 16 窗纯推理提速 **`4.14×`（`1,930 us → 467 us`）**。<br>• 全链路 Scheme-B 写回每窗 `rec` 与 493 窗网格 `A/B/D/E`；24-70/2.8 S 实机 2,286 帧达 **`0.275 px` MAE**、165 帧 120 Hz、601 帧红框救援。 |
| **`C 5.10` (`05.10.00`)** | **多镜头自动路由 + `mode=2` 支撑掩码 + 唯卓仕 135/1.8 优化** | • **`mode=2` 非零支撑掩码 + 分离保护**：彻底根除 `-35.8 px` 边缘假峰（唯卓仕 2,022 帧 `clamped_skip = 0`；原厂 2,527 窗 `0.0000 px` 回退）。<br>• **实时多镜头识别 + `NSH1 v3` 探针**：实读 `F_Q8`、`mount_prop`、`Z-Root`、`LensModel/Make`，自动路由 `-32/-48 Q8` 光学相心偏置与浅景深稀疏红框救援（192 帧重度虚化 0 误触发）。<br>• **唯卓仕 135/1.8 实机 2,022 帧**：最低推理 **`454 us`**、`492` 帧 120 Hz、`0.064 px` 偏置、`99.67%` `<2 px`。 |
