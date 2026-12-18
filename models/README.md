# Trained Models Archive (`C 4.52` → `C 5.29 / C 5.30`)

本目录按模型系列与固件版本归档全部从零自训的模型权重（PyTorch FP32 / RepVGG / QAT 检查点、纯权重 `.npz`、嵌入式 INT8 C 头文件及 `Z8AI` 二进制格式）。所有文件均为自主训练产出，不包含任何尼康固件容器或第三方厂商权重。

This directory archives all from-scratch self-trained models across firmware generations (`C 4.52` through `C 5.29 / C 5.30`), including PyTorch FP32/RepVGG/QAT checkpoints, pure tensor `.npz` exports, INT8 C headers, and `Z8AI` binaries. No proprietary vendor firmware containers or third-party vendor weights are included.

---

## 1. Neural PDAF (`models/neural_pdaf/`)

16 窗（`4×4`）相位对焦网络 `Z8-NPDNet` 各代版本（纯整数 ARM64 NEON Batch-8 推理）：

| 目录 | 对应固件版本 | 模型说明 | 包含文件 |
|---|---|---|---|
| `v1_c485_c521/` | `C 4.85` – `C 5.21` | 初代 `Z8-NPDNet-v1`（`1.2 KB` INT8 权重），用于 Shadow Mode 与 `C 5.00..C 5.21` 主动写回 | `z8_npd_fp32_state.pt`、`z8_npd_qat_state.pt`、`z8_npd_weights_int8.npz`、`z8_npd_weights_int8.h` |
| `v2_pre_c523/` | 过渡实验版 | 早期多镜头编码器真值联合训练版本 | `z8_npd_fp32_state.pt`、`z8_npd_qat_state.pt`、`z8_npd_weights_int8.npz`、`z8_npd_weights_int8.h` |
| `v3_c523/` | `C 5.23` | `Z8-NPDNet-v3`（`1,159 B` INT8），多镜头物理编码器真值与 `f/1.8` 焦外负样本联合训练 | `z8_npd_fp32_state.pt`、`z8_npd_qat_state.pt`、`z8_npd_weights_int8.npz`、`z8_npd_weights_int8.h` |
| `v4_c525_c528/` | `C 5.25` – `C 5.30` | `Z8-NPDNet-v4 / v4.1`（`691` INT8 参数 / `821 B`），Stage B-v4 4×4 跨窗自注意力与质量保护残差闸门，22 组 5 镜头家族编码器真值训练；`C 5.29` 起叠加 `v4.1` 眼部引导加权与时间先验 | `z8_npd_fp32_state.pt`、`z8_npd_qat_state.pt`、`z8_npd_weights_int8.npz`、`z8_npd_weights_int8.h` |

---

## 2. Dual-Skeleton NeuPro-S NPU (`models/skeleton_npu/`)

运行于 EXPEED 7 NeuPro-S NPU 硬件的双骨架模型（仅提供纯自训 PyTorch 检查点与纯权重 `.npz`，不包含原厂 `qdata` 封装头；可配合 `npu_compiler/rebuild_skeleton_qdata.py` 使用）：

| 目录 | 对应固件版本 | 模型说明 | 包含文件 |
|---|---|---|---|
| `people_0x1f_v1_c466_c526/` | `C 4.66` – `C 5.26` | `0x1F` 人像 10 点骨架 v1（16 层卷积） | `people_0x1f_v1_fp32.pt`、`people_0x1f_v1_qat.pt`、`people_0x1f_v1_weights.npz` |
| `people_0x1f_v2_c527_c528/` | `C 5.27` – `C 5.28` | `0x1F` 人像 10 点骨架 v2（16 层卷积，加入净化 COCO/树影困难负样本、`p_joint` OHEM 与背影/侧脸 2× 过采样） | `people_0x1f_v2_fp32.pt`、`people_0x1f_v2_qat.pt`、`people_0x1f_v2_weights.npz` |
| `people_0x1f_v3_c529/` | `C 5.29` (早期) | `0x1F` 人像骨架 v3（RepVGG 重参数化 + 教师蒸馏 + YUV420 增强，16 层卷积） | `people_0x1f_v3_rep.pt`、`people_0x1f_v3_qat.pt`、`people_0x1f_v3_weights.npz` |
| `people_0x1f_v4_c529/` | **`C 5.29` – `C 5.30`** | **`0x1F` 人像 10 类刚性脊柱中线骨架 v4**（`eye/nose/ear/head_box/neck/chest/pelvis/shoulder/elbow/body_box`，侧脸眼召回 `+12.05 pp`、树干误眼 `0.00%`，`wraps = 0`） | `people_0x1f_v4_rep.pt`、`people_0x1f_v4_qat.pt`、`people_0x1f_v4_weights.npz` |
| `bird_0x20_v1_c466_c528/` | `C 4.66` – `C 5.28` | `0x20` 鸟类 7 点骨架 v1（15 层卷积） | `bird_0x20_v1_fp32.pt`、`bird_0x20_v1_qat.pt`、`bird_0x20_v1_weights.npz` |
| `bird_0x20_v2_c529/` | `C 5.29` (早期) | `0x20` 鸟类骨架 v2（RepVGG 重参数化 + 教师蒸馏，15 层卷积） | `bird_0x20_v2_rep.pt`、`bird_0x20_v2_qat.pt`、`bird_0x20_v2_weights.npz` |
| `bird_0x20_v3_c529/` | `C 5.29` (中期) | `0x20` 鸟类骨架 v3（加入 Z8 实拍高难鸟图精调，15 层卷积） | `bird_0x20_v3_rep.pt`、`bird_0x20_v3_qat.pt`、`bird_0x20_v3_weights.npz` |
| `bird_0x20_v4_acro_c529/` | **`C 5.29` – `C 5.30`** | **`0x20` 鸟类 8 类全身解剖 + 倒挂/特化精调骨架 v4**（`eye/head_box/beak/crown/wing/legs/tail/body`，倒挂鸟眼召回 `18.13% → 75.13%`，Z8 实拍 240 图 `76.81%`，`wraps = 0`） | `bird_0x20_v4_acro_rep.pt`、`bird_0x20_v4_acro_qat.pt`、`bird_0x20_v4_acro_weights.npz` |

---

## 3. Legacy CPU Vision (`models/vision_legacy/`)

`C 4.52` – `C 4.64` 阶段在 Cortex-A57 上运行的初代轻量级视觉模型（`C 4.71` 起已由硬件 NeuPro-S NPU 双骨架替代），每个模型同时提供 PyTorch 检查点（`.pt`）与嵌入式 `Z8AI` 二进制格式（`.z8ai`）：

| 模型文件前缀 | 用途 | `.z8ai` 大小 |
|---|---|---|
| `bird_refine_real` | 鸟头/鸟眼初代精修网络 | `28,200 B` |
| `bird_refine_headzoom_v2.0` | HeadZoom v2.0 鸟眼精修网络 | `84,472 B` |
| `bird_refine_headzoom_slim` | HeadZoom Slim 轻量化鸟眼精修网络 | `41,096 B` |
| `bird_refine_headzoom_slim_veto` | HeadZoom Slim + Veto 联合精修网络 | `41,096 B` |
| `bird_veto_64` | 64×64 鸟类误检抑制网络（VetoNet） | `23,488 B` |
| `bird_vetohead_64` | 64×64 Veto + 鸟头定位联合网络 | `22,260 B` |
| `land5_real` | 5 点人脸/人眼关键点定位网络（Land5） | `5,936 B` |
| `face_vip_dual_real` | 双路人脸精修网络（FaceVIP） | `43,896 B` |
| `z8_nanobird` | Stage R18 远距小鸟检测与眼部定位网络（NanoBird） | `23,992 B` |
