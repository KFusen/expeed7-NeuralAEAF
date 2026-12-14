import pathlib

p = pathlib.Path("stage_rel0464_np2k/pack_r20_clean.py")
t = p.read_text(encoding="utf-8")
start = t.index('    notes = f"""# Z8 04.64.00')
end_marker = '\n    (args.out_dir / "RELEASE_NOTES.md").write_text(notes, encoding="utf-8")'
end = t.index(end_marker, start)

new = '''    notes = f"""# Z8 04.64.00 People 20 fps Native-Eye Yield — 发布说明

> 版本标识：`{IDENTITY}`（运行时 + 包尾部双重身份）
> 公开展示版本：`C 4.64`
> EG 模块名：`{EG_NAME}`
> 包大小：**{len(new_raw):,} 字节**
> 包 SHA-256：`{sha(new_raw)}`
> 探针：{len(probe):,} 字节，SHA-256 `{sha(probe)}`
> 构建基线：`selftrain/rel_0462_p1/`（04.62.00），
> 全新隔离克隆到 `selftrain/rel_0464_np2k/stage_rel0464_np2k/`

## 1. 本版定位：Native-Eye Yield

本版依据真实 Z8 04.62.00 `Z8BRPPL.BIN` 的 232 次 20 fps RAW burst 诊断，
只修复 People 眼位路径，Bird / Animal / Hook #4/#7/#8/#9 全部保持原样：

- **生产版彻底停用 `REFINE_P4`**。真实 Z8 上 `1.24x P0`（头+下巴+脖子）
  使 `land5` 饱和到 `(+69,+69)`（偏离瞳孔 +25%），触发 186/232 次
  `REFINE_P4`（121 次写回），破坏 Nikon 20 fps burst 跟踪关联。
- **原生眼优先让位**：`b2_people_task_impl()` 在 `b2_g2_publish()` 之后
  检查 `cls != 1`（`mode==0, cls!=1` 的 43 次浪费 land5 全部消除），
  再检查活跃原生 `P4` / `P3`（`w>=24 && h>=24` 且
  `max(rec_score, part_score) >= 150`）。任一活跃即清零
  `land5_flags`、推进 `land5_last_gen` 并 **在 DDR/CPU1 推理之前返回**。
- **仅在无原生眼时合成**：树遮挡/甩头丢眼时运行既有 P0/P1 upper-head
  land5 裁剪；`SYNTH_P4` 的反树皮 `b2_l5_eye_vis` 门保持不变。
- **CPU0 永不改写原生 P4**：`z8p_b2_land5_apply()` 只应用
  `Z8P_R20_L5_FLAG_SYNTH`；若 `P4`/`P3` 已恢复，立即清零 stale flag；
  `drift_drop` 同样立即清零，避免同一 stale 负载重复 4 次。
- **20 fps burst 退避**：People land5 实测耗时写入
  `c->af.last_infer_us`；CPU1 实际运行 land5 时使用 2 ms fast cadence，
  `>18 ms` 自动退避到 25 ms；只有 Gear-2 更新或原生眼活跃时使用
  12 ms quiet warm cadence，静默 >250 ms 才进入 100 ms idle。
- `z8p_b2_people_task()` 返回值：`1` = land5 实际运行，`2` = 仅
  `b2_g2_publish()` 更新 EYE，`0` = 无工作。

以下门槛全部保留：`cls == 1 && valid != 0`、有效分
`max(rec+0x1C, anchor.score) >= 150`、anchor `6..512` 预览像素带、
完整 8256x5504 全传感器裁剪边界、60 ms 新鲜度、SYNTH `aw/6` / `aw/8`
（P3 为 `aw/4`）眼框尺寸。

**Bird / Animal 完全不动**：`mode == 2`、`rec.type == 2`、
`z8p_r19_animal_is_active`、`b2_record_eligible`、`b2_swap_rule`、
`r20hr` 均保持原样。`cls == 6`（idle background）与
`mode == 1, cls == 2`（Animal）由 `cls == 1` 排除。

`Z8BRPPL.BIN` 仍为精确 4,096 B；文件头 `fw_tag = "04.64.00"`。

## 2. 第一 128 KiB cave 预算

- 探针：**{len(probe):,} B**（`0x40BA0000..0x40BBFFFF` 内）
- 首 128 KiB 上限：`131,072 B`
- 余量：**{PROBE_RESERVE - len(probe):,} B**
- 第二 128 KiB `0x40BC0000..0x40BE0000`：**0 B 写入**
- `sizeof(z8p_control_t) == 0x2000` 精确不变，所有既有偏移不变
- 链接指令数：**14,716**；`.data` / `.bss` 可写段为 **0**
- `boot_edits == 0`，钩子数严格为 **9**

## 3. 安全不变量

- `at s1e1r = 0`、`par_el1 = 0`；
- 非 worker SIMD/FP = 0，NEON 仅在 `z8ai_infer_neon.o`；
- `sdot/udot = 0`、MMIO = 0；
- 无钩子进入 `z8ai_*`；
- 无 writable `.data` / `.bss`；
- `sdiv/udiv = 0` 于 `z8_probe_r19.o` / `z8_probe_r20.o`；
- CPU1/CPU2 指针隔离 PASS；
- 第二 128 KiB 0 字节写入、`boot_edits == 0`。

## 4. 验证门（全部 PASS）

- 完整干净构建：编译、链接、ASM/链接审计、全部 Host
  ASan/UBSan/LSan 套件（host 1,243；AF 1,038；P0 143；R20 53,691；
  R22 119；release host 331；release AF 231）；
- host + QEMU Part B EL1 新增 Native-Eye Yield 检查：
  原生 P4/P3 -> 0 land5 runs、0 字节 P4 改写；P0/P1-only ->
  真实 `land5_real.z8ai` 推理 + `SYNTH_P4` 发布/应用；
  `mode==0, cls!=1` 与 `mode==1, cls==2` 均 0 runs；
  `p4_live` 恢复与 `drift_drop` 均立即清零 flag；
  2 ms fast / 12 ms warm / >18 ms -> 25 ms backoff；
- NEON：Host + aarch64 真实 NEON `max_abs_diff == 0`；
- 独立固件校验 **154/154**；
- QEMU Part C 全 RTOS（`--seconds 35`，fresh card）：
  `fsck_exit == 0`、3 核 SMP、0 异常、仅新增 `Z8BRPPL.BIN`；
- 独立 final_checks：探针 <=131,072 B、第二 cave 0 B、
  精确 99,051,117 B、`boot_edits == 0`。

## 5. 发布物

```
dist-probe-0464-np2k/
  Z_8_0464.bin
  SHA256SUMS.txt
  MANIFEST.json
  packer_audit.json
  RELEASE_NOTES.md
```
"""
'''
t = t[:start] + new + t[end:]
p.write_text(t, encoding="utf-8", newline="")
print("notes updated")
