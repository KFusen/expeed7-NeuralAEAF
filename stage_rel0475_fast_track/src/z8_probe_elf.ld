/* Audit-only ELF layout for build_r8/z8_probe.elf.
 *
 * The shipped payload is produced by the checked ABS-capable linker
 * (stage4b_link.py -> z8_probe_linked.bin).  This script exists only so the
 * exact same combined object can also be inspected as a normal AArch64 ELF
 * with the entry point at the head of the first cave.  It is never packed.
 */
OUTPUT_FORMAT("elf64-littleaarch64")
OUTPUT_ARCH(aarch64)
ENTRY(z8_probe_entry)
SECTIONS
{
  . = 0x40BA0000;
  .text : {
    *(.text.entry)
    *(.text.z8_probe_result_trampoline)
    *(.text.z8_probe_publish_trampoline)
    *(.text.z8_probe_spawn_trampoline)
    *(.text.z8_probe_deadband_trampoline)
    *(.text.z8_probe_mode_tap_trampoline)
    *(.text.z8_probe_cand_tap_trampoline)
    *(.text*)
  }
  .rodata : {
    *(.rodata*)
  }
  /DISCARD/ : {
    *(.comment)
    *(.note*)
    *(.eh_frame*)
  }
}
