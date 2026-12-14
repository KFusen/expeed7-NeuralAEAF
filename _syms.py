import subprocess
out = subprocess.check_output([
    'aarch64-linux-gnu-nm', '-S', '--size-sort',
    'build_rel0464_np2k/z8_probe_combined.o'], text=True)
rows = []
for line in out.splitlines():
    parts = line.split()
    if len(parts) >= 4:
        try:
            size = int(parts[1], 16)
        except ValueError:
            continue
        rows.append((size, parts[3]))
for size, name in sorted(rows, reverse=True):
    if size >= 100:
        print(size, name)
