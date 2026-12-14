import json
for tag, path in [('BASE', r'selftrain\rel_0456_r1\build_rel0456_r1\z8_probe_link.json'),
                  ('NEW', r'selftrain\rel_0458_r1\build_rel0458_r1\z8_probe_link.json')]:
    d = json.load(open(path))
    syms = [(int(v['size']), k) for k, v in d['symbols'].items() if v.get('size', 0) >= 300]
    syms.sort(reverse=True)
    print('==', tag, d['size'])
    for s, k in syms[:40]:
        print(f'{s:6d} {k}')
