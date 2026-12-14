import json, sys
d = json.load(open('build_rel0464_np2k/z8_probe_link.json'))
ss = sorted(d['sections'], key=lambda s: -s['bytes'])
for s in ss[:60]:
    print(s['bytes'], s['name'])
print('total', d['size'])
