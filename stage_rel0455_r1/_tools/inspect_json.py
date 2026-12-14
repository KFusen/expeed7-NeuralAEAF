import json
import sys

d = json.load(open(sys.argv[1]))
print(list(d.keys()))
for k, v in d.items():
    print(k, type(v).__name__, (len(v) if hasattr(v, '__len__') else v))
