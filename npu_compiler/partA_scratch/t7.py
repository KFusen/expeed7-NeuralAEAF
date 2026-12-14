import pickle, os
d = pickle.load(open(r'partA_scratch\elf3.pkl','rb'))
syms = d['syms']
kws = ["Postprocess","DecodeBBox","DecodeBoundingBox","DetectionOutput","AnimalDetection","VehicleDetection","CDNNNetworkInference","getSupportedLayerSize"]
seen=set()
for s in syms:
    for k in kws:
        if k.lower() in s['nm'].lower():
            key=(s['nm'],s['val'],s['size'])
            if key in seen: break
            seen.add(key)
            print(f"0x{s['val']:08X} sz=0x{s['size']:06X} shndx={s['shndx']:2d} typ={s['typ']} {s['nm']}")
            break
