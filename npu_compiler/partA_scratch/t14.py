import pickle
d = pickle.load(open(r'partA_scratch\elf3.pkl','rb'))
syms = [s for s in d['syms'] if s['typ']==2 and s['size']>0]
print('functions with size:', len(syms))
kws = ['Task','Main','Inference','Run','Thread','Ipc','Mailbox','Cmd','Command','Handler','Dispatch','Entry','Start','Init','Np','NP','App','Api','Api','Cnn','CNN','Detect']
seen=set()
for k in ['Ipc','Mailbox','Cmd','Command','Handler','Dispatch','Task']:
    hits=[s for s in syms if k.lower() in s['nm'].lower()]
    print('---',k,len(hits))
    for s in hits[:40]:
        print(f"   0x{s['val']:08X} sz=0x{s['size']:06X} {s['nm']}")
