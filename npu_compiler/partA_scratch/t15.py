import re
from csdis import DATA
blobs = {'vehicle':(0x1BB0E30,1042864), 'animal':(0x1CAF7E0,1083248)}
keys = ['DetectionOutput','PriorBox','detection_out','Detection','conv','Conv','pool','Pool','relu','Relu','concat','Concat','reshape','Reshape','permute','softmax','region','Region','Yolo','yolo','anchor','Anchor','box','Box','nms','Nms','NMS','fc','drop','Split','slice','Slice','upsample','Eltwise','eltwise','Input','input','Output','output','bn','scale','deconv']
for name,(lo,sz) in blobs.items():
    s=DATA[lo:lo+sz]
    print('==========',name,hex(lo),hex(sz))
    for k in keys:
        c = s.count(k.encode())
        if c: print(f'   {k!r}: {c}')
