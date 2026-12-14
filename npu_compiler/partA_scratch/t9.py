from csdis import DATA, BASE
pats = [b'Darkent2Caffe', b'Darknet2Caffe', b'UserInputBuffer', b'layer19-conv', b'layer20-conv', b'Darknet', b'Yolo', b'yolo', b'UserInput', b'layer19', b'layer20', b'conv2d_', b'DetectionOutput', b'Postprocess', b'InputBuffer', b'output']
for p in pats:
    offs=[]; s=0
    while True:
        i=DATA.find(p,s)
        if i<0: break
        offs.append(i); s=i+1
        if len(offs)>12: break
    print(p, len(offs), [hex(x) for x in offs])
