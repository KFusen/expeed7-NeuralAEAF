
### VEH — mini-containers

| sec | base | records | record table | block table | payload start | end |
|---:|---:|---:|---|---|---:|---:|
| 0 | `0x0` | 8 | `0x50..0x1B0` | `0x1B0..0x2C0` | `0x2C0` | `0x3E3C0` |
| 1 | `0x3E3C0` | 4 | `0x3E410..0x3E4C0` | `0x3E4C0..0x3E4E0` | `0x3E4E0` | `0xC1600` |
| 2 | `0xC1600` | 3 | `0xC1650..0xC16D4` | `0xC16D4..0xC16F0` | `0xC16F0` | `0xFB8B0` |

### VEH — every conv layer (exact offsets, weights-relative)

| conv | C_out | C_pad | C_in | k_sem | k_store | weight_off | bytes | qparam0 | qparam1 | shift | bias | aux | aux2 | block |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `layer1-conv` | 16 | 16 | 3 | 3 | 4 | `0x2C0` | 1,536 | `0x8C0` | `0x900` | `0x940` | `0x950` | `0x970` | `0x980` | `0x2C890` |
| `layer2-conv` | 16 | 16 | 16 | 3 | 4 | `0x990` | 8,192 | `0x2990` | `0x29D0` | `0x2A10` | `0x2A20` | `0x2A40` | `0x2A50` | `0x2FBE0` |
| `layer3-conv` | 16 | 16 | 16 | 3 | 3 | `0x2A60` | 4,608 | `0x3C60` | `0x3CA0` | `0x3CE0` | `0x3CF0` | `0x3D10` | `0x3D20` | `0x348B0` |
| `layer4-conv` | 32 | 32 | 16 | 3 | 4 | `0x3D30` | 16,384 | `0x7D30` | `0x7DB0` | `0x7E30` | `0x7E50` | `0x7E90` | `0x7EB0` | `0x39580` |
| `layer5-conv` | 32 | 32 | 32 | 3 | 3 | `0x7ED0` | 18,432 | `0xC6D0` | `0xC750` | `0xC7D0` | `0xC7F0` | `0xC830` | `0xC850` | `0x3A6D0` |
| `layer6-conv` | 32 | 32 | 32 | 3 | 3 | `0xC870` | 18,432 | `0x11070` | `0x110F0` | `0x11170` | `0x11190` | `0x111D0` | `0x111F0` | `0x3B820` |
| `layer7-conv` | 64 | 64 | 32 | 3 | 3 | `0x11210` | 36,864 | `0x1A210` | `0x1A310` | `0x1A410` | `0x1A450` | `0x1A4D0` | `0x1A510` | `0x3C970` |
| `layer9-conv` | 64 | 64 | 64 | 3 | 3 | `0x1A550` | 73,728 | `0x2C550` | `0x2C650` | `0x2C750` | `0x2C790` | `0x2C810` | `0x2C850` | `0x3DAC0` |
| `layer10-conv` | 64 | 64 | 64 | 3 | 3 | `0x3E4E0` | 73,728 | `0x504E0` | `0x505E0` | `0x506E0` | `0x50720` | `0x507A0` | `0x507E0` | `0xBF2A0` |
| `layer11-conv` | 128 | 128 | 64 | 3 | 3 | `0x50820` | 147,456 | `0x74820` | `0x74A20` | `0x74C20` | `0x74CA0` | `0x74DA0` | `0x74E20` | `0xBFB70` |
| `layer12-conv` | 128 | 128 | 128 | 3 | 3 | `0x74EA0` | 294,912 | `0xBCEA0` | `0xBD0A0` | `0xBD2A0` | `0xBD320` | `0xBD420` | `0xBD4A0` | `0xC0440` |
| `layer13-conv` | 26 | 28 | 128 | 1 | 1 | `0xBD520` | 7,168 | `0xBF120` | `0xBF190` | `0xBF200` | `0xBF220` | `0xBF260` | `0xBF280` | `0xC0D10` |
| `layer17-conv` | 64 | 64 | 64 | 3 | 3 | `0xC16F0` | 73,728 | `0xD36F0` | `0xD37F0` | `0xD38F0` | `0xD3930` | `0xD39B0` | `0xD39F0` | `0xF9E30` |
| `layer18-conv` | 128 | 128 | 64 | 3 | 3 | `0xD3A30` | 147,456 | `0xF7A30` | `0xF7C30` | `0xF7E30` | `0xF7EB0` | `0xF7FB0` | `0xF8030` | `0xFA700` |
| `layer19-conv` | 26 | 28 | 128 | 1 | 1 | `0xF80B0` | 7,168 | `0xF9CB0` | `0xF9D20` | `0xF9D90` | `0xF9DB0` | `0xF9DF0` | `0xF9E10` | `0xFAFD0` |

### VEH — spatial contract (C,H,W)

| layer | kind | out shape | k/s/p |
|---|---|---|---|
| `data` | input | 3x256x384 | - |
| `layer1-conv` | conv | 16x128x192 | 3/2/1 |
| `layer2-conv` | conv | 16x64x96 | 3/2/1 |
| `layer3-conv` | conv | 16x64x96 | 3/1/1 |
| `layer4-conv` | conv | 32x32x48 | 3/2/1 |
| `layer5-conv` | conv | 32x32x48 | 3/1/1 |
| `layer6-conv` | conv | 32x32x48 | 3/1/1 |
| `layer7-conv` | conv | 64x32x48 | 3/1/1 |
| `layer8-maxpool` | maxpool | 64x16x24 | 2/2/0 |
| `layer9-conv` | conv | 64x16x24 | 3/1/1 |
| `layer10-conv` | conv | 64x16x24 | 3/1/1 |
| `layer11-conv` | conv | 128x16x24 | 3/1/1 |
| `layer12-conv` | conv | 128x16x24 | 3/1/1 |
| `layer13-conv` | conv | 26x16x24 | 1/1/0 |
| `layer15-route` | route | 64x16x24 | - |
| `layer16-maxpool` | maxpool | 64x8x12 | 2/2/0 |
| `layer17-conv` | conv | 64x8x12 | 3/1/1 |
| `layer18-conv` | conv | 128x8x12 | 3/1/1 |
| `layer19-conv` | conv | 26x8x12 | 1/1/0 |

### VEH — changed bytes per named layer (stock vs optimized)

| layer | changed bytes |
|---|---:|
| `layer1-conv` | 560 |
| `layer2-conv` | 2,702 |
| `layer3-conv` | 2,726 |
| `layer4-conv` | 5,646 |
| `layer5-conv` | 10,913 |
| `layer6-conv` | 10,869 |
| `layer7-conv` | 21,006 |
| `layer9-conv` | 41,510 |
| `layer10-conv` | 46,230 |
| `layer11-conv` | 87,422 |
| `layer12-conv` | 165,262 |
| `layer13-conv` | 5,343 |
| `layer17-conv` | 47,835 |
| `layer18-conv` | 86,239 |
| `layer19-conv` | 5,284 |
| **total** | **539,547** |

### ANI — mini-containers

| sec | base | records | record table | block table | payload start | end |
|---:|---:|---:|---|---|---:|---:|
| 0 | `0x0` | 8 | `0x50..0x1B0` | `0x1B0..0x2C0` | `0x2C0` | `0x3E3C0` |
| 1 | `0x3E3C0` | 4 | `0x3E410..0x3E4C0` | `0x3E4C0..0x3E4E0` | `0x3E4E0` | `0xC1A40` |
| 2 | `0xC1A40` | 4 | `0xC1A90..0xC1B40` | `0xC1B40..0xC1B60` | `0xC1B60` | `0x1053B0` |

### ANI — every conv layer (exact offsets, weights-relative)

| conv | C_out | C_pad | C_in | k_sem | k_store | weight_off | bytes | qparam0 | qparam1 | shift | bias | aux | aux2 | block |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `layer1-conv` | 16 | 16 | 3 | 3 | 4 | `0x2C0` | 1,536 | `0x8C0` | `0x900` | `0x940` | `0x950` | `0x970` | `0x980` | `0x2C890` |
| `layer2-conv` | 16 | 16 | 16 | 3 | 4 | `0x990` | 8,192 | `0x2990` | `0x29D0` | `0x2A10` | `0x2A20` | `0x2A40` | `0x2A50` | `0x2FBE0` |
| `layer3-conv` | 16 | 16 | 16 | 3 | 3 | `0x2A60` | 4,608 | `0x3C60` | `0x3CA0` | `0x3CE0` | `0x3CF0` | `0x3D10` | `0x3D20` | `0x348B0` |
| `layer4-conv` | 32 | 32 | 16 | 3 | 4 | `0x3D30` | 16,384 | `0x7D30` | `0x7DB0` | `0x7E30` | `0x7E50` | `0x7E90` | `0x7EB0` | `0x39580` |
| `layer5-conv` | 32 | 32 | 32 | 3 | 3 | `0x7ED0` | 18,432 | `0xC6D0` | `0xC750` | `0xC7D0` | `0xC7F0` | `0xC830` | `0xC850` | `0x3A6D0` |
| `layer6-conv` | 32 | 32 | 32 | 3 | 3 | `0xC870` | 18,432 | `0x11070` | `0x110F0` | `0x11170` | `0x11190` | `0x111D0` | `0x111F0` | `0x3B820` |
| `layer7-conv` | 64 | 64 | 32 | 3 | 3 | `0x11210` | 36,864 | `0x1A210` | `0x1A310` | `0x1A410` | `0x1A450` | `0x1A4D0` | `0x1A510` | `0x3C970` |
| `layer9-conv` | 64 | 64 | 64 | 3 | 3 | `0x1A550` | 73,728 | `0x2C550` | `0x2C650` | `0x2C750` | `0x2C790` | `0x2C810` | `0x2C850` | `0x3DAC0` |
| `layer10-conv` | 64 | 64 | 64 | 3 | 3 | `0x3E4E0` | 73,728 | `0x504E0` | `0x505E0` | `0x506E0` | `0x50720` | `0x507A0` | `0x507E0` | `0xBF6C0` |
| `layer11-conv` | 128 | 128 | 64 | 3 | 3 | `0x50820` | 147,456 | `0x74820` | `0x74A20` | `0x74C20` | `0x74CA0` | `0x74DA0` | `0x74E20` | `0xBFF90` |
| `layer12-conv` | 128 | 128 | 128 | 3 | 3 | `0x74EA0` | 294,912 | `0xBCEA0` | `0xBD0A0` | `0xBD2A0` | `0xBD320` | `0xBD420` | `0xBD4A0` | `0xC0860` |
| `layer13-conv` | 30 | 32 | 128 | 1 | 1 | `0xBD520` | 8,192 | `0xBF520` | `0xBF5A0` | `0xBF620` | `0xBF640` | `0xBF680` | `0xBF6A0` | `0xC1130` |
| `layer17-conv` | 64 | 64 | 64 | 3 | 3 | `0xC1B60` | 73,728 | `0xD3B60` | `0xD3C60` | `0xD3D60` | `0xD3DA0` | `0xD3E20` | `0xD3E60` | `0x103060` |
| `layer18-conv` | 64 | 64 | 64 | 3 | 3 | `0xD3EA0` | 73,728 | `0xE5EA0` | `0xE5FA0` | `0xE60A0` | `0xE60E0` | `0xE6160` | `0xE61A0` | `0x103930` |
| `layer19-conv` | 96 | 96 | 64 | 3 | 3 | `0xE61E0` | 110,592 | `0x1011E0` | `0x101360` | `0x1014E0` | `0x101540` | `0x101600` | `0x101660` | `0x104200` |
| `layer20-conv` | 30 | 32 | 96 | 1 | 1 | `0x1016C0` | 6,144 | `0x102EC0` | `0x102F40` | `0x102FC0` | `0x102FE0` | `0x103020` | `0x103040` | `0x104AD0` |

### ANI — spatial contract (C,H,W)

| layer | kind | out shape | k/s/p |
|---|---|---|---|
| `data` | input | 3x256x384 | - |
| `layer1-conv` | conv | 16x128x192 | 3/2/1 |
| `layer2-conv` | conv | 16x64x96 | 3/2/1 |
| `layer3-conv` | conv | 16x64x96 | 3/1/1 |
| `layer4-conv` | conv | 32x32x48 | 3/2/1 |
| `layer5-conv` | conv | 32x32x48 | 3/1/1 |
| `layer6-conv` | conv | 32x32x48 | 3/1/1 |
| `layer7-conv` | conv | 64x32x48 | 3/1/1 |
| `layer8-maxpool` | maxpool | 64x16x24 | 2/2/0 |
| `layer9-conv` | conv | 64x16x24 | 3/1/1 |
| `layer10-conv` | conv | 64x16x24 | 3/1/1 |
| `layer11-conv` | conv | 128x16x24 | 3/1/1 |
| `layer12-conv` | conv | 128x16x24 | 3/1/1 |
| `layer13-conv` | conv | 30x16x24 | 1/1/0 |
| `layer15-route` | route | 64x16x24 | - |
| `layer16-maxpool` | maxpool | 64x8x12 | 2/2/0 |
| `layer17-conv` | conv | 64x8x12 | 3/1/1 |
| `layer18-conv` | conv | 64x8x12 | 3/1/1 |
| `layer19-conv` | conv | 96x8x12 | 3/1/1 |
| `layer20-conv` | conv | 30x8x12 | 1/1/0 |

### ANI — changed bytes per named layer (stock vs optimized)

| layer | changed bytes |
|---|---:|
| `layer1-conv` | 554 |
| `layer2-conv` | 2,681 |
| `layer3-conv` | 2,736 |
| `layer4-conv` | 5,356 |
| `layer5-conv` | 10,960 |
| `layer6-conv` | 10,952 |
| `layer7-conv` | 21,045 |
| `layer9-conv` | 41,898 |
| `layer10-conv` | 44,418 |
| `layer11-conv` | 84,865 |
| `layer12-conv` | 164,560 |
| `layer13-conv` | 3,497 |
| `layer17-conv` | 47,395 |
| `layer18-conv` | 45,384 |
| `layer19-conv` | 67,460 |
| `layer20-conv` | 2,266 |
| **total** | **556,027** |

### 4x4 storage stencil (proven)

Flat index `i = kx + 4*ky` inside one `k_store=4` 16-cell slot:

```
ky=0:  #  #  #  #      indices 0 1 2 3     (all 4 semantic)
ky=1:  #  .  #  .      indices 4 . 6 .     (5,7 pad)
ky=2:  #  #  .  .      indices 8 9 . .     (10,11 pad)
ky=3:  #  .  .  .      index  12 . . .     (13,14,15 pad)

STENCIL_4x4 = [0, 1, 2, 3, 4, 6, 8, 9, 12]
PAD_4x4     = [5, 7, 10, 11, 13, 14, 15]
```

### 4x4 stencil verification matrix

| blob | 4x4 kernels | pad-position violations | real-weight zeros |
|---|---:|---:|---:|
| `VEH` | 816 | 0 | 2 |
| `ANI` | 816 | 0 | 2 |
| `VEH` | 816 | 0 | 5 |
| `ANI` | 816 | 0 | 1 |