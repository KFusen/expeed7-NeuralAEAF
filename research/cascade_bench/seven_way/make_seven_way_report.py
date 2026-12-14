#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Render Slim-2 seven-way report/chart from the measured comparison JSON."""
from __future__ import annotations
import json, pathlib, sys
from PIL import Image, ImageDraw, ImageFont
ROOT=pathlib.Path(__file__).resolve().parents[3]
SEVEN=ROOT/'selftrain'/'cascade_bench'/'seven_way'
P=json.loads((SEVEN/'seven_way_comparison.json').read_text(encoding='utf-8'))
NAMES=list(P['configurations'])
COLORS={
 'Stock (原厂)':(107,114,128),'V2':(59,130,246),'V3':(37,99,235),
 'V2 + 5.70M':(245,158,11),'V3 + 5.70M':(234,88,12),
 'V2 + 2.52M Slim':(16,185,129),'V3 + 2.52M Slim':(5,150,105)}
SHORT={'Stock (原厂)':'Stock','V2':'V2','V3':'V3','V2 + 5.70M':'V2+5.70M','V3 + 5.70M':'V3+5.70M','V2 + 2.52M Slim':'V2+Slim','V3 + 2.52M Slim':'V3+Slim'}
ENV_SHORT={'2_lowlight_gull':'Low light','6_backlit_gull':'Backlit','7_small_gull':'Small','8_flying_eagle':'Eagle'}

def font(sz,bold=False):
 for p in ('C:/Windows/Fonts/arialbd.ttf' if bold else 'C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/segoeui.ttf','DejaVuSans.ttf'):
  try:return ImageFont.truetype(p,sz)
  except OSError:pass
 return ImageFont.load_default()

def val(name,kind):
 c=P['configurations'][name]
 if kind=='pooled': return c['positive_pooled']['eye_cam_pct']
 if kind=='hardneg': return c['negative']['eye_clean_pct']
 return c['positive_per_env'][kind]['eye_cam_pct']

def chart():
 labels=['Pooled\npositive','Low light','Backlit','Small','Eagle','Hard-neg\nclean']
 keys=['pooled','2_lowlight_gull','6_backlit_gull','7_small_gull','8_flying_eagle','hardneg']
 W,H=2600,1120; im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
 d.text((50,28),'BIRD_REFINE v2.1-slim — 7-way bird-eye cascade',fill=(20,20,20),font=font(34,True))
 d.text((50,78),'Real Host C INT8; same 645 frames (540 pos + 105 hard-neg), 10 environments; Safe Refine + Head-to-Eye Recovery (τref=0.35, τrec=0.65, peak gate 256)',fill=(80,80,80),font=font(18))
 L,T,R,B=110,185,2520,920; d.rectangle([L,T,R,B],outline=(210,210,210),width=1)
 for y in range(0,101,20):
  yy=B-(B-T)*y/100.0; d.line([L,yy,R,yy],fill=(235,235,235)); d.text((L-52,yy-10),f'{y}%',fill=(90,90,90),font=font(16))
 n=len(NAMES); gw=(R-L)/len(labels); bw=gw/(n+1.2)
 for gi,lab in enumerate(labels):
  x=L+gi*gw
  for j,name in enumerate(NAMES):
   v=val(name,keys[gi]); h=(B-T)*v/100.0
   bx=x+0.6*bw+j*bw; by=B-h
   d.rectangle([bx,by,bx+bw*0.86,B],fill=COLORS[name],outline=(255,255,255),width=1)
   d.text((bx+bw*0.43,by-23),f'{v:.1f}',fill=(30,30,30),font=font(15),anchor='ma')
  d.text((x+gw/2,B+16),lab,fill=(30,30,30),font=font(18,True),anchor='ma')
 # legend in two rows, no overlap
 for j,name in enumerate(NAMES):
  col=j%4; row=j//4; x=120+(col*610); y=1015+row*38
  d.rectangle([x,y,x+22,y+18],fill=COLORS[name]); d.text((x+30,y-2),SHORT[name],fill=(35,35,35),font=font(18))
 d.text((50,1088),'Source: seven_way_comparison.json; upstream 744 metrics from bench_v2_v3; 5.70M from cascade_benchmark.json; slim measured in this run.',fill=(100,100,100),font=font(13))
 im.save(SEVEN/'seven_way_chart.png',format='PNG',optimize=True)

def main():
 chart()
 lines=[]; add=lines.append
 add('# Slim-2 — Seven-Way Bird-Eye Recognition Comparison'); add('')
 add('**Status: COMPLETE.** Real Host C INT8 slim vs Stock/V2/V3 and 5.70M under the same Safe Refine + Head-to-Eye Recovery policy, 645 frames (540 positive + 105 hard-negative), 10 environments. Both feeds are in `seven_way_comparison.json`; the table below is `isp_fullres` (headline).'); add('')
 add('## Verified catches'); add('')
 add('| item | expected | observed |'); add('|---|---:|---:|')
 add(f"| Stock pooled eye lock | 21.296% | {P['baseline_verification']['stock']['eye_cam_pct']:.3f}% |")
 add(f"| Stock hard-neg clean | 78.095% | {P['baseline_verification']['stock']['clean_pct']:.3f}% |")
 add(f"| V2 pooled eye lock | 52.037% | {P['baseline_verification']['v2']['eye_cam_pct']:.3f}% |")
 add(f"| V2 hard-neg clean | 94.286% | {P['baseline_verification']['v2']['clean_pct']:.3f}% |")
 add(f"| V3 pooled eye lock | 43.148% | {P['baseline_verification']['v3']['eye_cam_pct']:.3f}% |")
 add(f"| V3 hard-neg clean | 99.048% | {P['baseline_verification']['v3']['clean_pct']:.3f}% |")
 add('')
 add('Stock/V2/V3 are the verified upstream 744 benchmark aggregate; 5.70M is `cascade_benchmark.json`; slim is this run. The upstream benchmark has a single aggregate, so its raw bars are used for both feeds; the 5.70M/slim cascade values are measured for both feeds.')
 add('')
 add('## Pooled / challenging / hard-negative — isp_fullres'); add('')
 add('| configuration | Pooled | Low light | Backlit | Small | Eagle | Hard-neg clean | Neg FP boxes |')
 add('|---|---:|---:|---:|---:|---:|---:|---:|')
 for name in NAMES:
  c=P['configurations'][name]
  add(f"| {name} | {c['positive_pooled']['eye_cam_pct']:.3f}% | {c['positive_per_env']['2_lowlight_gull']['eye_cam_pct']:.3f}% | {c['positive_per_env']['6_backlit_gull']['eye_cam_pct']:.3f}% | {c['positive_per_env']['7_small_gull']['eye_cam_pct']:.3f}% | {c['positive_per_env']['8_flying_eagle']['eye_cam_pct']:.3f}% | {c['negative']['eye_clean_pct']:.3f}% | {c['negative']['fp_boxes']} |")
 add('')
 add('## All 9 positive environments — isp_fullres eye lock (%)'); add('')
 add('| env | Stock | V2 | V3 | V2+5.70M | V3+5.70M | V2+Slim | V3+Slim |'); add('|---|---:|---:|---:|---:|---:|---:|---:|')
 for key in P['meta']['environments']:
  row=[]
  for name in NAMES: row.append(P['configurations'][name]['positive_per_env'][key]['eye_cam_pct'])
  add(f"| {key} | "+' | '.join(f'{x:.3f}' for x in row)+' |')
 add('')
 add('## Both feeds — pooled / hard-negative'); add('')
 add('| configuration | isp positive | ipu positive | isp hard-neg | ipu hard-neg |'); add('|---|---:|---:|---:|---:|')
 for name in NAMES:
  c=P['configurations'][name]; f=c['feeds']
  add(f"| {name} | {f['isp_fullres']['positive_pooled']['eye_cam_pct']:.3f}% | {f['ipu_384x256']['positive_pooled']['eye_cam_pct']:.3f}% | {f['isp_fullres']['negative']['eye_clean_pct']:.3f}% | {f['ipu_384x256']['negative']['eye_clean_pct']:.3f}% |")
 add('')
 add('Per-environment values for both feeds are in `seven_way_comparison.json`.')
 add('')
 add('## Runtime / refinement'); add('')
 add('| configuration | .z8ai B | MMACs | Host C ms/crop | crops/frame | added ms/frame | Backlit refine | Blur refine |')
 add('|---|---:|---:|---:|---:|---:|---:|---:|')
 for name in NAMES:
  c=P['configurations'][name]; rf=c.get('refinement') or {}
  add(f"| {name} | {c['bytes']} | {c['macs']/1e6:.3f} | {c['runtime']['host_c_ms_per_crop']:.4f} | {c['runtime']['crops_per_frame']:.4f} | {c['runtime']['added_ms_per_frame']:.4f} | {rf.get('6_backlit_gull',{}).get('rate_pct',0):.3f}% | {rf.get('4_blur_gull',{}).get('rate_pct',0):.3f}% |")
 add('')
 add('Stock/V2/V3 have no refiner (0 bytes / 0 MMACs / 0 added ms). 5.70M uses the verified Host C 2.215704 ms/crop and cascade crop counts; slim used real Host C 1.286710 ms/crop in this run.')
 add('')
 add('## Honest verdict'); add('')
 v2=P['configurations']['V2 + 2.52M Slim']; v2r=P['configurations']['V2 + 5.70M']; v3=P['configurations']['V3 + 2.52M Slim']; v3r=P['configurations']['V3 + 5.70M']
 add(f"- Slim is close but **not equal** to 5.70M: V2 **{v2['positive_pooled']['eye_cam_pct']:.3f}%** vs **{v2r['positive_pooled']['eye_cam_pct']:.3f}%** ({v2['positive_pooled']['eye_cam_pct']-v2r['positive_pooled']['eye_cam_pct']:+.3f} pp); V3 **{v3['positive_pooled']['eye_cam_pct']:.3f}%** vs **{v3r['positive_pooled']['eye_cam_pct']:.3f}%** ({v3['positive_pooled']['eye_cam_pct']-v3r['positive_pooled']['eye_cam_pct']:+.3f} pp).")
 add(f"- Hard negatives do **not** improve: V2+Slim {v2['negative']['eye_clean_pct']:.3f}% / {v2['negative']['fp_boxes']} FP boxes vs V2+5.70M {v2r['negative']['eye_clean_pct']:.3f}% / {v2r['negative']['fp_boxes']}; V3 both {v3['negative']['eye_clean_pct']:.3f}% / {v3['negative']['fp_boxes']} FP.")
 add(f"- Slim activates refinement less often on Backlit/Blur (V2: {v2['refinement']['6_backlit_gull']['rate_pct']:.1f}% / {v2['refinement']['4_blur_gull']['rate_pct']:.1f}% vs 5.70M {v2r['refinement']['6_backlit_gull']['rate_pct']:.1f}% / {v2r['refinement']['4_blur_gull']['rate_pct']:.1f}%).")
 add(f"- Runtime: **{v2['runtime']['added_ms_per_frame']:.4f} ms/frame** (V2+Slim) vs **{v2r['runtime']['added_ms_per_frame']:.4f}** (V2+5.70M); **{v3['runtime']['added_ms_per_frame']:.4f}** (V3+Slim) vs **{v3r['runtime']['added_ms_per_frame']:.4f}** (V3+5.70M). File size **41,096 B** vs **84,472 B**; MACs **2.520M** vs **5.698M**.")
 add('')
 add('Slim-2 is an apples-to-apples measured comparison, not a claim that slim replaces 5.70M. A deployment choice should use the V2 or V3 upstream based on the hard-negative/recall tradeoff, then accept the slim ~0.2–0.7 pp positive lock loss if the 1.67x refiner speed / 51% size reduction matters.')
 add('')
 add('**Stop point: no Stage 4B work was started.**')
 (SEVEN/'seven_way_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 print('wrote chart/report',SEVEN/'seven_way_chart.png',SEVEN/'seven_way_report.md')

if __name__=='__main__': main()
