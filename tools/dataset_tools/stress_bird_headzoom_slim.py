import json, pathlib, sys
ROOT=pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from selftrain.tools.stress_bird_headzoom import build_corpora, backlit_stress, motion_stress, run_model, sha256_file, E, ARTIFACTS
SLIM=ARTIFACTS/'bird_refine_headzoom_slim.z8ai'
REF=ARTIFACTS/'bird_refine_headzoom.z8ai'
OUT=ARTIFACTS/'bird_refine_headzoom_slim_stress.json'
EVAL_JSON=ARTIFACTS/'bird_refine_headzoom_slim_eval.json'
arrays,targets,indices=build_corpora()
corpora={'clean':arrays,'backlit':[backlit_stress(a) for a in arrays],'motion_7px':[motion_stress(a) for a in arrays]}
binary=E._build_batch_evaluator()
payload={'val_visible':len(arrays),'val_indices':indices,
 'stress_definitions':{'backlit':'bench_v2_v3 exact low-contrast/haze/bloom/sun formula scaled from 384x256 to 96x64; no extra randomness','motion_7px':'7.0 px directional line PSF, angle 15 deg, Gaussian cross-section sigma=0.6 px','pass_threshold':0.35},
 'models':{
  'slim':{'path':str(SLIM),'bytes':SLIM.stat().st_size,'sha256':sha256_file(SLIM),'metrics':run_model(binary,SLIM,'slim',corpora,targets)},
  'v2.1':{'path':str(REF),'bytes':REF.stat().st_size,'sha256':sha256_file(REF),'metrics':run_model(binary,REF,'v21',corpora,targets)}}}
slim=payload['models']['slim']['metrics']; ref=payload['models']['v2.1']['metrics']
payload['delta_slim_minus_v21']={s:{k:round(slim[s][k]-ref[s][k],6) for k in ('pass_p_bird_ge_0_35','eye_median_px','eye_mean_px','eye_p90_px','hit_2px','hit_5px')} for s in corpora}
OUT.write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
ev=json.loads(EVAL_JSON.read_text(encoding='utf-8')); ev['stress_check']=payload; EVAL_JSON.write_text(json.dumps(ev,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
print('wrote',OUT)
for s in corpora:
 print(s,'slim',slim[s]['pass_p_bird_ge_0_35'],slim[s]['eye_median_px'],'ref',ref[s]['pass_p_bird_ge_0_35'],ref[s]['eye_median_px'],'delta',payload['delta_slim_minus_v21'][s])
