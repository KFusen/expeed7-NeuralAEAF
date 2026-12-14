import pathlib
p=pathlib.Path("scripts/r20_targets.py"); s=p.read_text(encoding="utf-8")
s=s.replace('''def dual_teacher_loss(fine, coarse, targets, v2_fine, v2_coarse,
                      anchor_weight=0.35, obj_weight=4.0, cls_weight=4.0,
                      box_weight=2.0, v2_weight=0.05, v2_mask_negatives=True,
                      sample_w=None, anchor_mult=None, is_neg=None,
                      neg_obj_weight=0.0, neg_obj_margin=0.25):''','''def dual_teacher_loss(fine, coarse, targets, v2_fine, v2_coarse,
                      anchor_weight=0.35, obj_weight=4.0, cls_weight=4.0,
                      box_weight=2.0, v2_weight=0.05, v2_mask_negatives=True,
                      sample_w=None, anchor_mult=None, is_neg=None,
                      neg_obj_weight=0.0, neg_obj_margin=0.25,
                      anchor_mask_mode="v2"):''')
s=s.replace('''            if v2_mask_negatives:
                vo = v2_split[stage]["obj"].sigmoid()
                go = t[stage]["obj"]
                mask = ((vo < 0.5) | (go > 0.5)).to(pred.dtype)''','''            if anchor_mask_mode == "not_gt":
                # retention anchor never fights a GT-positive cell
                mask = (t[stage]["obj"] <= 0.5).to(pred.dtype)
            elif v2_mask_negatives:
                vo = v2_split[stage]["obj"].sigmoid()
                go = t[stage]["obj"]
                mask = ((vo < 0.5) | (go > 0.5)).to(pred.dtype)''')
assert "anchor_mask_mode" in s
p.write_text(s,encoding="utf-8")
print("patched targets")
