# crowns_v2: small vs medium (2026-11-23)

**Decision: keep `yolo26s-seg` @1024 (small). The medium was stopped at epoch 68/80
and discarded.** On validation it was only marginally better (+0.007 mask
mAP50-95), far below the +0.03 margin set beforehand as the bar for a larger model.
It needs ~2.3× the FLOPs per inference.

## Setup

- **Dataset:** `crowns_v2`.
  - 2,231 tiles of 640 px at 0.25 m: 1,365 train / 286 val / 580 test.
  - 536k crowns, 2 classes: `holm_oak` and `olive`.
  - 26 sites. The held-out sites are entirely in test: d3_cardena, d9_cazalla,
    o5_estepa and p5_villacarrillo.
- **Training config, identical for both runs:**
  - imgsz 1024, 80 epochs, patience 20, cos_lr;
  - flips 0.5/0.5, scale 0.5, HSV;
  - max_det 1500, seed 0, deterministic, workers 6.
- **Batch:** small 6, medium 4. The small alone already holds ~59 GB at batch 6;
  the dense mask loss is the cause, not the model size. So both runs could not
  share the GPU and ran one after the other.
- **Hardware:** Colab A100-SXM4-80GB, at ~8.9 compute units/h.
  - Small: 80 epochs in 2.7 h (~2.0 min/epoch).
  - Medium: ~2.3 min/epoch.

## Validation (Ultralytics, val split, epoch with the best fitness)

| Model | Epochs | Mask P | Mask R | Mask mAP50 | Mask mAP50-95 | Box mAP50-95 |
|---|---|---|---|---|---|---|
| **yolo26s-seg** | 80 (best 64) | 0.851 | 0.734 | 0.815 | **0.402** | 0.447 |
| yolo26m-seg | 68, stopped (best 67) | 0.857 | 0.736 | 0.818 | **0.409** | 0.456 |

**Small per class (best.pt, mask P / R / mAP50 / mAP50-95):**
- holm_oak: 0.836 / 0.765 / 0.835 / 0.457
- olive: 0.864 / 0.702 / 0.796 / 0.348

**Course of the runs:**
- At equal epochs the medium led by +0.03 mAP50-95 at epoch 10.
- From epoch 20 to 57 the two were tied (±0.01, alternating).
- From epoch 60 onward the medium was consistently ahead by about +0.007.

## Held-out test of the small (`crown-evaluate`, local CPU)

**Method.**
- Detection: `crown-detect --conf 0.10 --min-diameter 1.0`, then a sweep of
  `--min-confidence`.
- Reference: `crowns_clean.gpkg` from LiDAR, without the `ignore` crowns.
- Matching: crown centroids at most 2 m apart.

| Site | P / R / F1 @ conf 0.30 | Best F1 (conf) | Defaults (conf 0.50, min-diam 3 m) |
|---|---|---|---|
| o5_estepa (olive) | 0.986 / 0.719 / **0.83** | 0.89 (0.10) | 0.60 |
| p5_villacarrillo (olive) | 0.972 / 0.714 / **0.82** | 0.84 (0.15) | 0.72 |
| d3_cardena (holm oak) | 0.894 / 0.526 / **0.66** | 0.74 (0.10) | 0.60 |
| d9_cazalla (holm oak)\* | 0.504 / 0.249 / 0.33 | 0.35 (0.15) | 0.31 |

\*d9 is not a reliable test site:
- 78 % of its reference crowns are `ignore`;
- the orthophoto is offset 1.2 m from the LiDAR;
- it covers only 33 ha.

**Other findings at conf 0.30.**
- Crown diameter: RMSE 10–16 %, bias +0.25 to +0.56 m (predicted crowns are
  larger, probably including some shadow). Mean IoU 0.66–0.74.
- Canopy cover per tile: MAE 2.8 pts in p5 and 3.4 pts in o5.
- Class confusion: o5 labels 19 % of matched olives as holm_oak. p5 and d3 show
  no confusion.
- Recall by crown diameter is weakest on small crowns: olives < 3 m and
  holm oaks 3–6 m.
- The crown-detect defaults (conf 0.50, min-diameter 3 m) cost 0.1–0.3 F1. These
  scores are low because YOLO26 confidences run low (mean ~0.63 on accepted
  crowns), and because 44 % of the o5 reference olives are < 3 m.
- F1 peaks at conf 0.10–0.15 on every site.

The medium was not tested on held-out sites.

## Artifacts

- **Drive:** `My Drive/crowns_runs/crowns_v2_s_vs_m_runs.zip` (283 MB). It holds
  both runs with plots, `results.csv`, `args.yaml`, logs and `best.pt`.
  `last.pt` is excluded.
- **Local, git-ignored:** `models/crowns_v2_yolo26s/weights/best.pt`
  (sha256 `8c501c63…f1828`, 23.4 MB).
- **Held-out outputs:** `Proyecto_Carbono/outputs/eval_crowns_v2_s1024_c010/<site>/conf_*/`.

## Next levers (instead of a larger backbone)

1. **Default confidence of `crown-detect`.** Lower it from 0.50 to about 0.15.
2. **Mask resolution for small olives.** The mask protos are at 1/4 of the input:
   a 4 m olive is ~4 proto px wide at 1024. Try imgsz 1280.
3. **More and better dehesa labels.** d3 recall on large crowns is only 0.54–0.61.
4. **Olive/holm-oak confusion in o5.**
