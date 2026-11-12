# GeoAD: Camera-Based Defect Inspection with 3D Depth and Language Explanations

Code for the CSD361 (Introduction to Machine Learning) final report, `report/main.tex`.
Team: Adithya Chigullapally (2410110110), Indraneel Ghosh (2410110146), Nikhil Sharma (2410110219),
Shiv Nadar University. (The repository and Python package are named `ExplainAD` / `explainad`, the project's
working name; the paper calls the method GeoAD.)

Factory defect inspection that works from the colour image of a fixed inspection camera and becomes more accurate when a 3D
scanner is also available, built from published models:

1. **SAM** (Kirillov et al., *Segment Anything*, ICCV 2023) separates the object from the background.
2. **SegAD** (Baitieva et al., *Supervised Anomaly Detection for Complex Industrial Images*, CVPR 2024; the base paper)
   combines three **PatchCore** (Roth et al., CVPR 2022) anomaly maps, on WideResNet-50 features, on
   **DINO** ViT-B/8 features (Caron et al., *Emerging Properties in Self-Supervised Vision Transformers*,
   ICCV 2021) and on **CLIP** ViT-B/16 features (Radford et al., *Learning Transferable Visual Models From
   Natural Language Supervision*, ICML 2021), and decides whether the part is defective and where.
   With a 3D scanner (3D mode), a fourth PatchCore map on the measured depth image is added.
3. **Qwen3-VL-2B-Instruct** describes the flagged defect in one sentence (not part of the score).

## Datasets (not included; download from)

| Dataset | Used for | Download | Put at |
|---|---|---|---|
| MVTec 3D-AD (CC BY-NC-SA 4.0) | main results, camera and 3D mode | https://www.mvtec.com/company/research/datasets/mvtec-3d-ad | `data/mvtec3d/<class>/{train,validation,test}/...` |
| VisA (CC BY 4.0) | second dataset, camera mode | https://github.com/amazon-science/spot-diff (`VisA_20220922.tar`) | extract to `data/visa_raw`, then `python visa.py prepare` |
| Good and bad classification of Fresh CARROT (Mendeley Data, CC BY 4.0) | outside phone photos, capture-setup test | https://data.mendeley.com/datasets/ww83r63rtr/1 | `data/ext/carrot_mendeley/` (folder as extracted) |

## Code layout

| File | What it does |
|---|---|
| `explainad/parts.py` | SAM masks -> colour-clustered part maps (k-means in CIELAB) |
| `explainad/patchcore.py` | PatchCore memory banks and anomaly maps on WRN50, DINO, CLIP |
| `explainad/features.py` | SegAD per-segment statistics (99.5 % quantile, skew, kurtosis, mean) |
| `explainad/head.py` | SegAD head: XGBoost classifier, fixed hyper-parameters |
| `pipeline.py` | MVTec 3D-AD: data loading, `fit` (maps), `eval` (heads + metrics), `calibrate`, `explain` (one image) |
| `visa.py` | VisA: data preparation, fit, eval, calibrate (reuses `pipeline.py`) |
| `ablation.py` | ablation (Sec. VI): crop, DINO, CLIP, 384 px input |
| `more_defects.py` | more labelled defects: 10 vs 60 % vs 70 % |
| `vlm_eval.py`, `vlm_detect_probe.py` | description quality; Qwen3-VL as a zero-shot detector |
| `app.py` | Streamlit web demo |
| `report/make_figures.py` | every figure of the paper, from `results/` and the caches |
| `report/main.tex` | the paper (IEEEtran); `report/GeoAD_report_overleaf.zip` is the Overleaf upload |
| `results/` | all result logs the paper's numbers come from |

## Run

Needs an NVIDIA GPU with CUDA (8 GB is enough) for `fit`, `explain`, the web demo, the VLM scripts and the
`examples`/`phone` figures; `eval`, `calibrate`, `more_defects.py` and `make_figures.py figs` run on the CPU from the
cache that `fit` writes. Python 3.12; exact package versions in `requirements.txt`. The fitted models (about 11 GB)
are not included, so `fit` must run once before anything else (about 50 min for MVTec 3D-AD, 2 h for VisA, on an
8 GB laptop GPU). Without a GPU, every number in the paper can still be checked in `results/` (see the table below).

```
python -m venv .venv
.venv\Scripts\activate             # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130   # plain PyPI gives CPU-only torch on Windows
python pipeline.py fit         # SAM part maps + PatchCore (WRN50, DINO, CLIP, real depth) per class (~5 min/class, 8 GB laptop GPU)
python pipeline.py eval        # SegAD heads for camera and 3D modes -> results/report.txt, classification.txt, operating_point.txt
python pipeline.py calibrate   # per-class demo threshold -> cache/thresholds.json (else 0.5)
python pipeline.py explain data/mvtec3d/dowel/test/bent/rgb/000.png   # camera-mode demo -> results/explain_*.png (add --3d for 3D mode)
streamlit run app.py           # web demo: pick a dataset, class and image (or upload), camera or 3D mode
```

VisA (second dataset):

```
python visa.py prepare     # data/visa_raw -> data/visa in the pipeline's folder layout (hard links)
python visa.py fit         # SAM part maps + PatchCore (WRN50, DINO, CLIP) per class (~10 min/class)
python visa.py masks       # results/visa_masks.png, looked at before any score
python visa.py eval        # SegAD camera heads -> results/report_visa.txt, classification_visa.txt
python visa.py calibrate   # per-class demo threshold -> cache_visa/thresholds.json
```

Further experiments and figures:

```
python ablation.py fit && python ablation.py eval    # ablation -> results/report_ablation.txt
python more_defects.py                               # -> results/more_defects.txt
python vlm_eval.py                                   # description quality -> results/vlm_eval.txt
python vlm_detect_probe.py                           # zero-shot Qwen3-VL detector -> results/vlm_detect.txt
python report/make_figures.py examples               # GPU: pipeline on a few unseen images -> report/fig_examples.json
python report/make_figures.py phone                  # GPU: carrot detector on the phone photos -> report/fig_phone.json
python report/make_figures.py figs                   # CPU: all report/fig_*.pdf|png
```

Models download from Hugging Face on first use (`facebook/sam-vit-base`, `facebook/dino-vitb8`,
`openai/clip-vit-base-patch16`, `Qwen/Qwen3-VL-2B-Instruct`).

## Where each number in the paper comes from

| Paper | File |
|---|---|
| Table II (AUROC, MVTec 3D-AD), Fig. 4 | `results/report.txt`, `results/per_seed.csv` |
| Table II (VisA column) | `results/report_visa.txt`, `results/per_seed_visa.csv` |
| Table III (accuracy, precision, recall, F1, confusion matrix) | `results/classification.txt`, `results/classification_visa.txt` |
| Fig. 5 (operating point, more defects) | `results/operating_point*.txt`, `results/more_defects.txt` |
| Ablations (Sec. VI) | `results/report_ablation.txt`, `results/per_seed_ablation.csv` |
| Descriptions (Sec. V-F), zero-shot VLM | `results/vlm_eval.txt`, `results/vlm_detect.txt` |
| Phone photos (Sec. V-G) | `report/fig_phone.json` |

## Results (MVTec 3D-AD, 10 classes × 10 seeds, image AUROC)

| Setup | 3D sensor needed | AUROC |
|---|---|---|
| SegAD, 1 segment (whole image) | no | 78.6 ± 1.2 |
| SegAD + SAM parts (colour-clustered) | no | 78.7 ± 1.1 |
| SegAD + SAM object/background | no | 82.4 ± 0.9 |
| SegAD + SAM object/background + DINO | no | 85.2 ± 1.1 |
| **GeoAD camera mode: + CLIP** | **no** | **87.5 ± 0.9** |
| **GeoAD 3D mode: + real depth** | **yes** | **92.1 ± 1.3** |
| SegAD, 1 segment + real 3D-sensor depth | yes | 90.3 ± 0.9 |

At threshold 0.5 on the held-out images: camera mode 77.9 % accuracy, 92.7 % precision, 77.5 % recall, 84.4 % F1;
3D mode 82.7 / 94.3 / 82.6 / 88.1 (`results/classification.txt`).

Protocol: SegAD head trained on validation/good plus 10 defective test images per seed (official SegAD seeds),
evaluated on the remaining test images.

Ablations (`results/report_ablation.txt`), all on SAM object/background: WRN50 82.4, cropped to the SAM object 79.4;
+ DINO 85.2, cropped 84.2, at 384 px 83.9; + CLIP 87.5, at 384 px 86.2. More labelled defects (same held-out 30 % of defects in
every setting, so not the SegAD protocol): 10 / 60 % / 70 % of the defective images give 87.1 / 89.2 / 89.4 in
camera mode and 92.0 / 93.6 / 93.9 in 3D mode.

Known limitations: tire (black on black) cannot be separated from the background; the description is weak: on 316
held-out defective images the box centre lies on the defect in 49.1 % and a keyword match finds the right type in
40.8 % (bent, cut and open near 0 %). At threshold 0.5 the false-alarm rate is high on some classes (tire 66 %,
cookie 48 %). Each class's detector is tied to its capture setup: on 74 phone photos of carrots (other camera,
lighting and carrot variety) it scored 45.2 AUROC, chance level, so it has to be refitted for a new station.
Zero-shot Qwen3-VL as a yes/no detector reaches 73.0, so the language model alone is not a substitute.

## Second dataset: VisA (12 classes × 10 seeds, image AUROC, camera mode only)

| Setup | AUROC |
|---|---|
| SegAD, 1 segment (whole image) | 86.9 ± 0.9 |
| SegAD + SAM object/background | 88.4 ± 0.7 |
| + DINO | 91.5 ± 0.8 |
| **+ CLIP (GeoAD camera mode)** | **93.9 ± 0.4** |

At threshold 0.5: 82.8 % accuracy, 96.8 % precision, 69.8 % recall, 81.1 % F1. The object mask is wrong on candle
and capsules (`results/visa_masks.png`); not corrected, since the protocol was fixed beforehand. Not comparable row
by row with the SegAD paper's VisA numbers (96.1-98.4), which use other base detectors.
