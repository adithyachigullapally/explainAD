"""Figures for the paper (report/main.tex). Run from the project root:

    python report/make_figures.py examples   # GPU: full pipeline on a few unseen test images
    python report/make_figures.py phone      # GPU: carrot detector on the outside phone photos
    python report/make_figures.py figs       # CPU: every fig_*.pdf / fig_*.png from results/ and the caches

Every number drawn comes from results/*.csv|txt or the caches written by pipeline.py / visa.py; nothing is typed in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pipeline as pl  # noqa: E402

OUT = ROOT / "report"
RES = ROOT / "results"
EX = OUT / "fig_examples.json"
PH = OUT / "fig_phone.json"
PHONE = ROOT / "data" / "ext" / "carrot_mendeley" / "Good and bad classification of Fresh CARROT" / "CARROT"
# (class, defect type) shown in the qualitative figure; the image is the first test image of that type
# the demo head never saw. Chosen to cover shape, surface and colour defects, not by outcome.
CANDIDATES = [("dowel", "bent"), ("cookie", "crack"), ("peach", "contamination"), ("cable_gland", "bent"),
              ("carrot", "cut"), ("potato", "hole"), ("foam", "color"), ("rope", "open")]

CAM, D3, GREY, INK = "#2a78d6", "#eb6834", "#9a9893", "#2b2b2b"   # camera mode, 3D mode, baselines, text


def first_unseen(cls: str, kind: str) -> tuple[int, Path]:
    todo = pl.paths(cls, "validation") + pl.paths(cls, "test")
    used = set(json.loads((pl.CACHE / f"head_{cls}_train.json").read_text()))
    return next((i, p) for i, p in enumerate(todo)
                if p.parts[-4] == "test" and p.parts[-3] == kind and pl.uid(p) not in used)


def examples() -> None:
    describe = pl.describe
    pl.describe = lambda img, cls: describe(img, cls, free=False)   # keep the VLM loaded between images
    rows = []
    for cls, kind in CANDIDATES:
        i, p = first_unseen(cls, kind)
        cam = pl.inspect(pl.load_rgb(p), cls, threshold=pl.demo_threshold(cls, "camera"))
        d3 = pl.inspect(pl.load_rgb(p), cls, pl.load_depth(p), threshold=pl.demo_threshold(cls, "3D"))
        rows.append({"cls": cls, "kind": kind, "index": i, "path": str(p.relative_to(ROOT)),
                     "p_camera": cam["defect_probability"], "camera_defective": bool(cam["defective"]),
                     "text": cam.get("description", ""), "p_3d": d3["defect_probability"],
                     "thr_camera": pl.demo_threshold(cls, "camera"), "thr_3d": pl.demo_threshold(cls, "3D")})
        print(rows[-1], flush=True)
    EX.write_text(json.dumps({"examples": rows}, indent=1))
    print("wrote", EX)


def phone() -> None:
    """The carrot detector (camera mode) on every unique outside phone photo (the folder repeats each photo)."""
    import hashlib
    from sklearn.metrics import roc_auc_score
    seen, rows = set(), []
    for lab in ("GOOD", "BAD"):
        for f in sorted((PHONE / lab).iterdir()):
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            r = pl.inspect(pl.load_rgb(f), "carrot", threshold=2.0)   # > 1: score only, no description
            rows.append({"label": lab.lower(), "path": str(f.relative_to(ROOT)), "p": r["defect_probability"]})
    y = [r["label"] == "bad" for r in rows]
    auc = 100 * roc_auc_score(y, [r["p"] for r in rows])
    PH.write_text(json.dumps({"auroc": auc, "photos": rows}, indent=1))
    print(f"{len(rows)} unique photos, AUROC {auc:.1f}")


# ------------------------------------------------------------------ figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5,
                         "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.linewidth": 0.6, "xtick.color": INK,
                         "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
                         "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


def tag(ax, letter: str, x: float = -0.02, y: float = 1.02) -> None:
    """Panel letter in a rounded box, as in the IEEE figures we follow."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=INK, lw=0.7))


def gt_mask(p: Path) -> np.ndarray:
    from PIL import Image
    g = p.parent.parent / "gt" / p.name
    return np.asarray(Image.open(g).convert("L").resize((pl.SIZE, pl.SIZE))) > 0


def cached_map(cls: str, det: int, i: int) -> np.ndarray:
    return np.load(pl.detectors(cls)[det][3], mmap_mode="r")[i].astype(np.float32)


def fig_overview(plt) -> None:
    """Fig. 1: (A) the setting, good and defective parts from one fixed station; (B) method; (C) one output."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    ex = {(e["cls"], e["kind"]): e for e in json.loads(EX.read_text())["examples"]}
    fig = plt.figure(figsize=(3.5, 3.75))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 0.55, 1.6], hspace=0.3, wspace=0.06)
    # (A) good vs defective, colour and depth, same station
    picks = [("cookie", "good"), ("cookie", "crack"), ("potato", "good"), ("potato", "hole")]
    for j, (cls, kind) in enumerate(picks):
        _, p = first_unseen(cls, kind)
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(pl.load_rgb(p))
        if kind != "good":
            ax.contour(gt_mask(p), levels=[0.5], colors="red", linewidths=0.7)
        ax.set_title(f"{cls} {kind}", fontsize=6.5, pad=2)
        ax.axis("off")
        if j == 0:
            tag(ax, "A", -0.04, 1.2)
    # (B) methodology flow
    ax = fig.add_subplot(gs[1, :])
    ax.set_xlim(0, 10); ax.set_ylim(0, 2.2); ax.axis("off")
    tag(ax, "B", -0.01, 1.0)
    ax.text(0.35, 2.1, "Methodology", fontsize=7, fontweight="bold", va="top")
    boxes = [("Image\n(+ depth)", "#eeeeec"), ("SAM\nobj / bg", "#dbe8f7"),
             ("PatchCore\n3 maps\n(+ depth)", "#fbe3d6"), ("SegAD\nhead", "#dff2e9"),
             ("Qwen3-VL\ntext", "#e9e4f7")]
    w, gap, x = 1.72, 0.3, 0.05
    for k, (t, c) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((x, 0.15), w, 1.3, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=c, ec=INK, lw=0.7))
        ax.text(x + w / 2, 0.8, t, ha="center", va="center", fontsize=5.6)
        if k < len(boxes) - 1:
            ax.annotate("", (x + w + gap - 0.03, 0.8), (x + w + 0.03, 0.8),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=6))
        x += w + gap
    # (C) one output: input, anomaly map + box, verdict and sentence
    e = ex[("dowel", "bent")]
    p = ROOT / e["path"]
    rgb, amap = pl.load_rgb(p), cached_map("dowel", 1, e["index"])
    x0, y0, x1, y1 = pl.defect_box(amap)
    a1 = fig.add_subplot(gs[2, 0:2]); a2 = fig.add_subplot(gs[2, 2:4])
    a1.imshow(rgb); a1.contour(gt_mask(p), levels=[0.5], colors="red", linewidths=0.7)
    a1.set_title("input (ground truth: bent)", fontsize=6.5, pad=2)
    a2.imshow(amap, cmap="inferno")
    a2.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.2))
    a2.set_title(f"anomaly map, p = {e['p_camera']:.2f}", fontsize=6.5, pad=2)
    for a in (a1, a2):
        a.axis("off")
    tag(a1, "C", -0.1, 1.08)
    a2.text(0.5, -0.04, f"Qwen3-VL: “{e['text']}”", transform=a1.transAxes, ha="left", va="top",
            fontsize=6, style="italic")
    fig.savefig(OUT / "fig_overview.pdf")
    plt.close(fig)


def fig_method(plt) -> None:
    """Fig. 2: (A) SAM masks -> colour clusters -> object/background; (B) the anomaly maps fed to the head."""
    from explainad import parts
    import joblib
    fig = plt.figure(figsize=(7.16, 2.2))
    gs = fig.add_gridspec(2, 8, hspace=0.12, wspace=0.05, width_ratios=[1, 1, 1, 0.15, 1, 1, 1, 1])
    rows = [("cookie", "crack"), ("cable_gland", "bent")]
    for r, (cls, kind) in enumerate(rows):
        i, p = first_unseen(cls, kind)
        rgb = pl.load_rgb(p)
        seg = np.load(pl.CACHE / f"segs_{cls}.npy", mmap_mode="r")[i].astype(int)
        obj = seg != pl.bg_cluster(cls)
        panels = [(rgb, None, "input"), (seg, "tab10", "SAM clusters"), (obj, "gray", "object / bg")]
        for c, (img, cmap, title) in enumerate(panels):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(img, cmap=cmap, vmin=0 if cmap == "tab10" else None, vmax=9 if cmap == "tab10" else None)
            ax.axis("off")
            if r == 0:
                ax.set_title(title, fontsize=6.5, pad=2)
            if r == 0 and c == 0:
                tag(ax, "A", -0.03, 1.13)
        names = ["WRN-50", "DINO ViT-B/8", "CLIP ViT-B/16", "depth (3D mode)"]
        for det in range(4):
            ax = fig.add_subplot(gs[r, 4 + det])
            ax.imshow(cached_map(cls, det, i), cmap="inferno")
            ax.contour(gt_mask(p), levels=[0.5], colors="cyan", linewidths=0.6)
            ax.axis("off")
            if r == 0:
                ax.set_title(names[det], fontsize=6.5, pad=2)
            if r == 0 and det == 0:
                tag(ax, "B", -0.03, 1.13)
    fig.savefig(OUT / "fig_method.pdf")
    plt.close(fig)


def fig_datasets(plt) -> None:
    """Fig. 3: one test image per class, (A) MVTec 3D-AD colour + depth, (B) VisA colour."""
    fig = plt.figure(figsize=(7.16, 2.05))
    mv = pl.CLASSES
    gs = fig.add_gridspec(4, 12, hspace=0.12, wspace=0.04, height_ratios=[1, 1, 0.22, 1])
    for j, cls in enumerate(mv):
        _, p = first_unseen(cls, "good")
        for r, img in enumerate((pl.load_rgb(p), pl.load_depth(p))):
            ax = fig.add_subplot(gs[r, j + 1])
            ax.imshow(img, cmap="viridis" if r else None)
            ax.axis("off")
            if r == 0:
                ax.set_title(cls.replace("_", " "), fontsize=6, pad=1.5)
            if j == 0:
                ax.text(-0.12, 0.5, ("colour", "depth")[r], transform=ax.transAxes, rotation=90, fontsize=6,
                        ha="right", va="center")
            if r == 0 and j == 0:
                tag(ax, "A", -0.3, 1.22)
    visa = sorted(d.name for d in (ROOT / "data" / "visa").iterdir() if d.is_dir())
    from PIL import Image
    for j, cls in enumerate(visa):
        f = sorted((ROOT / "data" / "visa" / cls / "test" / "good" / "rgb").iterdir())[0]
        ax = fig.add_subplot(gs[3, j])
        ax.imshow(Image.open(f).convert("RGB").resize((256, 256)))
        ax.axis("off")
        ax.set_title(cls.replace("_", " "), fontsize=6, pad=1.5)
        if j == 0:
            tag(ax, "B", -0.05, 1.22)
    fig.savefig(OUT / "fig_datasets.png")
    plt.close(fig)


LADDER = ["1 segment", "SAM object/bg", "SAM object/bg + DINO", "SAM object/bg + DINO + CLIP"]
LADDER_LABELS = ["whole image", "+ SAM obj/bg", "+ DINO", "+ CLIP"]


def seed_means(f: str) -> pd.DataFrame:
    r = pd.read_csv(RES / f)
    return r[r.group == "all"].groupby(["arm", "seed"]).auroc.mean().unstack("arm")


def fig_results(plt) -> None:
    """Fig. 4: (A) the ladder on both datasets, (B) per-class camera vs 3D, (C) paired per-seed gains."""
    mv, vi = seed_means("per_seed.csv"), seed_means("per_seed_visa.csv")
    fig = plt.figure(figsize=(7.16, 2.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.55, 1.0], wspace=0.32)
    # (A)
    ax = fig.add_subplot(gs[0])
    xs = np.arange(len(LADDER) + 1)
    w = 0.38
    shades = ["#c6dbf5", "#93bdeb", "#5e9be0", CAM]
    for k, arm in enumerate(LADDER):
        for d, (tab, off) in enumerate(((mv, -w / 2), (vi, w / 2))):
            m, s = tab[arm].mean(), tab[arm].std()
            ax.bar(xs[k] + off, m, w * 0.92, color=shades[k], ec="white", lw=0.5, hatch="////" if d else None)
            ax.errorbar(xs[k] + off, m, s, color=INK, lw=0.6, capsize=1.5)
    m3 = mv["with 3D scanner: + real depth"]
    ax.bar(xs[-1] - w / 2, m3.mean(), w * 0.92, color=D3, ec="white", lw=0.5)
    ax.errorbar(xs[-1] - w / 2, m3.mean(), m3.std(), color=INK, lw=0.6, capsize=1.5)
    for k, arm in enumerate(LADDER + ["with 3D scanner: + real depth"]):
        ax.text(xs[k] - w / 2, mv[arm].mean() + 1.6, f"{mv[arm].mean():.1f}", fontsize=5.2, ha="center",
                rotation=90, va="bottom")
        if arm in vi:
            ax.text(xs[k] + w / 2, vi[arm].mean() + 1.6, f"{vi[arm].mean():.1f}", fontsize=5.2, ha="center",
                    rotation=90, va="bottom")
    ax.set_xticks(xs, LADDER_LABELS + ["+ depth"], rotation=35, ha="right")
    ax.set_ylim(70, 100); ax.set_ylabel("Image AUROC (%)")
    from matplotlib.patches import Patch
    ax.legend([Patch(fc="#93bdeb"), Patch(fc="#93bdeb", hatch="////", ec="white")], ["MVTec 3D-AD", "VisA"],
              loc="upper left", frameon=False, handlelength=1.2)
    tag(ax, "A", -0.22, 1.02)
    # (B) per class: whole image -> camera mode -> 3D mode
    r = pd.read_csv(RES / "per_seed.csv")
    pc = r[r.group == "all"].groupby(["cls", "arm"]).auroc.mean().unstack("arm")
    pc = pc.sort_values("SAM object/bg + DINO + CLIP")
    ax = fig.add_subplot(gs[1])
    y = np.arange(len(pc))
    ax.hlines(y, pc[["SAM object/bg + DINO + CLIP", "with 3D scanner: + real depth"]].min(1),
              pc[["SAM object/bg + DINO + CLIP", "with 3D scanner: + real depth"]].max(1), color="#cfcdc8", lw=1.6)
    ax.scatter(pc["1 segment"], y, s=14, marker="|", color=GREY, lw=1.2, label="whole image (WRN-50)", zorder=3)
    ax.scatter(pc["SAM object/bg + DINO + CLIP"], y, s=16, color=CAM, ec="white", lw=0.6, label="camera mode", zorder=4)
    ax.scatter(pc["with 3D scanner: + real depth"], y, s=16, color=D3, ec="white", lw=0.6, marker="D",
               label="3D mode", zorder=4)
    ax.set_yticks(y, [c.replace("_", " ") for c in pc.index])
    ax.set_xlim(48, 101); ax.set_xlabel("Image AUROC (%)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.2, fontsize=5.8)
    ax.grid(axis="x", color="#ebeae6", lw=0.5); ax.set_axisbelow(True)
    tag(ax, "B", -0.25, 1.02)
    # (C) paired per-seed gain of each added component
    steps = [("SAM obj/bg", mv, "SAM object/bg", "1 segment"), ("DINO", mv, LADDER[2], LADDER[1]),
             ("CLIP", mv, LADDER[3], LADDER[2]), ("depth", mv, "with 3D scanner: + real depth", LADDER[3]),
             ("SAM obj/bg", vi, LADDER[1], LADDER[0]), ("DINO", vi, LADDER[2], LADDER[1]),
             ("CLIP", vi, LADDER[3], LADDER[2])]
    ax = fig.add_subplot(gs[2])
    rng = np.random.default_rng(0)
    for k, (name, tab, a, b) in enumerate(steps):
        d = tab[a] - tab[b]
        c = D3 if name == "depth" else CAM
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(d)), d, s=6, color=c, alpha=0.75, lw=0)
        ax.hlines(d.mean(), k - 0.3, k + 0.3, color=INK, lw=1)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.axvline(3.5, color="#d8d6d0", lw=0.6, ls="--")
    ax.text(1.5, 7.6, "MVTec 3D-AD", ha="center", fontsize=6); ax.text(5, 7.6, "VisA", ha="center", fontsize=6)
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], rotation=35, ha="right")
    ax.set_ylabel("AUROC gain per seed (pts)"); ax.set_ylim(-0.5, 8.3)
    tag(ax, "C", -0.27, 1.02)
    fig.savefig(OUT / "fig_results.pdf")
    plt.close(fig)


def fig_operating(plt) -> None:
    """Fig. 5: (A) AUROC vs labelled defects, (B) recall and false alarms per class at threshold 0.5."""
    md = pd.read_csv(RES / "per_seed_more_defects.csv")
    fig = plt.figure(figsize=(3.5, 2.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.8, 1.35], wspace=0.55)
    ax = fig.add_subplot(gs[0])
    order = ["10 images", "60 %", "70 %"]
    for mode, c, mk in (("camera", CAM, "o"), ("3D", D3, "D")):
        s = md[md["mode"] == mode].groupby(["setting", "seed"]).auroc.mean().groupby("setting").agg(["mean", "std"])
        s = s.loc[order]
        ax.errorbar(range(3), s["mean"], s["std"], color=c, marker=mk, ms=3.5, lw=1.2, capsize=1.5, label=mode)
        ax.text(2.15, s["mean"].iloc[-1], f"{s['mean'].iloc[-1]:.1f}", fontsize=5.8, va="center")
    ax.set_xticks(range(3), ["10", "60%", "70%"]); ax.set_xlim(-0.3, 2.7)
    ax.set_xlabel("Defective training images"); ax.set_ylabel("Image AUROC (%)")
    ax.legend(frameon=False, loc="lower right")
    tag(ax, "A", -0.42, 1.02)
    op = []
    for f, ds in (("operating_point.txt", "mv"), ("operating_point_visa.txt", "visa")):
        for line in (RES / f).read_text(encoding="utf-8").splitlines()[3:]:
            if "scanner" in line:   # the 3D-mode block follows; this panel is camera mode
                break
            t = line.split()
            op.append((t[-3], float(t[-2]), float(t[-1]), ds))
    op = pd.DataFrame(op, columns=["cls", "recall", "fa", "ds"])
    ax = fig.add_subplot(gs[1])
    for ds, mk, c in (("mv", "o", CAM), ("visa", "s", "#1baf7a")):
        o = op[op.ds == ds]
        ax.scatter(o.fa, o.recall, s=12, marker=mk, color=c, ec="white", lw=0.5,
                   label="MVTec 3D-AD" if ds == "mv" else "VisA", zorder=3)
    nudge = {"macaroni2": (4, 3), "pcb3": (4, -6)}
    for _, o in op.iterrows():
        if o.fa > 25 or o.recall < 52:
            ax.annotate(o.cls.replace("_", " "), (o.fa, o.recall), xytext=nudge.get(o.cls, (3, -2)),
                        textcoords="offset points", fontsize=5.3)
    ax.set_xlabel("False alarms on good parts (%)"); ax.set_ylabel("Defects caught (%)")
    ax.set_xlim(-3, 75); ax.set_ylim(30, 100)
    ax.legend(frameon=False, loc="lower right", handletextpad=0.1)
    ax.grid(color="#ebeae6", lw=0.5); ax.set_axisbelow(True)
    tag(ax, "B", -0.3, 1.02)
    fig.savefig(OUT / "fig_operating.pdf")
    plt.close(fig)


def fig_explain(plt) -> None:
    """Fig. 6: (A) outputs on unseen images, (B) description quality per defect type,
    (C) the carrot detector on outside phone photos."""
    from matplotlib.patches import Rectangle
    from PIL import Image
    import textwrap
    data = json.loads(EX.read_text())
    ex = data["examples"]
    fig = plt.figure(figsize=(7.16, 2.85))
    gs = fig.add_gridspec(2, 8, height_ratios=[1.25, 1], hspace=0.75, wspace=0.3)
    for k, e in enumerate(ex[:8]):
        ax = fig.add_subplot(gs[0, k])
        p = ROOT / e["path"]
        rgb = pl.load_rgb(p)
        ax.imshow(rgb)
        ax.contour(gt_mask(p), levels=[0.5], colors="cyan", linewidths=0.5)
        if e["camera_defective"]:
            x0, y0, x1, y1 = pl.defect_box(cached_map(e["cls"], 1, e["index"]))
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=1))
        ax.axis("off")
        ax.set_title(f"{e['cls'].replace('_', ' ')}\n{e['kind']}\np = {e['p_camera']:.2f}", fontsize=5.4, pad=2)
        txt = e["text"] if e["camera_defective"] else "(below threshold: no description)"
        ax.text(0.5, -0.04, "\n".join(textwrap.wrap(txt, 22)), transform=ax.transAxes, ha="center", va="top",
                fontsize=4.3, style="italic")
        if k == 0:
            tag(ax, "A", -0.05, 1.28)
    gb = gs[1, :].subgridspec(1, 2, width_ratios=[1.5, 1.0], wspace=0.25)
    ax = fig.add_subplot(gb[0])
    v = pd.read_csv(RES / "vlm_eval.csv")
    g = v.groupby("kind")[["localised", "type_match"]].mean().mul(100)
    g = g.loc[g.type_match.sort_values().index]
    x = np.arange(len(g))
    ax.bar(x - 0.2, g.localised, 0.38, color="#93bdeb", label="box centre on defect")
    ax.bar(x + 0.2, g.type_match, 0.38, color=CAM, label="type named right")
    ax.axhline(100 * v.localised.mean(), color="#93bdeb", lw=0.7, ls="--")
    ax.axhline(100 * v.type_match.mean(), color=CAM, lw=0.7, ls="--")
    ax.set_xticks(x, g.index, rotation=30, ha="right")
    ax.set_ylabel("% of images"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.13))
    tag(ax, "B", -0.14, 1.12)
    # (C) carrot detector: its own station's test images vs outside phone photos
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier
    sub = gb[1].subgridspec(2, 2, width_ratios=[0.42, 1], wspace=0.55, hspace=0.3)
    todo = pl.paths("carrot", "validation") + pl.paths("carrot", "test")
    used = set(json.loads((pl.CACHE / "head_carrot_train.json").read_text()))
    keep = [i for i, q in enumerate(todo) if q.parts[-4] == "test" and pl.uid(q) not in used]
    clf = XGBClassifier(); clf.load_model(pl.CACHE / "head_carrot.json")
    ps = clf.predict_proba(pl.features("carrot")["SAM object/bg + DINO + CLIP"][keep])[:, 1]
    ys = np.array([todo[i].parts[-3] != "good" for i in keep])
    ph = json.loads(PH.read_text())["photos"]
    pp, yp = np.array([q["p"] for q in ph]), np.array([q["label"] == "bad" for q in ph])
    _, st_img = first_unseen("carrot", "good")
    for r, (img, name) in enumerate(((pl.load_rgb(st_img), "station"),
                                     (pl.load_rgb(ROOT / ph[0]["path"]), "phone photo"))):
        ax = fig.add_subplot(sub[r, 0]); ax.imshow(img); ax.axis("off")
        ax.set_title(name, fontsize=5.6, pad=1.5)
        if r == 0:
            tag(ax, "C", -0.55, 1.2)
    ax = fig.add_subplot(sub[:, 1])
    rng = np.random.default_rng(0)
    groups = [(ps[~ys], "good"), (ps[ys], "defect."), (pp[~yp], "good"), (pp[yp], "defect.")]
    for k, (v, _) in enumerate(groups):
        c = CAM if k < 2 else "#b45b3e"
        ax.scatter(rng.uniform(-0.18, 0.18, len(v)) + k, v, s=4, color=c, alpha=0.6, lw=0)
    ax.set_xticks(range(4), [g[1] for g in groups], fontsize=5.6)
    ax.set_ylabel("defect probability"); ax.set_ylim(-0.03, 1.03)
    ax.axvline(1.5, color="#d8d6d0", lw=0.6, ls="--")
    ax.text(0.5, 1.1, f"station\nAUROC {100 * roc_auc_score(ys, ps):.1f}", ha="center", fontsize=5.6, clip_on=False)
    ax.text(2.5, 1.1, f"phone\nAUROC {json.loads(PH.read_text())['auroc']:.1f}", ha="center", fontsize=5.6,
            clip_on=False)
    fig.savefig(OUT / "fig_explain.pdf")
    plt.close(fig)


def figs() -> None:
    plt = _plt()
    for f in (fig_overview, fig_method, fig_datasets, fig_results, fig_operating, fig_explain):
        f(plt)
        print("ok", f.__name__, flush=True)


if __name__ == "__main__":
    {"examples": examples, "phone": phone, "figs": figs}[sys.argv[1]]()
