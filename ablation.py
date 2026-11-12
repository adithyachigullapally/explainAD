"""Ablation (paper Sec. VI): which changes to the camera-mode inputs of the SegAD head help on MVTec 3D-AD.

Every arm uses SAM object/background segments, the same SegAD head, the same 10 seeds and splits; arms were fixed
before any number was seen, each run once, all reported.
  WRN50                         PatchCore on WideResNet-50, full image at 256 px             (82.4)
  WRN50, crop                   same, on a crop around the SAM object (original resolution)
  WRN50 + DINO                  + PatchCore on DINO ViT-B/8                                    (85.2)
  WRN50 + DINO, crop            both on the crop
  WRN50 + DINO, 384 px          both at 384 px input
  WRN50 + DINO + CLIP           + PatchCore on CLIP ViT-B/16 = camera mode                     (87.5)
  WRN50 + DINO + CLIP, 384 px   all three at 384 px input

Needs `python pipeline.py fit` first (it writes the 256 px WRN50 / DINO / CLIP maps and the SAM part maps).

    python ablation.py fit    # SAM on the train images, crop boxes, the crop and 384 px map streams (GPU, resumable)
    python ablation.py eval   # results/report_ablation.txt, results/per_seed_ablation.csv (CPU)
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

import pipeline as P
from explainad import parts
from explainad.features import segment_stats
from explainad.patchcore import ClipCore, DinoCore, PatchCore

SIZE, CACHE, HI = P.SIZE, P.CACHE, 384
MARGIN, MIN_SIDE = 1.15, 32   # crop box: square, side x 1.15, at least 32 px (256-px coords)
NO_CROP_BELOW = 0.04          # classes whose mean object share is below this keep the full image (tire, 2 %)


# ---------------------------------------------------------------- crop around the SAM object
def crop_box(obj: np.ndarray) -> tuple[int, int, int, int]:
    """Square box (256-px coords) around the largest connected object component."""
    lab, n = ndimage.label(obj)
    if n == 0:
        return 0, 0, SIZE, SIZE
    ys, xs = np.nonzero(lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    side = int(round(min(max(max(np.ptp(ys), np.ptp(xs)) + 1, MIN_SIDE) * MARGIN, SIZE)))
    x0 = int(np.clip(round((xs.min() + xs.max()) / 2 - side / 2), 0, SIZE - side))
    y0 = int(np.clip(round((ys.min() + ys.max()) / 2 - side / 2), 0, SIZE - side))
    return x0, y0, x0 + side, y0 + side


def load_crop(p, box) -> np.ndarray:
    """Crop from the original-resolution image (that is where the extra detail comes from), resized to 256 px."""
    im = Image.open(p).convert("RGB")
    sx, sy = im.size[0] / SIZE, im.size[1] / SIZE
    x0, y0, x1, y1 = box
    return np.asarray(im.crop((x0 * sx, y0 * sy, x1 * sx, y1 * sy)).resize((SIZE, SIZE), Image.BILINEAR))


def load_size(p, size: int) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BILINEAR))


def crop_seg(seg: np.ndarray, box) -> np.ndarray:
    return np.asarray(Image.fromarray(seg.astype(np.uint8)).crop(box).resize((SIZE, SIZE), Image.NEAREST))


def boxes(cls: str) -> dict[str, np.ndarray]:
    """Crop boxes for the train and the validation+test images; full image for classes with a tiny object."""
    f = CACHE / f"boxes_{cls}.npz"
    if f.exists():
        return dict(np.load(f))
    bg = P.bg_cluster(cls)
    out = {}
    for k, seg_f in (("train", f"segs_train_{cls}.npy"), ("todo", f"segs_{cls}.npy")):
        obj = np.load(CACHE / seg_f) != bg
        out[k] = np.array([crop_box(o) for o in obj])
    if (np.load(CACHE / f"segs_{cls}.npy") != bg).mean() < NO_CROP_BELOW:
        out = {k: np.tile([0, 0, SIZE, SIZE], (len(v), 1)) for k, v in out.items()}
    np.savez(f, **out)
    return out


# ---------------------------------------------------------------- fit / eval
def fit(cls: str) -> None:
    train, todo = P.paths(cls, "train"), P.paths(cls, "validation") + P.paths(cls, "test")
    seg_f = CACHE / f"segs_train_{cls}.npy"
    if not seg_f.exists():   # SAM part maps of the train images, for their crop boxes
        km = joblib.load(CACHE / f"parts_{cls}.joblib")
        segs = np.stack([parts.part_map(r, P._masks(r), km) for r in map(P.load_rgb, train)]).astype(np.uint8)
        np.save(seg_f, segs)
    b = boxes(cls)
    crop = lambda ps, bx: [load_crop(p, x) for p, x in zip(ps, bx)]   # noqa: E731
    hi = lambda ps, _: [load_size(p, HI) for p in ps]                 # noqa: E731
    # (cache name, detector, image loader, batch); every map comes back at 256 px so the SAM masks line up
    streams = (("wrn_zoom", PatchCore, crop, 4), ("dino_zoom", DinoCore, crop, 4),
               ("wrn_384", PatchCore, hi, 2), ("dino_384", DinoCore, hi, 2), ("clip_384", ClipCore, hi, 2))
    for name, Det, load, bs in streams:
        f = CACHE / f"maps_{name}_{cls}.npy"
        if f.exists():
            continue
        det = Det(seed=0).fit(load(train, b["train"]), batch=bs)
        maps = [m for i in range(0, len(todo), bs)
                for m in det.score(np.stack(load(todo[i:i + bs], b["todo"][i:i + bs])), batch=bs)]
        np.save(f, np.stack(maps).astype(np.float16))
        del det
        torch.cuda.empty_cache()
        print(f"[{name}] {cls}: scored {len(todo)}", flush=True)


def features(cls: str) -> dict[str, np.ndarray]:
    """SegAD features (object/background statistics) of every arm, for the validation+test images."""
    segs = np.load(CACHE / f"segs_{cls}.npy")
    bg, bx = P.bg_cluster(cls), boxes(cls)["todo"]
    obj = (segs != bg).astype(np.int32)
    obj_crop = np.stack([crop_seg(s, x) != bg for s, x in zip(segs, bx)]).astype(np.int32)

    def stats(name: str, o: np.ndarray) -> np.ndarray:
        maps = np.load(CACHE / (f"maps_{name}_{cls}.npy" if name else f"maps_{cls}.npy")).astype(np.float32)
        return np.stack([segment_stats(m, s, 2) for m, s in zip(maps, o)])

    wrn, dino, clip = stats("", obj), stats("dino_full", obj), stats("clip_256", obj)
    wrn_c, wrn_hi, dino_hi = stats("wrn_zoom", obj_crop), stats("wrn_384", obj), stats("dino_384", obj)
    return {"WRN50": wrn,
            "WRN50, crop": wrn_c,
            "WRN50 + DINO": np.hstack([wrn, dino]),
            "WRN50 + DINO, crop": np.hstack([wrn_c, stats("dino_zoom", obj_crop)]),
            "WRN50 + DINO, 384 px": np.hstack([wrn_hi, dino_hi]),
            "WRN50 + DINO + CLIP": np.hstack([wrn, dino, clip]),
            "WRN50 + DINO + CLIP, 384 px": np.hstack([wrn_hi, dino_hi, stats("clip_384", obj)])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fit", "eval"])
    ap.add_argument("--classes", nargs="+", default=P.CLASSES)
    a = ap.parse_args()
    if a.stage == "fit":
        for c in a.classes:
            fit(c)
    else:
        P.report(a.classes, features, name="report_ablation")


if __name__ == "__main__":
    # self-check of the crop box: square, covers the object, ignores a stray speck
    o = np.zeros((SIZE, SIZE), bool); o[100:120, 40:200] = True; o[5, 5] = True
    x0, y0, x1, y1 = crop_box(o)
    assert x1 - x0 == y1 - y0 and x0 <= 40 and x1 >= 200 and y0 <= 100 and y1 >= 120, (x0, y0, x1, y1)
    assert x0 > 5 or y0 > 5, "speck must not enlarge the box"
    assert crop_box(np.zeros((SIZE, SIZE), bool)) == (0, 0, SIZE, SIZE)
    main()
