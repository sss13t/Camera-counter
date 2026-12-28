"""Draft "arm" outlines for datasets/arms/images (see make_arm_frames.py), saved as X-AnyLabeling / labelme JSON
next to each image, so they can be checked and fixed in X-AnyLabeling (label_arms.bat).

    python autolabel_arms.py [--only NAME ...] [--overwrite]     # needs tools/models/sam2.1_b.pt (ultralytics)
    python autolabel_arms.py --review                            # -> datasets/arms/review/NN.jpg contact sheets

How: gloves (light blue) and sleeves (mint green) are found by colour above the lane only (the belt's blue looks
like a glove); a glove whose tip is near the outer lane gives SAM 2.1 three points (glove tip, glove, sleeve) and
SAM outlines the arm, into the lane too. An outline is kept if the hand reaches the lane. Images whose JSON says
"checked": true in "flags" are never overwritten (fixed by hand).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DS = ROOT / "datasets" / "arms"
NEAR = 1.           # glove tip within this share of the frame height of the lane: a candidate (1 = every arm)
REACH_PX = 2         # with REACH_N > 0: outline must reach this far into the lane band (px) ...
REACH_N = 0          # ... with at least this many pixels (0 = every arm is labelled; the counter decides reach)


def lane_in_crop(row, meta, cfg, h=632):
    y0, y1 = cfg["lanes"][row]
    return int(y0 * h) - int(meta["crop_y0"]), int(y1 * h) - int(meta["crop_y0"])


def candidates(im, row, lane, h=632):
    """-> [(tip, glove centre, sleeve point)] for gloves near the lane"""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    H, S, V = (hsv[..., i].astype(int) for i in range(3))
    glove = (H >= 95) & (H <= 110) & (S >= 110) & (V >= 115)      # 135849 is hazier: darker gloves, sleeves
    sleeve = (H >= 68) & (H <= 98) & (S >= 45) & (S <= 140) & (V >= 95)
    ly0, ly1 = lane
    band = np.zeros(glove.shape, bool)                 # the lane (+2 px) and everything past it is left out: the
    if row == "top":                                   # belt's blue looks like a glove; workers sit on one side
        band[max(0, ly0 - 2):] = True
    else:
        band[:ly1 + 2] = True
    glove &= ~band
    sleeve &= ~band
    arm = cv2.morphologyEx((glove | sleeve).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(arm)
    near = NEAR * h
    out = []
    for c in range(1, n):
        if stats[c, cv2.CC_STAT_AREA] < 60:
            continue
        comp = lab == c
        gy, gx = np.nonzero(comp & glove)
        sy, sx = np.nonzero(comp & sleeve)
        if len(gy) < 15:
            continue
        # a component can hold both hands of one worker: take each glove blob of it separately, and give each
        # pixel of the component to the glove it is closest to along the component (both sleeves, split)
        gl = np.zeros(glove.shape, np.uint8)
        gl[gy, gx] = 1
        m, glab, gst, _ = cv2.connectedComponentsWithStats(gl)
        keep = [g for g in range(1, m) if gst[g, cv2.CC_STAT_AREA] >= 15]
        part = split(comp, [glab == g for g in keep])
        for g, pm in zip(keep, part):
            yy, xx = np.nonzero(glab == g)
            i = int(np.argmax(yy)) if row == "top" else int(np.argmin(yy))
            tip = (int(xx[i]), int(yy[i]))
            dist = ly0 - tip[1] if row == "top" else tip[1] - ly1
            if dist > near:
                continue                               # hand still at the box: not reaching
            cen = (int(xx.mean()), int(yy.mean()))
            d = np.hypot(sx - cen[0], sy - cen[1])     # sleeve of this hand: sleeve pixels 12..45 px from it
            ok = (d > 12) & (d < 45)
            sl = None
            if ok.sum() >= 5:                          # (a helper in a white coat has no green sleeve)
                j = np.nonzero(ok)[0][np.argmin(np.abs(d[ok] - 28))]
                sl = (int(sx[j]), int(sy[j]))
            out.append((tip, cen, sl, pm))
    return out


def split(comp, seeds):
    """grow each seed inside comp one pixel ring at a time; a pixel goes to the seed that reaches it first"""
    if len(seeds) == 1:
        return [comp.copy()]
    lab = np.zeros(comp.shape, np.int16)
    for i, s in enumerate(seeds, 1):
        lab[s & comp] = i
    k = np.ones((3, 3), np.uint8)
    while True:
        free = comp & (lab == 0)
        if not free.any():
            break
        grown = False
        new = lab.copy()
        for i in range(1, len(seeds) + 1):
            d = cv2.dilate((lab == i).astype(np.uint8), k).astype(bool) & free & (new == 0)
            if d.any():
                new[d], grown = i, True
        lab = new
        if not grown:
            break
    return [lab == i for i in range(1, len(seeds) + 1)]


def body_points(im, row):
    """negative points for SAM: each yellow cap's centre and the back of the coat behind it (away from the
    lane; the shoulders are left alone, the arm should reach up to them)"""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    cap = cv2.inRange(hsv, (22, 120, 150), (40, 255, 255))
    n, _, st, cen = cv2.connectedComponentsWithStats(cap)
    pts = []
    for c in range(1, n):
        if st[c, cv2.CC_STAT_AREA] < 150:
            continue
        x, y = cen[c]
        r = .5 * max(st[c, cv2.CC_STAT_WIDTH], st[c, cv2.CC_STAT_HEIGHT])
        for dx, dy in ((0, 0), (0, -1.3 if row == "top" else 1.3)):
            px, py = int(x + dx * r), int(y + dy * r)
            if 0 <= px < im.shape[1] and 0 <= py < im.shape[0]:
                pts.append((px, py))
    return pts


def outline(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.2, True)[:, 0]
    return [[float(x), float(y)] for x, y in c]


def label_image(sam, path, meta, cfg):
    im = cv2.imread(str(path))
    row = meta["row"]
    lane = lane_in_crop(row, meta, cfg)
    cands = candidates(im, row, lane)
    shapes = []
    if cands:
        # SAM outlines the glove (into the lane, where colour fails); the colour part gives the sleeve
        r = sam(str(path), points=[[list(t), list(c)] for t, c, _, _ in cands], labels=[[1, 1]] * len(cands),
                verbose=False)[0]
        masks = r.masks.data.cpu().numpy().astype(bool) if r.masks is not None else []
        ly0, ly1 = lane
        k5 = np.ones((5, 5), np.uint8)
        for (t, c, _, part), gm in zip(cands, masks):
            if gm.sum() > 3000:
                gm = np.zeros_like(gm)                 # SAM took the belt: keep the colour part only
            mk = cv2.morphologyEx((gm | part).astype(np.uint8), cv2.MORPH_CLOSE, k5)
            n, lab, st, _ = cv2.connectedComponentsWithStats(mk)
            if n < 2:
                continue
            mk = lab == lab[t[1], t[0]] if lab[t[1], t[0]] else lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            into = mk[ly0 + REACH_PX:ly1] if row == "top" else mk[ly0:ly1 - REACH_PX]
            if (REACH_N and into.sum() < REACH_N) or mk.sum() < 80:
                continue                               # the hand does not reach the lane
            if any((mk & s).sum() > .6 * min(mk.sum(), s.sum()) for s in [sh["_m"] for sh in shapes]):
                continue                               # same arm twice
            shapes.append(dict(label="arm", points=outline(mk), group_id=None, description="auto", difficult=False,
                               shape_type="polygon", flags={}, attributes={}, _m=mk))
    for s in shapes:
        s.pop("_m")
    return dict(version="4.3.5", flags={"checked": False}, shapes=shapes, imagePath=path.name, imageData=None,
                imageHeight=im.shape[0], imageWidth=im.shape[1])


def review(per_sheet=10):
    (DS / "review").mkdir(exist_ok=True)
    files = sorted((DS / "images").glob("*.jpg"))
    sheet = 0
    for i in range(0, len(files), per_sheet):
        tiles = []
        for f in files[i:i + per_sheet]:
            im = cv2.imread(str(f))
            js = f.with_suffix(".json")
            shapes = json.loads(js.read_text(encoding="utf-8"))["shapes"] if js.exists() else []
            ov = im.copy()
            for k, s in enumerate(shapes):
                p = np.array(s["points"], np.int32)
                cv2.fillPoly(ov, [p], (255, 0, 255))
            im = cv2.addWeighted(ov, .45, im, .55, 0)
            for k, s in enumerate(shapes):
                p = np.array(s["points"], np.int32)
                cv2.polylines(im, [p], True, (255, 0, 255), 1)
            cv2.rectangle(im, (0, 0), (330, 16), (0, 0, 0), -1)
            cv2.putText(im, f"{i // per_sheet:02d}.{files.index(f) - i} {f.stem}  arms={len(shapes)}", (3, 12), 0, .42,
                        (255, 255, 255), 1)
            tiles.append(im)
        w = max(t.shape[1] for t in tiles)
        img = np.vstack([np.pad(t, ((0, 4), (0, w - t.shape[1]), (0, 0))) for t in tiles])
        cv2.imwrite(str(DS / "review" / f"{sheet:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        sheet += 1
    print(f"{sheet} sheets -> {DS / 'review'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--review", action="store_true")
    a = ap.parse_args()
    if a.review:
        return review()
    from ultralytics import SAM
    sam = SAM(str(ROOT / "tools" / "models" / "sam2.1_b.pt"))
    metas = {r["file"]: r for r in csv.DictReader(open(DS / "frames.csv", encoding="utf-8"))}
    cfgs = {}
    done = 0
    for name, meta in metas.items():
        if a.only and not any(o in name for o in a.only):
            continue
        path, js = DS / "images" / name, DS / "images" / (Path(name).stem + ".json")
        if js.exists():
            old = json.loads(js.read_text(encoding="utf-8"))
            if old.get("flags", {}).get("checked") or not a.overwrite:
                continue
        clip = meta["clip"]
        if clip not in cfgs:
            cfgs[clip] = json.loads((ROOT / "configs" / f"stations_config_{clip}.json").read_text(encoding="utf-8"))
        res = label_image(sam, path, meta, cfgs[clip])
        js.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        done += 1
        print(f"{done} {name}: {len(res['shapes'])} arms", flush=True)


if __name__ == "__main__":
    main()
