"""Step 2b: features of pretrained models (frozen) for every labelled seat-minute, plain and mirrored ->
output/reachnet/feat_<model>.npz. Then heads.py trains small models over time on them, in seconds.

    python experiments/reachnet/features.py mbv3|dino|s3d
mbv3 = MobileNetV3-L (ImageNet), dino = DINOv2 ViT-S/14, s3d = S3D (video, Kinetics-400 human actions)."""
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as fn

import extract
from common import CLIPS, OUT, ROOT, cfg_of, truth
from lane_counter import zones
from main import load_config

GRID = (3, 5)                             # keeps where things are: average over 3 x 5 cells of the crop
MEAN, STD = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
SMEAN, SSTD = torch.tensor([.43216, .394666, .37645]).view(1, 3, 1, 1), torch.tensor([.22803, .22145, .216989]).view(1, 3, 1, 1)


def crops(size):
    """-> {window index: T,H,W,3 RGB}, the same moments as train.load()"""
    extract.CH, extract.CW = size
    W, out = truth(), {}
    for c in CLIPS:
        cfg = cfg_of(c)
        cap = cv2.VideoCapture(str(ROOT / cfg["video_source"]))
        w, h = int(cap.get(3)), int(cap.get(4))
        st, _ = load_config(ROOT / "configs" / f"stations_config_{c}.json", w, h)
        z = dict(zip([s.id for s in st], zones(cfg, st, w, h)[1]))
        d = np.load(OUT / f"{c}.npz")
        t = d["t"]
        idx = [i for i, x in enumerate(W) if x["clip"] == c]
        want = {int(round(v * cap.get(5))): v for v in t}
        for i in idx:
            out[i] = []
        for f in range(max(want) + 1):
            if not cap.grab():
                break
            if f in want:
                use = [i for i in idx if W[i]["from"] - 6 <= want[f] <= W[i]["to"] + 6]
                if use:
                    im = cap.retrieve()[1][:, :, ::-1].copy()
                    for i in use:
                        out[i].append(extract.seat_crop(im, z[W[i]["seat"]], h))
    return {i: np.stack(v) for i, v in out.items()}


def make(name):
    import torchvision.models as tm
    if name == "mbv3":
        m = tm.mobilenet_v3_large(weights="IMAGENET1K_V2").features[:13].eval()      # stride 16, 112 channels
        return (96, 160), lambda x: m((x - MEAN) / STD)
    if name == "dino":
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval()
        return (98, 168), lambda x: m.get_intermediate_layers((x - MEAN) / STD, n=1, reshape=True)[0]
    if name == "s3d":
        m = tm.video.s3d(weights="KINETICS400_V1").features[:12].eval()

        def run(x):                                          # whole stretch at once, each crop twice (= 20 per s)
            x = ((x - SMEAN) / SSTD).repeat_interleave(2, 0).transpose(0, 1)[None]
            y = m(x)[0].transpose(0, 1)                       # T', C, h, w
            y = fn.adaptive_avg_pool2d(y, GRID)
            q = y.flatten(1).T[None]
            q = fn.interpolate(q, size=x.shape[2] // 2, mode="linear", align_corners=False)[0].T
            return q.reshape(-1, *y.shape[1:])
        return (96, 160), run
    raise SystemExit(name)


def main(name):
    torch.set_num_threads(2)
    size, run = make(name)
    C, t0, out = crops(size), time.time(), {}
    print(name, "crops ready", len(C), flush=True)
    n = 144 if name == "s3d" else 48
    with torch.inference_mode():
        for i, c in C.items():
            for flip in (0, 1):
                x = torch.from_numpy(np.ascontiguousarray(c[:, :, ::-1] if flip else c)).permute(0, 3, 1, 2).float() / 255
                fs = []
                for a in range(0, len(x), n):
                    if name == "s3d":                         # overlap, so chunk ends have context
                        lo, hi = max(0, a - 16), min(len(x), a + n + 16)
                        fs.append(run(x[lo:hi])[a - lo:a - lo + n])
                    else:
                        fs.append(fn.adaptive_avg_pool2d(run(x[a:a + n]), GRID))
                out[f"{i}_{flip}"] = torch.cat(fs).flatten(1).half().numpy()
            if i % 6 == 0:
                print(name, i, out[f"{i}_0"].shape, f"{time.time() - t0:.0f} s", flush=True)
    np.savez(OUT / f"feat_{name}.npz", **out)
    print(name, "done", f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
