"""Wrist detection with YOLO11-Pose on OpenVINO, on the iGPU when there is one, several frames in flight."""
import queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

L_WRIST, R_WRIST, L_ELBOW, R_ELBOW = 9, 10, 7, 8          # COCO keypoint indices


class PosePool:
    """The model expects upright people, but the top row is upside down in this camera view.
    So the top strip is rotated 180 deg and stacked on the bottom strip: still ONE inference per frame.

    Two people standing shoulder to shoulder tend to be detected as one person with one arm of each.
    `splits` (pose_splits in the config) pulls such a pair apart in the network input: an empty piece of floor
    ("remove") is taken out, the left person moves into it, and a grey gap opens before the right person."""

    def __init__(self, model_dir, stations, w, h, conf=.12, iou=.6, devices=None, splits=(), strips=None):
        import openvino as ov
        core = ov.Core()
        xml = next(Path(model_dir).glob("*.xml"))
        if not devices:
            # One device only: GPU and CPU round differently, so mixing them makes counts vary from run to run.
            # It also leaves the CPU free for decoding, OCR and encoding.
            devices = {"GPU": 2} if "GPU" in core.available_devices else {"CPU": 1}
        self.free, self.names = queue.Queue(), []
        for dev, n in devices.items():
            hint = "THROUGHPUT" if dev == "GPU" else "LATENCY"
            m = core.compile_model(xml, dev, {"PERFORMANCE_HINT": hint})
            for _ in range(n):
                self.free.put(m.create_infer_request())
                self.names.append(dev)
        self.in_h, self.in_w = (int(x) for x in m.input(0).shape[2:])
        self.size = len(self.names)
        self.pool = ThreadPoolExecutor(self.size)
        self.st, self.w, self.conf, self.iou = stations, w, conf, iou
        strips = strips or {"top": (.23, .62), "bot": (.53, .92)}        # image rows (0-1) holding each row of people
        self.t0, self.t1 = (int(v * h) for v in strips["top"])
        self.b0, self.b1 = (int(v * h) for v in strips["bot"])
        self.splits = {}                         # is top row -> pixels (gap start, gap end, left part ends, right part starts, right limit)
        for s in splits:
            self.splits[s["row"] == "top"] = [round(v * w) for v in (*s["remove"], *s["cut"], s.get("right_limit", 1))]

    def submit(self, frame):
        return self.pool.submit(self.run, frame)

    def close(self):
        self.pool.shutdown(cancel_futures=True)

    def prepare(self, frame):
        """-> (network input, scale, pad x, pad y)"""
        top, bot = self.pull_apart(frame[self.t0:self.t1], True), self.pull_apart(frame[self.b0:self.b1], False)
        img = np.vstack([cv2.rotate(top, cv2.ROTATE_180), bot])
        h, w = img.shape[:2]
        r = min(self.in_h / h, self.in_w / w)
        nw, nh = round(w * r), round(h * r)
        px, py = round((self.in_w - nw) / 2 - .1), round((self.in_h - nh) / 2 - .1)
        box = np.full((self.in_h, self.in_w, 3), 114, np.uint8)
        box[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return cv2.dnn.blobFromImage(box, 1 / 255., swapRB=True), r, px, py

    def pull_apart(self, strip, top):
        if top not in self.splits:
            return strip
        c0, c1, left_end, right_start, limit = self.splits[top]
        out = np.full_like(strip, 114)
        out[:, :c0] = strip[:, :c0]
        out[:, c0:c0 + left_end - c1] = strip[:, c1:left_end]
        out[:, right_start:limit] = strip[:, right_start:limit]
        return out

    def run(self, frame):
        """-> (n_stations, 2 wrists, [x, y, conf]) in full-frame pixels, NaN when unseen."""
        x, r, px, py = self.prepare(frame)
        req = self.free.get()
        try:
            req.infer({0: x})
            y = req.get_output_tensor(0).data[0].T.copy()        # (anchors, 4 box + 1 score + 17 * 3)
        finally:
            self.free.put(req)
        return self.assign(self.people(y, r, px, py))

    def people(self, y, r, px, py):
        y = y[y[:, 4] > self.conf]
        if len(y):
            b = y[:, :4].copy()
            b[:, :2] -= b[:, 2:] / 2
            y = y[np.asarray(cv2.dnn.NMSBoxes(b.tolist(), y[:, 4].tolist(), self.conf, self.iou), int).ravel()]
        ctr = (y[:, :2] - (px, py)) / r
        kpt = y[:, 5:].reshape(len(y), (y.shape[1] - 5) // 3, 3)[:, [L_WRIST, R_WRIST, L_ELBOW, R_ELBOW]].copy()
        kpt[..., :2] = (kpt[..., :2] - (px, py)) / r
        return ctr, kpt

    def assign(self, found):
        out = np.full((len(self.st), 2, 6), np.nan, np.float32)   # per hand: wrist x, y, conf, elbow x, y, conf
        ctr, kpt = found
        split = self.t1 - self.t0
        top = ctr[:, 1] < split
        for p in (ctr, kpt):                     # composite -> full-frame coordinates (in place)
            p[top, ..., 0] = self.w - 1 - p[top, ..., 0]
            p[top, ..., 1] = self.t1 - 1 - p[top, ..., 1]
            p[~top, ..., 1] += self.b0 - split
        for row, (c0, c1, left_end, _, _) in self.splits.items():       # move the shifted person back
            m = (top == row) & (ctr[:, 0] > c0 - 40) & (ctr[:, 0] < c0 + left_end - c1 + 20)
            ctr[m, 0] += c1 - c0
            kpt[m, :, 0] += c1 - c0
        pairs = []                               # greedy one-to-one person <-> station matching
        for k, (x, y) in enumerate(ctr):
            for i, s in enumerate(self.st):
                if s.top == top[k] and s.box[0] <= x <= s.box[2] and s.box[1] <= y <= s.box[3]:
                    pairs.append((abs(x - s.cx), k, i))
        used_k, used_i = set(), set()
        for _, k, i in sorted(pairs):
            if k in used_k or i in used_i:
                continue
            used_k.add(k)
            used_i.add(i)
            for j in range(2):
                if kpt[k, j, 2] >= .3:
                    out[i, j, :3] = kpt[k, j]
                    if kpt[k, j + 2, 2] >= .3:
                        out[i, j, 3:] = kpt[k, j + 2]
        return out
