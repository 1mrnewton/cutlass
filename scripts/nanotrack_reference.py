#!/usr/bin/env python3
"""NanoTrack V3 as its authors run it, for measuring and as the oracle a port
is checked against.

The two ONNX files (backbone and head) come from HonglinChu/SiamTrackers
(Apache-2.0); the tracking steps follow its nanotrack/tracker/nano_tracker.py
and base_tracker.py: a 127 square template and a 255 square search window
cut around the target with context, padded with the first frame's mean
colour, raw BGR 0-255 into the backbone, a 15 by 15 map of scores and box
distances out of the head, then a scale and aspect penalty, a cosine
window, and a smoothed size.

Needs numpy, onnx, onnxruntime and opencv-python-headless (not the app's
dependencies; a scratch venv will do). Writes, for each sequence, one line
per frame `x,y,w,h` in frame pixels, the first frame's line the starting
box, for the vot example's --boxes to score:

    python scripts/nanotrack_reference.py MODELS DATA OUT [--only a,b]
"""

import argparse
import pathlib
import time

import cv2
import numpy as np
import onnx
import onnxruntime

EXEMPLAR = 127
INSTANCE = 255
OUTPUT = 15
STRIDE = 16
CONTEXT = 0.5
PENALTY_K = 0.138
WINDOW_INFLUENCE = 0.455
LR = 0.348


def subwindow(image, centre, model_size, original_size, average):
    size = original_size
    c = (original_size + 1) / 2
    xmin = np.floor(centre[0] - c + 0.5)
    xmax = xmin + size - 1
    ymin = np.floor(centre[1] - c + 0.5)
    ymax = ymin + size - 1
    rows, cols, k = image.shape
    left = int(max(0.0, -xmin))
    top = int(max(0.0, -ymin))
    right = int(max(0.0, xmax - cols + 1))
    bottom = int(max(0.0, ymax - rows + 1))
    xmin, xmax, ymin, ymax = xmin + left, xmax + left, ymin + top, ymax + top
    if any([top, bottom, left, right]):
        padded = np.zeros((rows + top + bottom, cols + left + right, k), np.uint8)
        padded[top : top + rows, left : left + cols, :] = image
        if top:
            padded[0:top, left : left + cols, :] = average
        if bottom:
            padded[rows + top :, left : left + cols, :] = average
        if left:
            padded[:, 0:left, :] = average
        if right:
            padded[:, cols + left :, :] = average
        patch = padded[int(ymin) : int(ymax + 1), int(xmin) : int(xmax + 1), :]
    else:
        patch = image[int(ymin) : int(ymax + 1), int(xmin) : int(xmax + 1), :]
    if model_size != original_size:
        patch = cv2.resize(patch, (model_size, model_size))
    return patch.transpose(2, 0, 1)[np.newaxis].astype(np.float32)


class NanoTrack:
    def __init__(self, models: pathlib.Path):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        # The file fixes its input at 255 a side; the network is all
        # convolutions, and the 127 template reads through it the same way,
        # so the sides are left free.
        backbone = onnx.load(str(models / "nanotrack_backbone.onnx"))
        for value in list(backbone.graph.input) + list(backbone.graph.output):
            for dim in value.type.tensor_type.shape.dim[2:]:
                dim.dim_param = "side"
        self.backbone = onnxruntime.InferenceSession(
            backbone.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )
        self.head = onnxruntime.InferenceSession(
            str(models / "nanotrack_head.onnx"), options, providers=["CPUExecutionProvider"]
        )
        hanning = np.hanning(OUTPUT)
        self.window = np.outer(hanning, hanning).flatten()
        origin = -(OUTPUT // 2) * STRIDE
        steps = [origin + STRIDE * d for d in range(OUTPUT)]
        x, y = np.meshgrid(steps, steps)
        self.points = np.stack([x.flatten(), y.flatten()], 1).astype(np.float32)

    def features(self, crop):
        return self.backbone.run(None, {"input": crop})[0]

    def init(self, image, box):
        x, y, w, h = box
        self.centre = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
        self.size = np.array([w, h], dtype=np.float64)
        wz = self.size[0] + CONTEXT * self.size.sum()
        hz = self.size[1] + CONTEXT * self.size.sum()
        sz = round(np.sqrt(wz * hz))
        self.average = np.mean(image, axis=(0, 1))
        self.template = self.features(subwindow(image, self.centre, EXEMPLAR, sz, self.average))

    def track(self, image):
        wz = self.size[0] + CONTEXT * self.size.sum()
        hz = self.size[1] + CONTEXT * self.size.sum()
        sz = np.sqrt(wz * hz)
        scale = EXEMPLAR / sz
        sx = sz * (INSTANCE / EXEMPLAR)
        crop = subwindow(image, self.centre, INSTANCE, round(sx), self.average)
        cls, loc = self.head.run(None, {"input1": self.template, "input2": self.features(crop)})

        logits = cls.transpose(1, 2, 3, 0).reshape(2, -1).T
        logits = logits - logits.max(1, keepdims=True)
        score = (np.exp(logits) / np.exp(logits).sum(1, keepdims=True))[:, 1]

        delta = loc.transpose(1, 2, 3, 0).reshape(4, -1).astype(np.float64)
        x1 = self.points[:, 0] - delta[0]
        y1 = self.points[:, 1] - delta[1]
        x2 = self.points[:, 0] + delta[2]
        y2 = self.points[:, 1] + delta[3]
        box = np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])

        def change(r):
            return np.maximum(r, 1.0 / r)

        def size_of(w, h):
            pad = (w + h) * 0.5
            return np.sqrt((w + pad) * (h + pad))

        s_c = change(size_of(box[2], box[3]) / size_of(self.size[0] * scale, self.size[1] * scale))
        r_c = change((self.size[0] / self.size[1]) / (box[2] / box[3]))
        penalty = np.exp(-(r_c * s_c - 1) * PENALTY_K)
        pscore = penalty * score
        pscore = pscore * (1 - WINDOW_INFLUENCE) + self.window * WINDOW_INFLUENCE
        best = int(np.argmax(pscore))
        found = box[:, best] / scale
        lr = penalty[best] * score[best] * LR
        cx = found[0] + self.centre[0]
        cy = found[1] + self.centre[1]
        width = self.size[0] * (1 - lr) + found[2] * lr
        height = self.size[1] * (1 - lr) + found[3] * lr
        rows, cols = image.shape[:2]
        cx = max(0, min(cx, cols))
        cy = max(0, min(cy, rows))
        width = max(10, min(width, cols))
        height = max(10, min(height, rows))
        self.centre = np.array([cx, cy])
        self.size = np.array([width, height])
        return [cx - width / 2, cy - height / 2, width, height], float(score[best])


def upright(line: str):
    values = [float(v) for v in line.replace("\t", ",").replace(" ", ",").split(",") if v]
    if len(values) == 4:
        return values
    xs, ys = values[0::2], values[1::2]
    return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=pathlib.Path)
    parser.add_argument("data", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--only", default="")
    args = parser.parse_args()
    data = args.data.expanduser()
    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    names = [n for n in (data / "list.txt").read_text().split() if n]
    if args.only:
        wanted = set(args.only.split(","))
        names = [n for n in names if n in wanted]
    tracker = NanoTrack(args.models.expanduser())
    spent, frames = 0.0, 0
    for name in names:
        folder = data / name
        truth = (folder / "groundtruth.txt").read_text().splitlines()
        images = sorted((folder / "color").glob("*.jpg"))[: len(truth)]
        lines = []
        for k, path in enumerate(images):
            image = cv2.imread(str(path))
            clock = time.perf_counter()
            if k == 0:
                box = upright(truth[0])
                tracker.init(image, box)
            else:
                box, _ = tracker.track(image)
            spent += time.perf_counter() - clock
            frames += 1
            lines.append(",".join(f"{v:.3f}" for v in box))
        (out / f"{name}.txt").write_text("\n".join(lines) + "\n")
        print(f"{name}: {len(images)} frames", flush=True)
    print(f"{spent * 1000 / max(frames, 1):.2f} ms a frame, one thread", flush=True)


if __name__ == "__main__":
    main()
