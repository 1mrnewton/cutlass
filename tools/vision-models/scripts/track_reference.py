"""Reference for the vision crate's NanoTrack V3.

Cuts a template (127 square) around a box in the first frame and a search
window (255 square) around the same place in the second, as the authors'
tracker cuts them, and keeps onnxruntime's backbone outputs for both and
the head's two outputs. Every tensor is stored channels last (height,
width, channels), the way the crate keeps maps; crops are BGR, 0 to 255.

usage: track_reference.py MODELS_DIR OUT.safetensors FIRST.png SECOND.png
"""
import pathlib
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from safetensors.numpy import save_file

models = pathlib.Path(sys.argv[1])
out = sys.argv[2]
first = cv2.imread(sys.argv[3])
second = cv2.imread(sys.argv[4])


def subwindow(image, centre, model_size, original_size, average):
    c = (original_size + 1) / 2
    xmin = np.floor(centre[0] - c + 0.5)
    ymin = np.floor(centre[1] - c + 0.5)
    xmax, ymax = xmin + original_size - 1, ymin + original_size - 1
    rows, cols, k = image.shape
    left, top = int(max(0.0, -xmin)), int(max(0.0, -ymin))
    right, bottom = int(max(0.0, xmax - cols + 1)), int(max(0.0, ymax - rows + 1))
    padded = np.zeros((rows + top + bottom, cols + left + right, k), np.uint8)
    padded[:, :] = average
    padded[top : top + rows, left : left + cols] = image
    patch = padded[int(ymin + top) : int(ymax + top + 1), int(xmin + left) : int(xmax + left + 1)]
    if model_size != original_size:
        patch = cv2.resize(patch, (model_size, model_size))
    return patch.astype(np.float32)


backbone = onnx.load(str(models / "nanotrack_backbone.onnx"))
for value in list(backbone.graph.input) + list(backbone.graph.output):
    for dim in value.type.tensor_type.shape.dim[2:]:
        dim.dim_param = "side"
backbone = ort.InferenceSession(backbone.SerializeToString(), providers=["CPUExecutionProvider"])
head = ort.InferenceSession(str(models / "nanotrack_head.onnx"), providers=["CPUExecutionProvider"])

# The walker in the middle of the frame, about 60 by 150 pixels.
rows, cols = first.shape[:2]
centre = np.array([cols / 2, rows / 2])
size = np.array([60.0, 150.0])
side = round(np.sqrt((size[0] + 0.5 * size.sum()) * (size[1] + 0.5 * size.sum())))
average = first.mean(axis=(0, 1))
z = subwindow(first, centre, 127, side, average)
x = subwindow(second, centre, 255, round(side * 255 / 127), average)


def nchw(hwc):
    return np.ascontiguousarray(hwc.transpose(2, 0, 1)[None])


def hwc(nchw_):
    return np.ascontiguousarray(nchw_[0].transpose(1, 2, 0))


zf = backbone.run(None, {"input": nchw(z)})[0]
xf = backbone.run(None, {"input": nchw(x)})[0]
cls, loc = head.run(None, {"input1": zf, "input2": xf})
save_file(
    {
        "z": z,
        "x": x,
        "zf": hwc(zf),
        "xf": hwc(xf),
        "cls": hwc(cls),
        "loc": hwc(loc),
    },
    out,
)
print(f"zf {zf.shape} xf {xf.shape} cls {cls.shape} loc {loc.shape}")
