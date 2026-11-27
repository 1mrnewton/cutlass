"""Read PP-HumanSeg v2 Lite's weights out of PaddleSeg's training
checkpoint and save them as safetensors, named as the vision crate's
humanseg module names them.

    python3 -I scripts/humanseg_weights.py model.pdparams OUT.safetensors

It needs nothing but Python's standard library, so every machine that
packages the app can run it. The checkpoint is a pickle of a dict of
numpy arrays; it is read with an unpickler that builds nothing but those
arrays' shapes, types and bytes, and refuses anything else, so a damaged
or swapped file cannot run code. (The packaging scripts also check the
archive's hash first.)

The names are MobileSeg's own from PaddleSeg: a MobileNetV3 large
backbone, then the PP-LiteSeg style head. They change in four ways:
Paddle's batch-norm statistics `_mean` and `_variance` become PyTorch's
`running_mean` and `running_var`, so the crate's converter reads them as
it reads every other model; the leading underscores of `_conv` and
`_batch_norm` go; the misspelt `piontwise_conv` becomes `pointwise`; and
the pooling step of each context stage, which has no weights, leaves its
index out. The three extra segmentation heads used only in training are
dropped. Weights stay in Paddle's layout, which is PyTorch's.
"""
import json
import math
import pickle
import re
import struct
import sys
from pathlib import Path


class Dtype:
    """A numpy dtype as pickled: its name, then its byte order."""

    def __init__(self, name, *_):
        self.name = name
        self.order = "|"

    def __setstate__(self, state):
        self.order = state[1]


class Array:
    """A numpy array as pickled: its shape, dtype and bytes."""

    def __init__(self, *_):
        self.shape = None

    def __setstate__(self, state):
        _, shape, dtype, fortran, data = state
        if fortran:
            sys.exit("a weight is stored column-major, which is not expected")
        self.shape, self.dtype, self.data = tuple(shape), dtype, data


def reconstruct(cls, *_):
    if cls is not Array:
        sys.exit(f"unexpected type in the checkpoint: {cls}")
    return Array()


class Reader(pickle.Unpickler):
    ALLOWED = {
        ("numpy", "ndarray"): Array,
        ("numpy", "dtype"): Dtype,
        ("numpy.core.multiarray", "_reconstruct"): reconstruct,
        ("numpy._core.multiarray", "_reconstruct"): reconstruct,
    }

    def find_class(self, module, name):
        found = self.ALLOWED.get((module, name))
        if found is None:
            sys.exit(f"the checkpoint asks for {module}.{name}, which is not a weight")
        return found


def rename(key):
    key = re.sub(r"^ppseg_head\.cm\.stages\.(\d+)\.1\.", r"head.cm.stages.\1.", key)
    key = key.replace("ppseg_head.", "head.")
    key = key.replace("seg_heads.0.", "out.")
    key = key.replace("._conv.", ".conv.").replace("._batch_norm.", ".bn.")
    key = key.replace(".piontwise_conv.", ".pointwise.")
    key = key.replace(".depthwise_conv.", ".depthwise.")
    key = key.replace("._mean", ".running_mean").replace("._variance", ".running_var")
    return key


def save_safetensors(tensors, path):
    """The safetensors format: a little-endian length, a JSON header, the
    bytes."""
    header, offset = {}, 0
    for name in sorted(tensors):
        shape, data = tensors[name]
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as file:
        file.write(struct.pack("<Q", len(text)))
        file.write(text)
        for name in sorted(tensors):
            file.write(tensors[name][1])


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    with open(src, "rb") as file:
        state = Reader(file).load()
    tensors = {}
    for key, value in state.items():
        if not isinstance(value, Array):
            continue  # Paddle's own bookkeeping, such as its name table.
        if re.match(r"^seg_heads\.[1-9]", key):
            continue
        if value.dtype.name != "f4" or value.dtype.order not in "<|=":
            sys.exit(f"{key} is {value.dtype.order}{value.dtype.name}, not little-endian float32")
        if len(value.data) != 4 * math.prod(value.shape):
            sys.exit(f"{key} holds {len(value.data)} bytes for shape {value.shape}")
        name = rename(key)
        if name in tensors:
            sys.exit(f"{key} and another weight are both named {name}")
        tensors[name] = (value.shape, bytes(value.data))

    # The architecture the crate builds, checked against what was read: the
    # fifteen backbone blocks, four attention fusions, and the two classes.
    blocks = {int(m.group(1)) for k in tensors if (m := re.match(r"backbone\.blocks\.(\d+)\.", k))}
    assert blocks == set(range(15)), blocks
    arms = {int(m.group(1)) for k in tensors if (m := re.match(r"head\.arm_list\.(\d+)\.", k))}
    assert arms == set(range(4)), arms
    assert tensors["out.conv_out.weight"][0] == (2, 16, 1, 1)
    assert tensors["backbone.conv.conv.weight"][0] == (16, 3, 3, 3)

    out.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors(tensors, out)
    count = sum(math.prod(shape) for shape, _ in tensors.values())
    print(f"{out}: {len(tensors)} tensors, {count} weights")


if __name__ == "__main__":
    main()
