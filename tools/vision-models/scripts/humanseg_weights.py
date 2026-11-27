"""Read PP-HumanSeg v2 Lite's weights out of PaddleSeg's training
checkpoint and save them as safetensors, named as the vision crate's
humanseg module names them.

    uv run --python 3.12 --with paddlepaddle==3.2.0 --with numpy \
        --with safetensors --with setuptools \
        python -I scripts/humanseg_weights.py model.pdparams OUT.safetensors

The checkpoint is a dict of named arrays, MobileSeg's own names from
PaddleSeg: a MobileNetV3 large backbone, then the PP-LiteSeg style head.
The names change in four ways: Paddle's batch-norm statistics `_mean` and
`_variance` become PyTorch's `running_mean` and `running_var`, so the
crate's converter reads them as it reads every other model; the leading
underscores of `_conv` and `_batch_norm` go; the misspelt `piontwise_conv`
becomes `pointwise`; and the pooling step of each context stage, which
has no weights, leaves its index out. The three extra segmentation heads
used only in training are dropped. Weights stay in Paddle's layout, which
is PyTorch's.
"""
import re
import sys
from pathlib import Path

import numpy as np
import paddle
from safetensors.numpy import save_file

src, out = Path(sys.argv[1]), Path(sys.argv[2])
state = paddle.load(str(src))


def rename(key):
    key = re.sub(r"^ppseg_head\.cm\.stages\.(\d+)\.1\.", r"head.cm.stages.\1.", key)
    key = key.replace("ppseg_head.", "head.")
    key = key.replace("seg_heads.0.", "out.")
    key = key.replace("._conv.", ".conv.").replace("._batch_norm.", ".bn.")
    key = key.replace(".piontwise_conv.", ".pointwise.")
    key = key.replace(".depthwise_conv.", ".depthwise.")
    key = key.replace("._mean", ".running_mean").replace("._variance", ".running_var")
    return key


tensors = {}
for key, value in state.items():
    if re.match(r"^seg_heads\.[1-9]", key):
        continue
    name = rename(key)
    if name in tensors:
        sys.exit(f"{key} and another weight are both named {name}")
    tensors[name] = np.ascontiguousarray(np.asarray(value, np.float32))

# The architecture the crate builds, checked against what was read: the
# fifteen backbone blocks, four attention fusions, and the two classes.
blocks = {int(m.group(1)) for k in tensors if (m := re.match(r"backbone\.blocks\.(\d+)\.", k))}
assert blocks == set(range(15)), blocks
arms = {int(m.group(1)) for k in tensors if (m := re.match(r"head\.arm_list\.(\d+)\.", k))}
assert arms == set(range(4)), arms
assert tensors["out.conv_out.weight"].shape == (2, 16, 1, 1)
assert tensors["backbone.conv.conv.weight"].shape == (16, 3, 3, 3)

out.parent.mkdir(parents=True, exist_ok=True)
save_file(tensors, str(out))
count = sum(v.size for v in tensors.values())
print(f"{out}: {len(tensors)} tensors, {count} weights")
