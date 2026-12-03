"""Write the small checkpoints cutlass-ml's weight reader is tested on.

    uv run --no-project --with torch --with numpy --with safetensors \
        python -I scripts/weights_fixtures.py ../../crates/ml/tests/weights

Each fixture `NAME.pth` (or `.safetensors`) comes with `NAME.expect`: one
line per float tensor the reader must find, as

    name<TAB>dim,dim,...<TAB>value value ...

with every value as the float32 the reader must produce (half and bf16
values widened exactly). Integer and bool tensors are not listed: the
reader skips them. The random values come from a fixed seed, so running
this again writes the same values.
"""
import argparse
import collections
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
torch.manual_seed(7)


def flat(prefix, value, found):
    """The float tensors in `value`, keys joined with '.'."""
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            found[prefix] = value
    elif isinstance(value, dict):
        for key, item in value.items():
            flat(f"{prefix}.{key}" if prefix else str(key), item, found)
    elif isinstance(value, (list, tuple)):
        for key, item in enumerate(value):
            flat(f"{prefix}.{key}" if prefix else str(key), item, found)


def expect(name, value):
    found = {}
    flat("", value, found)
    with open(out / f"{name}.expect", "w") as f:
        for key, tensor in found.items():
            shape = ",".join(str(d) for d in tensor.shape)
            values = " ".join(repr(v) for v in tensor.detach().float().flatten().tolist())
            f.write(f"{key}\t{shape}\t{values}\n")


def save(name, value, **kwargs):
    torch.save(value, out / f"{name}.pth", **kwargs)
    expect(name, value)


# A real module's state dict: a convolution and a batch norm, whose
# num_batches_tracked is an integer buffer.
model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
model.train()
model(torch.randn(2, 3, 5, 5))
save("zip", model.state_dict())

# The same in the format before torch 1.6, with a half tensor and a view
# that starts partway into its storage.
legacy = model.state_dict()
legacy["half"] = torch.randn(3, 2).half()
legacy["view"] = torch.randn(10)[3:7]
save("legacy", legacy, _use_new_zipfile_serialization=False)

# Real-ESRGAN's layout: the weights one level down.
save("nested", {"params": collections.OrderedDict(
    [("body.0.weight", torch.randn(2, 1, 3, 3)), ("body.0.bias", torch.randn(2))])})

# Half, bf16 and double, and views laid out out of order: a transpose and
# a slice with an offset, both of one storage; and a scalar.
base = torch.arange(20, dtype=torch.float32).reshape(4, 5) / 8
save("dtypes", {
    "half": torch.randn(2, 3).half(),
    "bf16": torch.randn(3, 2).bfloat16(),
    "double": torch.randn(4, dtype=torch.float64),
    "transposed": base.t(),
    "slice": base[1:3, 2:5],
    "scalar": torch.tensor(1.5),
    "ints": torch.arange(6),
    "flags": torch.tensor([True, False]),
})


class Config:
    """A hyper-parameter object the reader cannot know."""

    def __init__(self):
        self.width = 32
        self.name = "small"


# A Lightning-style checkpoint, in pickle protocol 4 so the newer opcodes
# (frames, short strings, memoize, stack globals, sets) are read too.
lightning = {
    "epoch": 3,
    "global_step": 1200,
    "pytorch-lightning_version": "2.4.0",
    "state_dict": collections.OrderedDict(
        [("net.weight", torch.randn(3, 2)), ("net.bias", torch.randn(3))]),
    "optimizer_states": [{"state": {0: {"step": torch.tensor(5.0),
                                        "exp_avg": torch.randn(3)}},
                          "param_groups": [{"lr": 0.001, "betas": (0.9, 0.999),
                                            "amsgrad": False, "params": [0, 1]}]}],
    "hyper_parameters": {"config": Config(), "args": argparse.Namespace(depth=4),
                         "tags": {"a", "b"}, "frozen": frozenset([1]), "big": 2**70,
                         "blob": b"\x00\x01", "none": None, "rate": -0.5},
}
save("lightning", lightning, pickle_protocol=4)

# safetensors: the float types, and integer and bool ones to skip.
tensors = {
    "f32": torch.randn(2, 3),
    "f16": torch.randn(4).half(),
    "bf16": torch.randn(2, 2).bfloat16(),
    "f64": torch.randn(3, dtype=torch.float64),
    "i64": torch.arange(4),
    "mask": torch.tensor([True, False, True]),
    "scalar": torch.tensor(2.25),
}
save_file(tensors, out / "tensors.safetensors", metadata={"format": "pt"})
expect("tensors", tensors)
