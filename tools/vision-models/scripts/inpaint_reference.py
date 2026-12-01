"""Run MI-GAN 512 (Places2) under PyTorch on one made-up crop, and save
what the vision crate's inpaint test checks against.

    uv run --with torch --with numpy --with safetensors \
        python -I scripts/inpaint_reference.py WEIGHTS.pt OUT.safetensors

The model is written out here as Picsart AI Research's
`lib/model_zoo/migan_inference.py` defines it (MIT, code and weights), with
only what inference uses. Nothing from that repository runs, and the
weights load with `weights_only`.

Saved, channels last:
- `input`: 512 x 512 x 4, the model's own input (`mask - 0.5`, then the
  image in -1..1 times the mask; mask 1 known, 0 the hole).
- `output`: 512 x 512 x 3, the generator's answer in -1..1.
- `rgb` and `mask`: the bytes the input was made from, so the crate's
  own preparation is checked too.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from safetensors.numpy import save_file

SQRT2 = math.sqrt(2.0)


def act(x):
    return F.leaky_relu(x, 0.2).mul(SQRT2).clamp(-256.0, 256.0)


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.filter = nn.Conv2d(c, c, 4, stride=2, padding=1, groups=c, bias=False)

    def forward(self, x):
        return self.filter(x)


class Up(nn.Module):
    def __init__(self, c, res):
        super().__init__()
        self.register_buffer("filter_const", torch.zeros(1, 1, res, res))
        self.filter = nn.Conv2d(c, c, 4, groups=c, bias=False)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest") * self.filter_const
        return self.filter(F.pad(x, (2, 1, 2, 1)))


class Sep(nn.Module):
    def __init__(self, i, o, activation=True, res=None, noise=False, down=1, up=1):
        super().__init__()
        self.conv1 = nn.Conv2d(i, i, 3, padding=1, groups=i)
        self.conv2 = nn.Conv2d(i, o, 1, bias=False)
        self.downsample = Down(i) if down > 1 else None
        self.upsample = Up(o, res) if up > 1 else None
        self.use_noise = noise
        if noise:
            self.register_buffer("noise_const", torch.zeros(res, res))
            self.noise_strength = nn.Parameter(torch.zeros([]))
        self.activation = activation

    def forward(self, x):
        x = act(self.conv1(x))
        if self.downsample is not None:
            x = self.downsample(x)
        x = self.conv2(x)
        if self.upsample is not None:
            x = self.upsample(x)
        if self.use_noise:
            x = x + self.noise_const * self.noise_strength
        return act(x)


class EncBlock(nn.Module):
    def __init__(self, i, o, rgb=False, down=2):
        super().__init__()
        self.fromrgb = nn.Conv2d(4, i, 1) if rgb else None
        self.conv1 = Sep(i, i)
        self.conv2 = Sep(i, o, down=down)

    def forward(self, x, img):
        if self.fromrgb is not None:
            y = act(self.fromrgb(img))
            x = x + y if x is not None else y
        feat = self.conv1(x)
        return self.conv2(feat), feat


def channels(res):
    return min(32768 // res, 512)


class Encoder(nn.Module):
    def __init__(self, res=512):
        super().__init__()
        self.res = [2 ** i for i in range(int(math.log2(res)), 1, -1)]
        for n, (a, b) in enumerate(zip(self.res[:-1], self.res[1:])):
            setattr(self, f"b{a}", EncBlock(channels(a), channels(b), rgb=n == 0))
        self.b4 = EncBlock(channels(4), channels(4), down=1)

    def forward(self, img):
        x, feats = None, {}
        for r in self.res[:-1]:
            x, feats[r] = getattr(self, f"b{r}")(x, img)
        x, feats[4] = self.b4(x, img)
        return x, feats


class SynFirst(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = Sep(c, c)
        self.conv2 = Sep(c, c)
        self.torgb = nn.Conv2d(c, 3, 1)

    def forward(self, x, feat):
        x = self.conv2(self.conv1(x) + feat)
        return x, self.torgb(x)


class SynBlock(nn.Module):
    def __init__(self, i, o, res):
        super().__init__()
        self.conv1 = Sep(i, o, res=res, noise=True, up=2)
        self.conv2 = Sep(o, o, res=res, noise=True)
        self.torgb = nn.Conv2d(o, 3, 1)
        self.upsample = Up(3, res)

    def forward(self, x, feat, img):
        x = self.conv2(self.conv1(x) + feat)
        return x, self.upsample(img) + self.torgb(x)


class Synthesis(nn.Module):
    def __init__(self, res=512):
        super().__init__()
        self.res = [2 ** i for i in range(2, int(math.log2(res)) + 1)]
        self.b4 = SynFirst(channels(4))
        for a, b in zip(self.res[:-1], self.res[1:]):
            setattr(self, f"b{b}", SynBlock(channels(a), channels(b), b))

    def forward(self, x, feats):
        x, img = self.b4(x, feats[4])
        for r in self.res[1:]:
            x, img = getattr(self, f"b{r}")(x, feats[r], img)
        return img


class Generator(nn.Module):
    def __init__(self, res=512):
        super().__init__()
        self.synthesis = Synthesis(res)
        self.encoder = Encoder(res)

    def forward(self, x):
        x, feats = self.encoder(x)
        return self.synthesis(x, feats)


def pattern(side):
    y, x = np.mgrid[0:side, 0:side].astype(np.int64)
    chans = [(x * (3 + c) + y * (7 - c) + (x * y) % (11 + c)) % 256 for c in range(3)]
    return np.stack(chans, axis=-1).astype(np.uint8)


weights, out = Path(sys.argv[1]), Path(sys.argv[2])
state = torch.load(weights, map_location="cpu", weights_only=True)
model = Generator(512)
model.load_state_dict(state, strict=True)
model.eval()

side = 512
rgb = pattern(side)
mask = np.full((side, side), 255, np.uint8)
mask[180:330, 200:300] = 0
mask[60:90, 400:470] = 0

image = torch.from_numpy(rgb.astype(np.float32) * 2 / 255 - 1).permute(2, 0, 1)[None]
known = torch.from_numpy(mask.astype(np.float32) / 255)[None, None]
x = torch.cat([known - 0.5, image * known], dim=1)
with torch.no_grad():
    y = model(x)

save_file(
    {
        "rgb": rgb,
        "mask": mask,
        "input": x[0].permute(1, 2, 0).contiguous().numpy(),
        "output": y[0].permute(1, 2, 0).contiguous().numpy(),
    },
    str(out),
)
print("names:", len(state), "output range", float(y.min()), float(y.max()))
