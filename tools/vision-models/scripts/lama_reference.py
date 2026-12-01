"""Run big-lama's generator under PyTorch on one made-up picture, and save
what the vision crate's LaMa test checks against.

    uv run --with torch --with numpy --with safetensors \
        python -I scripts/lama_reference.py GENERATOR.safetensors OUT.safetensors

GENERATOR.safetensors is the generator's weights as the vision crate's
`write_the_generator_weights` test writes them from big-lama's checkpoint
(read without running anything in it). The model is written out here as
advimman/lama's `saicinpainting/training/modules/ffc.py` defines it
(Apache-2.0) for big-lama's config: ngf 64, three ways down, 18 blocks,
0.75 of a block's channels global, no LFU, a sigmoid at the end. Nothing
from that repository runs.

Saved, channels last:
- `input`: H x W x 4, the picture with the hole zeroed (0..1), then the
  hole (1 in it).
- `output`: H x W x 3, the generator's answer, 0..1.
- `down`: after the way down, H/8 x W/8 x 512.
- `block0`: after the first residual block.
"""
import sys

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file
from safetensors.numpy import save_file


class FourierUnit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv_layer = nn.Conv2d(2 * c, 2 * c, 1, bias=False)
        self.bn = nn.BatchNorm2d(2 * c)
        self.relu = nn.ReLU()

    def forward(self, x):
        b = x.shape[0]
        f = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
        f = torch.stack((f.real, f.imag), dim=-1).permute(0, 1, 4, 2, 3).contiguous()
        f = f.view((b, -1) + f.size()[3:])
        f = self.relu(self.bn(self.conv_layer(f)))
        f = f.view((b, -1, 2) + f.size()[2:]).permute(0, 1, 3, 4, 2).contiguous()
        f = torch.complex(f[..., 0], f[..., 1])
        return torch.fft.irfftn(f, s=x.shape[-2:], dim=(-2, -1), norm="ortho")


class Spectral(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(cin, cout // 2, 1, bias=False), nn.BatchNorm2d(cout // 2), nn.ReLU()
        )
        self.fu = FourierUnit(cout // 2)
        self.conv2 = nn.Conv2d(cout // 2, cout, 1, bias=False)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class FFC(nn.Module):
    def __init__(self, cin, cout, k, gin, gout, stride=1, padding=0):
        super().__init__()
        in_g, out_g = int(cin * gin), int(cout * gout)
        in_l, out_l = cin - in_g, cout - out_g
        self.gout = gout
        conv = lambda i, o: nn.Conv2d(i, o, k, stride, padding, bias=False, padding_mode="reflect")
        self.convl2l = conv(in_l, out_l) if in_l and out_l else None
        self.convl2g = conv(in_l, out_g) if in_l and out_g else None
        self.convg2l = conv(in_g, out_l) if in_g and out_l else None
        self.convg2g = Spectral(in_g, out_g) if in_g and out_g else None

    def forward(self, x):
        xl, xg = x if isinstance(x, tuple) else (x, 0)
        out_l, out_g = 0, 0
        if self.gout != 1:
            out_l = self.convl2l(xl) + (self.convg2l(xg) if self.convg2l else 0)
        if self.gout != 0:
            out_g = self.convl2g(xl) + (self.convg2g(xg) if self.convg2g else 0)
        return out_l, out_g


class FFCBnAct(nn.Module):
    def __init__(self, cin, cout, k, gin, gout, stride=1, padding=0):
        super().__init__()
        self.ffc = FFC(cin, cout, k, gin, gout, stride, padding)
        g = int(cout * gout)
        self.bn_l = nn.BatchNorm2d(cout - g) if gout != 1 else nn.Identity()
        self.bn_g = nn.BatchNorm2d(g) if gout != 0 else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        xl, xg = self.ffc(x)
        xl = self.relu(self.bn_l(xl)) if torch.is_tensor(xl) else xl
        xg = self.relu(self.bn_g(xg)) if torch.is_tensor(xg) else xg
        return xl, xg


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = FFCBnAct(512, 512, 3, 0.75, 0.75, padding=1)
        self.conv2 = FFCBnAct(512, 512, 3, 0.75, 0.75, padding=1)

    def forward(self, x):
        xl, xg = x
        yl, yg = self.conv2(self.conv1((xl, xg)))
        return xl + yl, xg + yg


class Concat(nn.Module):
    def forward(self, x):
        return torch.cat(x, dim=1)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), FFCBnAct(4, 64, 7, 0, 0)]
        layers += [
            FFCBnAct(64, 128, 3, 0, 0, 2, 1),
            FFCBnAct(128, 256, 3, 0, 0, 2, 1),
            FFCBnAct(256, 512, 3, 0, 0.75, 2, 1),
        ]
        layers += [Block() for _ in range(18)]
        layers += [Concat()]
        for i, o in [(512, 256), (256, 128), (128, 64)]:
            layers += [
                nn.ConvTranspose2d(i, o, 3, 2, 1, output_padding=1),
                nn.BatchNorm2d(o),
                nn.ReLU(),
            ]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Sigmoid()]
        self.model = nn.Sequential(*layers)


def main():
    weights, out = sys.argv[1], sys.argv[2]
    net = Generator().eval()
    missing, unexpected = net.load_state_dict(load_file(weights), strict=False)
    missing = [m for m in missing if not m.endswith("num_batches_tracked")]
    assert not missing and not unexpected, (missing, unexpected)

    h, w = 128, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb = np.stack(
        [
            0.5 + 0.4 * np.sin(xx / 7.0) * np.cos(yy / 11.0),
            0.5 + 0.3 * np.cos((xx + yy) / 9.0),
            (xx / w) * 0.6 + 0.2,
        ],
        axis=-1,
    ).astype(np.float32)
    hole = ((xx - 70) ** 2 / 30**2 + (yy - 60) ** 2 / 40**2 < 1).astype(np.float32)
    x = np.concatenate([rgb * (1 - hole[..., None]), hole[..., None]], axis=-1)

    t = torch.from_numpy(x).permute(2, 0, 1)[None]
    keep = {}
    with torch.no_grad():
        y = t
        for i, layer in enumerate(net.model):
            y = layer(y)
            if i == 4:
                keep["down"] = torch.cat(y, dim=1)
            if i == 5:
                keep["block0"] = torch.cat(y, dim=1)
    last = lambda v: v[0].permute(1, 2, 0).contiguous().numpy()
    save_file(
        {
            "input": x,
            "output": last(y),
            "down": last(keep["down"]),
            "block0": last(keep["block0"]),
        },
        out,
    )


if __name__ == "__main__":
    main()
