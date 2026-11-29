"""Run PP-HumanSeg v2 Lite under Paddle itself on one frame, and save what
the vision crate's humanseg test checks burn against.

    uv run --python 3.12 --with paddlepaddle==3.2.0 --with numpy \
        --with safetensors --with setuptools \
        python -I scripts/humanseg_reference.py INFERENCE_MODEL_DIR OUT.safetensors

The reference is PaddleSeg's own exported inference program, run by
Paddle's predictor with its graph rewrites off, so it runs the operators
as exported. It is not an ONNX conversion: paddle2onnx replaces the
context module's adaptive pooling with a fixed average pool, which is not
the same sum at most sizes. The program takes any input size. (Paddle
2.6 crashes on its first computation on macOS 27; 3.2 does not.)

The frame is 256 by 448, a size the model reads as is (each side a whole
number of 32 pixels, the short side 256), so the crate's resize is not part
of the comparison. It is drawn here: a person standing, head, shoulders,
arms and legs, in front of a wall and a floor. It is normalized as the
crate does, so both read the same input. What is saved is the share of
each pixel kept, the softmax's person channel.
"""
import sys
from pathlib import Path

import numpy as np
from paddle import inference
from safetensors.numpy import save_file

model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
w, h = 256, 448

y, x = np.mgrid[0:h, 0:w].astype(np.float32)
rgb = np.zeros((h, w, 3), np.float32)
# A wall of soft vertical stripes over a darker floor.
rgb[:] = (0.6 + 0.08 * np.sin(x / 7.0))[..., None] * np.array([0.8, 0.78, 0.7])
rgb[y > 380] = [0.35, 0.3, 0.25]
skin = np.array([0.85, 0.65, 0.52])
# Legs in dark trousers, feet on the floor.
for lx in (112, 144):
    rgb[(np.abs(x - lx) < 13) & (y > 260) & (y < 415)] = [0.15, 0.17, 0.25]
    rgb[(np.abs(x - lx - 4) < 16) & (y >= 415) & (y < 428)] = [0.08, 0.06, 0.05]
# A torso in a shirt, narrower at the waist.
half = 30 + (y - 120) * 0.08
torso = (np.abs(x - 128) < half) & (y > 120) & (y <= 265)
rgb[torso] = [0.7, 0.2, 0.18]
# Arms hanging beside it, hands at the end.
for side in (-1, 1):
    ax = 128 + side * (48 + (y - 125) * 0.05)
    rgb[(np.abs(x - ax) < 10) & (y > 125) & (y < 250)] = [0.7, 0.2, 0.18]
    rgb[((x - ax) / 9) ** 2 + ((y - 258) / 12) ** 2 < 1] = skin
# A neck, a head, and hair over its top.
rgb[(np.abs(x - 128) < 9) & (y > 95) & (y <= 122)] = skin
head = ((x - 128) / 23) ** 2 + ((y - 75) / 29) ** 2 < 1
rgb[head] = skin * np.clip(0.8 + (128 - x) / 200, 0, 1)[..., None][head]
rgb[head & (y < 62)] = [0.15, 0.1, 0.07]
for ex in (119, 137):
    rgb[((x - ex) / 3) ** 2 + ((y - 75) / 2) ** 2 < 1] = [0.1, 0.1, 0.1]
pixels = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)

normed = (pixels.astype(np.float32) / 255.0 - 0.5) / 0.5
tensor = np.ascontiguousarray(normed.transpose(2, 0, 1)[None])

config = inference.Config(str(model_dir / "model.pdmodel"), str(model_dir / "model.pdiparams"))
config.disable_gpu()
config.switch_ir_optim(False)
predictor = inference.create_predictor(config)
(name,) = predictor.get_input_names()
feed = predictor.get_input_handle(name)
feed.reshape(tensor.shape)
feed.copy_from_cpu(tensor)
predictor.run()
probs = predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()
assert probs.shape == (1, 2, h, w), probs.shape
matte = np.ascontiguousarray(probs[0, 1].astype(np.float32))

out.parent.mkdir(parents=True, exist_ok=True)
save_file({"rgb": pixels, "matte": matte}, str(out))
print(f"{out}: {pixels.shape}, matte {matte.shape} from {matte.min():.3f} to "
      f"{matte.max():.3f}, {np.mean(matte > 0.5):.3f} kept")
