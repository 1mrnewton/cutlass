# Kokoro reference

`hello.json` and `hello.f32` are what the official Kokoro code gave for the
phonemes `həlˈO wˈɜɹld.` with the voice `af_heart` at speed 1.0. The `.f32`
file holds 37,800 little-endian float samples at 24 kHz. The `.json` file
holds the token ids, the token lengths, and the pitch (`f0`) and loudness
(`n`) curves.

The reference was made with:

- `model.py`, `modules.py`, `istftnet.py` and `custom_stft.py` from
  github.com/hexgrad/kokoro at commit dfb907a (Apache-2.0);
- `kokoro-v1_0.pth`, `config.json` and `voices/af_heart.pt` from
  huggingface.co/hexgrad/Kokoro-82M at revision f3ff357 (Apache-2.0);
- Python 3.12 and torch 2.9.1 on the CPU, with the default complex STFT
  (`disable_complex=False`).

`torch.rand` and `torch.randn_like` were replaced with zeros before the model
was imported. That removes the vocoder's two random sources: the harmonic
source's starting phases and its noise. `Noise::Off` does the same on our
side. The input was `[0, ids…, 0]`, with the style row `pack[len(phonemes) - 1]`.

The samples cannot match one for one, because the vocoder amplifies the
arbitrary phase of near-zero STFT bins in breathy and silent stretches. The
official code's two STFT paths differ from each other by 0.69 spectral
convergence on this input. So the test compares spectra; see `parity.rs`.
