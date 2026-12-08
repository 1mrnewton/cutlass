# cutlass-voice

Text to speech on the device: an English front end (CMUdict and the g2p_en
spelling network) and the Kokoro-82M voice model on Cutlass's own engine
(`cutlass-ml`). Nothing is bundled; `catalog` pins every file the first use
downloads, and `make` is the job every shell runs.

## Memory

Measured on a Mac, release build, 8 Dec 2026:

- The model's file is 327 MB. Loaded, it holds about 1.08 GB, 3.3 times the
  file.
- Loading peaks at 1.13 GB.
- Saying a piece takes about 30 MB more for each second of sound: a short
  line peaks near 1.2 GB, one 13 second sentence at 1.5 GB, and pieces of
  half a minute at 1.9 GB.

What is done about it today:

- On phones (iOS and Android builds) a text is said one sentence a pass
  (`Pieces::for_this_device`), so a long text never needs more than its
  longest sentence.
- A phone that reports under 5 GB of memory, which is every phone sold with
  less than 6 GB, is told it does not have enough (`memory::phone_refusal`)
  and is not offered the download.
- The phones let the model go after each job and when the panel closes.

The next step is the engine side: bring the loaded size down from 3.3 times
the file toward the file's own size (find what the loaders in `kokoro` and
`cutlass-ml` keep twice), then lower the phones' memory line to match what
is measured on real phones. None of the figures above were measured on a
phone.
