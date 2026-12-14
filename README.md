# wordbeat

Word-level timestamps from narration audio, for animation sync.

`wordbeat` runs a Parakeet speech-recognition model (via
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)) over a voiceover WAV
file and writes every spoken word with its start time:

```json
[
 {"word": "your", "start": 0.0},
 {"word": "phone", "start": 0.4},
 {"word": "steals", "start": 1.04},
 {"word": "your", "start": 1.6},
 {"word": "attention", "start": 1.84}
]
```

## Why

Explainer videos live or die on beat sync: the visual must move on the exact
word that names it — on "steals", the arm grabs the orb; on "2010", the date
stamp lands. Guessing those timings by ear is slow and drifts. wordbeat
measures them from the recorded voiceover itself, so an animation pipeline
(Remotion, Manim, ffmpeg, anything frame-based) can trigger each beat on its
keyword frame: `frame = round(start * fps)`.

It was built for a real faceless-documentary production pipeline and is used
to time every shot of those films.

## Install

```bash
pip install sherpa-onnx numpy
```

Download a Parakeet transducer model for sherpa-onnx, e.g.
`sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8`, from the
[sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases).
The model directory must contain `encoder.int8.onnx`, `decoder.int8.onnx`,
`joiner.int8.onnx`, and `tokens.txt`.

## Usage

The voiceover must be 16 kHz mono 16-bit WAV. Convert anything else first:

```bash
ffmpeg -i voice.mp3 -ar 16000 -ac 1 voice16k.wav
```

Then:

```bash
python3 wordbeat.py voice16k.wav --model-dir ./parakeet-model -o words.json
```

Optionally pass the script to sanity-check recognition quality:

```bash
python3 wordbeat.py voice16k.wav --model-dir ./parakeet-model \
    --script script.txt -o words.json
# transcript: Almost every passenger jet flies on an engine from GE, ...
# 70 words -> words.json
# script coverage: 66/72 words (91.7%)
```

Coverage below ~90% usually means the audio is noisy, the wrong file, or the
narration does not match the script. Number words ("ten") recognized as
digits ("10") count as misses, so a few percent of undercount is normal.

## Output

`words.json` is a list of `{"word", "start"}` objects, `start` in seconds
from the beginning of the audio, words lowercased, in spoken order.

## Example

[`examples/words.json`](examples/words.json) is real measured output from a
28-second explainer voiceover ("Almost every passenger jet flies on an
engine from GE, Rolls-Royce, or Pratt & Whitney..."): 70 words with start
times, used to sync that film's animation beats to the narration.

## Limitations

- English narration is what this is tested on; accuracy follows the model.
- Timestamps are token-level estimates from the transducer — good to about
  a frame or two at 30 fps, which is what beat sync needs, but they are not
  sample-exact forced alignment.
- One speaker, reasonably clean audio. Music under the voice hurts accuracy;
  run it on the dry voiceover before mixing.

## License

MIT — see [LICENSE](LICENSE).
