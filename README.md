# micro-whisper

A small PyTorch implementation of [Whisper](https://github.com/openai/whisper)
for learning how speech becomes text. The model uses OpenAI's pretrained
multilingual `tiny` weights and vocabulary. All inference code lives in this directory.

## Run

Install FFmpeg (on macOS, `brew install ffmpeg`), then run with Python 3.12.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt

# Make a short example on macOS, or use your own WAV, MP3, or FLAC.
say -o /tmp/hello.aiff "Hello world. This is a simple test of speech recognition."
python -m micro_whisper /tmp/hello.aiff --trace
```

English is the default. For Chinese, use `python -m micro_whisper memo.wav --chinese`
or `--language zh`. Both modes transcribe speech in the selected language.

The first run with the multilingual model downloads about 76 MB into `~/.cache/micro-whisper/`.
Later runs work offline. Omit `--trace` to print only the transcript.

```text
log-Mel (1, 80, 3000) -> encoder (1, 1500, 384)
18435  b' Hello'
 2159  b' World'
   11  b','
...
Hello world, this is a simple test of speech recognition.
```

## Website

[Open Micro Whisper](https://whisper.lzwjava.com/) or start it locally after setup.

```sh
python -m uvicorn micro_whisper.server:app --port 10500
```

Open <http://127.0.0.1:10500/> and drop an MP3, M4A, AAC or WAV. On an iPhone,
share a Voice Memo to Files, then tap **Choose audio** and select it. The page
then asks for the spoken language (**English** or **中文**); press **Transcribe**.
Keep the page open until transcription finishes. Edit, copy, or download the result.

[The web server](micro_whisper/server.py) accepts one recording at a time
(up to 10 minutes and 32 MB). It deletes the temporary file after decoding.
It sends a JSON line for each 30-second window to [the page](micro_whisper/web/index.html).
A word split across windows may be lost. Anyone with the URL can submit audio.
There is no account or transcript history.

```sh
curl -N --data-binary @memo.m4a http://127.0.0.1:10500/transcribe
curl -N --data-binary @chinese.wav 'http://127.0.0.1:10500/transcribe?language=zh'
```

The [Supervisor configs](deploy/) run the CPU service on loopback and a
dedicated Cloudflare tunnel. The tunnel token lives outside the project.
The hostname has its own Cloudflare Worker route to bypass the blog wildcard.

## Read the code in one pass

Start with `transcribe()` in [transcribe.py](micro_whisper/transcribe.py).
Follow one clip through these steps.

1. **Waveform to features** — [audio.py](micro_whisper/audio.py) asks FFmpeg
   for mono audio at 16 kHz and pads it to 30 seconds. A Fourier transform
   measures power in 25 ms windows spaced 10 ms apart. Overlapping triangular
   filters combine frequencies into 80 bands. Taking the logarithm gives
   3,000 frames of log-Mel features.
2. **Features to audio memory** — In [model.py](micro_whisper/model.py),
   the second convolution halves the frame count. Four encoder blocks let
   each of the 1,500 positions attend to the whole recording. Each position
   now holds 384 numbers.
3. **Audio memory to next token** — The decoder starts with four tokens for the
   transcript start, spoken language, transcription task and no timestamps. Causal self-attention reads the
   text so far. Cross-attention uses text as queries and the encoder output
   as keys and values. Look at the two calls to `Attention` in `Block.forward`
   to see how the source changes.
4. **Tokens to text** — `generate()` picks the highest-scoring allowed token
   and appends it to the prefix until the end marker or 224 generated tokens.
   [assets.py](micro_whisper/assets.py) loads the mapping from IDs to bytes.
   A token can contain part of a UTF-8 character, so we join bytes before
   decoding them.

Try changing the first-token rule in `next_token()` and rerunning the trace.
Run `python -m unittest -v` to check the log floor, causal mask and token rules.

## Scope

The CLI handles one English or Chinese clip of up to 30 seconds on CPU. The encoder runs once.
The decoder recomputes the full prefix at every step to keep the loop easy
to follow. There is no KV cache, beam search, timestamp prediction, or
context carried between windows. Noisy or quiet clips can produce invented text.
