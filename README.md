# grpc-asr

gRPC ASR collector (whisper.cpp) for audio and video, projecting transcripts
into the gRParse Document data plane.

A standalone C++ gRPC server embedding whisper.cpp. Media streams in over a
bidirectional `Transcribe` RPC; timed transcript segments stream back as the
decoder commits them, so transcription starts while the upload is still in
flight for both in-process audio (WAV, MP3, FLAC) and streamable containers
demuxed over an ffmpeg pipe (Ogg, Matroska/WebM, fast-start MP4/MOV, AMR,
MPEG-PS/TS, raw ADTS AAC). Seekable-only containers (trailing-`moov` MP4, AVI,
ASF/WMA/WMV) and keyframe extraction use a single-copy anonymous memfd
(diskless), with optional keyframe stills emitted alongside the transcript.

```mermaid
sequenceDiagram
    participant C as Client
    participant S as grpc-asr server
    participant F as ffmpeg (pipe:0 or sealed memfd)
    participant W as whisper.cpp
    C->>S: TranscribeOptions, then MediaChunk stream
    S->>F: stream pipe:0 live (or demux sealed memfd)
    F-->>S: 16 kHz PCM
    S->>W: whisper_full over stall-aware PCM windows
    S-->>C: MediaInfo
    W-->>S: committed segments
    S-->>C: PartialSegment / FinalSegment
    S-->>C: Keyframe PNGs (optional)
    S-->>C: Document (with emit_document)
    S-->>C: TranscriptComplete
```

## Unified media streaming

This repository is the canonical maintained service, incorporating the former
`whisper-grpc` prototype. Both duplicate projects are now archived. One `grpc-asr-server` registers the existing `AsrService` and the
additive `MediaService` and `SpeechWorkerService` contracts on port 50055.
Existing ASR protobuf messages remain unchanged.

The media API supports incremental direct and allowlisted HTTP input, original
source bytes with checksums, native encoded packets and audio, stream UUIDs,
explicit open/finish accounting, filtered subscriptions and bounded hydration.
An empty subscription UUID list follows all streams on this server, including
future streams. There is no durable replay store. Native FFmpeg calls process
streamable containers without request files or subprocesses. The existing
collector API retains its Document projection, keyframes and seekable-video
compatibility path.

Whisper processing borrows the existing CPU/CUDA/OpenVINO model pool. The two
APIs share loaded weights and concurrency limits. The media-to-worker call uses
an in-process gRPC channel by default; `GRPC_ASR_WORKER_TARGET=host:port`
selects a separately deployed worker using the same typed contract. `GRPC_ASR_STREAM_MODEL`
selects a loaded model for the window worker (defaults to the first loaded model).
`GRPC_ASR_STREAM_BACKEND=parakeet` instead selects the native Parakeet
adapter, with weights at `GRPC_ASR_PARAKEET_MODEL_PATH`; the existing collector
API continues to serve its configured Whisper models. Parakeet supports
transcription, not translation or language hints. It runs where the Whisper
pool runs: on the CPU under `GRPC_ASR_BACKEND=cpu`, and on the same CUDA
device under `cuda`, where startup runs one second of silence through it and
fails unless every compute node of its encoder, predictor and joint graphs
ran on the device (`grpc-asr placement: <id> (Parakeet) full graph on
CUDA<n> (...)`). Under `openvino` it stops startup: Parakeet has not been
qualified on ggml's OpenVINO backend. Under `metal` it stops startup too:
Parakeet has no qualified Metal path. The Silero VAD runs on the CPU in every image,
one model state per stream, and its placement line says so.

Speech requests select fixed windows or speech-aware boundaries. Mount Silero
weights and set `GRPC_ASR_VAD_MODEL_PATH` for speech-aware chunking. Maximum
window limits still apply when there is no pause; the caller selects failure
or a forced cut with overlap. Raw hypotheses remain available alongside
reconciled revisions, including unresolved joins.

HTTP ingestion is disabled unless `GRPC_ASR_HTTP_ORIGINS` contains exact comma-
separated `scheme://host:port` origins. Private addresses additionally require
`GRPC_ASR_HTTP_ALLOW_PRIVATE=1`. Redirects and nested media URLs are refused.
`GRPC_ASR_MACHINE_ID` optionally supplies a stable UUID for producer metadata.

For a single CPU deployment, put weights in `models/` and run
`docker compose up --build`. All three interfaces use port 50055, bound to
loopback by default. For smart chunking set
`GRPC_ASR_VAD_MODEL_PATH=/models/ggml-silero-v5.1.2.bin` before starting Compose.
Models are mounted read-only and never fetched by requests. Keep
`GRPC_ASR_MODELS` explicit when the directory also contains VAD or Parakeet
weights; automatic Whisper discovery expects only Whisper weights.

For local qualification, provision the weights and run
`bash scripts/qualify-unified.sh build models /path/to/silero.bin whisper`.
The same command with `parakeet` additionally requires
`GRPC_ASR_PARAKEET_MODEL_PATH`. It tests the actual unified server, including
HTTP, fixed/smart video windows, subscription delivery and hydration. Native
ARM and GPU results must be reported separately from CPU results.

## Wire API

`ai.pipestream.asr.v1.AsrService` (see
[`proto/ai/pipestream/asr/v1/asr_service.proto`](proto/ai/pipestream/asr/v1/asr_service.proto)).

`Transcribe(stream TranscribeRequest) returns (stream TranscribeResponse)`:
the first request message carries `TranscribeOptions` (`model`, `language`,
`task`, `word_timestamps`, `emit_keyframes`, `keyframe_interval_seconds`,
`emit_document`, `diarize`, `filename`, `window_seconds`, `decoding`,
`channel_mode`, `remote`, `audio_events`, `speaker_embeddings`), the rest
carry the encoded media as
`MediaChunk` messages. Response events arrive in order: `MediaInfo`
(including `ContainerFamily`), then `PartialSegment` and `FinalSegment`
events (finals replace partials by index), optional `Keyframe` PNGs, and a
`TranscriptComplete` trailer with counts, effective `window_seconds`,
per-channel segment counts, distinct detected `languages`, and
`decode_warnings`: media cut short or corrupt in the middle is transcribed
as far as it reads and the trailer says, in typed fields, that the decoder
skipped errors (`DECODER_ERRORS`, with a count) or that less audio came
out than the media states (`SHORTER_THAN_DECLARED`, with both lengths).

- **Local decoding options (`TranscribeOptions.decoding`):** `initial_prompt`
  (<= 1024 UTF-8 bytes), `SamplingStrategy` (`GREEDY` or `BEAM_SEARCH`),
  `beam_size` (1..8), `best_of` (1..8), `no_speech_threshold` (default 0.6),
  `logprob_threshold` (default -1.0), `entropy_threshold` (default 2.4), and
  `suppress_non_speech_tokens`. Out-of-range values fail `INVALID_ARGUMENT`
  before any media byte is read. Every Whisper segment carries
  `no_speech_prob` and `suppressed` (set when `no_speech_prob` exceeds the
  no-speech threshold and `avg_logprob` falls below the logprob threshold).
- **Multi-channel separation (`TranscribeOptions.channel_mode`):**
  `CHANNEL_MODE_MIXDOWN` (default) mixes all channels to mono;
  `CHANNEL_MODE_PER_CHANNEL` decodes each source channel independently (up to
  `GRPC_ASR_MAX_CHANNELS`, default 2; above the cap fails `INVALID_ARGUMENT`
  before decoding). Segments carry zero-based `channel` and speaker labels
  `C1`, `C2`, ... (or `C1-S1`, `C2-S1`, ... when `diarize` is also set), and
  `TranscriptComplete.segment_count_by_channel` reports per-channel counts.
- **Sound event tags (`TranscribeOptions.audio_events`):** tags what is
  audible besides the words (speech, music, a dog, an alarm; the 527
  AudioSet classes) with an audio model the server loaded, see
  [Audio models](#audio-models). The decoded audio is cut into the model's
  windows (10.12 s for CED) and each is scored as it is decoded, so
  `AudioEventWindow` events (`start_ms`, `end_ms`, `tags` with
  `class_index`, `label` and `score`, `channel` under
  `CHANNEL_MODE_PER_CHANNEL`) arrive between the segments while the upload
  is still in flight. `top_k` (default 10) and `min_score` (default 0.1)
  bound what a window reports; a window nothing passed is still sent, so
  the stream says which audio was scored. `TranscriptComplete` carries an
  `AudioEventSummary`: per reported class its highest and mean score and
  how long it was reported for. A server that loaded no audio model answers
  `FAILED_PRECONDITION`, an unknown model or a bad option
  `INVALID_ARGUMENT`, before any media is read: a request for tags is never
  answered with a transcript that silently has none. Not combined with
  `remote`, which decodes no audio here.
- **Speaker embeddings (`TranscribeOptions.speaker_embeddings`):** a voice
  print for every stretch of the audio, from a speaker embedding model the
  server loaded, see [Audio models](#audio-models). The decoded audio is cut
  into the model's windows (3 s for ECAPA) and each is embedded as it is
  decoded, so `SpeakerEmbeddingWindow` events (`start_ms`, `end_ms`,
  `values`, `channel` under `CHANNEL_MODE_PER_CHANNEL`) arrive between the
  segments while the upload is still in flight. `hop_ms` sets how far apart
  windows start: the window length by default, so they tile; down to 250 ms
  for overlapping windows. The audio after the last full window is covered
  by one more window that ends where the audio does, and audio shorter than
  a window gives one window as long as the audio. Two windows of one voice
  have a high cosine similarity and two voices a low one; the values are
  the model's output, not scaled to unit length. The model embeds whatever
  a window holds (it does not look for speech first), so use the segments'
  times or the sound event tags to pick the windows that hold speech.
  `TranscriptComplete` carries a `SpeakerEmbeddingSummary` (window count,
  dimensions, hop). The refusals are those of `audio_events`.
- **Spoken language (`TranscribeOptions.language_id`):** which of 107
  languages the audio sounds like, from a spoken language model the server
  loaded, see [Audio models](#audio-models). The decoded audio is cut into
  the model's 3 s windows, which tile it (the end is covered as for the
  speaker embeddings), and each is scored as it is decoded, so
  `LanguageIdWindow` events (`start_ms`, `end_ms`, `languages` with
  `class_index`, `language`, `name` and `score`, most probable first, at
  most `top_k`, default 5) arrive between the segments while the upload is
  still in flight. `TranscriptComplete` carries a `LanguageIdSummary`: per
  reported language its mean and highest probability over the windows and
  how many windows it led, highest mean first. This is a second reading
  beside Whisper's, from the sound alone: it never changes the language
  the transcript is decoded in, `Segment.language` or
  `TranscriptComplete.language`. Three seconds are little to go on: a
  single window is often wrong between related languages, and the mean
  over a recording is the steadier answer (see
  [Audio models](#audio-models) for what the model was trained on). The
  codes are the publisher's (`iw` for Hebrew, `jw` for Javanese). The
  refusals are those of `audio_events`.
- **Audio embeddings (`TranscribeOptions.audio_embeddings`):** a vector for
  every stretch of the audio that is close for stretches that sound alike,
  whatever they hold (speech, music, an engine, rain), from an audio
  embedding model the server loaded, see [Audio models](#audio-models).
  For CLAP it is the space the model shares with its text tower, so a sound
  can be found by a description of it once the description is embedded by
  that tower, which this service does not run. The audio is cut into the
  model's windows (10 s for CLAP) and each is embedded as it is decoded, so
  `AudioEmbeddingWindow` events (`start_ms`, `end_ms`, `values`, `channel`
  under `CHANNEL_MODE_PER_CHANNEL`) arrive between the segments while the
  upload is still in flight. `hop_ms` sets how far apart windows start: the
  window length by default, down to 1000 ms. The end of the audio is
  covered as for the speaker embeddings. The values have unit length, so
  the dot product of two is their cosine similarity. This model does not
  hear the transcript's 16 kHz audio: the server decodes the media a second
  time at the model's own rate (48 kHz for CLAP) for it, and the
  transcript's audio stays what it was. `TranscriptComplete` carries an
  `AudioEmbeddingSummary` (window count, dimensions, hop, and the rate the
  model heard). The refusals are those of `audio_events`.
- **Audio captions (`TranscribeOptions.audio_captions`):** a description in
  words of every stretch of the audio (who speaks and how, what else is
  heard, what the place sounds like), from an audio caption model the
  server loaded, see [Audio models](#audio-models) and
  [Audio captions](#audio-captions). The audio is cut into windows of
  `window_ms` (30 s by default, 5 to 60 s) that tile it, and each
  `AudioCaptionWindow` (`start_ms`, `end_ms`, `text`, `prompt_tokens`,
  `generated_tokens`, `truncated`, `channel` under
  `CHANNEL_MODE_PER_CHANNEL`) leaves as soon as it is written, in time
  order, while the upload is still in flight. A caption takes seconds, so
  it is written on a thread of its own and the transcript does not wait
  for it; the transcription is held back only once it is a whole window
  ahead of the captions. `max_tokens` (512 by default, 16 to 1024) bounds a
  caption; one that reaches it is marked `truncated`. A last stretch under
  one second gets no caption. `TranscriptComplete` carries an
  `AudioCaptionSummary` (caption count, audio described, the window and
  limit used, tokens written, captions cut short). The refusals are those
  of `audio_events`. Captions are off unless the operator named a caption
  model; the model is large, see below.
- **Speaker diarization (`diarize`):** asks the decoder for speaker turns;
  mono/mixdown segments carry stream-local `speaker_id` (`S1`, `S2`, ...). A
  model without speaker-turn training never predicts a turn, so everything
  stays on the first speaker.
- **Per-segment language:** `Segment.language` carries the ISO 639-1 code
  detected (or pinned) for that window, and `TranscriptComplete.languages`
  lists distinct codes in first-appearance order (`TranscriptComplete.language`
  remains the first).
- **Stall-aware windowing:** `TranscribeOptions.window_seconds` is clamped into
  `[GRPC_ASR_MIN_WINDOW_SECONDS, GRPC_ASR_WINDOW_SECONDS]`. Once at least
  `min_window_seconds` of PCM is buffered, if the upload stalls for
  `GRPC_ASR_WINDOW_STALL_MS` before EOF, the window cuts early and decodes
  immediately rather than waiting for the full maximum window.
- **Remote transcription (`TranscribeOptions.remote`):** forwards the media as
  streaming `multipart/form-data` over `libcurl` to an OpenAI-compatible
  `verbose_json` endpoint when authorized by `GRPC_ASR_REMOTE_ALLOWED_HOSTS`
  (`FAILED_PRECONDITION` when unset; `PERMISSION_DENIED` when unlisted or
  resolving to loopback/private/link-local addresses without an explicit
  `localhost` or IP literal allowlist entry). Caller HTTP headers are never
  logged or echoed in status messages.

With `emit_document`, one `ai.pipestream.document.v1.Document` event is
emitted immediately before the trailer: the collector-side fold of the
transcript.

- Final non-suppressed segments become text items located by **time
  provenance**: `prov[0].time` is the segment's span in milliseconds, and with
  `word_timestamps` one further entry per word carries that word's span plus
  its charspan (Unicode code points) inside the item text. Segments with
  `suppressed = true` stay on the typed stream and are skipped by the fold.
  Speakers are registered in `Document.media.speakers` only for speakers/channels
  that produced spoken text.
- `Document.body.children` is ordered by media time (`prov[0].time.start_ms`,
  pictures before texts at identical timestamps) so interleaved video keyframes
  and transcript segments read chronologically while the `texts` and `pictures`
  arenas keep arrival order.
- Every item keeps `TrackSource` (seconds) and
  `CollectorSource{collector: "asr", model, version, confidence}` for
  consumers that already read them. The confidence is a rescaled decoder
  score, not a calibrated probability, so the raw mean token logprob rides
  the same `CollectorSource` as a typed `raw_score` with `raw_score_kind`
  `"avg_logprob"`. A segment that scored no token claims neither field, and
  nothing is written in their place; a score of exactly 0 is a real value.
- Each text item sets `TextItemBase.meta.language` from `Segment.language`.
  Document-level `body.meta.language` and `Document.source_meta.language` are
  populated when at most one language is present and left unset on
  multi-language transcripts. The filename, sniffed mimetype, and
  incremental FNV-1a content hash land in `Document.name` and
  `Document.origin`.
- Every media fact is a typed field of `Document.media`, set only when it
  is known: `codec`, `sample_rate_hz`, `channels`, `has_video`,
  `video_codec`, `declared_duration_ms` (what the container states),
  `duration_ms` (what was decoded) and `token_count`. Nothing about the
  media is written to `body.meta.custom_fields`, and unprobed media leaves
  the stream facts unset instead of zero.
- The trailer's `decode_warnings` are also `Document.warnings`, from
  collector `asr`: decoder errors as
  `WARNING_CODE_SOURCE_STRUCTURE_MALFORMED` with a `count`, audio shorter
  than the media states as `WARNING_CODE_SOURCE_INPUT_INCOMPLETE` with
  `duration_kept_ms` and `duration_total_ms`. A Document folded from cut
  or damaged media says so itself.
- Keyframes become picture items whose `ImageRef.uri` is
  `keyframe:<timestamp_ms>`, a pointer back at the typed event rather than
  embedded PNG bytes, so the Document stays one bounded message; the frame's
  true instant is its own zero-length time span.

A word's probability is its provenance entry's `confidence`, unset when
the engine gave none. The typed event stream remains the lossless wire:
segment indexes, suppressed hallucinations, and the trailer's counts stay
there. The document schema is vendored verbatim from gRParse
(`proto/ai/pipestream/document/v1/document.proto`); do not edit it here.

`GetServiceInfo` reports the build, backend, loaded models, caps,
`min_window_seconds`, `max_window_seconds`, `warmed_up`, and `remote_enabled`,
plus the `UiInfo` block the shared demo shell reads to build its tab bar.
`audio_models` lists each loaded audio model with the device it runs on, the
memory it holds there, how many of its compute nodes ran on that device at
warmup, and its licence, origin and weights hash.
Standard `grpc.health.v1.Health` and server reflection are registered.

### Supported containers and memory model

| Container family | Extensions | Ingest & decode path |
|---|---|---|
| WAV, MP3, FLAC | `.wav`, `.mp3`, `.flac` | In-process (`miniaudio`) live while uploading |
| Ogg (Opus, Vorbis, FLAC, Speex) | `.ogg`, `.oga`, `.opus` | Live `ffmpeg -i pipe:0` while uploading |
| Matroska / WebM | `.mkv`, `.webm` | Live `ffmpeg -i pipe:0` while uploading |
| ISO BMFF (fast-start `moov` before `mdat`) | `.mp4`, `.m4a`, `.m4v`, `.mov` | Live `ffmpeg -i pipe:0` while uploading |
| ISO BMFF (trailing `moov` after `mdat`) | `.mp4`, `.m4a`, `.m4v`, `.mov` | Single-copy sealed memfd once upload finishes |
| AVI, ASF / WMA / WMV | `.avi`, `.asf`, `.wma`, `.wmv` | Single-copy sealed memfd once upload finishes |
| AMR-NB / AMR-WB | `.amr` | Live `ffmpeg -i pipe:0` while uploading |
| MPEG-PS, MPEG-TS | `.mpg`, `.mpeg`, `.ts`, `.m2ts` | Live `ffmpeg -i pipe:0` while uploading |
| Raw ADTS AAC | `.aac` | Live `ffmpeg -i pipe:0` while uploading |

When magic-byte sniffing does not match (for example custom header wrappers),
a `TranscribeOptions.filename` ending in one of the routed media extensions
above falls back to the ffmpeg path instead of failing `UNIMPLEMENTED`.
Trade-off: audio-only transcription on a pipeable container allocates zero
memfds beyond the upload chunks; enabling `emit_keyframes` or
`CHANNEL_MODE_PER_CHANNEL` on an ffmpeg container switches the upload buffer
itself into a single anonymous memfd so `ffprobe` and concurrent `ffmpeg`
readers share strictly one in-memory copy (`1x` media size, never `2x`).
Errors: cap overruns are `RESOURCE_EXHAUSTED`, undecodable media is
`INVALID_ARGUMENT`, unknown containers are `UNIMPLEMENTED`, remote allowlist
blocks are `FAILED_PRECONDITION` / `PERMISSION_DENIED`, decoder faults are
`INTERNAL`.

A stream stops working the moment its client cancels or its deadline
passes, whether it is decoding speech or a silent stretch that commits no
segment, waiting for a free model state, probing a video, or extracting
keyframes: the decoder and every ffmpeg child watch the call. A stream
that waits for a model state longer than `GRPC_ASR_QUEUE_TIMEOUT_SECONDS`
fails `RESOURCE_EXHAUSTED`.

## Build and test

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --target grpc-asr-server grpc-asr-tests
ctest --test-dir build -L asr --output-on-failure
```

gRPC and whisper.cpp are FetchContent-pinned; no system gRPC needed. Two
tests need provisioning and skip (exit 77) without it: `transcriber-test`
and `asr-service-test` need `models/ggml-tiny.en.bin` (`curl -L -o
models/ggml-tiny.en.bin
https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en.bin`),
and the video cases need `ffmpeg` and `ffprobe` on PATH.
`audio-event-model-test` and the tagging cases of `asr-service-test` need
the `ced-tiny` weights under `models/audio/ced-tiny`
(`scripts/fetch-test-models.sh models` fetches every test model, pinned and
sha256-checked). The tests author
their fixtures with `GRPC_ASR_TEST_FIXTURE_FFMPEG` (default `ffmpeg`), which
needs the libx264, libopus and libvorbis encoders; the image builds point it
at a distribution ffmpeg and test the decode-only one they ship.
Set `GRPC_ASR_TEST_REQUIRE_MODELS=1` to turn a missing model or sample into
a test failure instead of a skip; CI does, after fetching the model at a
pinned revision and checking its sha256.

Backend variants: `-DGRPC_ASR_CUDA=ON` (GGML CUDA) and
`-DGRPC_ASR_OPENVINO=ON` (ggml's OpenVINO backend for the whole Whisper
graph, plus the whisper OpenVINO encoder; needs OpenVINO 2026 or newer, its
TBB, and the OpenCL headers and ICD loader at build time, and ships as
`Dockerfile.openvino`).

Apple Silicon: `-DGRPC_ASR_METAL=ON` (ggml's Metal backend; native arm64
macOS only, refused anywhere else) with `GRPC_ASR_BACKEND=metal`. The build
needs the Command Line Tools and Homebrew's cmake, pkg-config, ffmpeg, grpc,
protobuf and openssl@3; no full Xcode. `scripts/build-macos-metal.sh`
configures, builds and runs the tests, and `scripts/run-macos-metal.sh`
starts the server on the Metal device. A Metal build adds
`transcriber-metal-test`, `asr-service-metal-test` and one
`<audio model>-metal-test` per audio model, which fail unless Whisper and
the audio models run every compute node on the Metal device. Homebrew's
ffmpeg has no libvorbis encoder, so the build script authors fixtures
through `tests/macos_fixture_ffmpeg.py`. macOS builds demux in the process
(`GRPC_ASR_NATIVE_DEMUX`, see docs/design.md) and leave ggml's Accelerate
BLAS device out, so `GRPC_ASR_BACKEND=cpu` there is one device, as on Linux,
and slower than Accelerate would make it. There is no macOS image: Metal
does not reach into a Linux container.

## Run

```bash
GRPC_ASR_BACKEND=cpu GRPC_ASR_MODELS_DIR=./models ./build/grpc-asr-server
```

The process loads every configured model at startup and fails loud: a
missing backend or weight file stops the boot, never the first RPC. Weights
are files named `ggml-<model>.bin` in the models dir; `GRPC_ASR_MODELS`
picks a subset, unset discovers all.

| Env | Default | Meaning |
|---|---|---|
| `GRPC_ASR_LISTEN_ADDRESS` | `0.0.0.0:50055` | listen address |
| `GRPC_ASR_BACKEND` | `cuda` | `cuda` \| `openvino` \| `cpu` \| `metal` (Apple Silicon builds with `-DGRPC_ASR_METAL=ON`); never silently substituted |
| `GRPC_ASR_METAL_DEVICE` | `0` | Metal device index for the `metal` backend; startup fails when the build has no Metal backend, when Metal has no such device, or when the warmup pass puts any Whisper compute node elsewhere |
| `GRPC_ASR_CUDA_DEVICE` | `0` | CUDA device index for the `cuda` backend; startup fails when CUDA has no such device (no `--gpus all`, a driver that did not start, an index past the last card), when a Whisper state does not open it, or when the warmup pass puts any Whisper compute node elsewhere |
| `GRPC_ASR_OPENVINO_MODE` | `full` | how the `openvino` backend runs Whisper: `full` puts the whole graph (conv, encoder, cross-attention and decoder) on the device and fails startup unless a warmup pass shows every compute node there; `encoder` runs only the encoder on the device from a converted IR and decodes on CPU. Never switched for you; see [Whisper on an Intel GPU](#whisper-on-an-intel-gpu) |
| `GRPC_ASR_OPENVINO_DEVICE` | `GPU` | OpenVINO device for the `openvino` backend, e.g. `GPU.1` on a multi-GPU host (OpenVINO names a lone GPU `GPU` and several `GPU.0`, `GPU.1`, ...); the OpenVINO image ships only the GPU plugin, a device OpenVINO cannot open stops the boot, and device lists (`AUTO:`, `HETERO:`, `MULTI:`, `BATCH:`) are refused because OpenVINO could move work to CPU through them |
| `GRPC_ASR_OPENVINO_CACHE_DIR` | `/tmp/grpc-asr-openvino-cache` | OpenVINO compiled-kernel cache directory; mount a persistent volume here to skip first-boot shader compilation across container restarts. In `full` mode the cached graphs include their weights: size the volume at twice the model files |
| `GRPC_ASR_MODELS_DIR` | `/models` | read-only weight mount |
| `GRPC_ASR_MODELS` | discover | comma list of model names to load |
| `GRPC_ASR_AUDIO_EVENT_MODELS` | *(empty, off)* | comma list of audio event models to load beside Whisper (`ced-tiny`, `ced-mini`, `ced-small`, `ced-base`), on the same device; the first is the default of `TranscribeOptions.audio_events`. Their weights are never in the image: see [Audio models](#audio-models). An unknown id, a missing or unpinned file, or a model whose graph does not run whole on the device stops the boot |
| `GRPC_ASR_SPEAKER_EMBEDDING_MODELS` | *(empty, off)* | comma list of speaker embedding models to load beside Whisper (`ecapa-voxceleb`), on the same device; the first is the default of `TranscribeOptions.speaker_embeddings`. Same rules as `GRPC_ASR_AUDIO_EVENT_MODELS` |
| `GRPC_ASR_LANGUAGE_ID_MODELS` | *(empty, off)* | comma list of spoken language models to load beside Whisper (`voxlingua107-ecapa`), on the same device; the first is the default of `TranscribeOptions.language_id`. Same rules as `GRPC_ASR_AUDIO_EVENT_MODELS` |
| `GRPC_ASR_AUDIO_EMBEDDING_MODELS` | *(empty, off)* | comma list of audio embedding models to load beside Whisper (`clap-htsat-unfused`), on the same device; the first is the default of `TranscribeOptions.audio_embeddings`. Same rules as `GRPC_ASR_AUDIO_EVENT_MODELS` |
| `GRPC_ASR_AUDIO_CAPTION_MODELS` | *(empty, off)* | comma list of audio caption models to load beside Whisper (`qwen3-omni-captioner`, about 21 GiB on the device; `qwen3-asr-0.6b`, the small stand-in), on the same device; the first is the default of `TranscribeOptions.audio_captions`. Same rules as `GRPC_ASR_AUDIO_EVENT_MODELS`, and one more: a caption model is refused at startup with `GRPC_ASR_BACKEND=openvino`, see [Audio captions](#audio-captions) |
| `GRPC_ASR_CONCURRENCY` | `2` | whisper states per model (concurrent transcriptions) |
| `GRPC_ASR_WARMUP` | `1` | run a 1 s digital-silence inference pass on every pooled whisper state before listening (`0` disables); warmup failures exit non-zero at startup. `0` is refused with `GRPC_ASR_BACKEND=cuda`, with `GRPC_ASR_BACKEND=metal` and with `GRPC_ASR_OPENVINO_MODE=full`, whose placement checks run on this pass |
| `GRPC_ASR_QUEUE_TIMEOUT_SECONDS` | `1800` | how long a stream waits for a free whisper state before `RESOURCE_EXHAUSTED`; `0` waits as long as the client does |
| `GRPC_ASR_MAX_MEDIA_BYTES` | `268435456` | upload cap, overrun is `RESOURCE_EXHAUSTED` |
| `GRPC_ASR_MAX_DURATION_SECONDS` | `14400` | media duration cap, overrun is `RESOURCE_EXHAUSTED` |
| `GRPC_ASR_WINDOW_SECONDS` | `480` | maximum PCM window per `whisper_full`; bounds resident PCM |
| `GRPC_ASR_MIN_WINDOW_SECONDS` | `30` | minimum buffered PCM seconds before an upload stall triggers an early window cut; also lower clamp bound for `TranscribeOptions.window_seconds` |
| `GRPC_ASR_WINDOW_STALL_MS` | `500` | upload stall threshold (ms) after `GRPC_ASR_MIN_WINDOW_SECONDS` is buffered; `0` disables stall cuts |
| `GRPC_ASR_MAX_CHANNELS` | `2` | maximum source channels allowed under `CHANNEL_MODE_PER_CHANNEL` |
| `GRPC_ASR_THREADS` | `min(4,hw)` | whisper decode threads |
| `GRPC_ASR_KEYFRAME_INTERVAL_SECONDS` | `10` | default keyframe spacing |
| `GRPC_ASR_DOCUMENT_WORD_PROVENANCE` | `1` | per-word provenance in the folded Document; `0` keeps segment spans only. Costs one provenance entry per word (~150 per transcribed minute, ~72k over eight hours) in a single bounded message |
| `GRPC_ASR_REMOTE_ALLOWED_HOSTS` | *(empty, off)* | comma-separated host allowlist for `TranscribeOptions.remote` (`host`, `host:port`, `*.domain`, or `*`); loopback/private/link-local targets additionally require an explicit `localhost` or IP literal entry |
| `GRPC_ASR_METRICS_ADDRESS` | *(empty, off)* | `host:port` for the HTTP/1.1 Prometheus `/metrics` exporter |
| `GRPC_ASR_METRICS_INTERVAL_SECONDS` | `60` | stdout metrics line; `0` off |
| `GRPC_ASR_TOOL_INACTIVITY_SECONDS` | `120` | ffmpeg/ffprobe no-output kill timer |
| `GRPC_ASR_FFMPEG` / `GRPC_ASR_FFPROBE` | `ffmpeg`/`ffprobe` | tool paths |

### Observability (`GRPC_ASR_METRICS_ADDRESS`)

Setting `GRPC_ASR_METRICS_ADDRESS=0.0.0.0:9095` (or `127.0.0.1:9095`) starts an
HTTP/1.1 listener serving Prometheus text exposition at `GET /metrics`:

- **Pool & queue:** `grpc_asr_states_total{model}`, `grpc_asr_states_busy{model}`,
  `grpc_asr_queue_depth{model}`, `grpc_asr_queue_depth_max{model}`,
  `grpc_asr_queue_wait_seconds{model}` (histogram), `grpc_asr_warmup_seconds`.
- **Placement:** `grpc_asr_whisper_off_device_nodes_total`, the Whisper
  compute nodes that ran outside the selected device after startup
  (`GRPC_ASR_BACKEND=cuda` and `GRPC_ASR_OPENVINO_MODE=full`). Startup fails
  on any; this counts what a later request shape might still move. Alert on
  anything above 0.
- **Audio models:** `grpc_asr_audio_model_off_device_nodes_total` (the same
  rule for the audio models' graphs; alert on anything above 0),
  `grpc_asr_audio_event_windows_total` and
  `grpc_asr_audio_event_inference_seconds_total` (windows scored and the
  wall time they took), `grpc_asr_speaker_embedding_windows_total` and
  `grpc_asr_speaker_embedding_inference_seconds_total` (the same for
  speaker embeddings), `grpc_asr_language_id_windows_total` and
  `grpc_asr_language_id_inference_seconds_total` (the same for spoken
  language identification), `grpc_asr_audio_embedding_windows_total` and
  `grpc_asr_audio_embedding_inference_seconds_total` (the same for audio
  embeddings), `grpc_asr_audio_caption_windows_total`,
  `grpc_asr_audio_caption_inference_seconds_total` and
  `grpc_asr_audio_caption_tokens_total` (captions written, the wall time
  they took and the tokens they hold; tokens over seconds is the caption
  model's speed).
- **Active streams & resident media bytes:** `grpc_asr_streams_active`,
  `grpc_asr_upload_bytes_resident`, `grpc_asr_memfd_bytes_resident`.
- **Latency, throughput & windowing:** `grpc_asr_first_segment_seconds{model,path}`
  (`path="live"` or `"ffmpeg"`), `grpc_asr_realtime_factor{model,backend}`
  (audio seconds per wall decode second), `grpc_asr_windows_total`,
  `grpc_asr_window_redecodes_total`, `grpc_asr_window_seconds_last`.
- **Outcomes & child tools:** `grpc_asr_stream_end_total{result}` (`ok`,
  `cancelled`, `deadline`, `queue_timeout`, `byte_cap`, `duration_cap`,
  `invalid_media`, `unknown_container`, `tool_error`, `internal`),
  `grpc_asr_tool_runs_total{tool,outcome}` (`tool="ffmpeg"|"ffprobe"`,
  `outcome="ok"|"rejected"|"exec_failed"|"inactivity_killed"|"cancelled"`),
  `grpc_asr_decode_warnings_total{code}` (`decoder_errors`,
  `shorter_than_declared`: transcripts that ended OK with that warning),
  `grpc_asr_streaming_unexpected_failures_total{handler}` (`pull`,
  `ingest_processing`, `ingest_finalization`, `subscribe`, `speech_worker`: a
  streaming handler answered `INTERNAL` with its fixed message because of an
  exception it did not expect; the cause is one stderr line starting
  `grpc-asr streaming:` with the handler and the stream id. Alert on any
  increase),
  `grpc_asr_audio_seconds_total{model}`, `grpc_asr_keyframes_total`,
  `process_resident_memory_bytes`, `process_cpu_seconds_total`.

## Audio models

Besides the transcript, the server can run small audio models over the same
decoded audio. Sound event tagging (`TranscribeOptions.audio_events`,
models named in `GRPC_ASR_AUDIO_EVENT_MODELS`) runs the CED models,
speaker embeddings (`TranscribeOptions.speaker_embeddings`, models named in
`GRPC_ASR_SPEAKER_EMBEDDING_MODELS`) run SpeechBrain's ECAPA-TDNN, and
spoken language identification (`TranscribeOptions.language_id`, models
named in `GRPC_ASR_LANGUAGE_ID_MODELS`) runs SpeechBrain's VoxLingua107
classifier on the same kind of encoder. General audio embeddings
(`TranscribeOptions.audio_embeddings`, models named in
`GRPC_ASR_AUDIO_EMBEDDING_MODELS`) run the audio tower of LAION's CLAP,
which hears a decode of its own at 48 kHz. Audio captions
(`TranscribeOptions.audio_captions`, models named in
`GRPC_ASR_AUDIO_CAPTION_MODELS`) run Qwen's audio captioner, which is not
small and has a section of its own, [Audio captions](#audio-captions):

| Model | Produces | Parameters | Weights | Licence | Trained on |
|---|---|---|---|---|---|
| `ced-tiny` | sound event tags, 527 classes | 5.5 M | 22 MB | Apache-2.0 | AudioSet |
| `ced-mini` | sound event tags, 527 classes | 9.6 M | 39 MB | Apache-2.0 | AudioSet |
| `ced-small` | sound event tags, 527 classes | 22 M | 87 MB | Apache-2.0 | AudioSet |
| `ced-base` | sound event tags, 527 classes | 86 M | 343 MB | Apache-2.0 | AudioSet |
| `ecapa-voxceleb` | speaker embedding, 192 values per 3 s | 21 M | 83 MB | Apache-2.0 | VoxCeleb1 and VoxCeleb2 |
| `voxlingua107-ecapa` | spoken language, 107 languages per 3 s | 21 M | 85 MB in three files | Apache-2.0 | VoxLingua107 |
| `clap-htsat-unfused` | audio embedding, 512 values per 10 s of 48 kHz audio | 28 M loaded (audio tower) | 615 MB (the file also holds the text tower) | Apache-2.0 | LAION-Audio-630K |
| `qwen3-omni-captioner` | a description in words per window of up to 60 s | 31.7 B | 20.8 GB in two files (4-bit text model, audio encoder) | Apache-2.0 | not stated by the publisher |
| `qwen3-asr-0.6b` | stand-in for the caption task: writes what is spoken | under 1 B | 1.0 GB in two files | Apache-2.0 | not stated by the publisher |

`voxlingua107-ecapa` was trained on 6628 hours of speech cut from YouTube
videos, sampled at 16 kHz, and its publisher reports an error rate of 6.7%
on the VoxLingua107 development set. The publisher lists what it is weak at: languages
with little training data, speech with a foreign accent, children's
speech, and probably female voices more than male ones. Telephone
recordings are outside what it was trained on: an 8 kHz Spanish call in
this repository's tests is read as Galician, Catalan and Spanish in turns,
and which of the three leads over the whole call depends on how the audio
was resampled to 16 kHz.

`clap-htsat-unfused` was trained on 48 kHz audio, and the transcript's
audio is 16 kHz, which holds nothing above 8 kHz. So a request for audio
embeddings makes the server decode the media a second time at 48 kHz, with
the same decoder (in process for wav, mp3 and flac; a second ffmpeg child
for the rest), and the model hears that. The transcript's decode is not
touched, and a request without `audio_embeddings` decodes once as before.
The reason is measured, not assumed: in the transformers library's
implementation with the published weights, the embedding of a full-band
clip and of the same clip passed through 16 kHz have a cosine of 0.89 on
average and 0.75 at worst over 20 environmental sound clips. That is about
as far apart as two different stretches of one speech are (0.85 in this
repository's tests). The coarse reading survived it (the zero-shot label
of all 20 clips was the same either way); the vector did not. A media that is itself 16 kHz or less is upsampled for the model and has no
upper band to give; `AudioEmbeddingSummary.sample_rate_hz` beside
`MediaInfo.sample_rate_hz` says when that happened. Only the audio tower
is loaded (28 of the file's 153 million parameters): the text tower, which
embeds a description into the same 512 values, is not part of this
service.

**Weights are never shipped.** No image, release or repository of grpc-asr
contains the weights of an audio model, whatever their licence. The operator
downloads them from the publisher, after reading the licence and answering
OK:

```bash
scripts/fetch-audio-models.sh --list
scripts/fetch-audio-models.sh ced-base ./models   # shows the licence, asks for OK
scripts/fetch-audio-models.sh ecapa-voxceleb ./models
scripts/fetch-audio-models.sh voxlingua107-ecapa ./models
scripts/fetch-audio-models.sh clap-htsat-unfused ./models
scripts/fetch-audio-models.sh qwen3-omni-captioner ./models   # 20.8 GB, opt-in
GRPC_ASR_MODELS_DIR=./models GRPC_ASR_AUDIO_EVENT_MODELS=ced-base \
  GRPC_ASR_SPEAKER_EMBEDDING_MODELS=ecapa-voxceleb \
  GRPC_ASR_LANGUAGE_ID_MODELS=voxlingua107-ecapa \
  GRPC_ASR_AUDIO_EMBEDDING_MODELS=clap-htsat-unfused ./build/grpc-asr-server
```

The script downloads from a pinned revision of the publisher's Hugging Face
repository into `<models-dir>/audio/<model>/` and keeps a file only when its
SHA-256 is the pinned one (every file of a model that has several: the
language model is an encoder, a classifier and a label file). The server pins the same hashes
(`src/engine/audio_model_catalog.cpp`; a test fails when the two lists
differ) and loads nothing else, so the licence and origin it reports in its
log and in `GetServiceInfo.audio_models` are statements about the bytes it
runs. A model whose licence forbids commercial use is marked
`non_commercial` there, in the script's prompt (`NON-COMMERCIAL USE ONLY`)
and in the log, and needs its own acceptance flag; none of the models above
is. `--accept-license` answers the prompt for unattended setups and is still
the operator's acceptance.

**Where they run.** On the device the backend selects, never anywhere else:
the published weights are read as they are (CED's safetensors file; the
PyTorch checkpoints of ECAPA, of the language model and of CLAP, read as
data by a reader that unpickles nothing and calls nothing) and the model runs as a ggml graph, like Whisper (`cuda`: ggml's CUDA backend on
`GRPC_ASR_CUDA_DEVICE`; `openvino`: ggml's OpenVINO backend on
`GRPC_ASR_OPENVINO_DEVICE`, which needs `GRPC_ASR_OPENVINO_MODE=full`;
`metal`: ggml's Metal backend on `GRPC_ASR_METAL_DEVICE`;
`cpu`: the explicit CPU backend). No ONNX Runtime, no PyTorch. A warmup
inference at startup must run every compute node of the network on that
device or the server does not start, and the log says what was loaded
where:

```text
grpc-asr audio model loaded: ced-base (sound event tags, 527 classes) on CUDA0 (NVIDIA GeForce RTX 4080 SUPER); weights 327.5 MiB and working memory 4.7 MiB on the device; compute nodes on the device: 301/301; warmup 406ms
```

The front ends (CED's log-mel and the sigmoid over its 527 outputs; the
filterbank and per-window mean normalization of ECAPA and of the language
model, and the softmax over its 107 outputs; CLAP's log-mel, the
normalization of its bands and their folding into the image the network
reads) run on the CPU, as Whisper's mel front end does.
`scripts/test/gpu-placement-cuda-test.sh` and
`scripts/test/gpu-placement-test.sh` check all of this on a GPU host when
`GRPC_ASR_AUDIO_EVENT_MODELS`, `GRPC_ASR_SPEAKER_EMBEDDING_MODELS`,
`GRPC_ASR_LANGUAGE_ID_MODELS`, `GRPC_ASR_AUDIO_EMBEDDING_MODELS` or
`GRPC_ASR_AUDIO_CAPTION_MODELS` is set.
The outputs themselves are checked on the device against a PyTorch
reference by `audio-event-model-cuda-test`,
`speaker-embedding-model-cuda-test`, `language-id-model-cuda-test` and
`audio-embedding-model-cuda-test` (a CUDA build on a host with the driver;
they fail when the card is gone) and `audio-event-model-openvino-test`,
`speaker-embedding-model-openvino-test`, `language-id-model-openvino-test`
and `audio-embedding-model-openvino-test` (an OpenVINO build; the OpenVINO
CPU device in image builds, `GRPC_ASR_TEST_OPENVINO_DEVICE=GPU` on a host
with the card). A GPU computes these networks in 16-bit floats, so an
embedding there is the reference's to a cosine of 0.9999, not to the last
digit; on the CPU backend it is the reference's to 0.0005 per value.

### Audio captions

`qwen3-omni-captioner` is Qwen3-Omni-30B-A3B-Captioner: Qwen's audio
encoder in front of a 30-billion-parameter text model, trained to describe
what it hears. The publisher's card says it takes audio alone, with no
instruction, and advises clips of 30 s or less, which is why 30 s is the
default window. It is opt-in in every sense: off unless named in
`GRPC_ASR_AUDIO_CAPTION_MODELS`, downloaded by the operator like the other
audio models, and far larger than they are. At 4 bits per weight the text
model is 17.3 GiB and the audio encoder 2.1 GiB, about 21 GiB on the device
with its working memory, beside whatever Whisper holds. A device without
that much room stops the server at startup, with the model named; nothing
is moved to the CPU or to a second device.

It does not run as one of this service's own ggml graphs. The model is a
text model with an audio front end, which is what llama.cpp runs, so the
build fetches llama.cpp (tag v0.6.0, the release the pinned whisper.cpp
pairs itself with) and links its library and its audio front end (libmtmd)
into the server, on the one ggml whisper.cpp brought. No second process and
no HTTP: a window's samples go to the model in memory and its words come
back on the typed stream. The weights are GGUF files, the format llama.cpp
reads. The publisher has released the model as PyTorch safetensors only, so
the catalogue pins a conversion made by a third party with llama.cpp's
converter (`presencesw/Qwen3-Omni-30B-A3B-Captioner-GGUF`), by revision and
SHA-256 like every other pin.

Placement follows the rule of the other models, with no exception. Left
alone, llama.cpp keeps a text model's token table in host memory and looks
each step's tokens up there, and it reads a score for every token of the
vocabulary back to the host to choose the next one. This build does
neither: the token table is loaded onto the device with the rest of the
weights (a one-line patch at fetch time, `cmake/PatchLlamaPlacement.cmake`),
and the next token is chosen by an argmax at the end of the step's graph.
llama.cpp would still copy the row of scores behind that choice to the host
in every step; the same patch file stops that, so a step sends one token id
to the device and gets one back. The warmup at
startup fails on any node off the device, and on a token chosen in host
memory:

```text
grpc-asr audio model loaded: qwen3-asr-0.6b (audio captions, a stand-in that writes what is spoken) on CPU; weights 966.2 MiB and working memory 480.0 MiB on the device, 0.0 MiB in host memory; compute nodes on the device: 4390/4390
```

**Backends.** `cuda`, `openvino` and `cpu` run a caption model. OpenVINO
needs the model built differently. ggml's OpenVINO backend translates a
graph once, compiles it for the device with its own copy of the weights,
and runs that for every later graph of the same size. llama.cpp builds a
different graph for a step of tokens, a step of audio, and a step that asks
for a token or not, and its audio front end builds one per audio length.
Under `GRPC_ASR_BACKEND=openvino` the build therefore gives each of the two
one fixed graph (`cmake/PatchLlamaFixedGraphs.cmake`): the text model takes
tokens and audio rows through the same input and chooses a token in every
step, and the audio encoder always computes a whole 8 s of chunks, with the
padded ones masked out of the attention, and returns the tokens of the real
ones. One compiled text model and one compiled encoder, whatever the window
lengths. The backend itself gets the argmax it lacked and two shape rules
(`cmake/PatchGgmlOpenvino.cmake`, edit 4). With a caption model loaded the
backend also keeps the text model's attention cache at one size, and runs
one graph at a time on the device, Whisper's included (edit 5; without
these the Arc B70 lost card memory with every caption, and a request with
several caption windows could stop for good in the GPU driver), so
transcriptions do not overlap on the device in such a server. The placement
rule is the same
as on CUDA: every node on the device, the token choice included, or the
server does not start.

**The stand-in.** `qwen3-asr-0.6b` is Qwen3-ASR-0.6B as converted and
published by ggml-org: the same construction (the same audio front end in
llama.cpp, a Qwen3 text model) at a small fraction of the size. It is what the
tests run and what proves the caption runtime on a card the captioner does
not fit. It writes the words that are spoken, not a description, so it is
marked wherever it appears: `stand-in` in `scripts/fetch-audio-models.sh
--list` and in its prompt, in the startup log, and
`AudioModelInfo.stand_in`. Do not serve it as a captioner.

**What has been run.** The runtime, the stream and the stand-in are tested
on the CPU backend (`audio-caption-model-test`, `audio-captioner-test`,
`asr-service-test`). `qwen3-omni-captioner` itself has not been run by this
project yet: no machine it was built on had 21 GiB free on one CUDA device.
Its pin states which bytes the server will load, not that they have been
seen to work.

## Docker

Three image variants, one per backend; tests run inside every image build
and gate it:

```bash
docker build -t grpc-asr .                                # CUDA (default)
docker build -f Dockerfile.cpu -t grpc-asr:cpu .          # CPU only
docker build -f Dockerfile.openvino -t grpc-asr:openvino . # Intel OpenVINO
docker run --rm --read-only --tmpfs /tmp --gpus all \
  -v ./models:/models:ro -p 50055:50055 grpc-asr
```

The hot path is diskless: media lives in memory and memfds, so run the
container `--read-only`.

### CUDA on Jetson Orin

For an Orin with a CUDA 13.2 driver, build the production stage locally
with CUDA 13.2.1 development and runtime images and target SM 87.
Both images default to CUDA 13.5.1. `GRPC_ASR_BUILD_JOBS` limits both
FFmpeg and CMake. If omitted, each uses the available processor count.

```bash
sudo -n docker buildx build --platform linux/arm64 --target production --load \
  --build-arg GRPC_ASR_BUILD_IMAGE=nvidia/cuda:13.2.1-devel-ubuntu24.04 \
  --build-arg GRPC_ASR_RUNTIME_IMAGE=nvidia/cuda:13.2.1-runtime-ubuntu24.04 \
  --build-arg CUDA_ARCHITECTURES=87 --build-arg GRPC_ASR_BUILD_JOBS=2 \
  -t grpc-asr:orin .
sudo -n docker run --rm --runtime=nvidia --read-only --tmpfs /tmp:size=128m \
  -v "$PWD/models:/models:ro" -p 127.0.0.1:50055:50055 \
  -e GRPC_ASR_MODELS=tiny.en -e GRPC_ASR_CONCURRENCY=1 \
  -e GRPC_ASR_WARMUP=1 grpc-asr:orin
```

Mount `ggml-tiny.en.bin` in the models directory for this example.
Linux retains the default FFmpeg subprocess and memfd collector path.
Check the startup placement report for the full Whisper graph on CUDA0.

For the CUDA placement test on Orin, set `GRPC_ASR_TEST_JETSON_NVMAP=1`
when `nvidia-smi` reports unavailable per-process memory. This requires
the server PID to hold an integrated GPU control handle and a positive
allocation in `/sys/kernel/debug/nvmap/iovmm/clients`. The mapped CUDA
driver must match the SHA-256 of the host L4T driver. The host test
uses `sudo -n` for privileged reads when run as a non-root user. The default
test continues to require per-process memory from `nvidia-smi` on other
hosts. All graph and startup checks apply in both modes.

### OpenVINO image

The OpenVINO image carries OpenVINO 2026.4.1 (Intel's release archive,
sha256-pinned, on an ubuntu:26.04 base), the Intel GPU plugin, and the NEO
compute runtime (`intel-opencl-icd` 26.05 from Ubuntu's 26.04 archive,
Battlemage-capable); it defaults to `GRPC_ASR_BACKEND=openvino`. Whisper runs
on an Intel GPU (`GRPC_ASR_OPENVINO_DEVICE`, default `GPU`), so the container
needs the render device:

```bash
docker run --rm --read-only --tmpfs /tmp --device /dev/dri \
  --group-add $(getent group render | cut -d: -f3) \
  -v ./models:/models:ro -p 50055:50055 grpc-asr:openvino
```

`--group-add render` because the image runs as the unprivileged user, which
has no render-node access otherwise. The OpenVINO compile cache defaults to
`GRPC_ASR_OPENVINO_CACHE_DIR=/tmp/grpc-asr-openvino-cache` because the models
mount is read-only; mount a dedicated persistent volume at that directory (or on
CUDA, mount `CUDA_CACHE_PATH` with `CUDA_CACHE_DISABLE=0`) to persist compiled
device kernels across restarts, while startup warmup (`GRPC_ASR_WARMUP=1`)
pre-populates per-state scratch buffers and kernels before the gRPC port opens.
Without `/dev/dri` the server refuses to boot: it asks OpenVINO for the
device first and stops with the list of what OpenVINO does see, never on
the first RPC and never on another device.

### Whisper on an Intel GPU

`GRPC_ASR_OPENVINO_MODE` picks one of two placements. The startup log states
the one in force, with the card's own name, and one line per model:

```
grpc-asr openvino: mode full (GRPC_ASR_OPENVINO_MODE), device GPU (Intel(R) Arc(TM) ... Graphics (dGPU))
grpc-asr placement: large-v3 full graph on OpenVINO GPU (Intel(R) Arc(TM) ... Graphics (dGPU)); compute nodes on the device: conv 6/6, encoder .../..., cross .../..., decoder .../...
```

| Mode | On the device | On CPU | Needs in the models mount |
|---|---|---|---|
| `full` (default) | conv, encoder, cross-attention, decoder | mel spectrogram, token sampling, Silero VAD | `ggml-<name>.bin` only |
| `encoder` | encoder | everything else, the decoder included | `ggml-<name>.bin` plus `ggml-<name>-encoder-openvino.xml` / `.bin` from whisper.cpp's `convert-whisper-to-openvino` tooling |

`full` runs the plain ggml weights through ggml's OpenVINO backend, which
translates each Whisper graph to an OpenVINO model and compiles it for the
device. It is strict about where the work lands:

- The device must exist. The server asks OpenVINO what it can open before
  it loads anything; a missing render node is a startup failure that lists
  the devices OpenVINO sees.
- Every state must hold the device. whisper.cpp carries on with CPU when a
  GPU backend fails to start; that is a startup failure here.
- Every compute node must run on it. ggml's scheduler hands an op the
  device cannot run to the CPU backend without a word. The warmup pass
  records the scheduler's real choice for each node of all four graphs, and
  any node elsewhere stops startup with the graph, the op and the backend
  that took it (`decoder: 4 x MUL_MAT on CPU`). After startup the same
  check keeps counting into `grpc_asr_whisper_off_device_nodes_total`.

Model format for `full`: the weights must be a type the backend runs. The
unquantized `f16` files (`ggml-large-v3.bin`, `ggml-base.en.bin`, ...) and
`q8_0`, `q5_0`, `q5_1`, `q4_0`, `q4_1`, `q4_k`, `q5_k` and `q6_k`
quantizations are accepted. `q5_0` is the quantization most published
whisper.cpp files use (`ggml-large-v3-turbo-q5_0.bin`); upstream ggml's
OpenVINO backend has no path for it, and this build adds one
(`cmake/PatchGgmlOpenvino.cmake`, written up for upstream in
`docs/upstream/ggml-openvino-q5_0.md`): the 5-bit values run on the device
as 8-bit weights with one scale per 32, the layout `q8_0` already uses.
Any other type (`q2_k`, `q3_k`) is refused by name at startup; requantize
from the f16 file with whisper.cpp's `quantize` tool
(`quantize ggml-x.bin ggml-x-q5_0.bin q5_0`) or serve the f16 file. `f16`,
`q8_0`, `q5_0`, `q5_1` and `q4_0` are the ones this repository has run end
to end.

`full` uses whisper.cpp's flash-attention graphs, the only form the backend
translates completely. The Whisper models of the pool are what moves to the
device. The Parakeet streaming backend cannot run under `openvino` (startup
stops), and the Silero VAD runs on the CPU. Graphs compile on first use, so the first boot of a
model is slow; `GRPC_ASR_OPENVINO_CACHE_DIR` on a volume keeps the compiled
graphs. In `full` mode a cached graph is stored with its weights (OpenVINO's
`OPTIMIZE_SPEED` cache), so the directory grows to about the size of the
model files, more once beam search or a temperature fallback has compiled a
second decoder graph: give it a volume with twice the models' size, and do
not leave it on a `tmpfs` for a large model, where it is held in RAM. The
weightless cache upstream ggml asks for is not used: on the Arc B70 a boot
from it decoded differently from the boot that wrote it and could crash in
the GPU plugin (`docs/upstream/ggml-openvino-cache-mode.md`).

The pinned ggml is built with three edits to its OpenVINO backend
(`cmake/PatchGgmlOpenvino.cmake`), each kept as a patch with a write-up for
the backend's maintainers under `docs/upstream/`: `q5_0` weights, a compiled
decoder graph that was reused after whisper.cpp replaced its self-attention
cache with a larger one (a greedy decode that fell back to a higher
temperature failed with "failed to decode"), and the cache mode above.

The OpenVINO in the image is Intel's own release build (runtime and GPU
plugin from the release archive), not a copy bundled inside another
package: bundled copies can carry a reduced GPU plugin.

`scripts/test/gpu-placement-test.sh <image> <models-dir>` is the receipt on a
host with the card: it fails (never skips) without a render node, requires
startup to fail with no `/dev/dri`, with a device list and with warmup off,
then boots twice over one cache volume that starts empty (a compiling boot,
then one that loads what it left) and requires the whole-graph placement line
for every model, the same line from both boots,
a zero off-device counter, and compute-engine cycles on the card; it also
prints the GPU memory the server holds after warmup. `openvino-full-test`
runs the same full-graph case in process on any OpenVINO device named by
`GRPC_ASR_TEST_OPENVINO_DEVICE` (the image builds use `CPU`), for the f16
file and for a `q5_0` quantization it writes, with two boots of a two-model
pool in child processes and a decode that is made to fall back;
`openvino-q5-0-test` compares `q5_0` weights read back from the device with
ggml's CPU dequantizer.

The CUDA image has the same receipt, `scripts/test/gpu-placement-cuda-test.sh
<image> <models-dir>`, for a host with an NVIDIA GPU: it fails (never skips)
without one, requires startup to fail with no GPU in the container, with
`GRPC_ASR_CUDA_DEVICE` one past the last card and with warmup off, then
requires the whole-graph placement line on `CUDA<n>` for every model, a zero
off-device counter, and GPU memory held by the server process. With
`GRPC_ASR_PARAKEET_MODEL` naming a Parakeet file it then boots with Parakeet
as the streaming model and requires its encoder, predictor and joint graphs
whole on the device and more GPU memory than Whisper alone. On a CUDA
host with the driver, `placement-test` covers the same cases in process.

Published tags: the CPU image (`:latest-cpu` and versioned `-cpu` tags) is a
multi-arch manifest list, linux/amd64 plus linux/arm64 (each leg builds and
boot-tests natively on a hosted runner of its own architecture). The CUDA
and OpenVINO images are linux/amd64 only.

## Licensing

grpc-asr-server links whisper.cpp and
ggml (MIT), miniaudio (public domain or MIT-0), and gRPC (Apache-2.0) with
the libraries it builds. The container images also ship `ffmpeg` and
`ffprobe`, built from the upstream FFmpeg 9.0.2 release by
[scripts/build-ffmpeg.sh](scripts/build-ffmpeg.sh) without `--enable-gpl` or
`--enable-nonfree` and with only the demuxers and decoders the service uses,
so they are LGPL-2.1-or-later. The streaming API links the FFmpeg shared libraries directly; the existing
collector video and keyframe path also uses the executables. Each image says so in its
`ai.pipestream.ffmpeg.license` label, carries the license text, the exact
configure line and the source tarball under `/opt/ffmpeg/share/doc/ffmpeg`,
and carries the details at `/usr/share/doc/grpc-asr/NOTICE` (this
repository's [NOTICE](NOTICE)).

Model weights are not part of grpc-asr: neither Whisper's nor an audio
model's are in an image or in this repository. Audio model weights are
downloaded by the operator from their publisher under the publisher's
licence, see [Audio models](#audio-models).

## Remotes

Forgejo (`git.rokkon.com/ai-pipestream/grpc-asr`) is the source of truth;
`main` lives there. GitHub is a public push-mirror of `main`: do not merge
to GitHub `main`, whose default branch is `development`. Push Forgejo first
and GitHub `main` updates from the Forgejo push-mirror.

## Docs

- [Architecture](docs/architecture.md): where this sits in the collector fleet
- [Design](docs/design.md): wire API, Document mapping, tests
- [Guidelines](docs/guidelines.md): how to build it so it matches the fleet
