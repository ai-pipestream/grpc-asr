# grpc-asr design

## 1. Goals

Transcribe audio and video containers with the Whisper model family
(including distil variants) behind the fleet's collector contract. Stream
partial segments as they decode: a two-hour file must not buffer the whole
transcript until the end, because UIs subscribe to the event stream rather
than waiting for `TranscriptComplete`. Memory stays bounded: encoded bytes
in RAM, decode in chunks, drop PCM after the window is transcribed. The hot
path is diskless; model weights are the only files, mounted read-only.

## 2. Non-goals (v1)

Training, fine-tuning, or serving as a general STT platform. mlx-whisper,
which is macOS-only; Linux CUDA, OpenVINO, and CPU cover the fleet.
Subtitle burn-in or video transcode. Separation of overlapping speech and
music. The media API does support Silero VAD for speech-aware windowing.

## 3. Wire API

`ai.pipestream.asr.v1.AsrService`

```text
rpc Transcribe(stream TranscribeRequest) returns (stream TranscribeResponse);
rpc GetServiceInfo(GetServiceInfoRequest) returns (GetServiceInfoResponse);
```

Options on the first message: `model` (`tiny`, `small`, `medium`,
`large-v3`, `distil-large-v3`, and the rest of the Whisper family),
`language` (empty or `auto` means detect; an English-only model such as
`tiny.en` never detects, so empty means English there, and another
language, or a language whisper does not know, is `INVALID_ARGUMENT`),
`task` / `task_raw` (`transcribe` by default, or `translate`, which an
English-only model refuses with `INVALID_ARGUMENT`), `word_timestamps`, `emit_keyframes` (video only),
`keyframe_interval_seconds`, `diarize` (speaker turns; a model without
speaker-turn training never predicts one), `filename` (names the folded
Document and provides extension fallback when magic sniffing is inconclusive),
`window_seconds` (clamped into `[min_window_seconds, window_seconds]`),
`decoding` (initial prompt, greedy/beam sampling, hallucination thresholds,
non-speech token suppression), `channel_mode` (`MIXDOWN` or `PER_CHANNEL`),
`remote` (allowlisted outbound OpenAI-compatible transcription), and
`audio_events` (sound event tags from an audio model the server loaded; see
3c), `speaker_embeddings` (a speaker embedding per window, from a
speaker embedding model the server loaded; see 3c), `language_id` (the
spoken language per window, from a spoken language model the server
loaded; see 3c), `audio_embeddings` (a general audio embedding per
window, from an audio embedding model the server loaded, which hears a
48 kHz decode of its own; see 3c) and `audio_captions` (a description in
words per window, from an audio caption model the server loaded; see 3c).

Events, in order:

1. `MediaInfo`: duration, codec, sample rate, channels, video present,
   `ContainerFamily`, and `probe_state`. The sample rate, the channel
   count and the video flag are facts only when `probe_state` is
   `MEDIA_PROBE_STATE_PROBED` (a decoded audio header, or ffprobe). On the
   live pipe path and for a remote endpoint nothing reads the streams, so
   the state is `MEDIA_PROBE_STATE_NOT_PROBED`, those fields stay at their
   zero values, and the folded Document leaves `Document.media`'s
   `sample_rate_hz`, `channels` and `has_video` unset rather than
   recording zeros.
2. `PartialSegment` / `FinalSegment`: index, start_ms, end_ms, text,
   optional words, avg logprob, `no_speech_prob`, `suppressed`, `channel`,
   `speaker_id`, `language`
3. `Keyframe`: timestamp plus PNG bytes (only if `emit_keyframes`)
4. `Document`: folded `ai.pipestream.document.v1.Document` (only if
   `emit_document`)
5. `TranscriptComplete`: primary `language`, distinct `languages`, duration,
   segment/token/keyframe counts, effective `window_seconds`,
   `segment_count_by_channel`, and `decode_warnings`

Media that is cut short or corrupt in the middle is still transcribed as
far as it can be read, and the stream still ends OK: the readable part is
worth having. What was lost is on the trailer as typed `DecodeWarning`
entries, at most one per code, never as an OK with nothing said:

- `DECODE_WARNING_CODE_DECODER_ERRORS`: ffmpeg runs without `-xerror`, so
  it skips a corrupt packet or a frame the file ends inside, prints one
  error line each and exits 0. `error_count` is how many lines it printed
  and `message` is the first of them. (`-xerror` was not the fix: it stops
  at the first decoder error and drops everything after it, and it does
  not see container errors such as "File ended prematurely" at all.)
  Two lines are not counted: the raw PCM muxer's "non monotonically
  increasing dts" and "pts < dts" notes. That muxer writes no timestamps,
  so libavformat logs the complaint and writes the packet all the same;
  no sample is lost, and a recording whose clock restarts draws one per
  packet.
- `DECODE_WARNING_CODE_SHORTER_THAN_DECLARED`: the media states how much
  audio it holds and more than a second less was decoded.
  `declared_duration_ms` and `decoded_duration_ms` are the two lengths.
  Checked where the header states a length: wav (data chunk size), flac
  (STREAMINFO) and probed mp4/mov (the audio track's own duration). Other
  containers have their duration measured or estimated by ffprobe from the
  bytes that are present, which cannot show a cut and would report false
  ones (a raw AAC estimate is off by several percent on a whole file).

A stream cut at a clean frame boundary in a container that states no length
(ogg, mpeg-ts, mpeg-ps, mp3) leaves nothing to detect and is not reported.
`grpc_asr_decode_warnings_total{code}` counts the transcripts that ended
with each warning.

### 3a. Consolidated media and worker APIs

`ai.pipestream.media.v1.MediaService` and `SpeechWorkerService` are implemented
in the same server as AsrService. Their contract is
`proto/ai/pipestream/media/v1/media.proto`; their implementation lives under
`streaming/` and is registered by `src/service/streaming_runtime.cpp`.

MediaService accepts ordered direct input through `Ingest`, pulls allowlisted
HTTP inputs through `Pull`, and exposes UUID-filtered `Subscribe` with bounded
in-memory hydration. Open, chunk and finish messages make lifecycle accounting
explicit. Source bytes and checksums remain available alongside decoded
packets, audio and optional speech results. Empty subscription filters follow
all streams, including future streams. Restarting the process loses retained
events; the server epoch identifies that boundary.

Native FFmpeg handles streamable containers incrementally without request
files or subprocesses. SpeechWorkerService supports pooled Whisper and native
CPU Parakeet TDT transcription. Whisper supports English translation; Parakeet
does not. Fixed windows or Silero speech-aware windows feed the worker;
uninterrupted speech still reaches a configured maximum window, where the
caller chooses failure or a forced cut with overlap. Raw hypotheses and
reconciled revisions remain separate results.

The default worker connection is an in-process gRPC channel sharing the loaded
Whisper pool. `GRPC_ASR_WORKER_TARGET` selects an external worker. This media
path does not change AsrService's seekable-video compatibility behavior below.

### 3b. Remote transcription engine (`TranscribeOptions.remote`, docling `ApiAsrOptions`)

`TranscribeOptions.remote` (field 10, `RemoteTranscriptionOptions`) is the
typed form of docling's `ApiAsrOptions`: `url`, `headers`
(`map<string, string>`), `model`, `language`, `initial_prompt`,
`word_timestamps`, `params` (`map<string, ScalarValue>`, so an integer stays
an integer) and `timeout_seconds` (unset is docling's 600). The multipart
form fields are built by `engine::remote_form_fields` and match docling-slim
2.140.0's `_ApiAsrModel._form_fields` field for field (`response_format`
pinned to `verbose_json`, empty strings omitted, bools as `true`/`false`).
The one difference: protobuf maps have no order, so `params` go out sorted
by key.

Validation and endpoint authorization run before any media byte is decoded:

- **Option validation (`INVALID_ARGUMENT`):** `url` must be `http` or `https`
  with a non-empty host, an optional port in `1..65535`, no userinfo and no
  whitespace; header names must be HTTP tokens, unique ignoring case, and
  values free of CR/LF; every `params` key must be non-empty with its value
  kind set; and `timeout_seconds` must be in `1..3600`. A `double` param prints
  as Python's `str()` does (shortest round-trip digits, fixed for decimal
  exponents in `[-4, 16)`, otherwise `1e+16` style).
- **Allowlist & SSRF gate (`GRPC_ASR_REMOTE_ALLOWED_HOSTS`):** Outbound remote
  transcription is off by default (`GetServiceInfoResponse.remote_enabled =
  false`). When `GRPC_ASR_REMOTE_ALLOWED_HOSTS` is unset or empty, any request
  carrying `remote` fails `FAILED_PRECONDITION`. When set (comma-separated
  `host`, `host:port`, `*.domain`, or `*`), an unlisted host:port fails
  `PERMISSION_DENIED`. Before opening a socket, DNS resolution pins the vetted
  addresses via `CURLOPT_RESOLVE` (with redirects disabled) and rejects
  loopback (`127.0.0.0/8`, `::1`), RFC 1918 private, link-local, CGNAT, and
  unspecified addresses with `PERMISSION_DENIED` unless the matching allowlist
  entry explicitly names `localhost` or that exact IP literal.
- **Streaming & status mapping:** `MediaInfo` is emitted first from the local
  container sniff, then `src/engine/remote_engine.cpp` streams the `file`
  multipart body directly out of `ByteStream` via `libcurl`'s read callback
  without duplicating the upload in memory, polling caller `stop_token` in
  `CURLOPT_XFERINFOFUNCTION` so client cancellation aborts an in-flight upload
  within one poll interval (`CANCELLED`). Request headers (such as
  `Authorization`) are never logged or echoed in error messages. Upstream
  responses above 16 MiB fail `RESOURCE_EXHAUSTED`, timeouts fail
  `DEADLINE_EXCEEDED`, HTTP 400, 404, 413, 415 and 422 payloads naming an
  invalid request field fail `INVALID_ARGUMENT`, and other non-2xx (a 401, 403
  or 429 whatever field its body mentions) or transport errors fail
  `UNAVAILABLE`.
  `verbose_json` segments and words map onto `FinalSegment` and
  `TranscriptComplete`, feeding `AsrDocumentFold` identically to local Whisper.
- **A 2xx is a transcript only when it has the shape of one.** The reply must
  be a JSON object with `segments` (an array) or `text` (a string); every
  segment must be an object with a numeric `start` and `end` and its `text`;
  every entry of a `words` array must be an object with its text and a numeric
  `start` and `end`. Anything else (an error object sent with 200, a segment
  without times) fails `UNAVAILABLE` "malformed response" naming the position
  and the key, never the reply's own text, and no segment of it is emitted: a
  missing time is never read as 0 ms and no entry is skipped. `null` counts as
  absent. Text with no segment to carry it (`response_format=json`, or an
  empty `segments` beside it) becomes one segment spanning the media.

### 3c. Audio models beside the transcript (`TranscribeOptions.audio_events`, `speaker_embeddings`, `language_id`, `audio_embeddings`, `audio_captions`)

Small audio models run over the PCM the transcription already decodes. The
service taps the reader each transcription pulls its samples through, so the
audio is decoded once, nothing is buffered beyond one model window (10.12 s
for CED), and the results leave on the same stream as the segments:

- `AudioEventWindow` (response event 7): one per window, as soon as its
  audio is decoded. Windows tile the audio without gap or overlap; the last
  one ends where the audio does. Tags are the classes at or above
  `min_score`, at most `top_k`, highest first.
- `TranscriptComplete.audio_event_summary`: per class reported at least
  once, its highest score, its mean over all scored audio weighted by
  window length, and how long and in how many windows it was reported.
- `GetServiceInfoResponse.audio_models`: each loaded model with its device,
  memory, node placement, licence, origin and weights hash.

Models are named in `GRPC_ASR_AUDIO_EVENT_MODELS` (and
`GRPC_ASR_SPEAKER_EMBEDDING_MODELS`, `GRPC_ASR_LANGUAGE_ID_MODELS`,
`GRPC_ASR_AUDIO_EMBEDDING_MODELS` and `GRPC_ASR_AUDIO_CAPTION_MODELS`,
below) and loaded at startup on the
backend's device. The catalogue (`src/engine/audio_model_catalog.cpp`)
pins each model's publisher repository, revision, file hashes and licence;
the server loads only files with the pinned SHA-256 from
`<GRPC_ASR_MODELS_DIR>/audio/<id>/`. Weights are never shipped: the operator
downloads them with `scripts/fetch-audio-models.sh`, which shows the licence
and asks for an OK. A non-commercial licence is marked in the catalogue, the
script, the log and `AudioModelInfo.non_commercial`.

CED (`src/engine/audio_event_model.cpp`) is a ViT over 16 by 16 log-mel
patches. It runs as a ggml graph on the scheduler, the way Whisper does: the
published safetensors file is mapped and its tensors uploaded to the device
(`src/engine/safetensors.cpp`), the log-mel front end
(`src/engine/audio_features.cpp`, matching torchaudio) and the input
BatchNorm run on the CPU, and the patch projection, the twelve transformer
blocks, the pooling and the classifier run on the device. A warmup inference
must place every compute node there or startup fails;
`grpc_asr_audio_model_off_device_nodes_total` counts any that move later.
Every window runs the same graph, sized for a full window. A shorter tail
window fills the first tokens; the rest are padding that an attention bias
keeps every token from attending to and that the pooling leaves out, so the
scores are the reference's at the tail's own length (which the model's
separable time and frequency position embeddings allow) while the device
compiles and holds one graph. A graph per length cost the Arc B70 about
180 MiB of card memory for each new tail length of ced-base, never
returned. Keys and values enter the attention node as half floats, the form
ggml's CUDA and OpenVINO attention both take, and every weight tensor has a
name of its own, which the OpenVINO backend keys its constants by.

Speaker embeddings (`TranscribeOptions.speaker_embeddings`, models in
`GRPC_ASR_SPEAKER_EMBEDDING_MODELS`) follow the same path with their own
events:

- `SpeakerEmbeddingWindow` (response event 8): one per window, as soon as
  its audio is decoded, with the window's time range and the model's
  vector as `repeated float` (192 values for ECAPA, not scaled to unit
  length). Windows start every `hop_ms` (default: the window length, so
  they tile; 250 ms at the least). The audio after the last full window is
  covered by one more full window that ends where the audio does, so it
  overlaps the one before it; audio shorter than a window is one window as
  long as the audio.
- `TranscriptComplete.speaker_embedding_summary`: model, window count,
  dimensions, hop, and the audio covered (an overlap counted once).

ECAPA-TDNN (`src/engine/ecapa_network.cpp`, wrapped for this task by
`src/engine/speaker_embedding_model.cpp`) is SpeechBrain's
`speechbrain/spkrec-ecapa-voxceleb`: 80 mel filterbank bands
(`FbankFrontend` in `src/engine/audio_features.cpp`, matching SpeechBrain's
`Fbank`), each band's mean over the window removed, then a convolution,
three squeeze-excitation Res2Net blocks, attentive statistics pooling and a
192-value projection. The publisher's file is a PyTorch checkpoint, a zip
holding a pickle and one raw blob per tensor.
`src/engine/torch_checkpoint.cpp` reads it as data: it walks the pickle
with a fixed list of opcodes, builds only an ordered dictionary of tensor
descriptions, refuses every other opcode and every other callable, and
never runs anything the file names. The network runs as one ggml graph in
`[channels, frames]` layout:

- A convolution over time is a sum over its taps of matrix products, each
  tap's `[out, in]` matrix times the input moved by the tap's distance.
  The move is a product with a constant 0/1 `[frames, frames]` matrix that
  also reflects the ends of the window, as the reference's padding does. A
  gather with an index tensor would do the same, but ggml's OpenVINO
  backend takes neither integer weights nor a gather over a computed
  tensor.
- BatchNorm is folded to a scale and a shift per channel at load; the one
  before the last projection is folded into that projection's weights.
- The model runs at one window length, 3 s. The reflected ends make a
  window padded to a longer graph differ from the same window alone, and a
  graph per length is a compiled model per length on OpenVINO; one length
  gives the reference's embedding and one graph. A shorter window is
  repeated to fill it.

No voice activity detection gates the windows: a window of music or silence
gets an embedding too, and the reader picks windows by the segments' times
or the sound event tags. On the CPU backend the embedding is SpeechBrain's
to 0.0005 per value. An OpenVINO device computes in 16-bit floats by
default (bf16 on a Xeon with AMX, f16 on a GPU): the same graph is then
within about 0.6 on values in the tens, a cosine of 0.99995, which is far
inside what separates two speakers (two windows of one voice in one recording score about 0.65; SpeechBrain's
own threshold for "same speaker" is 0.25).

Spoken language identification (`TranscribeOptions.language_id`, models in
`GRPC_ASR_LANGUAGE_ID_MODELS`) is the third task on that path:

- `LanguageIdWindow` (response event 9): one per window, as soon as its
  audio is decoded, with the window's time range and the `top_k` most
  probable languages (default 5), each a `LanguageScore` with the model's
  class index, code, name and probability. The windows tile the audio (the
  hop is the window, not an option) and its end is covered as for the
  speaker embeddings.
- `TranscriptComplete.language_id_summary`: per language reported in at
  least one window, its probability averaged over every window (each
  window counts the same), its highest probability and the number of
  windows it led; highest mean first.

The model (`src/engine/language_id_model.cpp`) is SpeechBrain's
`speechbrain/lang-id-voxlingua107-ecapa`: the same ECAPA-TDNN with 60 mel
bands and a 256-value embedding, and on it SpeechBrain's classifier, which
is two linear layers with a leaky ReLU and a BatchNorm in front of each.
`EcapaNetwork` takes the classifier as an optional head of the same graph
(554 compute nodes), so the encoder, the head and the placement check are
one piece of code for both tasks. The two BatchNorms are folded into the
linear layers that follow them, and the leaky ReLU is written as a ReLU
and two scalings, which every backend has. The graph ends at the 107
logits; the softmax runs on the CPU in double precision, so a window's
probabilities sum to 1 whatever the device's arithmetic. The model is
three pinned files (encoder, classifier, labels); the label file is the
publisher's `label_encoder.txt`, parsed strictly: every index from 0 to
106 exactly once, each `code: name`, or the server does not start. Codes
and names are passed on as published (`iw`, `jw`), not mapped to
Whisper's.

It is a second reading and stays one. Whisper's own language detection
decides what the transcript is decoded in, as before; the language model's
windows and summary are reported beside it and never fed back, because 3 s
of sound are often wrong between related languages (a Spanish telephone
recording in the tests goes to Galician, Catalan and Spanish in turns) and
a reader who wants one answer is better placed to weigh the two. On the
CPU backend the probabilities are SpeechBrain's to four decimals; on an
OpenVINO device, in 16-bit floats, to about 0.01.

General audio embeddings (`TranscribeOptions.audio_embeddings`, models in
`GRPC_ASR_AUDIO_EMBEDDING_MODELS`) are the fourth task, and the first whose
model does not hear the transcript's audio:

- `AudioEmbeddingWindow` (response event 10): one per window, as soon as
  its audio is decoded, with the window's time range and the model's 512
  values scaled to unit length. `hop_ms` is the distance between window
  starts, from 1000 to the window (10 s, the default); the end of the audio
  is covered as for the speaker embeddings, and audio shorter than a window
  is one window, filled the way the model's publisher fills a short clip
  (repeated as often as it fits whole, then silence).
- `TranscriptComplete.audio_embedding_summary`: model, window count,
  dimensions, audio covered, hop, and the sample rate the model heard.
- `AudioModelInfo.sample_rate_hz`: 48000 for this model, 16000 for the
  others.

The model (`src/engine/audio_embedding_model.cpp`) is the audio tower of
`laion/clap-htsat-unfused`: an HTSAT, which is a Swin transformer over a
64-band log-mel spectrogram, and the two-layer projection into the 512
values CLAP shares between audio and text. One window is 10 s at 48 kHz:
1001 frames of 64 bands (1024-point transform every 480 samples, Slaney's
mel scale from 50 Hz to 14 kHz, decibels with no floor), each band
normalized by the model's BatchNorm, the time axis stretched to 1024 frames
with PyTorch's bicubic kernel, and the result cut into four pieces stacked
along frequency: a 256 by 256 image. That runs on the CPU. The graph on the
device starts at the 4 by 4 patches (4096 tokens of 96 channels) and holds
four stages of 2, 2, 6 and 2 blocks at 96, 192, 384 and 768 channels, with
a patch merging between stages, then the mean over the last 64 tokens and
the projection: 424 compute nodes.

A Swin block attends within 8 by 8 windows of tokens, and every other
block shifts the grid by half a window first. On ggml that is: a reshape
and a permutation to cut the grid into windows, one batched matrix product
per window and head for the scores, the block's learned relative position
bias added, softmax, a second product with the values, and the reverse
reshape; the shift is `ggml_roll`. The bias is a weight tensor laid out per
(key, query, head, window), built at load time from the checkpoint's bias
table, and for a shifted block it also carries the -100 that keeps tokens
from attending across the seam where the shifted grid wraps around, so the
mask costs no graph node. The checkpoint's own `relative_position_index`
is not used to gather (ggml's OpenVINO backend takes no integer weights);
it is compared with the index this code computes, and a file that numbers
the pairs another way is refused. Patch merging takes four neighbouring
tokens in an order a reshape gives directly, with the columns of the
merging weights regrouped to match at load. Everything is one graph of one
size, as for the other models.

The second decode is `media::AudioAtRate` (`src/media/audio_at_rate.h`):
the same decoder as the transcript's (miniaudio in process, or an ffmpeg
child over the pipe or the memfd), opened on the same uploaded bytes with
only the output rate changed. The service pulls it in step with the
transcription, on the transcription's thread: each time the transcriber
has read a stretch of 16 kHz audio, the same stretch of the 48 kHz decode
is read and fed to the embedder, a tenth of a second behind so that a
resampler's look-ahead never waits for bytes the transcript did not need
yet; the end of the audio closes the gap. Nothing is buffered beyond the
embedder's two windows, the windows leave between the segments, and a slow
reader holds both decodes back together. The alternatives were rejected:
feeding the model the transcript's audio upsampled moves its embeddings
(cosine 0.89 on average to those of the full-band audio, 0.75 at worst,
measured with the transformers library's implementation and the published
weights on 20 environmental sound clips), and
decoding once at 48 kHz and resampling down for Whisper would change the
audio every transcript is made from. The cost is one more decode of the
media for the requests that ask for this model, and no cost for the others.

On the CPU backend the embedding is the transformers library's to the
sixth decimal; on an OpenVINO device, in 16-bit floats, to a cosine of
0.99998.

Audio captions (`TranscribeOptions.audio_captions`, models in
`GRPC_ASR_AUDIO_CAPTION_MODELS`) are the fifth task, and the first whose
model is not one of this service's own graphs:

- `AudioCaptionWindow` (response event 11): one per window, in time order,
  as soon as it is written, with the window's time range, the text, the
  tokens the audio and the prompt took, the tokens written, and `truncated`
  when the text stopped at the limit. Windows tile the audio, `window_ms`
  long (5 to 60 s, 30 s by default); the last one ends where the audio does
  and is dropped when it is under one second.
- `TranscriptComplete.audio_caption_summary`: model, caption count, audio
  described, the window and limit used, tokens written, captions cut short.
- `AudioModelInfo.host_bytes` and `stand_in`: see below.

The model is Qwen3-Omni-30B-A3B-Captioner, a text model with an audio
encoder in front, and llama.cpp is the runtime that runs such a model on
ggml. So llama.cpp is fetched after whisper.cpp (tag v0.6.0, the one the
pinned whisper.cpp pairs itself with in its own talk-llama example), finds
the `ggml` target whisper.cpp created and builds on it, and its library and
libmtmd are linked into the server: one ggml, one set of backends, one
device. Nothing else of llama.cpp is built (no server, no tools, no
common library). `AudioCaptionModel` (`src/engine/audio_caption_model.cpp`)
holds the text model, a context and the audio front end; one caption is one
ChatML turn that holds the audio and nothing else, as the publisher's card
prescribes, decoded greedily, with the context cleared before each window
so that a caption depends on its own audio alone. Inference is serialized
process-wide: two windows are never decoded at once on one context.

A caption takes seconds where the other models take milliseconds, so it
does not run on the transcription's thread. `AudioCaptioner`
(`src/engine/audio_captioner.cpp`) is fed from the same tap as the other
models, cuts the PCM into windows and hands each to a thread of its own:
one window is being described, at most one waits, and one fills. When the
transcription gets a whole window ahead, the tap blocks until the model is
free, which is the stream's ordinary backpressure and bounds memory at
three windows of PCM however long the media. A stream that ends, is
cancelled, or whose client stops reading sets a stop flag the decoding loop
checks before every token.

Placement is recorded by a two-line hook patched into llama.cpp at fetch
time (`cmake/PatchLlamaPlacement.cmake`): after each graph the text model
or the audio encoder computes, the scheduler's choice for every node is
counted the way it is for Whisper. Two things llama.cpp does in host memory
by default are moved onto the device. It always keeps the input layer (the
token table) in host memory, so each step's lookup (`GET_ROWS`) runs on the
CPU backend and no setting changes that; the same patch file assigns the
input layer to the device of layer 0, so the table and the lookup are on
the device. And it reads the scores of the whole vocabulary back to choose
the next token; here the context is created with a greedy sampler that
llama.cpp appends to the graph as an argmax, with one output per step, so
only the chosen token id crosses back (and the context reserves no score
buffer for 512 outputs, which took 280 MiB off the working memory of the
small model). A node off the device fails the warmup at startup, as does a
token that was not chosen on the device, and a node off the device in a
later request counts into `grpc_asr_audio_model_off_device_nodes_total`.
`AudioModelInfo.host_bytes` reports what llama.cpp still holds in host
memory for the model.

ggml's OpenVINO backend runs text-only models as it comes: it translates a
graph once, compiles it for the device, and reuses the compiled model for
every later graph with the same node count, leaf count and end names, with
input shapes fixed at the first translation unless it knows an input by its
role. A caption model broke that in four places, each seen on OpenVINO's
CPU device before it was fixed:

- The audio encoder cut the frames into chunks with a strided view of the
  graph's input, which the backend reads as a text model's dynamic sequence
  dimension ("Dynamic dim value mismatch for IM2COL node"), and repeated a
  view of the position table, which the backend does not slice (a tile of
  the whole table). The encoder now reshapes and permutes the input and
  adds the position rows by broadcast, on every backend; the arithmetic is
  the same.
- The encoder's graph depends on the number of 1 s chunks in the audio, one
  to eight, all with the same node count: the second length met the first
  length's compiled model ("Can't set the input tensor"), and a compiled
  model per length would hold the encoder's weights eight times. Under
  OpenVINO the graph always has eight chunks; the frames are padded with
  zero chunks, an attention mask keeps padded tokens out of every real
  token's attention, and only the real chunks' tokens are returned.
- llama.cpp builds the token input, the embedding input and a mixed input
  side by side and selects one per step, and selects again between the
  scores and the device sampler depending on whether the step asks for a
  token. All of these are one graph to the backend's key. Under OpenVINO
  the text model has one input path (token rows times a blend value, plus
  embedding rows; a token step sends a single zero for the embeddings) and
  computes the sampler in every step.
- The backend had no ARGMAX, so llama.cpp chose the token in host memory,
  and its RESHAPE rules froze the row in front of the argmax at the size of
  the first step. Both are added to the backend. The argmax is built from
  operations with one output each (largest value of the row, the positions
  equal to it, the smallest of those): a TopK of one ran on OpenVINO's CPU
  device, and the GPU plugin on the Arc B70 refused its index output as
  the graph's result.

The switches are `asr_llama_set_one_input_graph` and
`asr_mtmd_set_fixed_audio_window` (`cmake/PatchLlamaFixedGraphs.cmake`),
set by `AudioCaptionModel` for an OpenVINO device and off otherwise; the
backend's side is edit 4 of `cmake/PatchGgmlOpenvino.cmake`. The result is
one compiled text model and one compiled audio encoder for the life of the
process, each with its weights on the device once.

Two more things came from the first server runs on the Arc B70, and are
edit 5 of the same patch, set by `AudioCaptionModel` through
`asr_ggml_openvino_set_text_model` before it creates the context:

- The backend passes the text model's attention cache to every step cut to
  the positions in use. On the card that cost 169 MiB of memory per 11 s
  caption that never came back. The cache now goes in at its full size and
  the step's part of it is not written back through remote tensors; the
  server's card memory is then flat over captions of every length.
- A request with several caption windows has Whisper and the caption model
  at work at the same moment (captions are written on a worker thread while
  Whisper decodes on). Two graph runs inside OpenVINO's GPU plugin at once
  stopped for good in the Intel driver. In a process with a caption model
  the backend runs one graph at a time. Whisper's requests no longer overlap
  on the device there; a server without a caption model is unchanged.
  `openvino-full-test` runs the two together under a time limit.

The backend's stateful execution, which keeps the cache inside the compiled
model, would avoid passing it at all. It was tried and reverted: on the B70
it took card memory at about 2.6 GiB per second during the first caption.

One more copy to the host was found on the way and removed on every
backend: with the token chosen on the device, llama.cpp still copied the
row of scores the choice was made from to host memory in every step.
`cmake/PatchLlamaPlacement.cmake` now takes that row out of what the greedy
sampler hands back.

The catalogue pins two caption models. `qwen3-omni-captioner` is a
third-party GGUF conversion of the publisher's weights (the publisher
released safetensors only): 17.3 GiB of text model at 4 bits and 2.1 GiB of
audio encoder. `qwen3-asr-0.6b` is ggml-org's conversion of Qwen3-ASR-0.6B,
the same construction at a small fraction of the size, marked `stand_in`: the
tests run it, because its output is checkable (it writes what is spoken)
and it fits anywhere. Nothing in the code is specific to either.

The folded Document carries none of the five: the vendored Document
schema has no typed slot for sound events, for a vector of floats, for a
second language reading or for a description of a stretch of audio, and
nothing is written to a custom field, into the transcript's text or over
the transcript's language in their place. They stay on the typed stream
until the schema gains one.

## 4. Mapping to Document (implemented in-repo)

The fold lives here (`src/document/document_fold.{h,cpp}`), following the
fleet precedent: each collector produces its own source-tagged Document and
the merge heuristic stays downstream. Opt in with
`TranscribeOptions.emit_document`; the server folds its own event stream
and emits the Document immediately before the `TranscriptComplete` trailer.

| ASR | Document |
|---|---|
| final segment | `TextItem` (label TEXT) in `Document.texts` (segments with `suppressed = true` are skipped); `Document.body.children` orders all text and picture refs chronologically by `(prov[0].time.start_ms, picture_before_text, channel)` and `TranscriptComplete` canonicalizes `Document.texts`, `Document.pictures`, and `Document.media.speakers` to that order so concurrent per-channel workers produce byte-identical Documents |
| segment timing | `prov[0].time = TimeSpan{start_ms, end_ms}`, plus the item's whole-text charspan. Time is a locator, so it belongs in provenance; media has no pages, so `page_no` stays 0 and no box is invented. `TrackSource{start_time, end_time}` in seconds stays alongside for consumers that already read it, and keeps its 1 ms epsilon where the schema requires `end > start` strictly |
| words | one further `ProvenanceItem` each, in reading order: the word's own `TimeSpan` and its charspan (Unicode code points) inside the item text. On by default, `GRPC_ASR_DOCUMENT_WORD_PROVENANCE=0` off. The word's probability is the entry's `confidence` (0 to 1), left unset when the engine gave none (`Word.probability` 0): unknown, not zero |
| speaker | `TimeSpan.speaker` on the segment and its words (`S1..Sn`, `C1..Cn` under `CHANNEL_MODE_PER_CHANNEL`, or `C1-S1..`), with distinct labels for speakers who actually produced spoken text registered in `Document.media.speakers` in first-appearance order |
| segment confidence | `CollectorSource.confidence` (`exp(avg_logprob)`, a rescaled decoder score) plus `CollectorSource.raw_score` carrying the avg logprob verbatim, with `raw_score_kind = "avg_logprob"` naming it. A segment that scored no token claims none of the three and no sentinel is written for the absence; a score of 0 is a value, not a gap |
| keyframe | `PictureItem` plus `ImageRef{mimetype, size, uri: "keyframe:<timestamp_ms>"}`, a pointer at the typed event. PNG bytes are never embedded, so the Document stays one bounded message. Its `prov[0].time` is the true instant, a zero-length span |
| language | `TextItemBase.meta.language` per segment; `body.meta.language` (`code` enum, `code_raw`, `created_by`) and `Document.source_meta.language` when the transcript has at most one language (left unset when `TranscriptComplete.languages` has two or more) |
| MediaInfo / trailer | typed fields of `Document.media`, each set only when it is known: `codec` (audio), `sample_rate_hz`, `channels`, `has_video`, `video_codec` (the four stream facts only when `probe_state` is `PROBED`), `declared_duration_ms` (what the container states), `duration_ms` (what was decoded, from the trailer) and `token_count` (left unset when the trailer counts zero tokens beside transcript text, which is a count nobody took). Nothing about the media is written to `body.meta.custom_fields` |
| decode warnings | one `Document.warnings` entry per `TranscriptComplete.decode_warnings` entry, with `source.collector = "asr"`: `DECODER_ERRORS` as `WARNING_CODE_SOURCE_STRUCTURE_MALFORMED` (`count` = error lines, message = the decoder's first complaint), `SHORTER_THAN_DECLARED` as `WARNING_CODE_SOURCE_INPUT_INCOMPLETE` with `duration_kept_ms` (decoded) and `duration_total_ms` (what the media states); a code this build does not know keeps its words under `WARNING_CODE_UNSPECIFIED` |
| source identity | `Document.name` and `DocumentOrigin{filename, mimetype, binary_hash}` from `TranscribeOptions.filename` (basename; a name derived from the sniffed container when absent), the sniffed family, and the incremental FNV-1a content hash of the whole upload: the fold waits for the last uploaded byte even when the decoder was done sooner (a wav ends at its data chunk whatever follows), so the hash is never a placeholder |
| VTT | not produced here; the sink renders it from segment timestamps |

Every item carries `CollectorSource{collector: "asr", model: <whisper model
id>, version: <server build>}`. Partial segments are not folded (their
finals supersede them), and segment indexes and the trailer's counts stay on
the typed stream. The document schema is vendored verbatim from gRParse;
gRParse dials the collector through `GRPARSE_ASR_TARGET`.

Video without an audio track is `INVALID_ARGUMENT`. Audio-only files never
emit keyframes.

## 5. Runtime

One whisper.cpp context per pooled worker is loaded at process start.
`whisper_full` runs over a rolling PCM window and emits a segment when the
decoder commits it. ffmpeg via subprocess is acceptable for demux if it
writes only to a pipe or memfd; no temp files on the container root. Media
above a configured byte cap or duration cap fails with
`RESOURCE_EXHAUSTED`.

## 5a. Collector AsrService implementation notes

These notes describe AsrService, not the consolidated MediaService above.

**Streaming input and pipe demuxing.** WAV, MP3 and FLAC decode in-process from
the growing `ByteStream`. Streamable containers on the ffmpeg path (Ogg Vorbis
and Opus, Matroska/WebM, fast-start MP4/MOV whose `moov` box precedes `mdat`,
AMR-NB/WB, MPEG-PS, MPEG-TS, and raw ADTS AAC) stream live into
`ffmpeg -i pipe:0` via `VideoDemux::open_audio_from_pipe` while the upload is
still in flight, skipping `ffprobe`, extracting `MediaInfo.audio_codec` from
the container's leading header boxes (Ogg BOS, AMR magic, Matroska/WebM EBML
`Tracks`, and ISO BMFF `moov/.../stsd`), and allocating zero memfds so
`MediaInfo` and committed segments arrive before the client half-closes.
That `MediaInfo` carries `probe_state: MEDIA_PROBE_STATE_NOT_PROBED`: the
codec and the container are known from the header, the rate, the channels
and whether there is video are not.

**Seekable layouts and single-copy memfd.** Containers that require random
access (trailing-`moov` MP4, AVI, ASF/WMA/WMV), extension-fallback inputs,
`CHANNEL_MODE_PER_CHANNEL` on ffmpeg containers, and `emit_keyframes` switch
`ByteStream` into memfd-backed mode (`ByteStream::switch_to_memfd`). Incoming
gRPC chunks write directly into that anonymous memfd and seal on upload
completion, keeping resident media memory strictly at one copy (`1x` upload
size, never `2x`) while `ffprobe` and concurrent audio/keyframe `ffmpeg`
children read `/dev/fd/3`.

**In-process demux (macOS default).** macOS has no memfd, so the ffmpeg-child
demux above cannot hold an upload there. `GRPC_ASR_NATIVE_DEMUX=ON` (the
default on Apple, off elsewhere, buildable on Linux for its tests) replaces
it with libavformat and libavcodec in process, behind the same `VideoDemux`
interface: custom AVIO over the live `ByteStream` or over the completed
upload, a bounded 16 x 4096-sample PCM queue for the live path, and no
ffmpeg or ffprobe child. A completed upload stays in one heap buffer;
`switch_to_memfd()` is a no-op off Linux. It decodes at the model rate or
the wider rate an audio model asks for, selects a channel, skips a packet it
cannot decode and counts libav's error lines into the same decode warnings
the child demux reports, and refuses nested file or network opens. It also
places audio and stills on the container's own timeline (a container that
starts at 10 s gives times from 0) and enforces the duration cap from the
last packet it can time when the container states no total; neither has
been checked against the ffmpeg-child demux.

**Stall-aware windowing.** PCM is decoded into rolling windows bounded by
`GRPC_ASR_WINDOW_SECONDS` (or per-request `TranscribeOptions.window_seconds`,
clamped into `[GRPC_ASR_MIN_WINDOW_SECONDS, GRPC_ASR_WINDOW_SECONDS]`). Once at
least `GRPC_ASR_MIN_WINDOW_SECONDS` (default 30 s) of fresh PCM is buffered, if
the upstream source stalls for `GRPC_ASR_WINDOW_STALL_MS` (default 500 ms)
before EOF, the window cuts at the buffered sample count and runs `whisper_full`
immediately instead of waiting for 480 s of audio. A non-final window normally
holds its last segment for re-decoding from that segment's start. When at most
one second of audio remains there, Whisper can assign words to both sides of
the boundary. We also retain the preceding segment if it touches or overlaps the
tail, starts earlier in the second half of the window, and leaves at least one
segment to finalize. Live previews stop before held audio because the next
decode can merge segments or return silence. Finals replace partials by index.
EOF commits the remaining segments. PCM behind a final is dropped, so resident
memory stays bounded by the window.

**Live feeds.** Both `MediaService` (native libavformat) and `AsrService`
(in-process miniaudio and live `pipe:0` ffmpeg demux for Ogg, WebM/MKV,
fast-start MP4, MPEG-TS, AMR, and ADTS AAC) transcribe streamable feeds while
bytes are still arriving. An external relay can turn RTSP/RTMP into a
streamable container supplied through gRPC; the server itself does not
implement those transport protocols.

## 6. Tests

A fixture wav with a known transcript (assert substring plus timestamp
monotonicity). Silence produces an empty transcript and success. A
truncated mp3 is `INVALID_ARGUMENT`. A wav, a flac, a webm and an mp4 cut
short, and a webm with a corrupt middle, still transcribe and carry the
matching `decode_warnings`; the clean fixtures carry none. The video fixture asserts audio
segments are present and the keyframe count matches the interval when
enabled, zero when not. A missing backend makes the process exit at
startup, not on the first RPC.

Audio models: the log-mel front end is checked against torchaudio's values
(`audio-features-test`), the CED graph against an independent PyTorch
forward pass over the published weights (`audio-event-model-test` on ggml's
CPU backend, `audio-event-model-cuda-test` and
`audio-event-model-openvino-test` on the device of a build with that
backend), the
safetensors reader against malformed files (`safetensors-test`), the
windowing and the summary on a model authored by the test
(`audio-event-tagger-test`), and the catalogue against the download
script's pins (`audio-model-catalog-test`). `asr-service-test` asserts a tag
window arrives while the client still holds the last media chunk, that every
window precedes the trailer, and the refusals.
