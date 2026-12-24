# AGENTS.md: grpc-asr

This is the canonical **grpc-asr** implementation. Preserve the existing
AsrService contract while consolidating the native media and speech-worker
interfaces in this repository. `streaming/` came from whisper-grpc commit
b440304b304a016297763138d227b6a2987621be; it is maintained here now.
Do not restore a separate media-server executable or duplicate Whisper model
loading in the production runtime. Streaming Whisper uses the existing pool.

## Read this first, in order

1. This file
2. `docs/architecture.md`: fleet boundary, language, what we refuse to own
3. `docs/design.md`: wire API sketch, Document mapping, tests
4. `docs/guidelines.md`: fleet rules (streaming, proto, git, tests)

Do not start coding until those four are in your context. If architecture
and an existing sibling disagree on *process* (diskless, health, buf),
follow the sibling. If they disagree on *product* (live stream, Document
plane), follow architecture.md.

## This service

gRPC ASR collector (whisper.cpp) for audio and video, projecting transcripts into the gRParse Document data plane

- **Language:** C++ (whisper.cpp). ffmpeg/memfd for video containers and Ogg (Vorbis/Opus).
- **Copy from:** /work/main/grpc-services/gRParse (CMake, health, metrics) and /work/main/grpc-services/grpc-libreoffice (C++ gRPC server shape)
- **Stack:** whisper.cpp with CUDA and OpenVINO builds as first-class. No openai-whisper Python. Fail loud if the backend or model file is missing.
- **Live stream:** MediaInfo, then PartialSegment/FinalSegment as the decoder commits, optional Keyframe, then TranscriptComplete.

## Definition of done (v1)

Transcribe bidi stream, model pool, duration/byte caps, fixture wav test, video demux test, Dockerfile, health+reflection.

Also: README with build/run; proto lint clean; tests that fail if someone
turns the stream back into a batch (assert an event before the input is
fully consumed, or per-item events before Complete).

## Workspace

Checkout path: `/work/main/grpc-services/grpc-asr`.
Git: `origin` = Forgejo (push `main` here). `github` = GitHub mirror.
Never merge GitHub `main`. See `docs/guidelines.md`.

gRParse already dials AsrService through `GRPARSE_ASR_TARGET`. Changes to the
collector contract must also update its vendored gRParse and demo-shell copies.

## Pull requests, reviews and merges

- Pull requests go into `develop`, which is based on main. A draft is work in
  progress. No CI builds it, because every build here compiles gRPC first.
- A pull request that is ready is merged into `develop`. Whoever merges it
  closes its issues, with what proves them done. What is found on the way is
  fixed in the same pull request, not put into a follow-up issue.
- The long CI runs are on `develop` only. `scripts/ci-plan.sh` lists what runs
  when. Run the tests on your own machine before you call a pull request ready.
- The merged version on `develop` gets two to three review passes, by how
  complex it is, from different reviewers who did not write it. They are posted
  on the pull request from `develop` to main. It is merged with two `PASS`
  verdicts at its head, no unresolved `BLOCK`, and green checks. If main has
  something that `develop` lacks, it is merged into `develop` first. Afterwards
  `develop` is brought up to main.
- Dependency bumps keep the rule that gRParse's `AGENTS.md` gives for them.
- A pull request that breaks `develop` is reverted there, and the rest goes on
  without it.
- Only an urgent fix goes straight into main, as a pull request of its own and
  never as a push. It gets the whole CI and the same reviews, and main is
  merged back into `develop` afterwards.
- A reviewer may fix a draft, and says so in a comment on it before starting.
- A `BLOCK` means a problem in the code, and the reviewer names it: the file
  and the behaviour that is wrong. CI that has not finished, a reviewer
  standing aside or recusing, and a conflict are not a `BLOCK`.
- A new commit alone does not resolve a `BLOCK`. Its reviewer withdraws it
  with a later `PASS`, or a reviewer of the new head says in the `PASS` that
  the finding is fixed.
- No test is removed or weakened to make any of this pass.
- No script checks these rules in this repository yet. They come before any
  other line in it about pushing to `main` or merging it, here or on Forgejo.
