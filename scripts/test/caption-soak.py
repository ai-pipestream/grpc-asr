r"""Linux Transcribe soak. Run each mode against a fresh local server.

Generate bindings with grpcio-tools from the repository root:
  mkdir -p "$TMPDIR/py"
  python -m grpc_tools.protoc -Iproto --python_out="$TMPDIR/py" \
    --grpc_python_out="$TMPDIR/py" $(find proto -name '*.proto')
Start a fresh server for each mode with the same two models. For example,
on a free loopback port, with MODEL_DIR containing the downloaded weights:
  GRPC_ASR_BACKEND=cpu GRPC_ASR_CONCURRENCY=1 GRPC_ASR_LISTEN_ADDRESS=127.0.0.1:57841 \
    GRPC_ASR_MODELS_DIR="$MODEL_DIR" GRPC_ASR_MODELS=tiny.en \
    GRPC_ASR_AUDIO_CAPTION_MODELS=qwen3-asr-0.6b build/grpc-asr-server &
  pid=$!
After startup:
  PYTHONPATH="$TMPDIR/py" python scripts/test/caption-soak.py \
    127.0.0.1:57841 "$pid" build/_deps/whisper-src/samples/jfk.wav captions
  kill "$pid"
Repeat with transcription. Redirect stdout to a separate CSV for each run.
Use a speech WAV, e.g. the first two seconds of JFK or four copies joined
end to end (44 seconds, nine captions). Use a private port and verify the
server PID. For an allocator control, repeat with MALLOC_ARENA_MAX=2 on
glibc. Anonymous RSS plus swap includes free pages held by the allocator.
Compare live heap profiles before concluding that growth is a leak.
"""
import argparse
import csv
import sys
import time
import wave
from pathlib import Path

import grpc
from ai.pipestream.asr.v1 import asr_service_pb2 as pb
from ai.pipestream.asr.v1.asr_service_pb2_grpc import AsrServiceStub


def memory(proc):
    fields = dict(line.split()[:2] for line in (proc / "status").read_text().splitlines()
                  if line.startswith(("VmRSS:", "RssAnon:", "VmSwap:")))
    anon = int(fields["RssAnon:"])
    swap = int(fields["VmSwap:"])
    # Reading status can work even without permission to read smaps_rollup.
    try:
        rollup = (proc / "smaps_rollup").read_text()
    except (PermissionError, FileNotFoundError):
        rollup = ""
    detail = dict(line.split()[:2] for line in rollup.splitlines()
                  if line.startswith(("Pss:", "Anonymous:", "Swap:", "SwapPss:")))
    return [fields["VmRSS:"], anon, swap, anon + swap,
            *(detail.get(key) for key in ("Pss:", "Anonymous:", "Swap:", "SwapPss:"))]


def validate(stream, expected, duration_ms):
    complete = None
    finals = speech = captions = caption_tokens = 0
    for response in stream:
        if complete is not None:
            raise RuntimeError("event after trailer")
        event = response.WhichOneof("event")
        if event == "final_segment":
            finals += 1
            segment = response.final_segment
            if not segment.suppressed and segment.text.strip():
                speech += 1
        elif event == "audio_caption":
            captions += 1
            caption_tokens += response.audio_caption.generated_tokens
        elif event == "complete":
            complete = response.complete

    if complete is None or complete.decode_warnings:
        raise RuntimeError("missing trailer or incomplete decode")
    if not speech:
        raise RuntimeError("no unsuppressed final speech")
    if complete.segment_count != finals:
        raise RuntimeError(f"trailer reports {complete.segment_count} segments, saw {finals}")
    # The trailer counts decoded 16 kHz samples. Allow one millisecond for
    # resampling and integer conversion from the source WAV frame count.
    if abs(complete.duration_ms - duration_ms) > 1:
        raise RuntimeError(f"trailer duration {complete.duration_ms} ms, WAV {duration_ms} ms")
    summary = complete.audio_caption_summary
    if (captions != expected or summary.window_count != expected
            or complete.HasField("audio_caption_summary") != bool(expected)
            or summary.generated_tokens != caption_tokens or (expected and not caption_tokens)):
        raise RuntimeError(f"unexpected captions ({captions}, {summary})")
    return finals, speech, captions, caption_tokens, complete.duration_ms


def run(args):
    data = args.wav.read_bytes()
    with wave.open(str(args.wav)) as wav:
        duration_ms = wav.getnframes() * 1000 // wav.getframerate()
    options = pb.TranscribeOptions(model="tiny.en", language="en")
    expected = 0
    if args.mode == "captions":
        options.audio_captions.window_ms = 5000
        whole, tail = divmod(duration_ms, 5000)
        expected = whole + int(tail >= 1000)
        if not expected:
            raise ValueError("need at least one second of speech")

    def requests():
        yield pb.TranscribeRequest(options=options)
        for offset in range(0, len(data), 65536):
            yield pb.TranscribeRequest(chunk=pb.MediaChunk(data=data[offset:offset + 65536]))

    proc = Path(f"/proc/{args.pid}")
    memory(proc)  # Fail before sending any RPC if the PID is inaccessible.
    output = csv.writer(sys.stdout)
    output.writerow(["request", "seconds", "segments", "speech_segments",
                     "captions", "caption_tokens", "duration_ms",
                     "rss_kib", "anon_kib", "swap_kib", "anon_plus_swap_kib",
                     "pss_kib", "smaps_anon_kib", "smaps_swap_kib", "swap_pss_kib"])
    with grpc.insecure_channel(args.address) as channel:
        stub = AsrServiceStub(channel)
        for i in range(1, args.count + 1):
            start = time.monotonic()
            stream = stub.Transcribe(requests(), timeout=180)
            try:
                counts = validate(stream, expected, duration_ms)
            except RuntimeError as error:
                raise RuntimeError(f"request {i}: {error}") from error
            output.writerow([i, round(time.monotonic() - start, 3), *counts, *memory(proc)])
            sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address")
    parser.add_argument("pid", type=int)
    parser.add_argument("wav", type=Path)
    parser.add_argument("mode", choices=["captions", "transcription"])
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    run(args)
