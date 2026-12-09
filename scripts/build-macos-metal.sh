#!/bin/bash
set -euo pipefail
test "$(uname -s)" = Darwin && test "$(uname -m)" = arm64 || {
  echo 'Native Apple Silicon macOS is required; Linux Docker is not Metal.' >&2; exit 1;
}
test "$(sysctl -in sysctl.proc_translated 2>/dev/null || echo 0)" = 0 || exit 1
export PATH=/opt/homebrew/bin:$PATH
task_root=$(cd "$(dirname "$0")/.." && pwd)
cmake -S "$task_root" -B "$task_root/build-metal" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON -DGRPC_ASR_METAL=ON -DGRPC_ASR_NATIVE_DEMUX=ON \
  -DGRPC_ASR_SYSTEM_GRPC=ON -DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3 "$@"
nice -n 10 cmake --build "$task_root/build-metal" --parallel 2
# Homebrew's ffmpeg has no libvorbis encoder; the wrapper authors the Vorbis
# fixture with the native one. The code under test never runs it.
export GRPC_ASR_TEST_FIXTURE_FFMPEG="${GRPC_ASR_TEST_FIXTURE_FFMPEG:-python3 $task_root/tests/macos_fixture_ffmpeg.py}"
ctest --test-dir "$task_root/build-metal" --output-on-failure
