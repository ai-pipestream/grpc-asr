#!/usr/bin/env bash
# GPU placement receipt for the CUDA image (#34): proves Whisper runs whole on
# the NVIDIA GPU (conv, encoder, cross-attention and decoder), that the
# server process holds GPU memory, and that a missing GPU, a device index
# CUDA does not have, or warmup off stops startup instead of running on CPU.
#
#   scripts/test/gpu-placement-cuda-test.sh <cuda-image> <models-dir>
#
# <models-dir> holds the ggml-<name>.bin weights to serve. Set
# GRPC_ASR_MODELS (e.g. "tiny.en,base") when the directory also holds files
# that are not Whisper weights, such as a VAD or Parakeet model. Needs a host
# with an NVIDIA GPU and the container toolkit (`docker run --gpus all`);
# krick's RTX 4080 is the fleet's. Without one the test FAILS; it never
# skips, so a host that lost its GPU cannot pass.
#
# Checks, in order:
#   1. no GPU in the container: startup must fail (the image's CUDA build
#      cannot load without the driver, or CUDA sees no device);
#   2. GRPC_ASR_CUDA_DEVICE one past the last card: startup must fail with
#      the server's own "names no CUDA device" (whisper.cpp would have run
#      on the CPU and the server would have reported "cuda");
#   3. GRPC_ASR_WARMUP=0: startup must fail (the warmup pass carries the
#      placement check);
#   4. with the GPU: every loaded model must log "full graph on CUDA<n>
#      (<card name>)" with all compute nodes of all four Whisper graphs on
#      the device, the off-device counter must read 0, and the server PID must
#      hold GPU memory (nvidia-smi, or opt-in nvmap on Jetson Orin);
#   5. with GRPC_ASR_PARAKEET_MODEL set (#35): the same with Parakeet as the
#      streaming model, with the compute nodes of its encoder, predictor and
#      joint graphs on the device, and more GPU memory in use than in step 4;
#   6. with GRPC_ASR_AUDIO_EVENT_MODELS (e.g. "ced-base"),
#      GRPC_ASR_SPEAKER_EMBEDDING_MODELS (e.g. "ecapa-voxceleb"),
#      GRPC_ASR_LANGUAGE_ID_MODELS (e.g. "voxlingua107-ecapa"),
#      GRPC_ASR_AUDIO_EMBEDDING_MODELS (e.g. "clap-htsat-unfused") or
#      GRPC_ASR_AUDIO_CAPTION_MODELS (e.g. "qwen3-asr-0.6b") set, the
#      models downloaded into <models-dir>/audio/ with
#      scripts/fetch-audio-models.sh: each audio model must log that it
#      loaded on CUDA<n> with every compute node on the device, its
#      off-device counter must read 0, and more GPU memory must be in use
#      than in step 4.
set -euo pipefail
image=${1:?cuda image}
models=${2:?models dir}
models=$(cd "$models" && pwd)
work=$(mktemp -d)
server=grpc-asr-gpu-placement-cuda-$$
cleanup() {
  if docker inspect "$server" >/dev/null 2>&1; then
    echo "== server log (tail)"
    docker logs "$server" 2>&1 | tail -40 || true
    docker rm -f "$server" >/dev/null 2>&1 || true
  fi
  rm -rf "$work"
}
trap cleanup EXIT
fail() { echo "gpu-placement-cuda: FAIL: $*" >&2; exit 1; }

# Orin uses shared memory. Its nvidia-smi returns [N/A] even for the
# process running the model. Keep the desktop gate as the default. Never
# infer a server allocation from global GPU load or system memory usage.
server_memory_mib() {
  local pid=$1 ctrl kib driver host_hash loaded_hash
  [[ $pid =~ ^[1-9][0-9]*$ ]] || fail "invalid server PID"
  if [[ ${GRPC_ASR_TEST_JETSON_NVMAP:-0} == 0 ]]; then
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits |
      awk -F', ' -v pid="$pid" '$1 == pid { print $2 }'
    return
  fi
  [[ $GRPC_ASR_TEST_JETSON_NVMAP == 1 && $(uname -m) == aarch64 ]] &&
    grep -Fzxq nvidia,tegra234 /proc/device-tree/compatible ||
    fail "GRPC_ASR_TEST_JETSON_NVMAP=1 requires Jetson Orin"
  local -a reader=()
  if (( EUID != 0 )); then reader=(sudo -n); fi
  ctrl=$("${reader[@]}" find "/proc/$pid/fd" -maxdepth 1 -type l \
          -lname '/dev/nvgpu/igpu*/ctrl' -printf '%l\n' -quit)
  [[ -n $ctrl ]] || fail "no integrated GPU control handle for PID $pid"
  # Require one live L4T driver mapping, never the build stub. Resolve
  # the mapped path in the server's mount namespace, then compare bytes.
  driver=$("${reader[@]}" cat "/proc/$pid/maps" |
    awk '/\/libcuda\.so(\.|[[:space:]]|$)/ {
      if ($6 !~ /^\/opt\/nvidia\/l4t-gpu-libs\/nvgpu\/libcuda\.so\.1(\.[0-9]+)*$/ ||
          NF != 6 || (path && path != $6)) bad=1
      path=$6
      if ($2 ~ /x/) executable=1
    }
    END { if (bad || !executable) exit 1; print path }') ||
    fail "no unique executable L4T CUDA driver mapping for PID $pid"
  host_hash=$(sha256sum /opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1)
  loaded_hash=$("${reader[@]}" sha256sum "/proc/$pid/root$driver")
  host_hash=${host_hash%% *}
  loaded_hash=${loaded_hash%% *}
  [[ $host_hash =~ ^[0-9a-f]{64}$ && $loaded_hash == "$host_hash" ]] ||
    fail "server CUDA driver differs from host L4T driver"
  echo "Jetson PID $pid maps $driver matching host SHA256 $host_hash" >&2
  kib=$("${reader[@]}" cat /sys/kernel/debug/nvmap/iovmm/clients |
    awk -v pid="$pid" '
      $3 == pid {
        if ($1 != "user" || $2 != "grpc-asr-server" || NF != 4 || $4 !~ /^[1-9][0-9]*K$/) bad=1
        count++; size=$4
      }
      END { if (bad || count != 1) exit 1; sub(/K$/, "", size); print size }
    ') || fail "no unique positive nvmap allocation for PID $pid"
  [[ $(docker inspect -f '{{.State.Pid}}' "$server") == "$pid" ]] || fail "server PID changed"
  echo "Jetson PID $pid holds $ctrl and ${kib} KiB in nvmap" >&2
  echo "$((kib / 1024))"
}

command -v nvidia-smi >/dev/null 2>&1 || fail "no nvidia-smi on this host; this test needs the NVIDIA GPU"
cards=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$cards" -gt 0 ] || fail "nvidia-smi lists no GPU"
ls "$models"/ggml-*.bin >/dev/null 2>&1 || fail "no ggml-*.bin weights in $models"
base_env=(-e GRPC_ASR_BACKEND=cuda -e GRPC_ASR_METRICS_ADDRESS=0.0.0.0:9464)
[ -z "${GRPC_ASR_MODELS:-}" ] || base_env+=(-e "GRPC_ASR_MODELS=$GRPC_ASR_MODELS")
run_args=(--read-only --tmpfs /tmp -v "$models:/models:ro")

# A startup that must fail: exits non-zero within the timeout, never comes up
# listening, and its log carries the expected text. Later -e arguments
# override base_env.
expect_startup_failure() {
  local label=$1 text=$2; shift 2
  echo "== $label: startup must fail"
  set +e
  timeout 300 docker run --rm "${run_args[@]}" "${base_env[@]}" "$@" "$image" > "$work/fail.log" 2>&1
  local code=$?
  set -e
  grep -E "Startup failed|libcuda|CUDA|GRPC_ASR_" "$work/fail.log" | head -3 || true
  [ "$code" != 0 ] && [ "$code" != 124 ] || fail "$label: startup exit $code, wanted a failure"
  grep -qF "$text" "$work/fail.log" || fail "$label: log lacks '$text'"
  ! grep -q "grpc-asr listening on" "$work/fail.log" || fail "$label: the server came up"
  echo "failed as required (exit $code)"
}

# Without --gpus the CUDA build cannot even load (the driver library is
# missing); either that or the server's own refusal is a failure, never a
# CPU run.
echo "== no GPU in the container: startup must fail"
set +e
timeout 300 docker run --rm "${run_args[@]}" "${base_env[@]}" "$image" > "$work/nogpu.log" 2>&1
code=$?
set -e
head -3 "$work/nogpu.log"
[ "$code" != 0 ] && [ "$code" != 124 ] || fail "no GPU: startup exit $code, wanted a failure"
grep -Eq 'error while loading shared libraries: libcuda[.]so[.]1: cannot open shared object file|Startup failed: GRPC_ASR_BACKEND=cuda: GRPC_ASR_CUDA_DEVICE=0 names no CUDA device' "$work/nogpu.log" ||
  fail "no GPU: expected the missing driver or CUDA device error"
! grep -q "grpc-asr listening on" "$work/nogpu.log" || fail "no GPU: the server came up"
echo "failed as required (exit $code)"

expect_startup_failure "device past the last card" "names no CUDA device" \
  --gpus all -e "GRPC_ASR_CUDA_DEVICE=$cards"
expect_startup_failure "no warmup" "GRPC_ASR_WARMUP=0 cannot be combined with GRPC_ASR_BACKEND=cuda" \
  --gpus all -e GRPC_ASR_WARMUP=0

echo "== boot with the GPU"
docker run -d --name "$server" -p 127.0.0.1::9464 "${run_args[@]}" "${base_env[@]}" \
  --gpus all "$image" >/dev/null
listening=false
for _ in $(seq 1 600); do
  if docker logs "$server" 2>&1 | grep -q "grpc-asr listening on"; then listening=true; break; fi
  [ "$(docker inspect -f '{{.State.Running}}' "$server")" = true ] || break
  sleep 1
done
[ "$listening" = true ] || fail "server did not come up"
docker logs "$server" > "$work/boot.log" 2>&1
grep -E "grpc-asr (cuda|placement):" "$work/boot.log" || true

grep -q "^grpc-asr cuda: GRPC_ASR_CUDA_DEVICE=0 is ggml device CUDA0 (" "$work/boot.log" ||
  fail "the log does not name CUDA device 0 with the card's name"
grep "^grpc-asr placement: " "$work/boot.log" > "$work/placement.txt" || fail "no placement line"
loaded=$(grep -c "^grpc-asr model loaded: " "$work/boot.log")
[ "$(wc -l < "$work/placement.txt")" = "$loaded" ] ||
  fail "$loaded model(s) loaded but not as many placement lines"
# Every line: the full graph on CUDA, and for each of the four graphs
# "<nodes on device>/<compute nodes>" equal and above zero.
awk '
  !/ full graph on CUDA[0-9]+ \(.+\); compute nodes on the device: / { print "not the full graph on CUDA: " $0; bad = 1; next }
  {
    counts = $0; sub(/.*compute nodes on the device: /, "", counts)
    n = split(counts, stage, ", ")
    if (n != 4) { print "expected four graphs: " $0; bad = 1; next }
    split("conv encoder cross decoder", want, " ")
    for (i = 1; i <= 4; i++) {
      fields = split(stage[i], part, " "); split(part[2], frac, "/")
      if (fields != 2 || part[1] != want[i] || part[2] !~ /^[1-9][0-9]*\/[1-9][0-9]*$/ ||
          frac[1] != frac[2]) {
        print "graph " want[i] " is not fully on the device: " $0; bad = 1
      }
    }
  }
  END { exit bad }' "$work/placement.txt" || fail "placement is not complete"

port=$(docker port "$server" 9464/tcp | head -1 | sed 's/.*://')
curl -sf "http://127.0.0.1:$port/metrics" > "$work/metrics.prom"
grep -qx 'grpc_asr_whisper_off_device_nodes_total 0' "$work/metrics.prom" ||
  fail "grpc_asr_whisper_off_device_nodes_total is not 0"

if [[ ${GRPC_ASR_TEST_JETSON_NVMAP:-0} == 1 ]]; then
  grep -Fxq 'grpc-asr cuda: GRPC_ASR_CUDA_DEVICE=0 is ggml device CUDA0 (Orin)' "$work/boot.log" ||
    fail "expected the Orin CUDA device"
  if grep -Fv ' full graph on CUDA0 (Orin);' "$work/placement.txt"; then
    fail "expected all Whisper graphs on the Orin CUDA device"
  fi
  echo "Orin Whisper off-device nodes: 0"
fi
pid=$(docker inspect -f '{{.State.Pid}}' "$server")
held=$(server_memory_mib "$pid")
[ -n "$held" ] && [ "$held" -gt 0 ] || fail "no GPU memory for the server process"
echo "GPU memory held by the server after warmup: $held MiB"
docker rm -f "$server" >/dev/null

# Step 5: Parakeet as the streaming model, when GRPC_ASR_PARAKEET_MODEL names
# a ggml Parakeet file.
if [ -n "${GRPC_ASR_PARAKEET_MODEL:-}" ]; then
  parakeet_dir=$(cd "$(dirname "$GRPC_ASR_PARAKEET_MODEL")" && pwd)
  parakeet_file=$(basename "$GRPC_ASR_PARAKEET_MODEL")
  echo "== boot with the GPU and Parakeet as the streaming model"
  docker run -d --name "$server" -p 127.0.0.1::9464 "${run_args[@]}" "${base_env[@]}" \
    -v "$parakeet_dir:/parakeet:ro" -e GRPC_ASR_STREAM_BACKEND=parakeet \
    -e "GRPC_ASR_PARAKEET_MODEL_PATH=/parakeet/$parakeet_file" --gpus all "$image" >/dev/null
  listening=false
  for _ in $(seq 1 600); do
    if docker logs "$server" 2>&1 | grep -q "grpc-asr listening on"; then listening=true; break; fi
    [ "$(docker inspect -f '{{.State.Running}}' "$server")" = true ] || break
    sleep 1
  done
  [ "$listening" = true ] || fail "server with Parakeet did not come up"
  docker logs "$server" > "$work/parakeet.log" 2>&1
  grep -E "\(Parakeet\)|VAD" "$work/parakeet.log" || true
  line=$(grep "^grpc-asr placement: .* (Parakeet) full graph on CUDA[0-9]* (" "$work/parakeet.log" || true)
  [ -n "$line" ] || fail "no Parakeet placement line on CUDA"
  echo "$line" | awk '
    {
      counts = $0; sub(/.*compute nodes on the device: /, "", counts)
      n = split(counts, stage, ", ")
      if (n != 3) { print "expected encoder, predictor and joint: " $0; exit 1 }
      split("encoder predictor joint", want, " ")
      for (i = 1; i <= n; i++) {
        split(stage[i], part, " "); split(part[2], frac, "/")
        if (part[1] != want[i] || frac[1] != frac[2] || frac[2] + 0 <= 0) {
          print "graph " want[i] " is not fully on the device: " $0; exit 1
        }
      }
    }' || fail "Parakeet placement is not complete"
  pid=$(docker inspect -f '{{.State.Pid}}' "$server")
  with_parakeet=$(server_memory_mib "$pid")
  [ -n "$with_parakeet" ] && [ "$with_parakeet" -gt "$held" ] ||
    fail "GPU memory with Parakeet (${with_parakeet:-none} MiB) is not above Whisper only ($held MiB)"
  echo "GPU memory with Parakeet: $with_parakeet MiB"
  docker rm -f "$server" >/dev/null
fi
# Step 6: audio models beside Whisper, when GRPC_ASR_AUDIO_EVENT_MODELS,
# GRPC_ASR_SPEAKER_EMBEDDING_MODELS, GRPC_ASR_LANGUAGE_ID_MODELS,
# GRPC_ASR_AUDIO_EMBEDDING_MODELS or GRPC_ASR_AUDIO_CAPTION_MODELS names them. Same rule as Whisper: on the
# card, whole, or no startup.
audio_models="${GRPC_ASR_AUDIO_EVENT_MODELS:-},${GRPC_ASR_SPEAKER_EMBEDDING_MODELS:-},${GRPC_ASR_LANGUAGE_ID_MODELS:-},${GRPC_ASR_AUDIO_EMBEDDING_MODELS:-},${GRPC_ASR_AUDIO_CAPTION_MODELS:-}"
audio_models=${audio_models//,/ }
if [ -n "${audio_models// /}" ]; then
  echo "== boot with the GPU and audio models: $audio_models"
  docker run -d --name "$server" -p 127.0.0.1::9464 "${run_args[@]}" "${base_env[@]}" \
    -e "GRPC_ASR_AUDIO_EVENT_MODELS=${GRPC_ASR_AUDIO_EVENT_MODELS:-}" \
    -e "GRPC_ASR_SPEAKER_EMBEDDING_MODELS=${GRPC_ASR_SPEAKER_EMBEDDING_MODELS:-}" \
    -e "GRPC_ASR_LANGUAGE_ID_MODELS=${GRPC_ASR_LANGUAGE_ID_MODELS:-}" \
    -e "GRPC_ASR_AUDIO_EMBEDDING_MODELS=${GRPC_ASR_AUDIO_EMBEDDING_MODELS:-}" \
    -e "GRPC_ASR_AUDIO_CAPTION_MODELS=${GRPC_ASR_AUDIO_CAPTION_MODELS:-}" \
    --gpus all "$image" >/dev/null
  listening=false
  for _ in $(seq 1 600); do
    if docker logs "$server" 2>&1 | grep -q "grpc-asr listening on"; then listening=true; break; fi
    [ "$(docker inspect -f '{{.State.Running}}' "$server")" = true ] || break
    sleep 1
  done
  [ "$listening" = true ] || fail "server with audio models did not come up"
  docker logs "$server" > "$work/audio.log" 2>&1
  grep "^grpc-asr audio model " "$work/audio.log" || true
  for model in $audio_models; do
    line=$(grep "^grpc-asr audio model loaded: $model (.*) on CUDA[0-9]* (" "$work/audio.log" || true)
    [ -n "$line" ] || fail "audio model $model did not load on CUDA"
    echo "$line" | awk '
      {
        counts = $0; sub(/.*compute nodes on the device: /, "", counts); sub(/[;,].*/, "", counts)
        split(counts, frac, "/")
        if (frac[1] != frac[2] || frac[2] + 0 <= 0) { print "not fully on the device: " $0; exit 1 }
      }' || fail "audio model $model placement is not complete"
  done
  port=$(docker port "$server" 9464/tcp | head -1 | sed 's/.*://')
  curl -sf "http://127.0.0.1:$port/metrics" > "$work/audio.prom"
  grep -qx 'grpc_asr_audio_model_off_device_nodes_total 0' "$work/audio.prom" ||
    fail "grpc_asr_audio_model_off_device_nodes_total is not 0"
  grep -qx 'grpc_asr_whisper_off_device_nodes_total 0' "$work/audio.prom" ||
    fail "grpc_asr_whisper_off_device_nodes_total is not 0 with audio models loaded"
  pid=$(docker inspect -f '{{.State.Pid}}' "$server")
  with_audio=$(server_memory_mib "$pid")
  [ -n "$with_audio" ] && [ "$with_audio" -gt "$held" ] ||
    fail "GPU memory with audio models (${with_audio:-none} MiB) is not above Whisper only ($held MiB)"
  echo "GPU memory with audio models: $with_audio MiB (Whisper only: $held MiB)"
  docker rm -f "$server" >/dev/null
fi
echo "gpu-placement-cuda: ok"
