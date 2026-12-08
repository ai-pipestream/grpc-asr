#!/usr/bin/env bash
# Downloads the weights of one audio model from its publisher, after showing
# its licence and getting an OK.
#
# grpc-asr never ships model weights: not in its images, not in this
# repository. The operator who wants an audio model runs this, reads the
# licence, and answers OK; the files then come straight from the publisher's
# pinned revision and are checked against the SHA-256 the server pins too
# (src/engine/audio_model_catalog.cpp; tests/audio_model_catalog_test.cpp
# fails when the two lists differ). The server loads nothing else.
#
#   scripts/fetch-audio-models.sh ced-base /var/lib/grpc-asr/models
#   scripts/fetch-audio-models.sh --list
#
# Files land in <models-dir>/audio/<model-id>/, where the server finds them
# under GRPC_ASR_MODELS_DIR=<models-dir> once the model is named in the
# setting for its task (the script prints which when it is done).
#
# --accept-license answers the question for unattended setups (CI, an image
# an operator builds for their own cluster). It is still the operator's
# acceptance: pass it only after reading the licence the model's page states.
# A model marked non-commercial needs --accept-non-commercial-license
# instead, so the restriction cannot be accepted by a flag written for
# another model.
set -euo pipefail

# id|repository|revision|weights file|weights sha256|config file|config sha256|head file|head sha256|licence|non-commercial|task
# A model whose sizes are in its weights file alone has no config file, and a
# model in one weights file has no head file: those fields are empty.
pins() {
  cat <<'PINS'
pin ced-tiny|mispeech/ced-tiny|ace276d29dd0bb3f3517b0fa8cf300738c409019|model.safetensors|0e086f0cd62814c6def89001f3f25193f75955696f6975ef6800af31d00d6dd7|config.json|3a060c57c28b8138cf66bbab2c0dcab79f07c871b600f52a06f2652bf3cad2bd|||Apache-2.0|false|sound event tags
pin ced-mini|mispeech/ced-mini|26c3ebcae85d4330f4fc26763f029539a3afcda0|model.safetensors|e4070d02ca53ec7a1df83bbf779a0e70bc2bbc0a9bacde6330e1dc37c990b215|config.json|4036cba16f3759f5588e731029327969ff30a475fe23268fa698530cd7fd10ea|||Apache-2.0|false|sound event tags
pin ced-small|mispeech/ced-small|06bb40c5ec089e96867ebc5246be02441f4a71e4|model.safetensors|a495e319a620dec4c8b7ca7bb927667ed68169a9efc1a943ccbf5d5c6f9c0c71|config.json|8b76f3ed8b7a443cbcc7d124d23c7faf222e690f338e4753920697282978cac9|||Apache-2.0|false|sound event tags
pin ced-base|mispeech/ced-base|db3e14a8db4c21b56b165261c39649741a900e7f|model.safetensors|314935693ed1dcef07576ca0c41277c51c642f3847bc5eb03918c5277eb79af9|config.json|ac55e3cecfd75f3cd2e1b1a22ad3f74b4b197655efd7e3a14dd5228293b32dfb|||Apache-2.0|false|sound event tags
pin ecapa-voxceleb|speechbrain/spkrec-ecapa-voxceleb|0f99f2d0ebe89ac095bcc5903c4dd8f72b367286|embedding_model.ckpt|0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2|||||Apache-2.0|false|speaker embeddings
pin voxlingua107-ecapa|speechbrain/lang-id-voxlingua107-ecapa|0253049ae131d6a4be1c4f0d8b0ff483a0f8c8e9|embedding_model.ckpt|ab750d5c06d713477045fa798fab5d33e959dbc0dfe4de510a9a47844c79a19a|label_encoder.txt|9f566d83c4f19168be4a0bf86c0c7dac7d3264a95105bcbf33a7c32b83ccc17f|classifier.ckpt|a50d9024ff58d317031c9787d4c6c614d454a87a8ef32f9d36338cd3ff57adbc|Apache-2.0|false|spoken language
pin clap-htsat-unfused|laion/clap-htsat-unfused|8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a|pytorch_model.bin|1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb|||||Apache-2.0|false|audio embeddings
PINS
}

usage() {
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

accepted=false
accepted_non_commercial=false
list=false
arguments=()
for argument in "$@"; do
  case "$argument" in
    --accept-license) accepted=true ;;
    --accept-non-commercial-license) accepted_non_commercial=true ;;
    --list) list=true ;;
    -h|--help) usage ;;
    -*) echo "fetch-audio-models: unknown option $argument" >&2; exit 2 ;;
    *) arguments+=("$argument") ;;
  esac
done

if $list; then
  printf '%-19s %-19s %-22s %s\n' MODEL TASK LICENCE SOURCE
  while IFS='|' read -r id repository revision _ _ _ _ _ _ license non_commercial task; do
    id=${id#pin }
    $non_commercial && license="$license (non-commercial)"
    printf '%-19s %-19s %-22s %s\n' "$id" "$task" "$license" \
      "https://huggingface.co/$repository/tree/$revision"
  done < <(pins)
  exit 0
fi

[[ ${#arguments[@]} -ge 1 && ${#arguments[@]} -le 2 ]] || usage
model=${arguments[0]}
models_dir=${arguments[1]:-models}

pin=$(pins | grep -F "pin $model|" || true)
if [[ -z "$pin" ]]; then
  echo "fetch-audio-models: '$model' is not a model this build pins; --list names them" >&2
  exit 2
fi
IFS='|' read -r _ repository revision weights_file weights_sha256 config_file config_sha256 \
  head_file head_sha256 license non_commercial task <<<"$pin"

source_url="https://huggingface.co/$repository/tree/$revision"
destination="$models_dir/audio/$model"

verified() {
  [[ -f "$1" ]] && printf '%s  %s\n' "$2" "$1" | sha256sum -c - >/dev/null 2>&1
}
if verified "$destination/$weights_file" "$weights_sha256" &&
   { [[ -z "$config_file" ]] || verified "$destination/$config_file" "$config_sha256"; } &&
   { [[ -z "$head_file" ]] || verified "$destination/$head_file" "$head_sha256"; }; then
  echo "fetch-audio-models: $model is already in $destination and matches its pins"
  exit 0
fi

cat >&2 <<NOTICE

  Model       $model ($task)
  Publisher   https://huggingface.co/$repository
  Revision    $revision
  Licence     $license (read it on the model's page: $source_url)
NOTICE
if $non_commercial; then
  cat >&2 <<'NOTICE'
  Restriction NON-COMMERCIAL USE ONLY. The publisher does not allow these
              weights to be used commercially. grpc-asr reports the model as
              non-commercial wherever it reports it.
NOTICE
fi
cat >&2 <<NOTICE

  These weights are not part of grpc-asr. You are downloading them from the
  publisher to $destination, and you use them under the publisher's licence.

NOTICE

if $non_commercial; then
  ok=$accepted_non_commercial
  flag=--accept-non-commercial-license
else
  ok=$accepted
  flag=--accept-license
fi
if ! $ok; then
  if [[ ! -t 0 ]]; then
    echo "fetch-audio-models: no terminal to ask on; pass $flag once you accept the licence" >&2
    exit 1
  fi
  read -r -p "  Type OK to accept the licence and download: " answer
  if [[ "$answer" != "OK" ]]; then
    echo "fetch-audio-models: not accepted, nothing downloaded" >&2
    exit 1
  fi
fi

mkdir -p "$destination"
fetch() {
  local name=$1 digest=$2
  if verified "$destination/$name" "$digest"; then
    return
  fi
  local partial="$destination/.$name.partial"
  curl -fL --retry 5 --retry-all-errors -o "$partial" \
    "https://huggingface.co/$repository/resolve/$revision/$name"
  if ! printf '%s  %s\n' "$digest" "$partial" | sha256sum -c - >/dev/null; then
    rm -f "$partial"
    echo "fetch-audio-models: $name from $source_url does not match its pinned SHA-256;" \
      "nothing was kept" >&2
    exit 1
  fi
  mv "$partial" "$destination/$name"
}
[[ -z "$config_file" ]] || fetch "$config_file" "$config_sha256"
[[ -z "$head_file" ]] || fetch "$head_file" "$head_sha256"
fetch "$weights_file" "$weights_sha256"
case "$task" in
  "sound event tags") setting=GRPC_ASR_AUDIO_EVENT_MODELS ;;
  "speaker embeddings") setting=GRPC_ASR_SPEAKER_EMBEDDING_MODELS ;;
  "spoken language") setting=GRPC_ASR_LANGUAGE_ID_MODELS ;;
  "audio embeddings") setting=GRPC_ASR_AUDIO_EMBEDDING_MODELS ;;
  *) echo "fetch-audio-models: no server setting is known for task '$task'" >&2; exit 1 ;;
esac
echo "fetch-audio-models: $model is in $destination; serve it with" \
  "GRPC_ASR_MODELS_DIR=$models_dir $setting=$model"
