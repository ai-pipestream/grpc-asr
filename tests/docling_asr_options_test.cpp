// Docling-slim typed ASR fields on TranscribeOptions: engine / model_type /
// inline options. Unsupported engines and presets return UNIMPLEMENTED by
// name; whisper.cpp-servable presets resolve to a model id.

#include "engine/docling_asr_options.h"
#include "service/service_info_backend.h"

#include <cctype>
#include <iterator>
#include <print>
#include <string>

#include <google/protobuf/descriptor.h>

#include "fixture.h"

namespace asrv1 = ai::pipestream::asr::v1;
using asr::engine::apply_model_type_default;
using asr::engine::validate_docling_asr_options;
using asr::engine::whisper_cpp_model_for;

namespace {

void expect_ok(const asrv1::TranscribeOptions& options, const std::string& name) {
  const grpc::Status status = validate_docling_asr_options(options);
  require(status.ok(), name + ": expected OK, got " + status.error_message());
}

void expect_unimplemented(const asrv1::TranscribeOptions& options, const std::string& needle,
                          const std::string& name) {
  const grpc::Status status = validate_docling_asr_options(options);
  require(status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
          name + ": expected UNIMPLEMENTED, got " + std::to_string(status.error_code()) + " " +
              status.error_message());
  require(status.error_message().find(needle) != std::string::npos,
          name + ": message missing '" + needle + "': " + status.error_message());
}

void expect_invalid(const asrv1::TranscribeOptions& options, const std::string& needle,
                    const std::string& name) {
  const grpc::Status status = validate_docling_asr_options(options);
  require(status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
          name + ": expected INVALID_ARGUMENT, got " + status.error_message());
  require(status.error_message().find(needle) != std::string::npos,
          name + ": message missing '" + needle + "': " + status.error_message());
}

void verify_whisper_cpp_presets_map() {
  require(whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_WHISPER_TINY) == "tiny", "tiny");
  require(whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_WHISPER_BASE) == "base", "base");
  require(whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_WHISPER_SMALL) == "small", "small");
  require(whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_WHISPER_MEDIUM) == "medium", "medium");
  require(whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_WHISPER_LARGE) == "large-v3", "large");
  require(whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_WHISPER_TURBO) == "large-v3-turbo", "turbo");
  require(!whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_WHISPER_TINY_MLX).has_value(), "mlx");
  require(!whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_GRANITE_SPEECH_5_0_2B).has_value(),
          "granite");
  require(!whisper_cpp_model_for(asrv1::ASR_MODEL_TYPE_WHISPER_TINY_TRANSFORMERS).has_value(),
          "transformers preset");
}

void verify_engine_arms() {
  asrv1::TranscribeOptions options;
  options.set_model("tiny.en");
  expect_ok(options, "plain whisper.cpp");

  options.set_engine(asrv1::ASR_ENGINE_KIND_WHISPER_CPP);
  expect_ok(options, "explicit whisper_cpp");

  options.set_engine(asrv1::ASR_ENGINE_KIND_TRANSFORMERS);
  expect_unimplemented(options, "TRANSFORMERS", "transformers engine");

  options.set_engine(asrv1::ASR_ENGINE_KIND_MLX_WHISPER);
  expect_unimplemented(options, "MLX_WHISPER", "mlx engine");

  options.set_engine(asrv1::ASR_ENGINE_KIND_NATIVE_WHISPER);
  expect_unimplemented(options, "NATIVE_WHISPER", "native engine");

  options.set_engine(asrv1::ASR_ENGINE_KIND_REMOTE);
  expect_invalid(options, "REMOTE requires", "remote without remote options");
}

void verify_inline_options_unimplemented() {
  asrv1::TranscribeOptions options;
  options.set_model("tiny.en");
  options.mutable_transformers()->set_language("en");
  expect_unimplemented(options, "transformers", "transformers inline");

  options.Clear();
  options.set_model("tiny.en");
  options.mutable_mlx_whisper()->set_condition_on_previous_text(false);
  options.mutable_mlx_whisper()->set_hallucination_silence_threshold(1.5);
  options.mutable_mlx_whisper()->set_initial_prompt("vocab");
  expect_unimplemented(options, "mlx_whisper", "mlx inline with slim 2.145.0 fields");

  options.Clear();
  options.set_model("tiny.en");
  options.mutable_native_whisper()->set_condition_on_previous_text(true);
  expect_unimplemented(options, "native_whisper", "native inline");
}

void verify_model_type_resolution() {
  asrv1::TranscribeOptions options;
  options.set_model_type(asrv1::ASR_MODEL_TYPE_WHISPER_TINY);
  expect_ok(options, "tiny preset");
  apply_model_type_default(&options);
  require(options.model() == "tiny", "tiny preset fills model");

  options.Clear();
  options.set_model_type(asrv1::ASR_MODEL_TYPE_WHISPER_TINY_MLX);
  expect_unimplemented(options, "model_type", "mlx preset without model");

  options.Clear();
  options.set_model("tiny.en");
  options.set_model_type(asrv1::ASR_MODEL_TYPE_WHISPER_TINY_MLX);
  expect_unimplemented(options, "model_type", "explicit model cannot select an unsupported preset");

  options.Clear();
  options.set_model_type_raw("some-future-preset");
  expect_unimplemented(options, "model_type_raw", "raw without enum");
}

void verify_conflicts_and_unknown_values() {
  asrv1::TranscribeOptions options;
  options.set_model("tiny.en");
  options.set_model_type(static_cast<asrv1::AsrModelType>(999));
  expect_invalid(options, "model_type", "unknown enum with explicit model");
  options.clear_model_type();
  options.set_model_type_raw("future-backend");
  expect_unimplemented(options, "model_type_raw", "raw preset with explicit model");
  options.clear_model_type_raw();
  options.set_engine(asrv1::ASR_ENGINE_KIND_WHISPER_CPP);
  options.mutable_remote();
  expect_invalid(options, "engine", "local engine with remote options");
  options.clear_remote();
  options.mutable_mlx_whisper();
  expect_invalid(options, "engine", "local engine with mlx options");
  options.clear_engine();
  options.mutable_transformers();
  expect_invalid(options, "options", "multiple inline option messages");
  options.clear_transformers();
  options.mutable_remote();
  expect_invalid(options, "options", "remote and inline options");
}

void verify_task_and_task_raw() {
  asrv1::TranscribeOptions options;
  options.set_model("tiny.en");
  options.set_task(static_cast<asrv1::Task>(12345));
  expect_invalid(options, "TranscribeOptions.task", "unknown numeric task");

  options.Clear();
  options.set_model("tiny.en");
  options.set_task_raw("translate");
  expect_ok(options, "task_raw translate");
  apply_model_type_default(&options);
  require(options.task() == asrv1::TASK_TRANSLATE, "task_raw translate populates TASK_TRANSLATE");

  options.Clear();
  options.set_model("tiny.en");
  options.set_task_raw("  TASK_TRANSCRIBE ");
  expect_ok(options, "task_raw TASK_TRANSCRIBE");
  apply_model_type_default(&options);
  require(options.task() == asrv1::TASK_TRANSCRIBE,
          "task_raw TASK_TRANSCRIBE populates TASK_TRANSCRIBE");

  options.Clear();
  options.set_model("tiny.en");
  options.set_task(asrv1::TASK_TRANSCRIBE);
  options.set_task_raw("translate");
  expect_invalid(options, "conflicts with TranscribeOptions.task_raw",
                 "conflicting task and task_raw");

  options.Clear();
  options.set_model("tiny.en");
  options.set_task_raw("diarize-only");
  expect_invalid(options, "TranscribeOptions.task_raw", "unknown task_raw");
}

void verify_keep_media_option() {
  const auto* field = asrv1::TranscribeOptions::descriptor()->FindFieldByNumber(21);
  require(field != nullptr && field->name() == "keep_media",
          "TranscribeOptions.keep_media sits at tag 21");

  asrv1::TranscribeOptions unset;
  unset.set_model("tiny.en");
  require(!unset.has_keep_media() && !unset.keep_media(), "keep_media defaults unset");
  expect_ok(unset, "unset keep_media accepted");

  for (const bool flag : {true, false}) {
    asrv1::TranscribeOptions options;
    options.set_model("tiny.en");
    options.set_keep_media(flag);
    std::string bytes;
    require(options.SerializeToString(&bytes), "TranscribeOptions serializes");
    asrv1::TranscribeOptions decoded;
    require(decoded.ParseFromString(bytes), "TranscribeOptions parses");
    require(decoded.has_keep_media() && decoded.keep_media() == flag,
            "keep_media presence and value round-trip over protobuf");
    expect_ok(decoded, flag ? "keep_media=true accepted" : "keep_media=false accepted");
  }
}

// docling slim 2.158.0 AsrModelType members that gained a tag here (#5546
// registry): tag, docling id. Each enum value is named after its id in upper
// case, is a valid value, runs no whisper.cpp model, and is UNIMPLEMENTED by
// name rather than defaulted or refused as unknown.
void verify_registry_model_types() {
  struct Entry {
    int tag;
    const char* docling_id;
  };
  static constexpr Entry kEntries[] = {
      {49, "whisper_tiny_native"},          {50, "whisper_small_native"},
      {51, "whisper_medium_native"},        {52, "whisper_base_native"},
      {53, "whisper_large_native"},         {54, "whisper_turbo_native"},
      {55, "whisper_tiny_en_native"},       {56, "whisper_base_en_native"},
      {57, "whisper_small_en_native"},      {58, "whisper_medium_en_native"},
      {59, "whisper_distil_small_en_native"}, {60, "whisper_distil_medium_en_native"},
      {61, "whisper_distil_large_v3_native"}, {62, "whisper_distil_large_v3_5_native"},
      {63, "whisper_tiny_s2t"},             {64, "whisper_tiny_en_s2t"},
      {65, "whisper_base_s2t"},             {66, "whisper_base_en_s2t"},
      {67, "whisper_small_s2t"},            {68, "whisper_small_en_s2t"},
      {69, "whisper_distil_small_en_s2t"},  {70, "whisper_medium_s2t"},
      {71, "whisper_medium_en_s2t"},        {72, "whisper_distil_medium_en_s2t"},
      {73, "whisper_large_v3_s2t"},         {74, "whisper_distil_large_v3_s2t"},
      {75, "whisper_distil_large_v3_5_s2t"}, {76, "whisper_large_v3_turbo_s2t"},
  };
  static_assert(std::size(kEntries) == 28, "28 registry ids gained a tag");
  const google::protobuf::EnumDescriptor* descriptor = asrv1::AsrModelType_descriptor();
  for (const Entry& entry : kEntries) {
    std::string upper = entry.docling_id;
    for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    const auto* value = descriptor->FindValueByNumber(entry.tag);
    require(value != nullptr, std::string("tag exists for ") + entry.docling_id);
    require(value->name() == "ASR_MODEL_TYPE_" + upper,
            std::string("tag ") + std::to_string(entry.tag) + " is named for " + entry.docling_id +
                ", got " + std::string(value->name()));
    const auto model = static_cast<asrv1::AsrModelType>(entry.tag);
    require(asrv1::AsrModelType_IsValid(model), std::string(entry.docling_id) + " is valid");
    require(!whisper_cpp_model_for(model).has_value(),
            std::string(entry.docling_id) + " maps to no whisper.cpp model");
    asrv1::TranscribeOptions options;
    options.set_model_type(model);
    expect_unimplemented(options, "model_type",
                         std::string(entry.docling_id) + " is UNIMPLEMENTED, not defaulted");
    asrv1::TranscribeOptions wire_trip;
    std::string wire;
    require(options.SerializeToString(&wire) && wire_trip.ParseFromString(wire) &&
                wire_trip.has_model_type() && wire_trip.model_type() == model,
            std::string(entry.docling_id) + " round-trips over protobuf with presence");
  }
  // The two engine selectors keep their tags and still map to no model.
  require(descriptor->FindValueByNumber(13)->name() == "ASR_MODEL_TYPE_WHISPER_NATIVE" &&
              descriptor->FindValueByNumber(14)->name() == "ASR_MODEL_TYPE_WHISPER_S2T",
          "tags 13 and 14 keep their names");
  require(descriptor->value_count() == 1 + 48 + 28, "AsrModelType has 77 values (0 and 1 to 76)");
  require(descriptor->FindValueByNumber(77) == nullptr, "no tag past 76");
  asrv1::TranscribeOptions beyond;
  beyond.set_model_type(static_cast<asrv1::AsrModelType>(77));
  expect_invalid(beyond, "model_type", "a tag past 76 is an unknown value");
}

void verify_mlx_audio_options() {
  const auto* mlx_audio_field = asrv1::TranscribeOptions::descriptor()->FindFieldByNumber(22);
  require(mlx_audio_field != nullptr && mlx_audio_field->name() == "mlx_audio",
          "TranscribeOptions.mlx_audio sits at tag 22");

  asrv1::TranscribeOptions engine_only;
  engine_only.set_engine(asrv1::ASR_ENGINE_KIND_MLX_AUDIO);
  expect_unimplemented(engine_only, "MLX_AUDIO", "mlx_audio engine arm");

  asrv1::TranscribeOptions inline_opts;
  inline_opts.set_engine(asrv1::ASR_ENGINE_KIND_MLX_AUDIO);
  auto* cfg = inline_opts.mutable_mlx_audio();
  cfg->set_language("fr");
  cfg->set_max_new_tokens(2048);
  cfg->set_prompt("Initial prompt");
  cfg->set_revision("abcdef123456");
  cfg->add_supported_devices("mps");
  cfg->add_supported_devices("cpu");
  cfg->set_task(asrv1::TASK_TRANSLATE);
  cfg->set_task_raw("translate");
  cfg->set_transformers_fallback(false);
  cfg->set_trust_remote_code(true);

  std::string bytes;
  require(inline_opts.SerializeToString(&bytes), "mlx_audio options serialize");
  asrv1::TranscribeOptions decoded;
  require(decoded.ParseFromString(bytes), "mlx_audio options parse");
  require(decoded.has_mlx_audio() && decoded.mlx_audio().language() == "fr" &&
              decoded.mlx_audio().max_new_tokens() == 2048 &&
              decoded.mlx_audio().prompt() == "Initial prompt" &&
              decoded.mlx_audio().revision() == "abcdef123456" &&
              decoded.mlx_audio().supported_devices_size() == 2 &&
              decoded.mlx_audio().supported_devices(0) == "mps" &&
              decoded.mlx_audio().task() == asrv1::TASK_TRANSLATE &&
              decoded.mlx_audio().task_raw() == "translate" &&
              decoded.mlx_audio().has_transformers_fallback() &&
              !decoded.mlx_audio().transformers_fallback() &&
              decoded.mlx_audio().trust_remote_code(),
          "all 9 InlineAsrMlxAudioOptions fields round-trip over protobuf");

  decoded.clear_engine();
  expect_unimplemented(decoded, "mlx_audio", "mlx_audio inline options alone");

  decoded.set_engine(asrv1::ASR_ENGINE_KIND_WHISPER_CPP);
  expect_invalid(decoded, "engine", "whisper_cpp engine conflicts with mlx_audio");

  decoded.clear_engine();
  decoded.mutable_transformers();
  expect_invalid(decoded, "options", "mlx_audio conflicts with transformers");

  for (const auto model : {asrv1::ASR_MODEL_TYPE_WHISPER_TINY_MLX_WHISPER,
                           asrv1::ASR_MODEL_TYPE_WHISPER_TINY_MLX_AUDIO,
                           asrv1::ASR_MODEL_TYPE_PARAKEET_CTC_1_1B_MLX_AUDIO,
                           asrv1::ASR_MODEL_TYPE_PARAKEET_CTC_1_1B_TRANSFORMERS}) {
    asrv1::TranscribeOptions preset_opt;
    preset_opt.set_model_type(model);
    require(preset_opt.model_type_raw().empty(), "enum value does not coerce into model_type_raw");
    expect_unimplemented(preset_opt, "model_type", "new #5181 AsrModelType returns UNIMPLEMENTED");
  }

  verify_registry_model_types();

  asrv1::TranscribeOptions unknown_raw;
  unknown_raw.set_model_type_raw("future_unlisted_asr_model");
  require(!unknown_raw.has_model_type(), "unknown preset keeps model_type unset");
  expect_unimplemented(unknown_raw, "model_type_raw", "unknown model_type_raw returns UNIMPLEMENTED");
}

void verify_service_info_backend() {
  const auto* backend_field = asrv1::GetServiceInfoResponse::descriptor()->FindFieldByNumber(3);
  require(backend_field != nullptr && backend_field->name() == "backend",
          "GetServiceInfoResponse.backend sits at tag 3");
  const auto* enum_field = asrv1::GetServiceInfoResponse::descriptor()->FindFieldByNumber(15);
  require(enum_field != nullptr && enum_field->name() == "backend_enum",
          "GetServiceInfoResponse.backend_enum sits at tag 15");

  for (const auto& [name, expected] :
       {std::pair{"cpu", asrv1::COMPUTE_BACKEND_CPU},
        std::pair{"cuda", asrv1::COMPUTE_BACKEND_CUDA},
        std::pair{"openvino", asrv1::COMPUTE_BACKEND_OPENVINO},
        std::pair{"metal", asrv1::COMPUTE_BACKEND_METAL}}) {
    asrv1::GetServiceInfoResponse info;
    asr::populate_service_info_backend(name, &info);
    std::string wire;
    require(info.SerializeToString(&wire), "GetServiceInfoResponse serializes");
    asrv1::GetServiceInfoResponse decoded;
    require(decoded.ParseFromString(wire), "GetServiceInfoResponse parses");
    require(decoded.backend() == name && decoded.has_backend_enum() &&
                decoded.backend_enum() == expected,
            std::string("known backend sets both raw and backend_enum for ") + name);
  }

  asrv1::GetServiceInfoResponse unknown;
  asr::populate_service_info_backend("vulkan", &unknown);
  std::string wire;
  require(unknown.SerializeToString(&wire), "unknown backend serializes");
  asrv1::GetServiceInfoResponse decoded_unknown;
  require(decoded_unknown.ParseFromString(wire), "unknown backend parses");
  require(decoded_unknown.backend() == "vulkan" && !decoded_unknown.has_backend_enum() &&
              decoded_unknown.backend_enum() == asrv1::COMPUTE_BACKEND_UNSPECIFIED,
          "unknown backend sets only raw and leaves backend_enum unset");
}

}  // namespace

int main() {
  try {
    verify_conflicts_and_unknown_values();
    verify_whisper_cpp_presets_map();
    verify_engine_arms();
    verify_inline_options_unimplemented();
    verify_model_type_resolution();
    verify_task_and_task_raw();
    verify_keep_media_option();
    verify_mlx_audio_options();
    verify_service_info_backend();
  } catch (const std::exception& ex) {
    std::println(stderr, "FAIL: {}", ex.what());
    return 1;
  }
  std::println("ok");
  return 0;
}
