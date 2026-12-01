#pragma once
#include "speech.h"
#include "ggml-backend.h"
namespace media {
// Where the native Parakeet graph runs: the CPU, or a ggml GPU device given by
// its index among GPU-type devices (how parakeet_context_params counts).
// `backend` is what the hypotheses report as their execution backend.
struct ParakeetDevice {
  bool use_gpu = false;
  int gpu_index = 0;
  std::string backend = "cpu";
};
class ParakeetModel final : public SpeechBackend {
 public:
  ParakeetModel(std::span<const char> model, std::string model_id, int threads,
                ParakeetDevice device = {});
  ~ParakeetModel() override;
  // True when the model's state opened `device` (parakeet.cpp runs on the CPU
  // alone when the selected GPU fails to initialize).
  bool opened(ggml_backend_dev_t device) const;
  // One inference over a second of silence, so every graph has run once.
  void warmup();
  std::string execution_backend() const override;
  void validate_options(const mediapb::SpeechOptions&) const override;
  std::vector<mediapb::TranscriptSegment> infer(const SpeechWindow&, uint32_t,
      const mediapb::SpeechOptions&, const std::function<bool()>&) override;
  const std::string& model_hash() const override;
  const std::string& model_id() const override;
  int threads() const override;
  std::optional<bool> multilingual_capability() const override { return std::nullopt; }
  bool supports_translation() const override { return false; }
  bool supports_language_hint() const override { return false; }
  bool reports_language() const override { return false; }
  std::optional<uint32_t> minimum_encoder_context_ms() const override { return 4000; }
  std::optional<mediapb::EncoderContext> encoder_context(size_t samples) const override;
  mediapb::SpeechBackendKind backend_kind() const override { return mediapb::SPEECH_BACKEND_KIND_PARAKEET; }
  std::string engine_version() const override;
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
