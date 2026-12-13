#include "engine/audio_caption_model.h"

#include <algorithm>
#include <array>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "llama-ext.h"
#include "llama.h"
#include "metrics.h"
#include "mtmd-helper.h"
#include "mtmd.h"

// cmake/PatchLlamaPlacement.cmake
extern "C" {
typedef void (*asr_llama_placement_fn)(void* user, const char* stage, ggml_backend_sched_t sched,
                                       struct ggml_cgraph* graph);
void asr_llama_set_placement_observer(asr_llama_placement_fn fn, void* user);
void asr_llama_set_one_input_graph(int on);
void asr_mtmd_set_fixed_audio_window(int on);
#ifdef GRPC_ASR_OPENVINO_BUILD
// cmake/PatchGgmlOpenvino.cmake, edit 5
void asr_ggml_openvino_set_text_model(int on);
#endif
}

namespace asr::engine {

namespace {

// llama.cpp's graph observer is one per process, and libmtmd's helpers are
// not thread safe; every inference of every caption model takes this lock.
std::mutex g_inference;

// Tokens the text model takes in one step of a prompt.
constexpr uint32_t kStepTokens = 512;

void quiet_log(enum ggml_log_level level, const char* text, void* /*user*/) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    }
}

void start_backend_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_backend_init();
        llama_log_set(quiet_log, nullptr);
        mtmd_log_set(quiet_log, nullptr);
        mtmd_helper_log_set(quiet_log, nullptr);
    });
}

struct ChunksDeleter {
    void operator()(mtmd_input_chunks* chunks) const { mtmd_input_chunks_free(chunks); }
};
struct BitmapDeleter {
    void operator()(mtmd_bitmap* bitmap) const { mtmd_bitmap_free(bitmap); }
};

// Tokens are byte pieces: a character of several bytes can be split over
// two tokens, so text that stops early (token limit, stop) can end inside
// one. Drops such an unfinished character; text that ran to the model's own
// end is whole.
void drop_unfinished_utf8(std::string& text) {
    size_t start = text.size();
    size_t continuation = 0;
    while (start > 0 && continuation < 3 &&
           (static_cast<unsigned char>(text[start - 1]) & 0xC0U) == 0x80U) {
        start--;
        continuation++;
    }
    if (start == 0) {
        return;
    }
    const unsigned char lead = static_cast<unsigned char>(text[start - 1]);
    const size_t expected =
        lead >= 0xF0U ? 3 : lead >= 0xE0U ? 2 : lead >= 0xC0U ? 1 : 0;
    if (expected != continuation && lead >= 0xC0U) {
        text.resize(start - 1);
    }
}

}  // namespace

AudioCaptionModel::AudioCaptionModel(std::string id, const std::string& model_path,
                                     const std::string& projector_path,
                                     const AudioModelDevice& device, int threads,
                                     AudioCaptionLimits limits)
    : id_(std::move(id)), device_(device), limits_(limits), threads_(std::max(1, threads)) {
    start_backend_once();
    const std::string what = "audio caption model '" + id_ + "'";
    required_device_ = device_.device != nullptr
                           ? device_.device
                           : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    // ggml's OpenVINO backend translates a graph once, compiles it for the
    // device, and runs that for every later graph of the same size and end
    // names. llama.cpp and libmtmd build a different graph per kind of step
    // (tokens or audio rows in, a token asked for or not) and per audio
    // length, so there the two are built to one fixed graph each
    // (cmake/PatchLlamaFixedGraphs.cmake): one compiled text model and one
    // compiled audio encoder, each holding its weights on the device once.
    fixed_graphs_ =
        device_.device != nullptr &&
        std::string_view(ggml_backend_reg_name(ggml_backend_dev_backend_reg(device_.device))) ==
            "OPENVINO";
    const std::lock_guard<std::mutex> lock(g_inference);
    try {
        asr_llama_set_one_input_graph(fixed_graphs_ ? 1 : 0);
        asr_mtmd_set_fixed_audio_window(fixed_graphs_ ? 1 : 0);
#ifdef GRPC_ASR_OPENVINO_BUILD
        // Two things the Arc B70 needs from the backend once a text model is
        // in the process, asked for before the context below is created and
        // for as long as the process lives: the attention cache goes to
        // every step at its full size (cut to the positions in use, the
        // server's card memory grew 169 MiB per 11 s caption and never came
        // back), and graph runs go one at a time (a text step and a Whisper
        // step inside the GPU plugin together stopped for good in the
        // driver). Whisper's requests no longer overlap on the device then;
        // that is the price of a caption model on this backend today.
        if (fixed_graphs_) {
            asr_ggml_openvino_set_text_model(1);
        }
#endif
        // One device, every layer on it. An empty device list is llama.cpp's
        // word for "host memory only", which is what the cpu backend asks
        // for even in a build that carries a GPU backend.
        std::array<ggml_backend_dev_t, 2> devices{device_.device, nullptr};
        llama_model_params model_params = llama_model_default_params();
        model_params.devices = devices.data();
        model_params.n_gpu_layers = device_.device != nullptr ? -1 : 0;
        model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
        model_ = llama_model_load_from_file(model_path.c_str(), model_params);
        if (model_ == nullptr) {
            throw std::runtime_error(device_.requirement + ": " + what + " could not be loaded from " +
                                     model_path + " on " + device_.label +
                                     " (not a GGUF text model llama.cpp knows, or no room on the "
                                     "device); nothing runs on the CPU instead");
        }

        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = limits_.context_tokens;
        // The working memory of the text model's graph grows with the
        // tokens of one step; the audio of a window goes in over several.
        context_params.n_batch = kStepTokens;
        context_params.n_ubatch = kStepTokens;
        context_params.n_seq_max = 1;
        context_params.n_threads = threads_;
        context_params.n_threads_batch = threads_;
        context_params.offload_kqv = true;
        context_params.op_offload = true;
        context_params.no_perf = true;
        // The next token is chosen where the text model ran: greedy is one
        // argmax at the end of the step's graph, and one token id comes
        // back instead of a score for every token of the vocabulary.
        sampler_ = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(sampler_, llama_sampler_init_greedy());
        llama_sampler_seq_config choose_on_device{.seq_id = 0, .sampler = sampler_};
        context_params.samplers = &choose_on_device;
        context_params.n_samplers = 1;
        // One step asks for one token, the last of the step.
        context_params.n_outputs_max = 1;
        context_ = llama_init_from_model(model_, context_params);
        if (context_ == nullptr) {
            throw std::runtime_error(device_.requirement + ": " + what +
                                     " could not reserve its context of " +
                                     std::to_string(limits_.context_tokens) + " tokens on " +
                                     device_.label);
        }

        mtmd_context_params media_params = mtmd_context_params_default();
        media_params.use_gpu = device_.device != nullptr;
        media_params.device = device_.device;
        media_params.n_threads = threads_;
        media_params.print_timings = false;
        media_params.warmup = false;
        media_ = mtmd_init_from_file(projector_path.c_str(), model_, media_params);
        if (media_ == nullptr) {
            throw std::runtime_error(device_.requirement + ": " + what +
                                     " could not load its audio encoder from " + projector_path +
                                     " on " + device_.label);
        }
        if (!mtmd_support_audio(media_)) {
            throw std::invalid_argument(what + ": " + projector_path +
                                        " is not an audio encoder (no audio input)");
        }
        const int rate = mtmd_get_audio_sample_rate(media_);
        if (rate != 16000) {
            throw std::invalid_argument(what + ": the audio encoder hears " +
                                        std::to_string(rate) + " Hz, this build feeds 16000 Hz");
        }
        sample_rate_ = static_cast<size_t>(rate);

        // Where the bytes are. llama.cpp accounts per buffer type. The
        // device's own type is the device, and so is any other type the
        // device owns that is not host memory: on Metal llama.cpp hands the
        // memory-mapped weights to the device as they are, in the device's
        // second buffer type (MTL0_Mapped), and the graphs read them there.
        // A device's host-side type (CUDA's pinned host memory, which also
        // names the device) says it is host memory and is counted as such,
        // like everything else.
        ggml_backend_buffer_type_t device_buffers =
            device_.device != nullptr ? ggml_backend_dev_buffer_type(device_.device) : nullptr;
        const auto on_device = [&](ggml_backend_buffer_type_t buffer_type) {
            return device_buffers == nullptr || buffer_type == device_buffers ||
                   (ggml_backend_buft_get_device(buffer_type) == device_.device &&
                    !ggml_backend_buft_is_host(buffer_type));
        };
        for (const auto& [buffer_type, bytes] : llama_get_memory_breakdown(context_)) {
            if (on_device(buffer_type)) {
                weights_bytes_ += bytes.model;
                compute_bytes_ += bytes.context + bytes.compute;
            } else {
                host_bytes_ += bytes.model + bytes.context + bytes.compute;
            }
        }
        const mtmd_memory_usage encoder = mtmd_get_memory_usage(projector_path.c_str(), media_params);
        for (const auto& [encoder_device, bytes] : encoder.backend_mem_usage) {
            if (device_.device == nullptr || encoder_device == device_.device) {
                weights_bytes_ += bytes;
            } else {
                host_bytes_ += bytes;
            }
        }

        // Warmup: two seconds of a quiet tone, a few tokens. Enough to run
        // the audio encoder's graph and the text model's with a prompt and
        // with a single token.
        std::vector<float> tone(2 * sample_rate_);
        for (size_t i = 0; i < tone.size(); i++) {
            tone[i] = 0.05f * static_cast<float>((i / 40) % 2 == 0 ? 1 : -1);
        }
        Seen warmup;
        run(tone, 4, {}, &warmup);
        const std::string stray = strays(warmup);
        compute_nodes_ = warmup.audio.compute_nodes + warmup.text.compute_nodes;
        on_device_nodes_ = warmup.audio.on_device + warmup.text.on_device;
        if (warmup.audio.graphs == 0 || warmup.text.graphs == 0 || !stray.empty()) {
            throw std::runtime_error(
                device_.requirement + ": " + what + " does not run completely on " + device_.label +
                ": " + (stray.empty() ? std::string("a graph was never computed") : stray) +
                " (compute nodes on the device: " + std::to_string(on_device_nodes_) + "/" +
                std::to_string(compute_nodes_) + ")");
        }
    } catch (...) {
        if (sampler_ != nullptr) {
            llama_sampler_free(sampler_);
        }
        if (media_ != nullptr) {
            mtmd_free(media_);
        }
        if (context_ != nullptr) {
            llama_free(context_);
        }
        if (model_ != nullptr) {
            llama_model_free(model_);
        }
        throw;
    }
}

AudioCaptionModel::~AudioCaptionModel() {
    const std::lock_guard<std::mutex> lock(g_inference);
    llama_sampler_free(sampler_);
    mtmd_free(media_);
    llama_free(context_);
    llama_model_free(model_);
}

void AudioCaptionModel::observe(void* user, const char* stage, ggml_backend_sched_t sched,
                                ggml_cgraph* graph) {
    auto* self = static_cast<AudioCaptionModel*>(user);
    if (self->observing_ == nullptr) {
        return;
    }
    StagePlacement& placement = std::string_view(stage) == "audio" ? self->observing_->audio
                                                                   : self->observing_->text;
    record_graph_placement(placement, self->required_device_, sched, graph);
}

std::string AudioCaptionModel::strays(const Seen& seen) const {
    std::string out;
    const auto add = [&](std::string_view stage, const StagePlacement& placement) {
        for (const auto& [op_on_backend, count] : placement.elsewhere) {
            out += (out.empty() ? "" : "; ") + std::to_string(count) + " x " + op_on_backend +
                   " (" + std::string(stage) + ")";
        }
    };
    add("audio encoder", seen.audio);
    add("text model", seen.text);
    return out;
}

void AudioCaptionModel::account(const Seen& seen) {
    const auto add = [&](const StagePlacement& placement) {
        for (const auto& [op_on_backend, count] : placement.elsewhere) {
            off_device_ += count;
            metrics_add_audio_model_off_device_nodes(count);
            if (reported_.insert(op_on_backend).second) {
                std::println(stderr,
                             "grpc-asr placement: audio caption model '{}' ran {} outside {}; "
                             "grpc_asr_audio_model_off_device_nodes_total counts every such node",
                             id_, op_on_backend, device_.label);
            }
        }
    };
    add(seen.audio);
    add(seen.text);
}

AudioCaption AudioCaptionModel::caption(std::span<const float> pcm, uint32_t max_tokens,
                                        const std::function<bool()>& stop) {
    if (pcm.empty()) {
        throw std::invalid_argument("audio caption model '" + id_ + "': no audio");
    }
    if (pcm.size() > limits_.max_window_samples) {
        throw std::invalid_argument("audio caption model '" + id_ + "': " +
                                    std::to_string(pcm.size()) + " samples in one window, the most is " +
                                    std::to_string(limits_.max_window_samples));
    }
    if (max_tokens == 0 || max_tokens > limits_.max_tokens) {
        throw std::invalid_argument("audio caption model '" + id_ + "': max_tokens " +
                                    std::to_string(max_tokens) + " is outside 1.." +
                                    std::to_string(limits_.max_tokens));
    }
    const std::lock_guard<std::mutex> lock(g_inference);
    Seen seen;
    AudioCaption result = run(pcm, max_tokens, stop, &seen);
    account(seen);
    return result;
}

AudioCaption AudioCaptionModel::run(std::span<const float> pcm, uint32_t max_tokens,
                                    const std::function<bool()>& stop, Seen* seen) {
    const std::string what = "audio caption model '" + id_ + "'";
    struct Observing {
        AudioCaptionModel* self;
        Observing(AudioCaptionModel* model, Seen* seen) : self(model) {
            self->observing_ = seen;
            asr_llama_set_placement_observer(&AudioCaptionModel::observe, self);
        }
        ~Observing() {
            asr_llama_set_placement_observer(nullptr, nullptr);
            self->observing_ = nullptr;
        }
    } observing(this, seen);

    asr_llama_set_one_input_graph(fixed_graphs_ ? 1 : 0);
    asr_mtmd_set_fixed_audio_window(fixed_graphs_ ? 1 : 0);
    // Every caption starts from an empty context: a window is described on
    // its own, never in the light of the one before.
    llama_memory_clear(llama_get_memory(context_), true);
    llama_sampler_reset(sampler_);

    // One user turn that is the audio alone, then the model's turn. These
    // models take no instruction; the turn markers are the ChatML ones every
    // Qwen audio model was trained with.
    const std::unique_ptr<mtmd_bitmap, BitmapDeleter> audio(
        mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
    const std::string prompt = std::string("<|im_start|>user\n") + mtmd_get_marker(media_) +
                               "<|im_end|>\n<|im_start|>assistant\n";
    mtmd_input_text text{};
    text.text = prompt.c_str();
    text.text_len = prompt.size();
    text.add_special = true;
    text.parse_special = true;
    const std::unique_ptr<mtmd_input_chunks, ChunksDeleter> chunks(mtmd_input_chunks_init());
    const mtmd_bitmap* bitmaps[1] = {audio.get()};
    if (const int32_t status = mtmd_tokenize(media_, chunks.get(), &text, bitmaps, 1); status != 0) {
        throw std::runtime_error(what + ": the audio could not be prepared (mtmd_tokenize " +
                                 std::to_string(status) + ")");
    }
    const size_t prompt_tokens = mtmd_helper_get_n_tokens(chunks.get());
    if (prompt_tokens + max_tokens > limits_.context_tokens) {
        throw std::runtime_error(what + ": " + std::to_string(prompt_tokens) +
                                 " prompt tokens and " + std::to_string(max_tokens) +
                                 " to write do not fit the context of " +
                                 std::to_string(limits_.context_tokens));
    }
    llama_pos past = 0;
    if (const int32_t status = mtmd_helper_eval_chunks(
            media_, context_, chunks.get(), 0, 0, static_cast<int32_t>(kStepTokens), true, &past);
        status != 0) {
        throw std::runtime_error(what + ": inference failed on " + device_.label +
                                 " (audio encoder or prompt, status " + std::to_string(status) + ")");
    }

    AudioCaption result;
    result.prompt_tokens = static_cast<uint32_t>(prompt_tokens);
    const llama_vocab* vocab = llama_model_get_vocab(model_);
    for (;;) {
        if (stop && stop()) {
            result.stopped = true;
            break;
        }
        // llama.cpp falls back to choosing from the scores in host memory,
        // without a word, when the device cannot run the argmax.
        if (llama_get_sampled_token_ith(context_, -1) == LLAMA_TOKEN_NULL) {
            throw std::runtime_error(device_.requirement + ": " + what +
                                     " did not choose its next token on " + device_.label +
                                     "; nothing is chosen in host memory instead");
        }
        llama_token token = llama_sampler_sample(sampler_, context_, -1);
        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }
        if (result.generated_tokens == max_tokens) {
            result.truncated = true;
            break;
        }
        std::array<char, 256> piece{};
        // Special tokens (turn and audio markers) are not text.
        const int32_t length =
            llama_token_to_piece(vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, false);
        if (length < 0) {
            throw std::runtime_error(what + ": a token did not fit its buffer");
        }
        result.text.append(piece.data(), static_cast<size_t>(length));
        result.generated_tokens++;
        if (llama_decode(context_, llama_batch_get_one(&token, 1)) != 0) {
            throw std::runtime_error(what + ": inference failed on " + device_.label +
                                     " (text model)");
        }
    }
    drop_unfinished_utf8(result.text);
    return result;
}

}  // namespace asr::engine
