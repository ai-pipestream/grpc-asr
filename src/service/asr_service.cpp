#include "service/asr_service.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include "cancellation.h"
#include "document/document_fold.h"
#include "engine/audio_event_tagger.h"
#include "engine/docling_asr_options.h"
#include "engine/audio_captioner.h"
#include "engine/audio_embedder.h"
#include "engine/language_id_tagger.h"
#include "engine/remote_engine.h"
#include "engine/remote_options.h"
#include "engine/speaker_embedder.h"
#include "engine/transcriber.h"
#include "media/audio_at_rate.h"
#include "media/audio_decoder.h"
#include "media/byte_stream.h"
#include "media/sniff.h"
#include "media/video_demux.h"
#include "metrics.h"
#include "whisper.h"

namespace asr {

namespace asrv1 = ai::pipestream::asr::v1;

namespace {

#ifndef GRPC_ASR_VERSION
#define GRPC_ASR_VERSION "0.0.0-dev"
#endif

// How often the RPC thread asks gRPC whether the call is still alive
// once the upload is in: the bound on how long work outlives a cancel or
// a passed deadline before its stop is requested.
constexpr std::chrono::milliseconds kCallWatchInterval{100};

// How far short of the length a container states a decode may fall before
// the trailer reports it. Encoder priming and padding, a last partial
// frame and resampler latency account for tens of milliseconds; a second
// is past all of them and still a loss worth knowing about.
constexpr uint64_t kDeclaredDurationSlackMs = 1000;

// gRPC stream Write is not thread-safe; transcription workers and the
// keyframe thread share the stream through this lock. write() returning
// false means the client is gone and the producer should stop. The same
// lock feeds the optional Document fold, so segment and keyframe events
// fold in the exact order they hit the wire.
class LockedWriter {
  public:
    LockedWriter(
        grpc::ServerReaderWriter<asrv1::TranscribeResponse, asrv1::TranscribeRequest>* stream,
        doc::AsrDocumentFold* fold)
        : stream_(stream), fold_(fold) {}

    bool write(const asrv1::TranscribeResponse& response) {
        std::lock_guard<std::mutex> lock(mutex_);
        return write_locked(response);
    }

    bool folding() {
        std::lock_guard<std::mutex> lock(mutex_);
        return fold_ != nullptr;
    }

    void set_source(std::string filename, std::string mimetype, uint64_t binary_hash) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (fold_ != nullptr) {
            fold_->set_source(std::move(filename), std::move(mimetype), binary_hash);
        }
    }

    bool finish(const asrv1::TranscribeResponse& trailer) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (fold_ != nullptr) {
            fold_->consume(trailer);
            asrv1::TranscribeResponse document_event;
            *document_event.mutable_document() = fold_->take();
            fold_ = nullptr;
            if (!write_locked(document_event)) {
                return false;
            }
        }
        return write_locked(trailer);
    }

  private:
    bool write_locked(const asrv1::TranscribeResponse& response) {
        if (fold_ != nullptr) {
            fold_->consume(response);
        }
        if (dead_) {
            return false;
        }
        if (!stream_->Write(response)) {
            dead_ = true;
            return false;
        }
        return true;
    }

    grpc::ServerReaderWriter<asrv1::TranscribeResponse, asrv1::TranscribeRequest>* stream_;
    doc::AsrDocumentFold* fold_;
    std::mutex mutex_;
    bool dead_ = false;
};

std::string source_filename(const std::string& requested, media::MediaFamily family) {
    if (requested.empty()) {
        return "media." + std::string(media::family_name(family));
    }
    return requested.substr(requested.find_last_of('/') + 1);
}

std::optional<std::string> resolve_pipe_audio_codec(media::MediaFamily family,
                                                    media::ByteStream& upload,
                                                    const std::string& initial_prefix) {
    const size_t initial_avail = static_cast<size_t>(
        std::min<uint64_t>(upload.size(), media::kMaxPipeCodecProbeBytes));
    std::string codec_prefix =
        initial_avail > initial_prefix.size() ? upload.prefix_bytes(initial_avail) : initial_prefix;
    while (true) {
        size_t needed = 0;
        const bool complete = upload.is_complete();
        const std::string_view codec = media::sniff_pipe_audio_codec(
            family, reinterpret_cast<const uint8_t*>(codec_prefix.data()), codec_prefix.size(),
            complete, &needed);
        if (!codec.empty()) {
            return std::string(codec);
        }
        if (complete || needed <= codec_prefix.size() || needed > media::kMaxPipeCodecProbeBytes) {
            const std::string_view fallback = media::sniff_pipe_audio_codec(
                family, reinterpret_cast<const uint8_t*>(codec_prefix.data()), codec_prefix.size(),
                /*stream_complete=*/true);
            return std::string(fallback);
        }
        const size_t got = upload.wait_for_prefix(needed);
        if (upload.is_aborted()) {
            return std::nullopt;
        }
        codec_prefix = upload.prefix_bytes(got);
    }
}

void fill_segment(const engine::EngineSegment& source, asrv1::Segment* out) {
    out->set_index(source.index);
    out->set_start_ms(source.start_ms);
    out->set_end_ms(source.end_ms);
    out->set_text(source.text);
    if (source.has_avg_logprob) {
        out->set_avg_logprob(source.avg_logprob);
    }
    if (source.has_no_speech_prob) {
        out->set_no_speech_prob(source.no_speech_prob);
    }
    out->set_suppressed(source.suppressed);
    if (source.channel.has_value()) {
        out->set_channel(*source.channel);
    }
    if (!source.language.empty()) {
        out->set_language(source.language);
    }
    if (!source.speaker.empty()) {
        out->set_speaker_id(source.speaker);
    }
    out->set_speaker_turn_next(source.speaker_turn_next);
    for (const engine::EngineWord& word : source.words) {
        asrv1::Word* out_word = out->add_words();
        out_word->set_text(word.text);
        out_word->set_start_ms(word.start_ms);
        out_word->set_end_ms(word.end_ms);
        out_word->set_probability(word.probability);
    }
}

void merge_channel_results(const std::vector<engine::EngineResult>& per_channel,
                           engine::EngineResult* merged,
                           std::vector<uint32_t>* segment_count_by_channel) {
    segment_count_by_channel->clear();
    segment_count_by_channel->reserve(per_channel.size());
    std::string fallback_lang;
    for (const engine::EngineResult& ch : per_channel) {
        segment_count_by_channel->push_back(ch.final_segments);
        merged->duration_ms = std::max(merged->duration_ms, ch.duration_ms);
        merged->final_segments += ch.final_segments;
        merged->tokens += ch.tokens;
        merged->windows += ch.windows;
        merged->window_redecodes += ch.window_redecodes;
        merged->decode_wall_ns += ch.decode_wall_ns;
        merged->aborted = merged->aborted || ch.aborted;
        if (fallback_lang.empty() && !ch.language.empty()) {
            fallback_lang = ch.language;
        }
        for (const std::string& lang : ch.languages) {
            if (!lang.empty() &&
                std::find(merged->languages.begin(), merged->languages.end(), lang) ==
                    merged->languages.end()) {
                merged->languages.push_back(lang);
            }
        }
    }
    merged->language =
        merged->languages.empty() ? fallback_lang : merged->languages.front();
}

struct PreparedCall {
    asrv1::TranscribeOptions options;
    engine::DecodingConfig decoding;
    std::optional<engine::RemoteEndpointPolicy> remote_policy;
    size_t eff_min_window_seconds = 30;
    size_t chosen_window_seconds = 480;
    // The audio event model of TranscribeOptions.audio_events, resolved and
    // checked before any media is read; nullptr when tagging was not asked
    // for.
    engine::AudioEventModel* audio_event_model = nullptr;
    engine::AudioEventSettings audio_event_settings;
    // The same for TranscribeOptions.speaker_embeddings.
    engine::SpeakerEmbeddingModel* speaker_model = nullptr;
    engine::SpeakerEmbeddingSettings speaker_settings;
    // The same for TranscribeOptions.language_id.
    engine::LanguageIdModel* language_model = nullptr;
    engine::LanguageIdSettings language_settings;
    // The same for TranscribeOptions.audio_embeddings.
    engine::AudioEmbeddingModel* embedding_model = nullptr;
    engine::AudioEmbeddingSettings embedding_settings;
    // The same for TranscribeOptions.audio_captions.
    engine::AudioCaptionModel* caption_model = nullptr;
    engine::AudioCaptionSettings caption_settings;
};

// Sound event tagging for one stream: taps the PCM each transcription pulls,
// so the audio is decoded once and tagged as it goes by, and the windows
// leave on the stream between the segments. One tagger per channel; under
// CHANNEL_MODE_PER_CHANNEL the channels are tapped from their own threads.
class AudioEventRun {
  public:
    AudioEventRun(const PreparedCall& call, LockedWriter& writer)
        : model_(call.audio_event_model),
          settings_(call.audio_event_settings),
          writer_(writer) {}

    // `read` itself when tagging is off; otherwise a reader that hands on
    // exactly what `read` returns and feeds the same samples to a tagger.
    engine::Transcriber::PcmRead tap(engine::Transcriber::PcmRead read,
                                     std::optional<uint32_t> channel) {
        if (model_ == nullptr) {
            return read;
        }
        engine::AudioEventTagger* tagger = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            taggers_.push_back(std::make_unique<engine::AudioEventTagger>(
                *model_, settings_, channel, [this](const asrv1::AudioEventWindow& window) {
                    asrv1::TranscribeResponse response;
                    *response.mutable_audio_events() = window;
                    return writer_.write(response);
                }));
            tagger = taggers_.back().get();
        }
        return [read = std::move(read), tagger](float* out, size_t max_samples) {
            const size_t got = read(out, max_samples);
            if (got > 0) {
                tagger->feed({out, got});
            }
            return got;
        };
    }

    // Every channel's audio has ended: tags what is left of each last
    // window and writes the totals to the trailer. Returns false when the
    // client went away while the last windows were written.
    bool finish(asrv1::TranscriptComplete* complete) {
        if (model_ == nullptr) {
            return true;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        engine::AudioEventTotals totals;
        for (const std::unique_ptr<engine::AudioEventTagger>& tagger : taggers_) {
            tagger->finish();
            if (tagger->stopped()) {
                return false;
            }
            totals.merge(tagger->totals());
        }
        totals.fill(*model_, complete->mutable_audio_event_summary());
        return true;
    }

  private:
    engine::AudioEventModel* model_;
    engine::AudioEventSettings settings_;
    LockedWriter& writer_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<engine::AudioEventTagger>> taggers_;
};

// Speaker embeddings for one stream, tapped from the PCM the same way: one
// embedder per channel, its windows leaving on the stream between the
// segments.
class SpeakerEmbeddingRun {
  public:
    SpeakerEmbeddingRun(const PreparedCall& call, LockedWriter& writer)
        : model_(call.speaker_model), settings_(call.speaker_settings), writer_(writer) {}

    // `read` itself when embedding is off; otherwise a reader that hands on
    // exactly what `read` returns and feeds the same samples to an
    // embedder.
    engine::Transcriber::PcmRead tap(engine::Transcriber::PcmRead read,
                                     std::optional<uint32_t> channel) {
        if (model_ == nullptr) {
            return read;
        }
        engine::SpeakerEmbedder* embedder = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            embedders_.push_back(std::make_unique<engine::SpeakerEmbedder>(
                *model_, settings_, channel, [this](const asrv1::SpeakerEmbeddingWindow& window) {
                    asrv1::TranscribeResponse response;
                    *response.mutable_speaker_embedding() = window;
                    return writer_.write(response);
                }));
            embedder = embedders_.back().get();
        }
        return [read = std::move(read), embedder](float* out, size_t max_samples) {
            const size_t got = read(out, max_samples);
            if (got > 0) {
                embedder->feed({out, got});
            }
            return got;
        };
    }

    // Every channel's audio has ended: embeds the end of each channel that
    // its full windows left uncovered and writes the totals to the trailer.
    // Returns false when the client went away meanwhile.
    bool finish(asrv1::TranscriptComplete* complete) {
        if (model_ == nullptr) {
            return true;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        engine::SpeakerEmbeddingTotals totals;
        for (const std::unique_ptr<engine::SpeakerEmbedder>& embedder : embedders_) {
            embedder->finish();
            if (embedder->stopped()) {
                return false;
            }
            totals.merge(embedder->totals());
        }
        totals.fill(*model_, settings_, complete->mutable_speaker_embedding_summary());
        return true;
    }

  private:
    engine::SpeakerEmbeddingModel* model_;
    engine::SpeakerEmbeddingSettings settings_;
    LockedWriter& writer_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<engine::SpeakerEmbedder>> embedders_;
};

// Spoken language identification for one stream, tapped from the PCM the
// same way: one tagger per channel, its windows leaving on the stream
// between the segments.
class LanguageIdRun {
  public:
    LanguageIdRun(const PreparedCall& call, LockedWriter& writer)
        : model_(call.language_model), settings_(call.language_settings), writer_(writer) {}

    // `read` itself when language identification is off; otherwise a
    // reader that hands on exactly what `read` returns and feeds the same
    // samples to a tagger.
    engine::Transcriber::PcmRead tap(engine::Transcriber::PcmRead read,
                                     std::optional<uint32_t> channel) {
        if (model_ == nullptr) {
            return read;
        }
        engine::LanguageIdTagger* tagger = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            taggers_.push_back(std::make_unique<engine::LanguageIdTagger>(
                *model_, settings_, channel, [this](const asrv1::LanguageIdWindow& window) {
                    asrv1::TranscribeResponse response;
                    *response.mutable_language_id() = window;
                    return writer_.write(response);
                }));
            tagger = taggers_.back().get();
        }
        return [read = std::move(read), tagger](float* out, size_t max_samples) {
            const size_t got = read(out, max_samples);
            if (got > 0) {
                tagger->feed({out, got});
            }
            return got;
        };
    }

    // Every channel's audio has ended: scores the end of each channel that
    // its full windows left uncovered and writes the totals to the trailer.
    // Returns false when the client went away meanwhile.
    bool finish(asrv1::TranscriptComplete* complete) {
        if (model_ == nullptr) {
            return true;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        engine::LanguageIdTotals totals;
        for (const std::unique_ptr<engine::LanguageIdTagger>& tagger : taggers_) {
            tagger->finish();
            if (tagger->stopped()) {
                return false;
            }
            totals.merge(tagger->totals());
        }
        totals.fill(*model_, complete->mutable_language_id_summary());
        return true;
    }

  private:
    engine::LanguageIdModel* model_;
    engine::LanguageIdSettings settings_;
    LockedWriter& writer_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<engine::LanguageIdTagger>> taggers_;
};

// General audio embeddings for one stream. The model does not hear the
// transcript's 16 kHz audio but a second decode of the media at its own
// rate (media/audio_at_rate.h), which this run pulls in step with the
// transcription: each time the transcription has read some audio, the same
// stretch of the wider decode is read and embedded, on the same thread. So
// the windows leave on the stream between the segments like the other
// models', nothing is buffered beyond the embedder's two windows, and a slow
// reader holds both decodes back together. One embedder per channel.
class AudioEmbeddingRun {
  public:
    AudioEmbeddingRun(const PreparedCall& call, LockedWriter& writer)
        : model_(call.embedding_model), settings_(call.embedding_settings), writer_(writer) {}

    // The sample rate to open the second decode at; unset when the request
    // asked for no audio embeddings and there is nothing to open.
    std::optional<uint32_t> sample_rate() const {
        if (model_ == nullptr) {
            return std::nullopt;
        }
        return static_cast<uint32_t>(model_->sample_rate());
    }

    // `read` itself when embedding is off; otherwise a reader that hands on
    // exactly what `read` returns and embeds the same stretch of `wide`,
    // which must outlive the reader.
    engine::Transcriber::PcmRead tap(engine::Transcriber::PcmRead read,
                                     std::optional<uint32_t> channel, media::AudioAtRate* wide) {
        if (model_ == nullptr) {
            return read;
        }
        if (wide == nullptr) {
            throw std::logic_error("audio embeddings were requested and no decode at the "
                                   "model's sample rate was opened");
        }
        auto follower = std::make_shared<Follower>();
        follower->wide = wide;
        // What the transcription has read so far is certainly decodable;
        // the wider decode stays a tenth of a second behind that, so that
        // its resampler's look-ahead never waits on bytes the transcript's
        // decode did not need yet. The end of the audio closes the gap.
        follower->lag = wide->sample_rate() / 10;
        follower->buffer.resize(wide->sample_rate());
        {
            std::lock_guard<std::mutex> lock(mutex_);
            embedders_.push_back(std::make_unique<engine::AudioEmbedder>(
                *model_, settings_, channel, [this](const asrv1::AudioEmbeddingWindow& window) {
                    asrv1::TranscribeResponse response;
                    *response.mutable_audio_embedding() = window;
                    return writer_.write(response);
                }));
            follower->embedder = embedders_.back().get();
        }
        return [read = std::move(read), follower](float* out, size_t max_samples) {
            const size_t got = read(out, max_samples);
            follower->heard += got;
            follower->follow(/*to_the_end=*/got == 0);
            return got;
        };
    }

    // Every channel's audio has ended: embeds the end of each channel that
    // its full windows left uncovered and writes the totals to the trailer.
    // Returns false when the client went away meanwhile.
    bool finish(asrv1::TranscriptComplete* complete) {
        if (model_ == nullptr) {
            return true;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        engine::AudioEmbeddingTotals totals;
        for (const std::unique_ptr<engine::AudioEmbedder>& embedder : embedders_) {
            embedder->finish();
            if (embedder->stopped()) {
                return false;
            }
            totals.merge(embedder->totals());
        }
        totals.fill(*model_, settings_, complete->mutable_audio_embedding_summary());
        return true;
    }

  private:
    // One channel's wider decode, read as far as its transcription got.
    struct Follower {
        media::AudioAtRate* wide = nullptr;
        engine::AudioEmbedder* embedder = nullptr;
        // Samples the transcription read at the model rate, and samples
        // read from `wide` at its own.
        uint64_t heard = 0;
        uint64_t fed = 0;
        uint64_t lag = 0;
        std::vector<float> buffer;

        void follow(bool to_the_end) {
            const uint64_t level =
                heard * wide->sample_rate() / media::kModelSampleRate;
            const uint64_t target =
                to_the_end ? std::numeric_limits<uint64_t>::max() : level - std::min(level, lag);
            while (fed < target && !wide->ended() && !embedder->stopped()) {
                const size_t want =
                    static_cast<size_t>(std::min<uint64_t>(buffer.size(), target - fed));
                const size_t got = wide->read(buffer.data(), want);
                if (got == 0) {
                    break;
                }
                embedder->feed({buffer.data(), got});
                fed += got;
            }
        }
    };

    engine::AudioEmbeddingModel* model_;
    engine::AudioEmbeddingSettings settings_;
    LockedWriter& writer_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<engine::AudioEmbedder>> embedders_;
};

// Descriptions in words for one stream. A caption takes seconds, so each
// channel's captioner describes its windows on a thread of its own
// (engine/audio_captioner.h): the tap only copies the samples, and holds the
// transcription back only when it is a whole window ahead of the captions.
// The captions leave on the stream as they are written, among the segments;
// finish() waits for the last.
class AudioCaptionRun {
  public:
    AudioCaptionRun(const PreparedCall& call, LockedWriter& writer)
        : model_(call.caption_model), settings_(call.caption_settings), writer_(writer) {}

    // `read` itself when captions are off; otherwise a reader that hands on
    // exactly what `read` returns and feeds the same samples to a
    // captioner.
    engine::Transcriber::PcmRead tap(engine::Transcriber::PcmRead read,
                                     std::optional<uint32_t> channel) {
        if (model_ == nullptr) {
            return read;
        }
        engine::AudioCaptioner* captioner = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            captioners_.push_back(std::make_unique<engine::AudioCaptioner>(
                [model = model_](std::span<const float> pcm, uint32_t max_tokens,
                                 const std::function<bool()>& stop) {
                    return model->caption(pcm, max_tokens, stop);
                },
                model_->id(), model_->sample_rate(), settings_, channel,
                [this](const asrv1::AudioCaptionWindow& window) {
                    asrv1::TranscribeResponse response;
                    *response.mutable_audio_caption() = window;
                    return writer_.write(response);
                }));
            captioner = captioners_.back().get();
        }
        return [read = std::move(read), captioner](float* out, size_t max_samples) {
            const size_t got = read(out, max_samples);
            if (got > 0) {
                captioner->feed({out, got});
            }
            return got;
        };
    }

    // Every channel's audio has ended: describes the last stretch of each
    // channel, waits for every caption and writes the totals to the
    // trailer. Returns false when the client went away meanwhile.
    bool finish(asrv1::TranscriptComplete* complete) {
        if (model_ == nullptr) {
            return true;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        engine::AudioCaptionTotals totals;
        for (const std::unique_ptr<engine::AudioCaptioner>& captioner : captioners_) {
            captioner->finish();
            if (captioner->stopped()) {
                return false;
            }
            totals.merge(captioner->totals());
        }
        totals.fill(model_->id(), settings_, complete->mutable_audio_caption_summary());
        return true;
    }

  private:
    engine::AudioCaptionModel* model_;
    engine::AudioCaptionSettings settings_;
    LockedWriter& writer_;
    std::mutex mutex_;
    std::vector<std::unique_ptr<engine::AudioCaptioner>> captioners_;
};

// Everything that listens to a stream's decoded audio beside the
// transcription. The audio is decoded once for the transcript, and the
// models that hear at its rate hear the same samples the transcript is made
// from; a model that hears at another rate follows a second decode at that
// rate (AudioEmbeddingRun).
class AudioTaps {
  public:
    AudioTaps(const PreparedCall& call, LockedWriter& writer)
        : events_(call, writer),
          speakers_(call, writer),
          languages_(call, writer),
          embeddings_(call, writer),
          captions_(call, writer) {}

    // The rate of the second decode `tap` needs; unset when it needs none.
    std::optional<uint32_t> wide_sample_rate() const { return embeddings_.sample_rate(); }

    // `wide` is the channel's decode at wide_sample_rate(), nullptr when
    // that is unset. It must outlive the returned reader.
    engine::Transcriber::PcmRead tap(engine::Transcriber::PcmRead read,
                                     std::optional<uint32_t> channel,
                                     media::AudioAtRate* wide) {
        return embeddings_.tap(
            captions_.tap(
                languages_.tap(speakers_.tap(events_.tap(std::move(read), channel), channel),
                               channel),
                channel),
            channel, wide);
    }

    // The audio has ended; false when the client went away meanwhile.
    bool finish(asrv1::TranscriptComplete* complete) {
        return events_.finish(complete) && speakers_.finish(complete) &&
               languages_.finish(complete) && embeddings_.finish(complete) &&
               captions_.finish(complete);
    }

  private:
    AudioEventRun events_;
    SpeakerEmbeddingRun speakers_;
    LanguageIdRun languages_;
    AudioEmbeddingRun embeddings_;
    AudioCaptionRun captions_;
};

grpc::Status process_stream(const Config& config_, engine::ModelPool& pool_,
                            const PreparedCall& call, media::ByteStream& upload,
                            LockedWriter& writer, std::atomic<long>& audio_ms,
                            StreamMetrics* telemetry, std::stop_token stop) {
    const auto stream_start = std::chrono::steady_clock::now();
    const asrv1::TranscribeOptions& options = call.options;
    const uint64_t max_duration_ms =
        static_cast<uint64_t>(config_.max_duration_seconds) * 1000ULL;
    const bool per_channel =
        options.channel_mode() == asrv1::CHANNEL_MODE_PER_CHANNEL;
    const std::string metric_model =
        options.has_remote() ? std::string("remote") : options.model();
    telemetry->model = metric_model;
    telemetry->chosen_window_seconds =
        options.has_remote() ? 0U : static_cast<uint32_t>(call.chosen_window_seconds);

    engine::EngineOptions base_engine_options{
        .language = options.language(),
        .translate = options.task() == asrv1::TASK_TRANSLATE,
        .word_timestamps = options.word_timestamps(),
        .diarize = options.diarize(),
        .threads = static_cast<int>(config_.threads),
        .window_seconds = call.chosen_window_seconds,
        .min_window_seconds = call.eff_min_window_seconds,
        .window_stall_ms = config_.window_stall_ms,
        .max_duration_seconds = config_.max_duration_seconds,
        .channel = std::nullopt,
        .decoding = call.decoding,
    };

    auto acquire_state = [&](std::stop_token token) {
        return pool_.acquire(options.model(), std::move(token),
                             config_.queue_timeout_seconds == 0
                                 ? std::chrono::steady_clock::time_point::max()
                                 : std::chrono::steady_clock::now() +
                                       std::chrono::seconds(config_.queue_timeout_seconds));
    };
    auto gone = [&] { return upload.is_aborted() || stop.stop_requested(); };
    AudioTaps audio_taps(call, writer);
    // Set when the request asks for a model that hears at another rate
    // than the transcript's: each decode path below then opens the media a
    // second time at that rate.
    const std::optional<uint32_t> wide_rate = audio_taps.wide_sample_rate();
    const grpc::Status cancelled{grpc::StatusCode::CANCELLED,
                                 "the stream went away mid-transcription"};

    try {
        // Sniff the container and stream layout from the leading prefix;
        // 400 bytes covers three 188-byte MPEG-TS sync packets and ISO BMFF
        // top-level box headers without waiting for the whole upload.
        const size_t prefix_size = upload.wait_for_prefix(media::kSniffPrefixBytes);
        if (upload.is_aborted()) {
            telemetry->result = StreamEndResult::kCancelled;
            return {grpc::StatusCode::CANCELLED, "upload aborted"};
        }
        const std::string prefix = upload.prefix_bytes(prefix_size);
        const auto* prefix_ptr = reinterpret_cast<const uint8_t*>(prefix.data());
        media::MediaFamily family = media::sniff(prefix_ptr, prefix.size());
        bool used_extension_fallback = false;
        if (family == media::MediaFamily::kUnknown &&
            media::has_routed_media_extension(options.filename())) {
            family = media::sniff_from_filename(options.filename());
            used_extension_fallback = true;
        }
        if (family == media::MediaFamily::kUnknown && !used_extension_fallback) {
            telemetry->result = StreamEndResult::kUnknownContainer;
            return {grpc::StatusCode::UNIMPLEMENTED,
                    "unrecognized media container; supported: wav, mp3, flac, ogg, mp4/mov, "
                    "mkv/webm, avi, asf/wma/wmv, amr, mpeg-ps, mpeg-ts, aac"};
        }

        asrv1::TranscribeResponse info_response;
        asrv1::MediaInfo* info = info_response.mutable_media_info();
        info->set_container(media::to_proto_container(family));

        engine::EngineResult result;
        // What the decode lost short of failing (#38). The audio length the
        // media itself states, 0 when it states none that can be held
        // against the decode; and what ffmpeg complained about before
        // exiting 0, the worst of the channels when each decoded the same
        // media. Both become typed warnings on the trailer.
        uint64_t declared_audio_ms = 0;
        std::mutex decode_report_mu;
        media::AudioDecodeReport decode_report;
        auto note_decode_report = [&](media::AudioDecodeReport report) {
            std::lock_guard<std::mutex> lock(decode_report_mu);
            if (report.error_lines > decode_report.error_lines) {
                decode_report = std::move(report);
            }
        };
        std::vector<uint32_t> segment_count_by_channel;
        std::atomic<uint32_t> keyframe_count{0};
        std::atomic<bool> observed_first_segment{false};
        FirstSegmentPath first_segment_path = FirstSegmentPath::kLive;

        auto segment_sink = [&](const engine::EngineSegment& segment, bool is_final) {
            if (!observed_first_segment.exchange(true, std::memory_order_relaxed)) {
                const uint64_t ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - stream_start)
                        .count());
                metrics_observe_first_segment(metric_model, first_segment_path, ns);
            }
            asrv1::TranscribeResponse response;
            fill_segment(segment, is_final ? response.mutable_final_segment()
                                           : response.mutable_partial_segment());
            return writer.write(response);
        };

        if (call.remote_policy.has_value()) {
            // Remote transcription path: emit MediaInfo from the local sniff,
            // wait for upload completion, and stream the body from ByteStream
            // via libcurl's read callback without copying it.
            first_segment_path = FirstSegmentPath::kFfmpeg;
            info->set_duration_ms(0);
            // Nothing here reads the media's streams: the bytes go to the
            // remote endpoint as they are. The rate, the channel count and
            // the video flag are unknown, and MediaInfo says so.
            info->set_probe_state(asrv1::MEDIA_PROBE_STATE_NOT_PROBED);
            if (family != media::MediaFamily::kUnknown) {
                const auto codec = resolve_pipe_audio_codec(family, upload, prefix);
                if (!codec.has_value()) {
                    telemetry->result = StreamEndResult::kCancelled;
                    return {grpc::StatusCode::CANCELLED, "upload aborted"};
                }
                info->set_audio_codec(*codec);
            }
            if (!writer.write(info_response)) {
                telemetry->result = StreamEndResult::kCancelled;
                return cancelled;
            }
            upload.wait_complete();
            if (gone()) {
                telemetry->result = StreamEndResult::kCancelled;
                return {grpc::StatusCode::CANCELLED, "upload aborted"};
            }
            grpc::Status remote_status = engine::run_remote_transcription(
                options.remote(), *call.remote_policy, upload,
                source_filename(options.filename(), family),
                std::string(media::family_mimetype(family)), segment_sink, &result, stop);
            if (!remote_status.ok()) {
                if (remote_status.error_code() == grpc::StatusCode::CANCELLED) {
                    telemetry->result = StreamEndResult::kCancelled;
                } else if (remote_status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED) {
                    telemetry->result = StreamEndResult::kDeadline;
                } else if (remote_status.error_code() == grpc::StatusCode::RESOURCE_EXHAUSTED) {
                    telemetry->result = StreamEndResult::kByteCap;
                } else if (remote_status.error_code() == grpc::StatusCode::INVALID_ARGUMENT ||
                           remote_status.error_code() == grpc::StatusCode::PERMISSION_DENIED) {
                    telemetry->result = StreamEndResult::kInvalidMedia;
                } else {
                    telemetry->result = StreamEndResult::kInternal;
                }
                return remote_status;
            }
        } else if (!used_extension_fallback && media::decodes_in_process(family)) {
            first_segment_path = FirstSegmentPath::kLive;
            // wav and flac state their length up front; mp3 would have to
            // be scanned for it.
            const bool header_declares = media::states_audio_duration(family);
            if (!per_channel) {
                media::AudioDecoder decoder(upload, header_declares, /*preserve_channels=*/false);
                if (decoder.info().duration_ms > max_duration_ms) {
                    telemetry->result = StreamEndResult::kDurationCap;
                    return {grpc::StatusCode::RESOURCE_EXHAUSTED,
                            "media duration exceeds GRPC_ASR_MAX_DURATION_SECONDS=" +
                                std::to_string(config_.max_duration_seconds)};
                }
                declared_audio_ms = decoder.info().declared_duration_ms;
                info->set_duration_ms(decoder.info().duration_ms);
                info->set_audio_codec(std::string(media::family_name(family)));
                info->set_sample_rate_hz(decoder.info().sample_rate_hz);
                info->set_channels(decoder.info().channels);
                info->set_has_video(false);
                info->set_probe_state(asrv1::MEDIA_PROBE_STATE_PROBED);
                if (!writer.write(info_response)) {
                    telemetry->result = StreamEndResult::kCancelled;
                    return cancelled;
                }

                std::optional<media::AudioAtRate> wide;
                if (wide_rate.has_value()) {
                    wide.emplace(upload, header_declares, *wide_rate, std::nullopt);
                }
                engine::ModelPool::Lease lease = acquire_state(stop);
                result = engine::Transcriber::run(
                    lease.context(), lease.state(), base_engine_options,
                    audio_taps.tap(
                        [&](float* out, size_t max_samples) {
                            return decoder.read(out, max_samples);
                        },
                        std::nullopt, wide.has_value() ? &*wide : nullptr),
                    segment_sink, stop,
                    [&](std::chrono::milliseconds timeout) {
                        return decoder.wait_for_input(timeout);
                    });
            } else {
                // Probe source channel count before acquiring any pool state or
                // decoding PCM, then run an independent AudioDecoder + Lease per
                // channel over the thread-safe ByteStream so a smaller pool can
                // never deadlock on a shared queue.
                uint32_t channels = 0;
                uint64_t duration_ms = 0;
                uint32_t sample_rate_hz = 0;
                {
                    media::AudioDecoder header_probe(upload, header_declares,
                                                     /*preserve_channels=*/true);
                    channels = header_probe.info().channels;
                    duration_ms = header_probe.info().duration_ms;
                    declared_audio_ms = header_probe.info().declared_duration_ms;
                    sample_rate_hz = header_probe.info().sample_rate_hz;
                }
                if (channels == 0) {
                    telemetry->result = StreamEndResult::kInvalidMedia;
                    return {grpc::StatusCode::INVALID_ARGUMENT, "media reports 0 audio channels"};
                }
                if (channels > config_.max_channels) {
                    telemetry->result = StreamEndResult::kInvalidMedia;
                    return {grpc::StatusCode::INVALID_ARGUMENT,
                            "media channel count " + std::to_string(channels) +
                                " exceeds GRPC_ASR_MAX_CHANNELS=" +
                                std::to_string(config_.max_channels)};
                }
                if (duration_ms > max_duration_ms) {
                    telemetry->result = StreamEndResult::kDurationCap;
                    return {grpc::StatusCode::RESOURCE_EXHAUSTED,
                            "media duration exceeds GRPC_ASR_MAX_DURATION_SECONDS=" +
                                std::to_string(config_.max_duration_seconds)};
                }
                info->set_duration_ms(duration_ms);
                info->set_audio_codec(std::string(media::family_name(family)));
                info->set_sample_rate_hz(sample_rate_hz);
                info->set_channels(channels);
                info->set_has_video(false);
                info->set_probe_state(asrv1::MEDIA_PROBE_STATE_PROBED);
                if (!writer.write(info_response)) {
                    telemetry->result = StreamEndResult::kCancelled;
                    return cancelled;
                }

                std::stop_source group_stop;
                std::stop_callback forward_caller(
                    stop, [&group_stop] { group_stop.request_stop(); });
                std::vector<engine::EngineResult> ch_results(channels);
                std::mutex err_mu;
                std::exception_ptr first_error;
                {
                    std::vector<std::jthread> workers;
                    workers.reserve(channels);
                    for (uint32_t ch = 0; ch < channels; ++ch) {
                        workers.emplace_back([&, ch]() {
                            try {
                                std::stop_token token = group_stop.get_token();
                                engine::ModelPool::Lease lease = acquire_state(token);
                                media::AudioDecoder ch_decoder(upload, header_declares,
                                                               /*preserve_channels=*/true);
                                std::optional<media::AudioAtRate> wide;
                                if (wide_rate.has_value()) {
                                    wide.emplace(upload, header_declares, *wide_rate, ch);
                                }
                                engine::EngineOptions ch_opts = base_engine_options;
                                ch_opts.channel = ch;
                                std::vector<float> interleaved;
                                ch_results[ch] = engine::Transcriber::run(
                                    lease.context(), lease.state(), ch_opts,
                                    audio_taps.tap(
                                        [&](float* out, size_t max_samples) -> size_t {
                                            interleaved.resize(max_samples * channels);
                                            const size_t frames = ch_decoder.read_frames(
                                                interleaved.data(), max_samples);
                                            for (size_t f = 0; f < frames; ++f) {
                                                out[f] = interleaved[f * channels + ch];
                                            }
                                            return frames;
                                        },
                                        ch, wide.has_value() ? &*wide : nullptr),
                                    segment_sink, token,
                                    [&](std::chrono::milliseconds timeout) {
                                        return ch_decoder.wait_for_input(timeout);
                                    });
                                if (ch_results[ch].aborted) {
                                    group_stop.request_stop();
                                }
                            } catch (...) {
                                std::lock_guard<std::mutex> lock(err_mu);
                                if (!first_error) {
                                    first_error = std::current_exception();
                                }
                                group_stop.request_stop();
                            }
                        });
                    }
                }
                if (first_error) {
                    std::rethrow_exception(first_error);
                }
                merge_channel_results(ch_results, &result, &segment_count_by_channel);
            }
        } else {
            const auto inactivity =
                std::chrono::milliseconds(config_.tool_inactivity_seconds * 1000);
            const media::AudioAtRate::Tools wide_tools{
                .ffmpeg = config_.ffmpeg, .ffprobe = config_.ffprobe, .inactivity = inactivity};
            media::StreamLayout layout = media::StreamLayout::kSeekableMemfd;
            std::string layout_prefix = prefix;
            if (!used_extension_fallback) {
                constexpr size_t kMaxLayoutProbeBytes = 1024 * 1024;
                while (true) {
                    size_t needed = 0;
                    layout = media::sniff_stream_layout(
                        family, reinterpret_cast<const uint8_t*>(layout_prefix.data()),
                        layout_prefix.size(), upload.is_complete(), &needed);
                    if (layout != media::StreamLayout::kNeedMoreBytes) {
                        break;
                    }
                    if (needed <= layout_prefix.size() || needed > kMaxLayoutProbeBytes) {
                        layout = media::StreamLayout::kSeekableMemfd;
                        break;
                    }
                    const size_t got = upload.wait_for_prefix(needed);
                    if (upload.is_aborted()) {
                        telemetry->result = StreamEndResult::kCancelled;
                        return {grpc::StatusCode::CANCELLED, "upload aborted"};
                    }
                    layout_prefix = upload.prefix_bytes(got);
                }
            }

            if (layout == media::StreamLayout::kPipeable && !options.emit_keyframes() &&
                !per_channel) {
                // Live ffmpeg pipe path: ogg, mkv/webm, fast-start mp4/mov, amr,
                // mpeg-ps/ts, and ADTS aac demux directly from pipe:0 while the
                // upload is still in flight, skipping ffprobe and allocating no
                // memfd.
                first_segment_path = FirstSegmentPath::kLive;
                info->set_duration_ms(0);
                const auto codec = resolve_pipe_audio_codec(family, upload, layout_prefix);
                if (!codec.has_value()) {
                    telemetry->result = StreamEndResult::kCancelled;
                    return {grpc::StatusCode::CANCELLED, "upload aborted"};
                }
                info->set_audio_codec(*codec);
                // ffprobe is skipped on this path, so the source rate, the
                // channel count and whether there is video are unknown.
                // They stay unset and the state says why: zeros sent as
                // facts made a stereo recording "0 channels" and a video
                // "has_video: false", in the event and in the Document.
                info->set_probe_state(asrv1::MEDIA_PROBE_STATE_NOT_PROBED);
                if (!writer.write(info_response)) {
                    telemetry->result = StreamEndResult::kCancelled;
                    return cancelled;
                }

                std::optional<engine::ModelPool::Lease> lease(acquire_state(stop));
                media::VideoDemux demux(config_.ffmpeg, config_.ffprobe, inactivity);
                demux.open_audio_from_pipe(upload, stop);
                // A second child fed from the same upload: the bytes stay
                // in the ByteStream for every reader.
                std::optional<media::AudioAtRate> wide;
                if (wide_rate.has_value()) {
                    wide.emplace(upload, wide_tools, *wide_rate, stop);
                }
                try {
                    result = engine::Transcriber::run(
                        lease->context(), lease->state(), base_engine_options,
                        audio_taps.tap(
                            [&](float* out, size_t max_samples) {
                                return demux.read_audio(out, max_samples);
                            },
                            std::nullopt, wide.has_value() ? &*wide : nullptr),
                        segment_sink, stop,
                        [&](std::chrono::milliseconds timeout) {
                            return demux.wait_for_audio(timeout, stop);
                        });
                } catch (...) {
                    lease.reset();
                    demux.cancel_audio();
                    throw;
                }
                lease.reset();
                if (result.aborted) {
                    demux.cancel_audio();
                } else {
                    note_decode_report(demux.close_audio());
                }
                // Wait for any trailing container footer bytes on the upload
                // before hashing for the Document fold.
                if (!result.aborted) {
                    upload.wait_complete();
                }
            } else {
                // Seekable memfd ffmpeg path: migrate ByteStream to a single
                // anonymous memfd now so remaining upload chunks land directly in
                // kernel pages with strictly 1x resident media memory.
                first_segment_path = FirstSegmentPath::kFfmpeg;
                upload.switch_to_memfd();
                upload.wait_complete();
                if (gone()) {
                    telemetry->result = StreamEndResult::kCancelled;
                    return {grpc::StatusCode::CANCELLED, "upload aborted"};
                }
                media::VideoDemux demux(upload, config_.ffmpeg, config_.ffprobe,
                                        inactivity);
                media::ProbeInfo probe = demux.probe(stop);
                if (!probe.has_audio) {
                    telemetry->result = StreamEndResult::kInvalidMedia;
                    return {grpc::StatusCode::INVALID_ARGUMENT,
                            "the media has no audio track to transcribe"};
                }
                if (per_channel && (probe.channels == 0 || probe.channels > config_.max_channels)) {
                    telemetry->result = StreamEndResult::kInvalidMedia;
                    return {grpc::StatusCode::INVALID_ARGUMENT,
                            "media channel count " + std::to_string(probe.channels) +
                                " exceeds GRPC_ASR_MAX_CHANNELS=" +
                                std::to_string(config_.max_channels)};
                }
                if (std::max(probe.duration_ms, probe.duration_lower_bound_ms) > max_duration_ms) {
                    telemetry->result = StreamEndResult::kDurationCap;
                    return {grpc::StatusCode::RESOURCE_EXHAUSTED,
                            "media duration exceeds GRPC_ASR_MAX_DURATION_SECONDS=" +
                                std::to_string(config_.max_duration_seconds)};
                }
                // Only a container whose index states the track's length
                // is held to it, and only when the bytes said what container
                // this is: ffprobe measures or estimates the others.
                if (!used_extension_fallback && media::states_audio_duration(family)) {
                    declared_audio_ms = probe.audio_duration_ms;
                }
                info->set_duration_ms(probe.duration_ms);
                info->set_audio_codec(probe.audio_codec);
                info->set_sample_rate_hz(probe.sample_rate_hz);
                info->set_channels(probe.channels);
                info->set_has_video(probe.has_video);
                info->set_video_codec(probe.video_codec);
                info->set_probe_state(asrv1::MEDIA_PROBE_STATE_PROBED);
                if (!writer.write(info_response)) {
                    telemetry->result = StreamEndResult::kCancelled;
                    return cancelled;
                }

                std::exception_ptr keyframe_error;
                std::jthread keyframe_thread;
                auto start_keyframes_if_requested = [&]() {
                    if (options.emit_keyframes() && probe.has_video) {
                        const uint32_t interval =
                            options.keyframe_interval_seconds() != 0
                                ? options.keyframe_interval_seconds()
                                : static_cast<uint32_t>(config_.keyframe_interval_seconds);
                        keyframe_thread = std::jthread([&, interval](std::stop_token kf_stop) {
                            try {
                                demux.extract_keyframes(
                                    interval,
                                    [&](uint64_t timestamp_ms, uint32_t width, uint32_t height,
                                        std::string png) {
                                        if (kf_stop.stop_requested()) {
                                            return false;
                                        }
                                        asrv1::TranscribeResponse response;
                                        asrv1::Keyframe* frame = response.mutable_keyframe();
                                        frame->set_timestamp_ms(timestamp_ms);
                                        frame->set_width(width);
                                        frame->set_height(height);
                                        frame->set_png(std::move(png));
                                        if (!writer.write(response)) {
                                            return false;
                                        }
                                        keyframe_count++;
                                        return true;
                                    },
                                    kf_stop);
                            } catch (...) {
                                keyframe_error = std::current_exception();
                            }
                        });
                    }
                };

                if (!per_channel) {
                    std::optional<engine::ModelPool::Lease> lease(acquire_state(stop));
                    start_keyframes_if_requested();
                    std::stop_callback forward_stop(
                        stop, [source = keyframe_thread.get_stop_source()]() mutable {
                            source.request_stop();
                        });

                    demux.open_audio(stop);
                    std::optional<media::AudioAtRate> wide;
                    if (wide_rate.has_value()) {
                        wide.emplace(upload, wide_tools, *wide_rate, std::nullopt, stop);
                    }
                    result = engine::Transcriber::run(
                        lease->context(), lease->state(), base_engine_options,
                        audio_taps.tap(
                            [&](float* out, size_t max_samples) {
                                return demux.read_audio(out, max_samples);
                            },
                            std::nullopt, wide.has_value() ? &*wide : nullptr),
                        segment_sink, stop);
                    lease.reset();
                    if (result.aborted) {
                        demux.cancel_audio();
                        keyframe_thread.request_stop();
                    } else {
                        note_decode_report(demux.close_audio());
                    }
                } else {
                    start_keyframes_if_requested();
                    std::stop_callback forward_kf_stop(
                        stop, [source = keyframe_thread.get_stop_source()]() mutable {
                            source.request_stop();
                        });

                    const uint32_t channels = probe.channels;
                    std::stop_source group_stop;
                    std::stop_callback forward_caller(
                        stop, [&group_stop] { group_stop.request_stop(); });
                    std::vector<engine::EngineResult> ch_results(channels);
                    std::mutex err_mu;
                    std::exception_ptr first_error;
                    {
                        std::vector<std::jthread> workers;
                        workers.reserve(channels);
                        for (uint32_t ch = 0; ch < channels; ++ch) {
                            workers.emplace_back([&, ch]() {
                                try {
                                    std::stop_token token = group_stop.get_token();
                                    std::optional<engine::ModelPool::Lease> lease(
                                        acquire_state(token));
                                    media::VideoDemux ch_demux(upload, config_.ffmpeg,
                                                               config_.ffprobe, inactivity);
                                    ch_demux.open_audio(token, ch);
                                    std::optional<media::AudioAtRate> wide;
                                    if (wide_rate.has_value()) {
                                        wide.emplace(upload, wide_tools, *wide_rate, ch, token);
                                    }
                                    engine::EngineOptions ch_opts = base_engine_options;
                                    ch_opts.channel = ch;
                                    ch_results[ch] = engine::Transcriber::run(
                                        lease->context(), lease->state(), ch_opts,
                                        audio_taps.tap(
                                            [&](float* out, size_t max_samples) {
                                                return ch_demux.read_audio(out, max_samples);
                                            },
                                            ch, wide.has_value() ? &*wide : nullptr),
                                        segment_sink, token);
                                    lease.reset();
                                    if (ch_results[ch].aborted) {
                                        ch_demux.cancel_audio();
                                        group_stop.request_stop();
                                    } else {
                                        note_decode_report(ch_demux.close_audio());
                                    }
                                } catch (...) {
                                    std::lock_guard<std::mutex> lock(err_mu);
                                    if (!first_error) {
                                        first_error = std::current_exception();
                                    }
                                    group_stop.request_stop();
                                }
                            });
                        }
                    }
                    if (first_error) {
                        keyframe_thread.request_stop();
                        if (keyframe_thread.joinable()) {
                            keyframe_thread.join();
                        }
                        std::rethrow_exception(first_error);
                    }
                    merge_channel_results(ch_results, &result, &segment_count_by_channel);
                    if (result.aborted) {
                        keyframe_thread.request_stop();
                    }
                }

                if (keyframe_thread.joinable()) {
                    keyframe_thread.join();
                }
                if (!result.aborted && keyframe_error != nullptr) {
                    std::rethrow_exception(keyframe_error);
                }
            }
        }

        if (result.aborted || gone()) {
            telemetry->result = StreamEndResult::kCancelled;
            return cancelled;
        }

        if (writer.folding()) {
            // The Document's binary hash is of every uploaded byte, and a
            // decoder can be done before the upload is: a wav ends at its
            // data chunk whatever follows it. Folding then put 0 where the
            // hash goes, which reads as a hash. Wait for the last byte; an
            // upload that ends any other way is a stream that went away.
            upload.wait_complete();
            if (gone() || !upload.is_complete()) {
                telemetry->result = StreamEndResult::kCancelled;
                return cancelled;
            }
            writer.set_source(source_filename(options.filename(), family),
                              std::string(media::family_mimetype(family)),
                              upload.content_hash());
        }

        asrv1::TranscribeResponse trailer;
        asrv1::TranscriptComplete* complete = trailer.mutable_complete();
        // The last window of each channel is tagged and embedded here,
        // before the Document and the trailer: the audio has ended.
        if (!audio_taps.finish(complete)) {
            telemetry->result = StreamEndResult::kCancelled;
            return cancelled;
        }
        complete->set_language(result.language);
        complete->set_duration_ms(result.duration_ms);
        complete->set_segment_count(result.final_segments);
        complete->set_token_count(result.tokens);
        complete->set_keyframe_count(keyframe_count.load());
        complete->set_window_seconds(telemetry->chosen_window_seconds);
        for (uint32_t count : segment_count_by_channel) {
            complete->add_segment_count_by_channel(count);
        }
        for (const std::string& lang : result.languages) {
            complete->add_languages(lang);
        }
        if (decode_report.error_lines > 0) {
            asrv1::DecodeWarning* warning = complete->add_decode_warnings();
            warning->set_code(asrv1::DECODE_WARNING_CODE_DECODER_ERRORS);
            warning->set_error_count(decode_report.error_lines);
            warning->set_message(decode_report.first_error.empty()
                                     ? "the decoder reported errors and carried on"
                                     : decode_report.first_error);
        }
        if (declared_audio_ms > result.duration_ms + kDeclaredDurationSlackMs) {
            asrv1::DecodeWarning* warning = complete->add_decode_warnings();
            warning->set_code(asrv1::DECODE_WARNING_CODE_SHORTER_THAN_DECLARED);
            warning->set_declared_duration_ms(declared_audio_ms);
            warning->set_decoded_duration_ms(result.duration_ms);
            warning->set_message("decoded " + std::to_string(result.duration_ms) +
                                 " ms of audio where the media states " +
                                 std::to_string(declared_audio_ms) +
                                 " ms: it was probably cut short");
        }
        if (!writer.finish(trailer)) {
            telemetry->result = StreamEndResult::kCancelled;
            return cancelled;
        }
        for (const asrv1::DecodeWarning& warning : complete->decode_warnings()) {
            metrics_record_decode_warning(
                warning.code() == asrv1::DECODE_WARNING_CODE_DECODER_ERRORS
                    ? DecodeWarningKind::kDecoderErrors
                    : DecodeWarningKind::kShorterThanDeclared);
        }

        if (!call.remote_policy.has_value() && result.duration_ms > 0 &&
            result.decode_wall_ns > 0) {
            const double audio_sec = static_cast<double>(result.duration_ms) / 1000.0;
            const double wall_sec = static_cast<double>(result.decode_wall_ns) / 1e9;
            if (wall_sec > 0.0) {
                metrics_observe_realtime_factor(options.model(), pool_.backend(),
                                                audio_sec / wall_sec);
            }
        }

        audio_ms += static_cast<long>(result.duration_ms);
        telemetry->result = StreamEndResult::kOk;
        telemetry->audio_ms = result.duration_ms;
        telemetry->keyframes = keyframe_count.load();
        telemetry->windows = result.windows;
        telemetry->window_redecodes = result.window_redecodes;
        return grpc::Status::OK;
    } catch (const Cancelled&) {
        telemetry->result = StreamEndResult::kCancelled;
        return cancelled;
    } catch (const engine::QueueTimeout& error) {
        telemetry->result = StreamEndResult::kQueueTimeout;
        return {grpc::StatusCode::RESOURCE_EXHAUSTED,
                std::string(error.what()) + " for GRPC_ASR_QUEUE_TIMEOUT_SECONDS=" +
                    std::to_string(config_.queue_timeout_seconds)};
    } catch (const media::DecodeError& error) {
        if (gone()) {
            telemetry->result = StreamEndResult::kCancelled;
            return {grpc::StatusCode::CANCELLED, "upload aborted mid-decode"};
        }
        telemetry->result = StreamEndResult::kInvalidMedia;
        return {grpc::StatusCode::INVALID_ARGUMENT, error.what()};
    } catch (const engine::DurationCapExceeded& error) {
        telemetry->result = StreamEndResult::kDurationCap;
        return {grpc::StatusCode::RESOURCE_EXHAUSTED, error.what()};
    } catch (const media::ToolError& error) {
        if (gone()) {
            telemetry->result = StreamEndResult::kCancelled;
            return cancelled;
        }
        telemetry->result = StreamEndResult::kToolError;
        return {grpc::StatusCode::INTERNAL, error.what()};
    } catch (const std::exception& error) {
        if (gone()) {
            telemetry->result = StreamEndResult::kCancelled;
            return cancelled;
        }
        telemetry->result = StreamEndResult::kInternal;
        return {grpc::StatusCode::INTERNAL,
                std::string("transcription failed: ") + error.what()};
    }
}

}  // namespace

AsrServiceImpl::AsrServiceImpl(const Config& config, engine::ModelPool& pool,
                               const engine::AudioModels& audio_models)
    : config_(config), pool_(pool), audio_models_(audio_models) {}

grpc::Status AsrServiceImpl::Transcribe(
    grpc::ServerContext* context,
    grpc::ServerReaderWriter<asrv1::TranscribeResponse, asrv1::TranscribeRequest>* stream) {
    metrics_inc_streams_active();
    struct ActiveGuard {
        ~ActiveGuard() { metrics_dec_streams_active(); }
    } active_guard;

    StreamMetrics telemetry;
    auto reject = [&](StreamEndResult kind, grpc::Status status) {
        telemetry.result = kind;
        metrics_record_stream_end(telemetry);
        rejected++;
        return status;
    };

    asrv1::TranscribeRequest request;
    if (!stream->Read(&request) || request.payload_case() != asrv1::TranscribeRequest::kOptions) {
        return reject(StreamEndResult::kInvalidMedia,
                      {grpc::StatusCode::INVALID_ARGUMENT,
                       "the first message must carry TranscribeOptions"});
    }
    const asrv1::TranscribeOptions options = request.options();
    if (grpc::Status status = engine::validate_docling_asr_options(options); !status.ok()) {
        const StreamEndResult kind =
            status.error_code() == grpc::StatusCode::UNIMPLEMENTED
                ? StreamEndResult::kUnknownContainer
                : StreamEndResult::kInvalidMedia;
        return reject(kind, std::move(status));
    }
    if (options.channel_mode() != asrv1::CHANNEL_MODE_UNSPECIFIED &&
        options.channel_mode() != asrv1::CHANNEL_MODE_MIXDOWN &&
        options.channel_mode() != asrv1::CHANNEL_MODE_PER_CHANNEL) {
        return reject(StreamEndResult::kInvalidMedia,
                      {grpc::StatusCode::INVALID_ARGUMENT, "unknown TranscribeOptions.channel_mode"});
    }

    PreparedCall call;
    call.eff_min_window_seconds =
        std::max<size_t>(1, std::min(config_.min_window_seconds, config_.window_seconds));
    const size_t eff_max_window = std::max<size_t>(1, config_.window_seconds);
    call.chosen_window_seconds =
        options.window_seconds() == 0
            ? eff_max_window
            : std::clamp<size_t>(options.window_seconds(), call.eff_min_window_seconds,
                                 eff_max_window);

    if (options.has_remote() && options.has_audio_events()) {
        // Refused before the endpoint is looked at: the request contradicts
        // itself whatever the URL is.
        return reject(StreamEndResult::kInvalidMedia,
                      {grpc::StatusCode::INVALID_ARGUMENT,
                       "TranscribeOptions.audio_events cannot be combined with remote: a "
                       "remote transcription decodes no audio on this server to tag"});
    }
    if (options.has_remote() && options.has_speaker_embeddings()) {
        return reject(StreamEndResult::kInvalidMedia,
                      {grpc::StatusCode::INVALID_ARGUMENT,
                       "TranscribeOptions.speaker_embeddings cannot be combined with remote: a "
                       "remote transcription decodes no audio on this server to embed"});
    }
    if (options.has_remote() && options.has_language_id()) {
        return reject(StreamEndResult::kInvalidMedia,
                      {grpc::StatusCode::INVALID_ARGUMENT,
                       "TranscribeOptions.language_id cannot be combined with remote: a remote "
                       "transcription decodes no audio on this server to listen to"});
    }
    if (options.has_remote() && options.has_audio_embeddings()) {
        return reject(StreamEndResult::kInvalidMedia,
                      {grpc::StatusCode::INVALID_ARGUMENT,
                       "TranscribeOptions.audio_embeddings cannot be combined with remote: a "
                       "remote transcription decodes no audio on this server to embed"});
    }
    if (options.has_remote() && options.has_audio_captions()) {
        return reject(StreamEndResult::kInvalidMedia,
                      {grpc::StatusCode::INVALID_ARGUMENT,
                       "TranscribeOptions.audio_captions cannot be combined with remote: a "
                       "remote transcription decodes no audio on this server to describe"});
    }
    if (options.has_remote()) {
        if (grpc::Status status = engine::validate_remote_options(options.remote()); !status.ok()) {
            return reject(StreamEndResult::kInvalidMedia, std::move(status));
        }
        engine::RemoteEndpointPolicy policy;
        if (grpc::Status status = engine::authorize_remote_endpoint(
                options.remote().url(), config_.remote_allowed_hosts, &policy);
            !status.ok()) {
            const StreamEndResult kind =
                status.error_code() == grpc::StatusCode::UNAVAILABLE
                    ? StreamEndResult::kInternal
                    : StreamEndResult::kInvalidMedia;
            telemetry.result = kind;
            telemetry.model = "remote";
            metrics_record_stream_end(telemetry);
            if (status.error_code() == grpc::StatusCode::UNAVAILABLE) {
                failed++;
            } else {
                rejected++;
            }
            return status;
        }
        call.options = options;
        engine::apply_model_type_default(&call.options);
        call.remote_policy = std::move(policy);
    } else {
        if (const auto err = engine::parse_decoding_options(options.decoding(), &call.decoding);
            err.has_value()) {
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT, *err});
        }
        asrv1::TranscribeOptions resolved = options;
        engine::apply_model_type_default(&resolved);
        if (resolved.model().empty()) {
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT,
                           "TranscribeOptions.model is required"});
        }
        if (!pool_.has_model(resolved.model())) {
            std::string loaded;
            for (const std::string& name : pool_.model_names()) {
                loaded += loaded.empty() ? name : ", " + name;
            }
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT,
                           "model '" + resolved.model() + "' is not loaded (loaded: " + loaded +
                               ")"});
        }
        // What the model cannot do is refused here, before any media is
        // read: an English-only model asked for another language or for a
        // translation would otherwise return a transcript that claims it.
        // An unnamed language on such a model becomes "en", never a
        // detection over a vocabulary with no language tokens.
        std::string language;
        if (const auto problem = engine::resolve_language(
                pool_.multilingual(resolved.model()), resolved.model(), resolved.language(),
                resolved.task() == asrv1::TASK_TRANSLATE, &language);
            problem.has_value()) {
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT, *problem});
        }
        resolved.set_language(language);
        call.options = std::move(resolved);
    }

    if (options.has_audio_events()) {
        // Checked like the Whisper model, before any media is read: a
        // request for tags is answered with tags or with an error, never
        // with a transcript that silently has none.
        const std::string& wanted = options.audio_events().model();
        call.audio_event_model = audio_models_.event_model(wanted);
        if (call.audio_event_model == nullptr) {
            if (audio_models_.event_model("") == nullptr) {
                return reject(StreamEndResult::kInvalidMedia,
                              {grpc::StatusCode::FAILED_PRECONDITION,
                               "TranscribeOptions.audio_events: this server loaded no audio event "
                               "model (GRPC_ASR_AUDIO_EVENT_MODELS is empty)"});
            }
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT,
                           "audio event model '" + wanted + "' is not loaded (loaded: " +
                               audio_models_.event_model_ids() + ")"});
        }
        if (const auto problem = engine::parse_audio_event_options(
                options.audio_events(), call.audio_event_model->labels().size(),
                &call.audio_event_settings);
            problem.has_value()) {
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT, *problem});
        }
    }

    if (options.has_speaker_embeddings()) {
        // The same rule: embeddings or an error, before any media is read.
        const std::string& wanted = options.speaker_embeddings().model();
        call.speaker_model = audio_models_.speaker_model(wanted);
        if (call.speaker_model == nullptr) {
            if (audio_models_.speaker_model("") == nullptr) {
                return reject(StreamEndResult::kInvalidMedia,
                              {grpc::StatusCode::FAILED_PRECONDITION,
                               "TranscribeOptions.speaker_embeddings: this server loaded no "
                               "speaker embedding model (GRPC_ASR_SPEAKER_EMBEDDING_MODELS is "
                               "empty)"});
            }
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT,
                           "speaker embedding model '" + wanted + "' is not loaded (loaded: " +
                               audio_models_.speaker_model_ids() + ")"});
        }
        if (const auto problem = engine::parse_speaker_embedding_options(
                options.speaker_embeddings(), *call.speaker_model, &call.speaker_settings);
            problem.has_value()) {
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT, *problem});
        }
    }

    if (options.has_language_id()) {
        // And again: the spoken language or an error, before any media is
        // read.
        const std::string& wanted = options.language_id().model();
        call.language_model = audio_models_.language_model(wanted);
        if (call.language_model == nullptr) {
            if (audio_models_.language_model("") == nullptr) {
                return reject(StreamEndResult::kInvalidMedia,
                              {grpc::StatusCode::FAILED_PRECONDITION,
                               "TranscribeOptions.language_id: this server loaded no spoken "
                               "language model (GRPC_ASR_LANGUAGE_ID_MODELS is empty)"});
            }
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT,
                           "spoken language model '" + wanted + "' is not loaded (loaded: " +
                               audio_models_.language_model_ids() + ")"});
        }
        if (const auto problem = engine::parse_language_id_options(
                options.language_id(), call.language_model->labels().size(),
                &call.language_settings);
            problem.has_value()) {
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT, *problem});
        }
    }

    if (options.has_audio_embeddings()) {
        // And once more: audio embeddings or an error, before any media is
        // read.
        const std::string& wanted = options.audio_embeddings().model();
        call.embedding_model = audio_models_.embedding_model(wanted);
        if (call.embedding_model == nullptr) {
            if (audio_models_.embedding_model("") == nullptr) {
                return reject(StreamEndResult::kInvalidMedia,
                              {grpc::StatusCode::FAILED_PRECONDITION,
                               "TranscribeOptions.audio_embeddings: this server loaded no audio "
                               "embedding model (GRPC_ASR_AUDIO_EMBEDDING_MODELS is empty)"});
            }
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT,
                           "audio embedding model '" + wanted + "' is not loaded (loaded: " +
                               audio_models_.embedding_model_ids() + ")"});
        }
        if (const auto problem = engine::parse_audio_embedding_options(
                options.audio_embeddings(), *call.embedding_model, &call.embedding_settings);
            problem.has_value()) {
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT, *problem});
        }
    }

    if (options.has_audio_captions()) {
        // And for captions: a caption model or an error, before any media
        // is read.
        const std::string& wanted = options.audio_captions().model();
        call.caption_model = audio_models_.caption_model(wanted);
        if (call.caption_model == nullptr) {
            if (audio_models_.caption_model("") == nullptr) {
                return reject(StreamEndResult::kInvalidMedia,
                              {grpc::StatusCode::FAILED_PRECONDITION,
                               "TranscribeOptions.audio_captions: this server loaded no audio "
                               "caption model (GRPC_ASR_AUDIO_CAPTION_MODELS is empty)"});
            }
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT,
                           "audio caption model '" + wanted + "' is not loaded (loaded: " +
                               audio_models_.caption_model_ids() + ")"});
        }
        if (const auto problem = engine::parse_audio_caption_options(
                options.audio_captions(), call.caption_model->id(),
                call.caption_model->sample_rate(), call.caption_model->limits(),
                &call.caption_settings);
            problem.has_value()) {
            return reject(StreamEndResult::kInvalidMedia,
                          {grpc::StatusCode::INVALID_ARGUMENT, *problem});
        }
    }

    media::ByteStream upload;
    std::optional<doc::AsrDocumentFold> fold;
    if (call.options.emit_document()) {
        const std::string fold_model =
            call.options.has_remote()
                ? (call.options.remote().model().empty() ? std::string("remote")
                                                         : call.options.remote().model())
                : call.options.model();
        fold.emplace(fold_model, GRPC_ASR_VERSION,
                     doc::FoldOptions{.word_provenance = config_.document_word_provenance});
    }
    LockedWriter writer(stream, fold.has_value() ? &*fold : nullptr);

    std::stop_source stop;
    grpc::Status worker_status = grpc::Status::OK;
    std::mutex worker_mutex;
    std::condition_variable worker_finished;
    bool worker_done = false;
    std::thread worker([&] {
        worker_status = process_stream(config_, pool_, call, upload, writer, audio_ms, &telemetry,
                                       stop.get_token());
        std::lock_guard<std::mutex> lock(worker_mutex);
        worker_done = true;
        worker_finished.notify_all();
    });

    grpc::Status reader_status = grpc::Status::OK;
    StreamEndResult reader_end = StreamEndResult::kOk;
    bool saw_bytes = false;
    while (stream->Read(&request)) {
        if (request.payload_case() != asrv1::TranscribeRequest::kChunk) {
            reader_status = {grpc::StatusCode::INVALID_ARGUMENT,
                             "only media chunks may follow TranscribeOptions"};
            reader_end = StreamEndResult::kInvalidMedia;
            break;
        }
        const std::string& data = request.chunk().data();
        if (upload.size() + data.size() > config_.max_media_bytes) {
            reader_status = {grpc::StatusCode::RESOURCE_EXHAUSTED,
                             "media exceeds GRPC_ASR_MAX_MEDIA_BYTES=" +
                                 std::to_string(config_.max_media_bytes)};
            reader_end = StreamEndResult::kByteCap;
            break;
        }
        saw_bytes = saw_bytes || !data.empty();
        upload.append(data.data(), data.size());
    }

    if (!reader_status.ok() || context->IsCancelled()) {
        stop.request_stop();
        upload.abort();
    } else if (!saw_bytes) {
        reader_status = {grpc::StatusCode::INVALID_ARGUMENT,
                         "stream ended without media bytes"};
        reader_end = StreamEndResult::kInvalidMedia;
        stop.request_stop();
        upload.abort();
    } else {
        upload.complete();
    }

    // With the upload in, a gone client surfaces only as a failed write,
    // and the worker can go minutes without one: a silent stretch, a
    // queue, the video probes. Watch the call instead, so a cancel or a
    // passed deadline (gRPC cancels the call at its deadline) requests stop
    // within one watcher interval. Completion is cooperative: worker.join()
    // below still waits for the current engine/decoder work to finish.
    {
        std::unique_lock<std::mutex> lock(worker_mutex);
        while (!worker_finished.wait_for(lock, kCallWatchInterval, [&] { return worker_done; })) {
            if (context->IsCancelled()) {
                stop.request_stop();
                break;
            }
        }
    }
    worker.join();

    grpc::Status status = reader_status.ok() ? worker_status : reader_status;
    if (!reader_status.ok()) {
        telemetry.result = reader_end;
    }
    if (telemetry.result == StreamEndResult::kCancelled &&
        context->deadline() <= std::chrono::system_clock::now()) {
        telemetry.result = StreamEndResult::kDeadline;
    }
    metrics_record_stream_end(telemetry);

    if (status.ok()) {
        transcribed++;
    } else if (status.error_code() == grpc::StatusCode::INVALID_ARGUMENT ||
               status.error_code() == grpc::StatusCode::RESOURCE_EXHAUSTED ||
               status.error_code() == grpc::StatusCode::UNIMPLEMENTED ||
               status.error_code() == grpc::StatusCode::FAILED_PRECONDITION ||
               status.error_code() == grpc::StatusCode::PERMISSION_DENIED) {
        rejected++;
    } else {
        failed++;
    }
    return status;
}

grpc::Status AsrServiceImpl::GetServiceInfo(grpc::ServerContext* /*context*/,
                                            const asrv1::GetServiceInfoRequest* /*request*/,
                                            asrv1::GetServiceInfoResponse* response) {
    response->set_version(GRPC_ASR_VERSION);
    response->set_whisper_version(whisper_version());
    populate_service_info_backend(pool_.backend(), response);
    for (const std::string& name : pool_.model_names()) {
        response->add_models(name);
    }
    response->set_max_media_bytes(config_.max_media_bytes);
    response->set_max_duration_ms(static_cast<uint64_t>(config_.max_duration_seconds) * 1000ULL);
    asrv1::UiInfo* ui = response->mutable_ui();
    ui->set_title("ASR");
    ui->set_path("/ui/asr");
    ui->set_description("Speech-to-text via embedded whisper.cpp");
    const uint32_t eff_max_window =
        static_cast<uint32_t>(std::max<size_t>(1, config_.window_seconds));
    const uint32_t eff_min_window = static_cast<uint32_t>(
        std::max<size_t>(1, std::min(config_.min_window_seconds, config_.window_seconds)));
    response->set_min_window_seconds(eff_min_window);
    response->set_max_window_seconds(eff_max_window);
    response->set_warmed_up(pool_.warmed_up());
    response->set_remote_enabled(!config_.remote_allowed_hosts.empty());
    audio_models_.describe(response);
    return grpc::Status::OK;
}

}  // namespace asr
