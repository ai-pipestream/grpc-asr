#include "engine/audio_event_tagger.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace asr::engine {

namespace asrv1 = ai::pipestream::asr::v1;

std::optional<std::string> parse_audio_event_options(const asrv1::AudioEventOptions& options,
                                                     size_t class_count,
                                                     AudioEventSettings* out) {
    AudioEventSettings settings;
    settings.top_k = options.top_k() == 0 ? std::min(kDefaultAudioEventTopK, class_count)
                                          : options.top_k();
    if (settings.top_k > class_count) {
        return "AudioEventOptions.top_k " + std::to_string(options.top_k()) +
               " is more than the model's " + std::to_string(class_count) + " classes";
    }
    settings.min_score = options.has_min_score() ? options.min_score()
                                                 : kDefaultAudioEventMinScore;
    if (!(settings.min_score >= 0.0f && settings.min_score <= 1.0f)) {
        return std::string("AudioEventOptions.min_score must be in [0, 1]");
    }
    if (out != nullptr) {
        *out = settings;
    }
    return std::nullopt;
}

void AudioEventTotals::merge(const AudioEventTotals& other) {
    windows += other.windows;
    tagged_ms += other.tagged_ms;
    if (classes.size() < other.classes.size()) {
        classes.resize(other.classes.size());
    }
    for (size_t i = 0; i < other.classes.size(); i++) {
        ClassTotal& mine = classes[i];
        const ClassTotal& theirs = other.classes[i];
        mine.weighted_score += theirs.weighted_score;
        mine.max_score = std::max(mine.max_score, theirs.max_score);
        mine.reported_ms += theirs.reported_ms;
        mine.reported_windows += theirs.reported_windows;
    }
}

void AudioEventTotals::fill(const AudioEventModel& model,
                            asrv1::AudioEventSummary* summary) const {
    summary->set_model(model.id());
    summary->set_window_count(windows);
    summary->set_tagged_duration_ms(tagged_ms);
    std::vector<size_t> reported;
    for (size_t i = 0; i < classes.size(); i++) {
        if (classes[i].reported_windows > 0) {
            reported.push_back(i);
        }
    }
    std::sort(reported.begin(), reported.end(), [&](size_t a, size_t b) {
        if (classes[a].max_score != classes[b].max_score) {
            return classes[a].max_score > classes[b].max_score;
        }
        return a < b;
    });
    for (const size_t index : reported) {
        const ClassTotal& total = classes[index];
        asrv1::AudioEventClassSummary* entry = summary->add_classes();
        entry->set_class_index(static_cast<uint32_t>(index));
        entry->set_label(model.labels()[index]);
        entry->set_max_score(total.max_score);
        entry->set_mean_score(tagged_ms == 0 ? 0.0f
                                             : static_cast<float>(total.weighted_score /
                                                                  static_cast<double>(tagged_ms)));
        entry->set_reported_duration_ms(total.reported_ms);
        entry->set_reported_window_count(total.reported_windows);
    }
}

AudioEventTagger::AudioEventTagger(AudioEventModel& model, AudioEventSettings settings,
                                   std::optional<uint32_t> channel, Sink sink)
    : model_(model), settings_(settings), channel_(channel), sink_(std::move(sink)) {
    pending_.reserve(model_.window_samples());
}

void AudioEventTagger::feed(std::span<const float> pcm) {
    const size_t window = model_.window_samples();
    while (!pcm.empty() && !stopped_) {
        const size_t take = std::min(pcm.size(), window - pending_.size());
        pending_.insert(pending_.end(), pcm.begin(), pcm.begin() + static_cast<std::ptrdiff_t>(take));
        pcm = pcm.subspan(take);
        if (pending_.size() == window) {
            emit(pending_);
            pending_.clear();
        }
    }
}

void AudioEventTagger::finish() {
    if (!pending_.empty() && !stopped_) {
        emit(pending_);
        pending_.clear();
    }
}

void AudioEventTagger::emit(std::span<const float> pcm) {
    const std::vector<float> scores = model_.score(pcm);
    const uint64_t rate = model_.sample_rate();
    const uint64_t start_ms = consumed_samples_ * 1000ULL / rate;
    consumed_samples_ += pcm.size();
    const uint64_t end_ms = consumed_samples_ * 1000ULL / rate;
    const uint64_t length_ms = end_ms - start_ms;

    // Highest score first; the class index breaks ties so the order is the
    // same on every run.
    std::vector<uint32_t> order;
    for (size_t i = 0; i < scores.size(); i++) {
        if (scores[i] >= settings_.min_score) {
            order.push_back(static_cast<uint32_t>(i));
        }
    }
    const size_t kept = std::min(order.size(), settings_.top_k);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(kept), order.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (scores[a] != scores[b]) {
                              return scores[a] > scores[b];
                          }
                          return a < b;
                      });
    order.resize(kept);

    asrv1::AudioEventWindow window;
    window.set_index(next_index_++);
    window.set_start_ms(start_ms);
    window.set_end_ms(end_ms);
    window.set_model(model_.id());
    if (channel_.has_value()) {
        window.set_channel(*channel_);
    }
    for (const uint32_t index : order) {
        asrv1::AudioEventTag* tag = window.add_tags();
        tag->set_class_index(index);
        tag->set_label(model_.labels()[index]);
        tag->set_score(scores[index]);
    }

    totals_.windows++;
    totals_.tagged_ms += length_ms;
    totals_.classes.resize(scores.size());
    for (size_t i = 0; i < scores.size(); i++) {
        AudioEventTotals::ClassTotal& total = totals_.classes[i];
        total.weighted_score += static_cast<double>(scores[i]) * static_cast<double>(length_ms);
        total.max_score = std::max(total.max_score, scores[i]);
    }
    for (const uint32_t index : order) {
        totals_.classes[index].reported_ms += length_ms;
        totals_.classes[index].reported_windows++;
    }

    if (!sink_(window)) {
        stopped_ = true;
    }
}

}  // namespace asr::engine
