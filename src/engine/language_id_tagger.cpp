#include "engine/language_id_tagger.h"

#include <algorithm>
#include <numeric>

namespace asr::engine {

namespace asrv1 = ai::pipestream::asr::v1;

std::optional<std::string> parse_language_id_options(const asrv1::LanguageIdOptions& options,
                                                     size_t class_count,
                                                     LanguageIdSettings* out) {
    LanguageIdSettings settings;
    settings.top_k = options.top_k() == 0 ? std::min(kDefaultLanguageIdTopK, class_count)
                                          : options.top_k();
    if (settings.top_k > class_count) {
        return "LanguageIdOptions.top_k " + std::to_string(options.top_k()) +
               " is more than the model's " + std::to_string(class_count) + " languages";
    }
    if (out != nullptr) {
        *out = settings;
    }
    return std::nullopt;
}

void LanguageIdTotals::merge(const LanguageIdTotals& other) {
    windows += other.windows;
    scored_ms += other.scored_ms;
    if (classes.size() < other.classes.size()) {
        classes.resize(other.classes.size());
    }
    for (size_t i = 0; i < other.classes.size(); i++) {
        ClassTotal& mine = classes[i];
        const ClassTotal& theirs = other.classes[i];
        mine.score_sum += theirs.score_sum;
        mine.max_score = std::max(mine.max_score, theirs.max_score);
        mine.top_windows += theirs.top_windows;
        mine.reported_windows += theirs.reported_windows;
    }
}

void LanguageIdTotals::fill(const LanguageIdModel& model,
                            asrv1::LanguageIdSummary* summary) const {
    summary->set_model(model.id());
    summary->set_window_count(windows);
    summary->set_scored_duration_ms(scored_ms);
    std::vector<size_t> reported;
    for (size_t i = 0; i < classes.size(); i++) {
        if (classes[i].reported_windows > 0) {
            reported.push_back(i);
        }
    }
    std::sort(reported.begin(), reported.end(), [&](size_t a, size_t b) {
        if (classes[a].score_sum != classes[b].score_sum) {
            return classes[a].score_sum > classes[b].score_sum;
        }
        return a < b;
    });
    for (const size_t index : reported) {
        const ClassTotal& total = classes[index];
        const LanguageLabel& label = model.labels()[index];
        asrv1::LanguageSummary* entry = summary->add_languages();
        entry->set_class_index(static_cast<uint32_t>(index));
        entry->set_language(label.code);
        entry->set_name(label.name);
        entry->set_mean_score(static_cast<float>(total.score_sum / static_cast<double>(windows)));
        entry->set_max_score(total.max_score);
        entry->set_top_window_count(total.top_windows);
    }
}

LanguageIdTagger::LanguageIdTagger(LanguageIdModel& model, LanguageIdSettings settings,
                                   std::optional<uint32_t> channel, Sink sink)
    : model_(model),
      settings_(settings),
      channel_(channel),
      sink_(std::move(sink)),
      windows_(model.window_samples(), model.window_samples(),
               [this](std::span<const float> pcm, uint64_t start) { return emit(pcm, start); }) {}

bool LanguageIdTagger::emit(std::span<const float> pcm, uint64_t start) {
    const std::vector<float> scores = model_.score(pcm);
    const uint64_t rate = model_.sample_rate();
    const uint64_t end = start + pcm.size();

    // Most probable first; the class index breaks ties so the order is the
    // same on every run.
    std::vector<uint32_t> order(scores.size());
    std::iota(order.begin(), order.end(), 0U);
    const size_t kept = std::min(order.size(), settings_.top_k);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(kept), order.end(),
                      [&](uint32_t a, uint32_t b) {
                          if (scores[a] != scores[b]) {
                              return scores[a] > scores[b];
                          }
                          return a < b;
                      });
    order.resize(kept);

    asrv1::LanguageIdWindow window;
    window.set_index(next_index_++);
    window.set_start_ms(start * 1000ULL / rate);
    window.set_end_ms(end * 1000ULL / rate);
    window.set_model(model_.id());
    if (channel_.has_value()) {
        window.set_channel(*channel_);
    }
    for (const uint32_t index : order) {
        const LanguageLabel& label = model_.labels()[index];
        asrv1::LanguageScore* language = window.add_languages();
        language->set_class_index(index);
        language->set_language(label.code);
        language->set_name(label.name);
        language->set_score(scores[index]);
    }

    totals_.windows++;
    totals_.scored_ms = end * 1000ULL / rate;
    totals_.classes.resize(scores.size());
    for (size_t i = 0; i < scores.size(); i++) {
        LanguageIdTotals::ClassTotal& total = totals_.classes[i];
        total.score_sum += static_cast<double>(scores[i]);
        total.max_score = std::max(total.max_score, scores[i]);
    }
    for (const uint32_t index : order) {
        totals_.classes[index].reported_windows++;
    }
    if (!order.empty()) {
        totals_.classes[order.front()].top_windows++;
    }
    return sink_(window);
}

}  // namespace asr::engine
