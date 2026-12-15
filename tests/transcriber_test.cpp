// Engine-level transcription over the fixture wav, including the
// anti-batch assertion: with a window smaller than the media, a final
// segment must be delivered before the PCM source is fully consumed.
// Whoever turns the window loop into one big batch breaks this test.
//
// Needs GRPC_ASR_TEST_MODEL (ggml weights) and GRPC_ASR_TEST_SAMPLE
// (whisper.cpp's samples/jfk.wav); skips with 77 otherwise.

#include "engine/transcriber.h"
#include "engine/model_pool.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <print>
#include <thread>
#include <utility>
#include <vector>

#include "fixture.h"
#include "media/audio_decoder.h"
#include "whisper.h"

using asr::engine::EngineOptions;
using asr::engine::EngineResult;
using asr::engine::EngineSegment;
using asr::engine::Transcriber;
using asr::media::AudioDecoder;

namespace {

whisper_context* g_ctx = nullptr;
whisper_state* g_state = nullptr;

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return text;
}

struct Collected {
    std::vector<EngineSegment> partials;
    std::vector<EngineSegment> finals;
    bool final_before_eof = false;
    EngineResult result;
};

Collected run_over(const std::string& media, const EngineOptions& options) {
    asr::media::ByteStream stream;
    stream.append(media.data(), media.size());
    stream.complete();
    AudioDecoder decoder(stream, /*header_declares_duration=*/true);
    Collected collected;
    bool source_exhausted = false;
    collected.result = Transcriber::run(
        g_ctx, g_state, options,
        [&](float* out, size_t max_samples) {
            size_t got = decoder.read(out, max_samples);
            if (got == 0) {
                source_exhausted = true;
            }
            return got;
        },
        [&](const EngineSegment& segment, bool is_final) {
            if (is_final) {
                if (!source_exhausted) {
                    collected.final_before_eof = true;
                }
                collected.finals.push_back(segment);
            } else {
                collected.partials.push_back(segment);
            }
            return true;
        });
    return collected;
}

void verify_jfk(const std::string& jfk) {
    EngineOptions options;
    options.language = "en";
    options.threads = 4;
    // jfk.wav is ~11s; a 10s window forces at least two windows, which is
    // what makes the anti-batch assertion meaningful.
    options.window_seconds = 10;
    Collected collected = run_over(jfk, options);

    require(!collected.finals.empty(), "final segments were emitted");
    require(!collected.partials.empty(), "partial segments were emitted");
    require(collected.final_before_eof,
            "a final segment must arrive before the PCM source is exhausted; the "
            "window loop has become a batch");

    std::string transcript;
    for (const EngineSegment& segment : collected.finals) {
        transcript += segment.text;
    }
    require(lower(transcript).find("country") != std::string::npos,
            "transcript contains 'country', got: " + transcript);

    // Index and timestamp discipline.
    uint64_t last_start = 0;
    for (size_t i = 0; i < collected.finals.size(); i++) {
        const EngineSegment& segment = collected.finals[i];
        require(segment.index == i, "final indexes are dense and ordered");
        require(segment.start_ms >= last_start, "final start times never go backward");
        require(segment.end_ms >= segment.start_ms, "segment end is not before its start");
        last_start = segment.start_ms;
    }
    // Every final index was previewed as a partial first (live paint).
    for (const EngineSegment& segment : collected.finals) {
        bool previewed = false;
        for (const EngineSegment& partial : collected.partials) {
            if (partial.index == segment.index) {
                previewed = true;
                break;
            }
        }
        require(previewed, "final index " + std::to_string(segment.index) +
                               " was previewed as a partial");
    }
    require(collected.result.language == "en", "language detected as en");
    require(collected.result.final_segments == collected.finals.size(),
            "trailer count matches finals");
    require(collected.result.duration_ms > 10000 && collected.result.duration_ms < 12000,
            "duration close to 11s");
}

void verify_word_timestamps(const std::string& jfk) {
    EngineOptions options;
    options.language = "en";
    options.word_timestamps = true;
    options.window_seconds = 30;
    Collected collected = run_over(jfk, options);
    require(!collected.finals.empty(), "segments with word timestamps");
    size_t words = 0;
    for (const EngineSegment& segment : collected.finals) {
        for (const auto& word : segment.words) {
            require(word.end_ms >= word.start_ms, "word end not before start");
            require(!word.text.empty(), "word has text");
            words++;
        }
    }
    require(words >= 10, "the quote yields at least 10 timed words, got " +
                             std::to_string(words));
}

void verify_speaker_labels(const std::string& jfk) {
    EngineOptions options;
    options.language = "en";
    options.window_seconds = 30;
    Collected quiet = run_over(jfk, options);
    for (const EngineSegment& segment : quiet.finals) {
        require(segment.speaker.empty(), "no speaker is claimed without diarization");
        require(!segment.speaker_turn_next, "no turn is reported without diarization");
    }

    // With diarization on, every segment is attributed. A model without
    // speaker-turn training never predicts a turn, so this fixture stays
    // on one voice; the labels must still be there and consistent.
    options.diarize = true;
    Collected diarized = run_over(jfk, options);
    require(!diarized.finals.empty(), "diarization does not break decoding");
    std::string transcript;
    for (const EngineSegment& segment : diarized.finals) {
        require(segment.speaker.starts_with("S"), "every segment carries a speaker label");
        transcript += segment.text;
    }
    require(lower(transcript).find("country") != std::string::npos,
            "the transcript survives diarization, got: " + transcript);
}

void verify_silence() {
    EngineOptions options;
    options.language = "en";
    options.window_seconds = 30;
    Collected collected = run_over(make_wav(12.0, 0.0), options);
    // Digital silence must not fail; whatever whisper emits for it must
    // carry no words (a lone [BLANK_AUDIO] marker is acceptable).
    std::string transcript;
    for (const EngineSegment& segment : collected.finals) {
        transcript += segment.text;
    }
    for (char c : transcript) {
        require(!std::isalnum(static_cast<unsigned char>(c)) || transcript.find('[') != std::string::npos,
                "silence produced words: " + transcript);
    }
}

// Decodes a whole media file to mono f32 at the model rate.
std::vector<float> decode_pcm(const std::string& media) {
    asr::media::ByteStream stream;
    stream.append(media.data(), media.size());
    stream.complete();
    AudioDecoder decoder(stream, /*header_declares_duration=*/true);
    std::vector<float> pcm;
    std::vector<float> chunk(16000);
    while (size_t got = decoder.read(chunk.data(), chunk.size())) {
        pcm.insert(pcm.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(got));
    }
    return pcm;
}

// Four copies of the 11 s JFK recording. On tiny.en the 30 s edge falls
// between "for you" and "ask". Restarting at 29 s used to repeat "for you".
void verify_repeated_speech(const std::string& jfk) {
    const auto unit = decode_pcm(jfk);
    std::vector<float> pcm;
    const std::string first = " and so my fellow americans ask not what your country can do for you";
    const std::string full = first + " ask what you can do for your country";
    for (int i = 0; i < 4; ++i) {
        pcm.insert(pcm.end(), unit.begin(), unit.end());
    }
    // When EOF falls exactly at the cut, the re-decode can replace two
    // tentative segments with just one. No preview may be left dangling.
    for (const auto& [seconds, words] : {std::pair{44, false}, {44, true}, {30, true}}) {
        const size_t samples = seconds * asr::media::kModelSampleRate;
        require(samples <= pcm.size(), "JFK fixture covers the requested audio");
        EngineOptions options;
        options.language = "en";
        options.window_seconds = 30;
        options.word_timestamps = words;
        size_t pos = 0;
        uint32_t finals = 0;
        uint32_t previews = 0;
        uint64_t tokens = 0;
        bool eof = false;
        bool streamed = false;
        std::string text;
        std::string timed_text;
        const auto result = Transcriber::run(
            g_ctx, g_state, options,
            [&](float* out, size_t max_samples) {
                // The next decode can return silence, leaving no final to
                // replace a speculative preview from the previous window.
                require(previews == finals, "no unresolved index crosses a window boundary");
                const size_t count = std::min(max_samples, samples - pos);
                eof = count == 0;
                std::copy_n(pcm.data() + pos, count, out);
                pos += count;
                return count;
            },
            [&](const EngineSegment& segment, bool is_final) {
                if (is_final) {
                    require(segment.index == finals && finals < previews,
                            "each final replaces its own preview in order");
                    ++finals;
                    tokens += segment.token_count;
                    streamed |= !eof && (seconds == 30 || pos < samples);
                    text += segment.text;
                    for (const auto& word : segment.words) timed_text += word.text;
                } else {
                    require(segment.index >= finals && segment.index <= previews,
                            "previews never revise a final or skip an index");
                    previews = std::max(previews, segment.index + 1);
                }
                return true;
            });
        require(finals == previews, "all partial indexes resolved at EOF");
        require(!result.aborted && result.duration_ms == seconds * 1000ULL &&
                    result.windows == 2 && result.window_redecodes == 1,
                "one held tail is re-decoded");
        require(result.final_segments == finals && result.tokens == tokens,
                "the trailer counts only committed segments and tokens");
        require(streamed, "previews and finals stream before EOF");
        const std::string expected = full + full + (seconds == 30 ? first : full + full);
        auto normalize = [](std::string value) {
            std::erase_if(value, [](unsigned char c) { return std::ispunct(c); });
            return lower(value);
        };
        require(normalize(text) == expected, "repeated JFK transcript at 30 s: " + text);
        require(normalize(timed_text) == (words ? expected : ""),
                "word timestamps preserve the repeated JFK transcript");
    }
}

// whisper pads every window to its 30 s analysis frame and can place a
// segment or word end inside that padding: the 11 s fixture alone used to
// publish end_ms=12400. No published time, partial or final, may pass the
// PCM the source had supplied when it was emitted, with or without a
// leading delay, in one window or across a window cut.
void verify_valid_pcm_bounds(const std::string& jfk) {
    const std::vector<float> speech = decode_pcm(jfk);
    struct Published {
        EngineSegment segment;
        bool is_final = false;
        uint64_t available_ms = 0;
    };
    for (const size_t window_seconds : {size_t{10}, size_t{30}}) {
        for (const size_t delay_ms : {size_t{0}, size_t{500}}) {
            // The delay is leading silence, so the fixture still ends on
            // speech: nothing trails it to absorb an overshoot.
            std::vector<float> pcm(delay_ms * asr::media::kModelSampleRate / 1000, 0.0f);
            pcm.insert(pcm.end(), speech.begin(), speech.end());
            const uint64_t duration_ms = pcm.size() * 1000ULL / asr::media::kModelSampleRate;
            for (const bool word_timestamps : {false, true}) {
                EngineOptions options;
                options.language = "en";
                options.threads = 2;
                options.window_seconds = window_seconds;
                options.word_timestamps = word_timestamps;
                size_t position = 0;
                std::vector<Published> events;
                const EngineResult result = Transcriber::run(
                    g_ctx, g_state, options,
                    [&](float* out, size_t max_samples) {
                        const size_t count = std::min(max_samples, pcm.size() - position);
                        std::copy_n(pcm.data() + position, count, out);
                        position += count;
                        return count;
                    },
                    [&](const EngineSegment& segment, bool is_final) {
                        events.push_back(
                            {segment, is_final,
                             position * 1000ULL / asr::media::kModelSampleRate});
                        return true;
                    });
                require(!result.aborted && result.duration_ms == duration_ms,
                        "the trailer reports the consumed PCM duration");

                const std::string where = " (window=" + std::to_string(window_seconds) +
                                          "s delay=" + std::to_string(delay_ms) +
                                          "ms words=" + (word_timestamps ? "on" : "off") + ")";
                std::string transcript;
                uint64_t previous_final_start = 0;
                size_t finals = 0;
                for (const Published& event : events) {
                    const EngineSegment& segment = event.segment;
                    require(segment.start_ms <= segment.end_ms &&
                                segment.end_ms <= event.available_ms,
                            "segment time passes the supplied PCM: start=" +
                                std::to_string(segment.start_ms) +
                                " end=" + std::to_string(segment.end_ms) +
                                " available=" + std::to_string(event.available_ms) + where);
                    uint64_t previous_word_start = segment.start_ms;
                    for (const auto& word : segment.words) {
                        require(word.start_ms >= previous_word_start &&
                                    word.start_ms <= word.end_ms &&
                                    word.end_ms <= segment.end_ms,
                                "word '" + word.text + "' leaves its segment: " +
                                    std::to_string(word.start_ms) + ".." +
                                    std::to_string(word.end_ms) + " in " +
                                    std::to_string(segment.start_ms) + ".." +
                                    std::to_string(segment.end_ms) + where);
                        previous_word_start = word.start_ms;
                    }
                    if (event.is_final) {
                        require(segment.start_ms >= previous_final_start,
                                "final segments stay in time order" + where);
                        previous_final_start = segment.start_ms;
                        transcript += segment.text;
                        finals++;
                    }
                }
                require(finals > 0, "the fixture produced final segments" + where);
                require(!word_timestamps ||
                            std::ranges::any_of(events,
                                                [](const Published& event) {
                                                    return !event.segment.words.empty();
                                                }),
                        "word timestamps were produced" + where);
                // Bounding times must leave the text alone.
                const std::string text = lower(transcript);
                require(text.find("my fellow americans") != std::string::npos &&
                            text.find("what your country can do for you") != std::string::npos &&
                            text.find("can do for your country") != std::string::npos,
                        "bounded times keep the fixture's transcript" + where + ": " +
                            transcript);
            }
        }
    }
}

void verify_empty_windows_before_speech(const std::string& jfk) {
    // 25 s of low hiss, then the spoken fixture, through 10 s windows.
    // whisper's no-speech gate decodes a speech-free window like the
    // first two into no segment at all (see make_hiss_wav). Such a window
    // used to finalize segment -1, stepping the index back and reading
    // whisper's segment array out of bounds for the resume point, so
    // everything after it came out misnumbered and mistimed.
    const std::vector<float> hiss = decode_pcm(make_hiss_wav(25.0));
    const std::vector<float> speech = decode_pcm(jfk);
    const size_t lead_in = hiss.size();
    const size_t total = lead_in + speech.size();
    const uint64_t total_ms = total * 1000ULL / asr::media::kModelSampleRate;
    EngineOptions options;
    options.language = "en";
    options.window_seconds = 10;
    std::vector<EngineSegment> finals;
    size_t position = 0;
    const EngineResult result = Transcriber::run(
        g_ctx, g_state, options,
        [&](float* out, size_t max_samples) {
            const size_t count = std::min(max_samples, total - position);
            for (size_t i = 0; i < count; i++, position++) {
                out[i] = position < lead_in ? hiss[position] : speech[position - lead_in];
            }
            return count;
        },
        [&](const EngineSegment& segment, bool is_final) {
            if (is_final) {
                finals.push_back(segment);
            }
            return true;
        });

    std::string transcript;
    uint64_t last_start = 0;
    for (size_t i = 0; i < finals.size(); i++) {
        const EngineSegment& segment = finals[i];
        transcript += segment.text;
        require(segment.index == i, "final indexes stay dense from 0 across empty windows, got " +
                                        std::to_string(segment.index) + " at " +
                                        std::to_string(i));
        require(segment.start_ms >= last_start && segment.end_ms <= total_ms + 1000,
                "finals stay ordered and inside the media, got " +
                    std::to_string(segment.start_ms) + ".." + std::to_string(segment.end_ms));
        last_start = segment.start_ms;
        // Nothing was spoken in the first two windows; whisper may time a
        // window's first words from the window start, so the bound is the
        // first window holding speech. Bracketed tags ("[BLANK_AUDIO]")
        // are whisper's non-speech markers, not words.
        const size_t first = segment.text.find_first_not_of(' ');
        const bool spoken = first != std::string::npos && segment.text[first] != '[' &&
                            segment.text[first] != '(';
        require(!spoken || segment.start_ms >= 20000,
                "speech is timed after the empty windows, got " + std::to_string(segment.start_ms));
    }
    require(lower(transcript).find("country") != std::string::npos,
            "the speech after the empty windows is transcribed, got: " + transcript);
    require(result.final_segments == finals.size(), "trailer count matches finals");
    require(result.duration_ms + 100 >= total_ms, "duration covers the lead-in too");
}

void verify_duration_cap() {
    EngineOptions options;
    options.language = "en";
    options.window_seconds = 10;
    options.max_duration_seconds = 5;
    bool threw = false;
    try {
        run_over(make_wav(12.0, 0.0), options);
    } catch (const asr::engine::DurationCapExceeded&) {
        threw = true;
    }
    require(threw, "media past the duration cap throws");
}

void verify_stall_cut_default_window(const std::string& jfk) {
    // Issue #13: feed 40 s of PCM, stall the upload until a FinalSegment
    // arrives (bounded by 15 s so a regression fails promptly rather than
    // hanging), then deliver the rest using the default 480 s window
    // configuration (min_window_seconds = 30, window_stall_ms = 500). A
    // FinalSegment must arrive while the upload is still stalled, proving the
    // 500 ms stall threshold cut the 480 s window early without racing CPU
    // inference wall-clock speed.
    const std::vector<float> unit = decode_pcm(jfk);
    std::vector<float> full_pcm;
    while (full_pcm.size() < 52 * asr::media::kModelSampleRate) {
        full_pcm.insert(full_pcm.end(), unit.begin(), unit.end());
    }
    const size_t first_burst_samples = 40 * asr::media::kModelSampleRate;

    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable stall_done_cv;
    size_t available = first_burst_samples;
    bool producer_done = false;
    bool in_stall = true;
    std::atomic<bool> final_during_stall{false};

    std::jthread producer([&] {
        {
            std::unique_lock<std::mutex> lock(mu);
            stall_done_cv.wait_for(lock, std::chrono::seconds(15), [&] {
                return final_during_stall.load(std::memory_order_acquire);
            });
            in_stall = false;
            available = full_pcm.size();
            producer_done = true;
        }
        cv.notify_all();
    });

    EngineOptions options;
    options.language = "en";
    options.threads = 4;
    options.window_seconds = 480;
    options.min_window_seconds = 30;
    options.window_stall_ms = 500;

    size_t cursor = 0;
    std::vector<EngineSegment> finals;
    const EngineResult result = Transcriber::run(
        g_ctx, g_state, options,
        [&](float* out, size_t max_samples) -> size_t {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return producer_done || available > cursor; });
            if (cursor >= available) {
                return 0;
            }
            const size_t count = std::min(max_samples, available - cursor);
            std::copy_n(full_pcm.data() + cursor, count, out);
            cursor += count;
            return count;
        },
        [&](const EngineSegment& segment, bool is_final) {
            if (is_final) {
                {
                    std::lock_guard<std::mutex> lock(mu);
                    if (in_stall) {
                        final_during_stall.store(true, std::memory_order_release);
                        stall_done_cv.notify_all();
                    }
                }
                finals.push_back(segment);
            }
            return true;
        },
        {},
        [&](std::chrono::milliseconds timeout) -> bool {
            std::unique_lock<std::mutex> lock(mu);
            return cv.wait_for(lock, timeout, [&] { return producer_done || available > cursor; });
        });

    require(final_during_stall.load(),
            "a FinalSegment must arrive during the upload stall with default 480 s window");
    require(!finals.empty(), "stall-cut run produced final segments");
    std::string transcript;
    for (size_t i = 0; i < finals.size(); ++i) {
        require(finals[i].index == i, "stall-cut final indexes remain dense");
        transcript += finals[i].text;
    }
    require(lower(transcript).find("country") != std::string::npos,
            "stall-cut transcript contains 'country', got: " + transcript);
    require(result.final_segments == finals.size(), "stall-cut trailer matches finals");
    require(result.windows >= 2, "stall-cut executed at least two windows");
}

void verify_decoding_options(const std::string& jfk) {
    // Issue #14:
    // 1. initial_prompt with a distinctive proper-noun spelling ("Amerikans")
    //    conditions the decoder to adopt that spelling across windows.
    {
        EngineOptions options;
        options.language = "en";
        options.threads = 4;
        options.window_seconds = 10;
        options.decoding.initial_prompt = "And so my fellow Amerikans, ask not.";
        Collected prompted = run_over(jfk, options);
        std::string transcript;
        for (const EngineSegment& segment : prompted.finals) {
            require(segment.has_no_speech_prob, "no_speech_prob populated on segment");
            require(segment.no_speech_prob >= 0.0f && segment.no_speech_prob <= 1.0f,
                    "no_speech_prob within [0, 1]");
            require(!segment.suppressed, "clear speech segment is not suppressed");
            transcript += segment.text;
        }
        require(lower(transcript).find("amerikans") != std::string::npos,
                "initial_prompt conditioned proper-noun spelling 'Amerikans', got: " +
                    transcript);
    }

    // 2. Beam search strategy produces the fixture text cleanly.
    {
        EngineOptions options;
        options.language = "en";
        options.threads = 4;
        options.window_seconds = 30;
        options.decoding.strategy = asr::engine::SamplingMode::kBeamSearch;
        options.decoding.beam_size = 3;
        Collected beamed = run_over(jfk, options);
        std::string transcript;
        for (const EngineSegment& segment : beamed.finals) {
            transcript += segment.text;
        }
        require(lower(transcript).find("country") != std::string::npos,
                "beam search transcript contains 'country', got: " + transcript);
    }

    // 3. Hiss fixture with default and explicit hallucination gates: when a
    //    segment appears on hiss/silence, no_speech_prob > 0.5 and suppressed.
    {
        EngineOptions options;
        options.language = "en";
        options.window_seconds = 30;
        Collected hiss_default = run_over(make_hiss_wav(6.0), options);
        for (const EngineSegment& segment : hiss_default.finals) {
            require(segment.has_no_speech_prob && segment.no_speech_prob > 0.5f,
                    "hiss segment reports high no_speech_prob");
            require(segment.suppressed, "hiss hallucinated segment is marked suppressed");
        }

        // Also deterministically trigger suppression on digital silence, where
        // whisper emits "[BLANK_AUDIO]" with high no_speech_prob and logprob < 0.
        options.decoding.no_speech_threshold = 0.4f;
        options.decoding.logprob_threshold = 0.0f;
        Collected gated_silence = run_over(make_wav(4.0, 0.0), options);
        require(!gated_silence.finals.empty(), "digital silence emits non-speech marker");
        for (const EngineSegment& segment : gated_silence.finals) {
            require(segment.has_no_speech_prob && segment.no_speech_prob > 0.5f,
                    "gated non-speech segment has no_speech_prob > 0.5");
            require(segment.suppressed, "gated non-speech segment has suppressed=true");
        }
    }
}

void verify_per_channel_labels(const std::string& jfk) {
    // Issue #15: channel=0 labels segments "C1" without diarize and "C1-S1"
    // with diarize.
    EngineOptions options;
    options.language = "en";
    options.window_seconds = 30;
    options.channel = 0;
    Collected ch0 = run_over(jfk, options);
    require(!ch0.finals.empty(), "per-channel run produced segments");
    for (const EngineSegment& segment : ch0.finals) {
        require(segment.channel == std::optional<uint32_t>(0), "segment carries channel 0");
        require(segment.speaker == "C1", "segment speaker is C1, got: " + segment.speaker);
    }

    options.diarize = true;
    options.channel = 1;
    Collected ch1_diarize = run_over(jfk, options);
    require(!ch1_diarize.finals.empty(), "per-channel + diarize run produced segments");
    for (const EngineSegment& segment : ch1_diarize.finals) {
        require(segment.channel == std::optional<uint32_t>(1), "segment carries channel 1");
        require(segment.speaker.starts_with("C2-S"),
                "per-channel + diarize speaker starts with C2-S, got: " + segment.speaker);
    }
}

// An English-only model (tiny.en, base.en) has no language tokens and no
// translate task. Asking it to detect the language reads logits that are
// not language tokens, and asking it for German or for a translation is
// ignored: either way the caller gets a transcript labelled with something
// the model never did. The model's limits are checked, not guessed.
void verify_english_only_model(const std::string& jfk) {
    using asr::engine::resolve_language;
    std::string resolved = "unset";

    // What a multilingual model accepts: any language whisper knows, by
    // code or by name, in any case, or none (detect it).
    require(!resolve_language(true, "base", "", false, &resolved) && resolved.empty(),
            "a multilingual model detects the language when none is given");
    require(!resolve_language(true, "base", "auto", false, &resolved) && resolved.empty(),
            "\"auto\" is the same as no language");
    require(!resolve_language(true, "base", "de", true, &resolved) && resolved == "de",
            "a multilingual model takes a language and translation");
    require(!resolve_language(true, "base", "German", false, &resolved) && resolved == "de",
            "a language name resolves to its code");
    const auto unknown = resolve_language(true, "base", "xx", false, &resolved);
    require(unknown.has_value() && unknown->contains("xx"),
            "a language whisper does not know is refused by name");
    require(resolve_language(true, "base", std::string("e\0n", 3), false, &resolved).has_value(),
            "a language with an embedded NUL is refused");

    // What an English-only model accepts: English, or nothing, and both
    // mean English with no detection.
    require(!resolve_language(false, "tiny.en", "", false, &resolved) && resolved == "en",
            "an English-only model is given \"en\" when no language is named");
    require(!resolve_language(false, "tiny.en", "auto", false, &resolved) && resolved == "en",
            "an English-only model never detects");
    require(!resolve_language(false, "tiny.en", "en", false, &resolved) && resolved == "en",
            "English is accepted");
    require(!resolve_language(false, "tiny.en", "English", false, &resolved) && resolved == "en",
            "English by name is accepted");
    const auto german = resolve_language(false, "tiny.en", "de", false, &resolved);
    require(german.has_value() && german->contains("tiny.en") && german->contains("English-only"),
            "another language names the model and why: " + german.value_or("(accepted)"));
    const auto translate = resolve_language(false, "tiny.en", "en", true, &resolved);
    require(translate.has_value() && translate->contains("translat"),
            "translation is refused: " + translate.value_or("(accepted)"));

    // The engine holds the same line for whoever calls it without asking
    // first. g_ctx is the English-only test model.
    require(whisper_is_multilingual(g_ctx) == 0, "the test model is English-only");
    EngineOptions options;
    options.window_seconds = 30;
    options.language.clear();
    Collected detected = run_over(jfk, options);
    require(!detected.finals.empty(), "an unnamed language still transcribes");
    for (const EngineSegment& segment : detected.finals) {
        require(segment.language == "en",
                "an English-only model reports English, got \"" + segment.language + "\"");
    }
    require(detected.result.language == "en", "and so does the result");

    auto refused = [&](const EngineOptions& asked, const char* what) {
        try {
            run_over(jfk, asked);
        } catch (const std::invalid_argument&) {
            return;
        }
        throw std::runtime_error(std::string("FAIL: ") + what);
    };
    options.language = "de";
    refused(options, "German on an English-only model is refused, not transcribed as English");
    options.language = "en";
    options.translate = true;
    refused(options, "translation on an English-only model is refused, not ignored");
}

void verify_language_switch(const std::string& jfk) {
    // Issue #16: concatenate the ~11 s English fixture (padded to 10 s boundary)
    // with the committed Spanish fixture on the multilingual model using a 10 s
    // window, and assert per-segment language switches to "es" and the trailer
    // lists both ["en", "es"] with language == "en".
    const char* multi_model = env_or_null("GRPC_ASR_TEST_MULTILINGUAL_MODEL");
    const char* es_sample = env_or_null("GRPC_ASR_TEST_ES_SAMPLE");
    if (multi_model == nullptr || slurp(multi_model).empty() || es_sample == nullptr ||
        slurp(es_sample).empty()) {
        std::println(stderr, "note: skipping multilingual switch sub-test (no multilingual model)");
        return;
    }

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    whisper_context* mctx = whisper_init_from_file_with_params_no_state(multi_model, cparams);
    require(mctx != nullptr, "multilingual model loads");
    whisper_state* mstate = whisper_init_state(mctx);
    require(mstate != nullptr, "multilingual state allocates");

    try {
        std::vector<float> en_pcm = decode_pcm(jfk);
        // Pad English part to 20 s (two clean 10 s windows, trailing silence so
        // cut_window does not hold English speech into the Spanish window).
        if (en_pcm.size() < 20 * asr::media::kModelSampleRate) {
            en_pcm.resize(20 * asr::media::kModelSampleRate, 0.0f);
        }
        const std::vector<float> es_pcm = decode_pcm(slurp(es_sample));
        require(!es_pcm.empty(), "Spanish fixture decoded to PCM");

        std::vector<float> combined = en_pcm;
        combined.insert(combined.end(), es_pcm.begin(), es_pcm.end());

        EngineOptions options;
        options.language.clear();  // autodetect per window
        options.threads = 4;
        options.window_seconds = 10;

        size_t pos = 0;
        std::vector<EngineSegment> finals;
        const EngineResult res = Transcriber::run(
            mctx, mstate, options,
            [&](float* out, size_t max_samples) -> size_t {
                const size_t n = std::min(max_samples, combined.size() - pos);
                std::copy_n(combined.data() + pos, n, out);
                pos += n;
                return n;
            },
            [&](const EngineSegment& segment, bool is_final) {
                if (is_final) {
                    finals.push_back(segment);
                }
                return true;
            });

        bool saw_en = false;
        bool saw_es_after_switch = false;
        for (const EngineSegment& seg : finals) {
            if (seg.start_ms < 15000 && seg.language == "en") {
                saw_en = true;
            }
            if (seg.start_ms >= 20000 && seg.language == "es") {
                saw_es_after_switch = true;
            }
        }
        require(saw_en, "English window segments tagged with language 'en'");
        require(saw_es_after_switch,
                "segments after the 20 s switch tagged with language 'es'");
        require(res.language == "en", "trailer primary language stays first ('en'), got: " +
                                          res.language);
        require(std::find(res.languages.begin(), res.languages.end(), "en") !=
                    res.languages.end(),
                "trailer languages lists 'en'");
        require(std::find(res.languages.begin(), res.languages.end(), "es") !=
                    res.languages.end(),
                "trailer languages lists 'es'");
    } catch (...) {
        whisper_free_state(mstate);
        whisper_free(mctx);
        throw;
    }
    whisper_free_state(mstate);
    whisper_free(mctx);
}

}  // namespace

int main() {
    const char* model = env_or_null("GRPC_ASR_TEST_MODEL");
    const char* sample = env_or_null("GRPC_ASR_TEST_SAMPLE");
    if (model == nullptr || slurp(model).empty()) {
        return missing_model_input("no model weights at $GRPC_ASR_TEST_MODEL");
    }
    std::string jfk = sample == nullptr ? "" : slurp(sample);
    if (jfk.empty()) {
        return missing_model_input("no fixture wav at $GRPC_ASR_TEST_SAMPLE");
    }

    try {
        // The engine runs on the backend GRPC_ASR_TEST_BACKEND names (cpu
        // when unset), loaded through the pool the server uses, so a device
        // build proves placement at warmup before any case runs.
        asr::Config config;
        config.backend = "cpu";
        if (const char* backend = env_or_null("GRPC_ASR_TEST_BACKEND")) {
            config.backend = backend;
        }
        require(config.backend == "cpu" || config.backend == "cuda" || config.backend == "metal",
                "GRPC_ASR_TEST_BACKEND must be cpu, cuda or metal");
        const std::filesystem::path model_path(model);
        const std::string filename = model_path.filename().string();
        require(filename.starts_with("ggml-") && filename.ends_with(".bin"),
                "the test model is named ggml-NAME.bin, as the pool expects");
        const std::string name = filename.substr(5, filename.size() - 9);
        config.models_dir = model_path.parent_path().string();
        config.models = {name};
        config.concurrency = 1;
        asr::engine::ModelPool pool(config);
        auto lease = pool.acquire(name);
        g_ctx = lease.context();
        g_state = lease.state();
        std::println("transcriber-test backend={}", config.backend);
        verify_jfk(jfk);
        verify_repeated_speech(jfk);
        verify_word_timestamps(jfk);
        verify_valid_pcm_bounds(jfk);
        verify_speaker_labels(jfk);
        verify_silence();
        verify_empty_windows_before_speech(jfk);
        verify_duration_cap();
        verify_stall_cut_default_window(jfk);
        verify_decoding_options(jfk);
        verify_per_channel_labels(jfk);
        verify_english_only_model(jfk);
        verify_language_switch(jfk);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("transcriber-test passed");
    return 0;
}
