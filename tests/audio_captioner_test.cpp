// The audio captioner over a stream of PCM: where the windows fall, what a
// caption carries, what happens to the last stretch, how far the caller may
// run ahead of a slow model, what the trailer's totals add up to, and what
// happens when the client goes away or a description fails. The model is a
// function authored by the test, so this needs no downloaded file; the real
// model is covered by audio_caption_model_test and asr_service_test.

#include "engine/audio_captioner.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "fixture.h"

namespace asrv1 = ai::pipestream::asr::v1;
using asr::engine::AudioCaption;
using asr::engine::AudioCaptioner;
using asr::engine::AudioCaptionLimits;
using asr::engine::AudioCaptionSettings;
using asr::engine::AudioCaptionTotals;
using asr::engine::parse_audio_caption_options;

namespace {

constexpr size_t kRate = 16000;

AudioCaptionSettings window_of(uint32_t ms, uint32_t max_tokens = 64) {
    return {.window_samples = ms * (kRate / 1000), .window_ms = ms, .max_tokens = max_tokens};
}

// Every sample carries its own position, so a description can say exactly
// which stretch it was handed.
std::vector<float> ramp(size_t samples) {
    std::vector<float> pcm(samples);
    for (size_t i = 0; i < samples; i++) {
        pcm[i] = static_cast<float>(i);
    }
    return pcm;
}

// Writes "<first sample>+<samples>" and counts one token per second heard.
AudioCaption describe_span(std::span<const float> pcm, uint32_t max_tokens,
                           const std::function<bool()>& /*stop*/) {
    AudioCaption caption;
    caption.text = std::to_string(static_cast<uint64_t>(pcm.front())) + "+" +
                   std::to_string(pcm.size());
    caption.prompt_tokens = 10;
    caption.generated_tokens = static_cast<uint32_t>(pcm.size() / kRate);
    caption.truncated = caption.generated_tokens >= max_tokens;
    return caption;
}

void verify_options() {
    const AudioCaptionLimits limits;  // 60 s windows, 1024 tokens
    asrv1::AudioCaptionOptions options;
    AudioCaptionSettings settings;
    require(!parse_audio_caption_options(options, "m", kRate, limits, &settings).has_value(),
            "defaults are valid");
    require(settings.window_ms == 30000 && settings.window_samples == 30 * kRate &&
                settings.max_tokens == 512,
            "the defaults are 30 second windows and 512 tokens");
    options.set_window_ms(5000);
    options.set_max_tokens(16);
    require(!parse_audio_caption_options(options, "m", kRate, limits, &settings).has_value() &&
                settings.window_samples == 5 * kRate && settings.max_tokens == 16,
            "the smallest window and the fewest tokens are accepted");
    options.set_window_ms(60000);
    options.set_max_tokens(1024);
    require(!parse_audio_caption_options(options, "m", kRate, limits, &settings).has_value() &&
                settings.window_samples == 60 * kRate && settings.max_tokens == 1024,
            "the largest window and the most tokens are accepted");
    for (const uint32_t bad : {1U, 4999U, 60001U, 4000000000U}) {
        options.set_window_ms(bad);
        const auto reason = parse_audio_caption_options(options, "m", kRate, limits, &settings);
        require(reason.has_value() && reason->contains("window_ms " + std::to_string(bad)) &&
                    reason->contains("5000 to 60000") && reason->contains("'m'"),
                "window_ms " + std::to_string(bad) + " is refused with the range");
    }
    options.set_window_ms(0);
    for (const uint32_t bad : {1U, 15U, 1025U, 4000000000U}) {
        options.set_max_tokens(bad);
        const auto reason = parse_audio_caption_options(options, "m", kRate, limits, &settings);
        require(reason.has_value() && reason->contains("max_tokens " + std::to_string(bad)) &&
                    reason->contains("16 to 1024"),
                "max_tokens " + std::to_string(bad) + " is refused with the range");
    }
    require(settings.window_ms == 60000 && settings.max_tokens == 1024,
            "a refused request leaves the settings alone");

    // A model with a shorter reach narrows both the range and the defaults.
    const AudioCaptionLimits small{.context_tokens = 1024,
                                   .max_window_samples = 20 * kRate,
                                   .max_tokens = 128};
    options.Clear();
    require(!parse_audio_caption_options(options, "s", kRate, small, &settings).has_value() &&
                settings.window_ms == 20000 && settings.max_tokens == 128,
            "the defaults stay inside the model's own limits");
    options.set_window_ms(30000);
    const auto reason = parse_audio_caption_options(options, "s", kRate, small, &settings);
    require(reason.has_value() && reason->contains("5000 to 20000"),
            "a window past the model's longest is refused with the model's range");
}

struct Collected {
    std::mutex mutex;
    std::vector<asrv1::AudioCaptionWindow> windows;
};

AudioCaptioner::Sink collect_into(Collected& collected) {
    return [&collected](const asrv1::AudioCaptionWindow& window) {
        const std::lock_guard<std::mutex> lock(collected.mutex);
        collected.windows.push_back(window);
        return true;
    };
}

void verify_tiled_windows() {
    // 12.5 s in 5 s windows, fed in chunks that straddle the boundaries.
    const std::vector<float> pcm = ramp(12 * kRate + kRate / 2);
    Collected collected;
    AudioCaptioner captioner(describe_span, "fake", kRate, window_of(5000), 1,
                             collect_into(collected));
    for (size_t at = 0; at < pcm.size(); at += 7001) {
        captioner.feed(std::span<const float>(pcm).subspan(at, std::min<size_t>(7001, pcm.size() - at)));
    }
    captioner.finish();
    require(!captioner.stopped(), "a finished captioner is not stopped");
    require(collected.windows.size() == 3,
            "two whole windows and a 2.5 s tail give three captions, got " +
                std::to_string(collected.windows.size()));
    const uint64_t starts[] = {0, 5000, 10000};
    const uint64_t ends[] = {5000, 10000, 12500};
    for (uint32_t i = 0; i < 3; i++) {
        const asrv1::AudioCaptionWindow& window = collected.windows[i];
        require(window.index() == i, "captions are numbered in order");
        require(window.start_ms() == starts[i] && window.end_ms() == ends[i],
                "caption " + std::to_string(i) + " covers its own stretch");
        const size_t samples = (ends[i] - starts[i]) * (kRate / 1000);
        require(window.text() ==
                    std::to_string(starts[i] * (kRate / 1000)) + "+" + std::to_string(samples),
                "caption " + std::to_string(i) + " was written from exactly its stretch, got " +
                    window.text());
        require(window.model() == "fake" && window.has_channel() && window.channel() == 1,
                "a caption names its model and its channel");
        require(window.prompt_tokens() == 10 &&
                    window.generated_tokens() == samples / kRate && !window.truncated(),
                "a caption carries the token counts of its description");
    }
    const AudioCaptionTotals& totals = captioner.totals();
    require(totals.windows == 3 && totals.captioned_ms == 12500 && totals.generated_tokens == 12 &&
                totals.truncated == 0,
            "the totals add up the captions written");

    asrv1::AudioCaptionSummary summary;
    AudioCaptionTotals both;
    both.merge(totals);
    both.merge(totals);
    both.fill("fake", window_of(5000), &summary);
    require(summary.model() == "fake" && summary.window_count() == 6 &&
                summary.captioned_duration_ms() == 25000 && summary.window_ms() == 5000 &&
                summary.max_tokens() == 64 && summary.generated_tokens() == 24 &&
                summary.truncated_count() == 0,
            "totals merge across channels and fill the trailer's summary");
}

void verify_ends() {
    {
        // A tail under a second is not described.
        const std::vector<float> pcm = ramp(5 * kRate + kRate - 1);
        Collected collected;
        AudioCaptioner captioner(describe_span, "fake", kRate, window_of(5000), std::nullopt,
                                 collect_into(collected));
        captioner.feed(pcm);
        captioner.finish();
        require(collected.windows.size() == 1 && collected.windows[0].end_ms() == 5000 &&
                    !collected.windows[0].has_channel(),
                "a last stretch under a second gets no caption");
        require(captioner.totals().captioned_ms == 5000,
                "the totals say how much audio was described, not how much there was");
    }
    {
        // A tail of exactly a second is.
        const std::vector<float> pcm = ramp(6 * kRate);
        Collected collected;
        AudioCaptioner captioner(describe_span, "fake", kRate, window_of(5000), std::nullopt,
                                 collect_into(collected));
        captioner.feed(pcm);
        captioner.finish();
        require(collected.windows.size() == 2 && collected.windows[1].start_ms() == 5000 &&
                    collected.windows[1].end_ms() == 6000,
                "a last stretch of one second gets a caption");
    }
    {
        // Audio shorter than a window is one caption of what there is.
        const std::vector<float> pcm = ramp(2 * kRate);
        Collected collected;
        AudioCaptioner captioner(describe_span, "fake", kRate, window_of(30000), std::nullopt,
                                 collect_into(collected));
        captioner.feed(pcm);
        captioner.finish();
        require(collected.windows.size() == 1 && collected.windows[0].end_ms() == 2000 &&
                    collected.windows[0].text() == "0+" + std::to_string(2 * kRate),
                "a short clip is described once, unpadded");
    }
    {
        // No audio, no caption, and finish returns.
        Collected collected;
        AudioCaptioner captioner(describe_span, "fake", kRate, window_of(5000), std::nullopt,
                                 collect_into(collected));
        captioner.finish();
        require(collected.windows.empty() && captioner.totals().windows == 0,
                "no audio gives no caption");
    }
    {
        // A description that ran into the token limit is counted.
        Collected collected;
        AudioCaptioner captioner(describe_span, "fake", kRate, window_of(20000, 16), std::nullopt,
                                 collect_into(collected));
        captioner.feed(ramp(40 * kRate));
        captioner.finish();
        require(collected.windows.size() == 2 && collected.windows[0].truncated() &&
                    captioner.totals().truncated == 2,
                "captions cut at the token limit are marked and counted");
    }
}

// The caller may run one window ahead of the model and no further: with a
// description held open, the first two windows are taken and the third
// waits in feed() until the model is free.
void verify_backpressure() {
    std::mutex mutex;
    std::condition_variable changed;
    bool release = false;
    int started = 0;
    const AudioCaptioner::Describe held = [&](std::span<const float> pcm, uint32_t max_tokens,
                                              const std::function<bool()>& stop) {
        std::unique_lock<std::mutex> lock(mutex);
        started++;
        changed.notify_all();
        changed.wait(lock, [&] { return release; });
        lock.unlock();
        return describe_span(pcm, max_tokens, stop);
    };
    Collected collected;
    AudioCaptioner captioner(held, "fake", kRate, window_of(5000), std::nullopt,
                             collect_into(collected));
    const std::vector<float> pcm = ramp(15 * kRate);
    std::atomic<int> fed{0};
    std::thread feeder([&] {
        for (int i = 0; i < 3; i++) {
            captioner.feed(std::span<const float>(pcm).subspan(i * 5 * kRate, 5 * kRate));
            fed++;
        }
    });
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return started == 1; });
    }
    // Window 0 is being described; window 1 may wait; window 2 may not.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (fed.load() < 2 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    require(fed.load() == 2, "the caller hands over a second window while the first is described");
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    require(fed.load() == 2, "the caller is held once a window already waits");
    {
        const std::lock_guard<std::mutex> lock(mutex);
        release = true;
    }
    changed.notify_all();
    feeder.join();
    captioner.finish();
    require(fed.load() == 3 && collected.windows.size() == 3 &&
                collected.windows[2].start_ms() == 10000,
            "every window is described once the model is free");
}

void verify_client_gone() {
    size_t delivered = 0;
    AudioCaptioner captioner(describe_span, "fake", kRate, window_of(5000), std::nullopt,
                             [&](const asrv1::AudioCaptionWindow&) {
                                 delivered++;
                                 return delivered < 2;
                             });
    captioner.feed(ramp(25 * kRate));
    captioner.finish();
    require(captioner.stopped(), "a refused caption stops the captioner");
    require(delivered == 2, "nothing is described after the client went away, got " +
                                std::to_string(delivered) + " captions");
    require(captioner.totals().windows == 1, "a refused caption is not counted");
}

// Destroying the captioner asks the description in flight to stop and does
// not wait for it to finish by itself.
void verify_destroyed_mid_description() {
    std::atomic<bool> entered{false};
    std::atomic<bool> saw_stop{false};
    const AudioCaptioner::Describe slow = [&](std::span<const float>, uint32_t,
                                              const std::function<bool()>& stop) {
        entered = true;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!stop() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        saw_stop = stop();
        AudioCaption caption;
        caption.stopped = true;
        return caption;
    };
    size_t delivered = 0;
    const auto began = std::chrono::steady_clock::now();
    {
        AudioCaptioner captioner(slow, "fake", kRate, window_of(5000), std::nullopt,
                                 [&](const asrv1::AudioCaptionWindow&) {
                                     delivered++;
                                     return true;
                                 });
        captioner.feed(ramp(5 * kRate));
        while (!entered.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    const auto took = std::chrono::steady_clock::now() - began;
    require(saw_stop.load(), "the description in flight is asked to stop");
    require(took < std::chrono::seconds(10), "destruction does not wait out the description");
    require(delivered == 0, "a stopped description writes no caption");
}

void verify_failure() {
    int calls = 0;
    const AudioCaptioner::Describe failing = [&](std::span<const float> pcm, uint32_t max_tokens,
                                                 const std::function<bool()>& stop) {
        if (++calls == 2) {
            throw std::runtime_error("the model fell over");
        }
        return describe_span(pcm, max_tokens, stop);
    };
    Collected collected;
    AudioCaptioner captioner(failing, "fake", kRate, window_of(5000), std::nullopt,
                             collect_into(collected));
    bool thrown = false;
    try {
        captioner.feed(ramp(30 * kRate));
        captioner.finish();
    } catch (const std::runtime_error& e) {
        thrown = std::string(e.what()) == "the model fell over";
    }
    require(thrown, "a failed description reaches the caller as its own error");
    require(collected.windows.size() == 1 && calls == 2,
            "nothing is described after a failure");
    bool again = false;
    try {
        captioner.finish();
    } catch (const std::runtime_error&) {
        again = true;
    }
    require(again, "the failure is reported again rather than forgotten");
}

}  // namespace

int main() {
    try {
        verify_options();
        verify_tiled_windows();
        verify_ends();
        verify_backpressure();
        verify_client_gone();
        verify_destroyed_mid_description();
        verify_failure();
    } catch (const std::exception& e) {
        std::println(stderr, "{}", e.what());
        return 1;
    }
    std::println("audio-captioner-test: ok");
    return 0;
}
