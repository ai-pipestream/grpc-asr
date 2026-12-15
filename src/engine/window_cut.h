#pragma once

#include <cstdint>

namespace asr::engine {

// Where one decoded window ends: segments [0, finalize) become final, and
// the next window starts resume_ms after this window's first sample.
struct WindowCut {
    int finalize = 0;
    uint64_t resume_ms = 0;
};

// Window-relative PCM times for the segment just before the tail.
struct PrecedingSegment {
    uint64_t start_ms = 0;
    uint64_t end_ms = 0;
};

// The last window finalizes everything. Otherwise the last segment is held
// back, because the window edge may have cut it, and the next window
// re-decodes from its start. Holding back needs a progress point strictly
// inside the window: a window that decoded nothing (silence, music), a
// single segment spanning the window, and a last segment that starts at
// the window's first sample or past its end all finalize what there is and
// resume at the window end. Resuming in place would re-decode the same
// window forever and emit its finals again under new indexes.
inline WindowCut cut_window(int segments, bool last_window, uint64_t window_ms,
                            uint64_t last_start_ms, PrecedingSegment preceding = {}) {
    if (segments <= 0) {
        return {.finalize = 0, .resume_ms = window_ms};
    }
    if (!last_window && segments >= 2 && last_start_ms > 0 && last_start_ms < window_ms) {
        // With at most one second of PCM left (our short-tail padding threshold),
        // the last words can be assigned to both sides of a shared boundary.
        // Re-decode the two segments together before either becomes final.
        // Still commit a prefix and never carry more than half the window
        // for this extra context. A gap already separates the two segments.
        if (segments >= 3 && window_ms - last_start_ms <= 1000 &&
            preceding.end_ms >= last_start_ms && preceding.start_ms < last_start_ms &&
            preceding.start_ms >= window_ms - window_ms / 2) {
            return {.finalize = segments - 2, .resume_ms = preceding.start_ms};
        }
        return {.finalize = segments - 1, .resume_ms = last_start_ms};
    }
    return {.finalize = segments, .resume_ms = window_ms};
}

}  // namespace asr::engine
