#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

#include "media/byte_stream.h"

namespace asr::media {

// The whisper.cpp input contract: mono float32 at 16 kHz.
inline constexpr uint32_t kModelSampleRate = 16000;

// Thrown when the media bytes cannot be decoded (bad container, truncated
// stream, unsupported codec inside a known container). The service maps
// this to INVALID_ARGUMENT.
class DecodeError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// In-process decoder for the audio container families (wav/mp3/flac)
// producing f32 PCM at the model rate, or at another rate for a model that
// does not hear at Whisper's (media/audio_at_rate.h). Pulls encoded bytes from a
// ByteStream through blocking reads, so decoding (and therefore
// transcription) starts while the media is still uploading. Nothing
// touches the filesystem.
class AudioDecoder {
  public:
    // Container facts for the MediaInfo event.
    struct Info {
        // Total duration at the output rate. 0 when unknown — a container
        // that only reveals its length by scanning the whole stream
        // reports 0 while the upload is still in flight rather than
        // stalling the live path to find out.
        uint64_t duration_ms = 0;
        // Source sample rate before resampling.
        uint32_t sample_rate_hz = 0;
        // Source channel count before downmix.
        uint32_t channels = 0;
        // How much audio the header says the stream holds, whatever is
        // really there; 0 when the header makes no claim and the
        // duration above, if any, was measured by scanning. Decoding
        // less than this means the media was cut short.
        uint64_t declared_duration_ms = 0;
    };

    // Opens the stream, blocking until enough header bytes exist.
    // `header_declares_duration` marks containers whose duration is declared in
    // the header (wav, flac), so it is safe to query before the upload completes.
    // When `preserve_channels` is true, output frames stay interleaved across
    // all source channels instead of mixing down to mono. `sample_rate` is
    // the rate of the PCM read() and read_frames() return.
    AudioDecoder(ByteStream& stream, bool header_declares_duration,
                 bool preserve_channels = false, uint32_t sample_rate = kModelSampleRate);
    ~AudioDecoder();

    AudioDecoder(const AudioDecoder&) = delete;
    AudioDecoder& operator=(const AudioDecoder&) = delete;

    const Info& info() const { return info_; }

    // Decodes up to `max_samples` mono samples at the output rate into `out`,
    // scrubbed to finite values in [-1, 1] (media/pcm_scrub.h), blocking while
    // the upload is behind. Returns 0 at end of stream (or aborted upload).
    size_t read(float* out, size_t max_samples);

    // Decodes up to `max_frames` PCM frames at the output rate into
    // `interleaved_out` (`max_frames * output_channels` floats), scrubbed to
    // finite values in [-1, 1]. Returns the number of frames written.
    size_t read_frames(float* interleaved_out, size_t max_frames);

    // Non-blocking check returning true when at least `min_bytes` of encoded
    // input (or EOF/abort) sit ahead of the decoder's read cursor.
    bool has_buffered_input(size_t min_bytes = 32768) const;

    // Blocks up to `timeout` until at least `min_bytes` of encoded input (or
    // EOF/abort) sit ahead of the decoder's read cursor.
    bool wait_for_input(std::chrono::milliseconds timeout, size_t min_bytes = 32768);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Info info_;
};

}  // namespace asr::media
