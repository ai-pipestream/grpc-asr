#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#include "media/audio_decoder.h"
#include "media/byte_stream.h"
#include "media/video_demux.h"

namespace asr::media {

// A media's audio decoded a second time, as mono f32 PCM at a sample rate
// of the caller's choosing, for a model that does not hear at the model
// rate (CLAP was trained on 48 kHz audio; what is left of a recording at
// 16 kHz is not what it learned from).
//
// It is a decode of its own over the same uploaded bytes, by the same
// decoder the transcript's audio comes from (miniaudio in process for wav,
// mp3 and flac; an ffmpeg child for the rest), with only the output rate
// changed. The transcript's decode is untouched: nothing it produces passes
// through here, and a request that asks for no such model never opens one.
// The price is decoding the media twice.
//
// read() blocks like the decode beside it: while the upload is behind for
// an in-process or piped decode. One per channel under
// CHANNEL_MODE_PER_CHANNEL, each used from that channel's thread.
class AudioAtRate {
  public:
    // How to run ffmpeg, as the service is configured.
    struct Tools {
        std::string ffmpeg;
        std::string ffprobe;
        std::chrono::milliseconds inactivity{};
    };

    // wav, mp3 or flac, decoded in process from `stream` as it arrives.
    // `channel` picks one 0-based source channel; unset mixes down to mono.
    // Throws DecodeError when the media cannot be decoded or has no such
    // channel.
    AudioAtRate(ByteStream& stream, bool header_declares_duration, uint32_t sample_rate,
                std::optional<uint32_t> channel);

    // Any other container, through an ffmpeg child that reads `stream` from
    // a pipe while the upload is still in flight, mixed down to mono.
    AudioAtRate(ByteStream& stream, const Tools& tools, uint32_t sample_rate,
                std::stop_token stop);

    // Any other container, over the completed upload, which must outlive
    // this object: an ffmpeg child over its sealed memfd on Linux, or its
    // heap buffer where the demux runs in process (macOS has no memfd).
    // `channel` as above.
    AudioAtRate(ByteStream& completed, const Tools& tools, uint32_t sample_rate,
                std::optional<uint32_t> channel, std::stop_token stop);

    AudioAtRate(const AudioAtRate&) = delete;
    AudioAtRate& operator=(const AudioAtRate&) = delete;

    uint32_t sample_rate() const { return sample_rate_; }

    // Up to `max_samples` mono samples at sample_rate(), scrubbed to finite
    // values in [-1, 1]. Returns 0 at the end of the audio, and from then
    // on.
    size_t read(float* out, size_t max_samples);

    // True once read() returned 0.
    bool ended() const { return ended_; }

  private:
    uint32_t sample_rate_;
    bool ended_ = false;
    // In process: the decoder, and which of its interleaved channels to
    // keep when it was asked to preserve them.
    std::optional<AudioDecoder> decoder_;
    std::optional<uint32_t> channel_;
    uint32_t channels_ = 1;
    std::vector<float> interleaved_;
    // Through ffmpeg.
    std::optional<VideoDemux> demux_;
};

}  // namespace asr::media
