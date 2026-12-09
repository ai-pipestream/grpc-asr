#include "media/audio_at_rate.h"

#include <utility>

namespace asr::media {

AudioAtRate::AudioAtRate(ByteStream& stream, bool header_declares_duration, uint32_t sample_rate,
                         std::optional<uint32_t> channel)
    : sample_rate_(sample_rate), channel_(channel) {
    decoder_.emplace(stream, header_declares_duration, /*preserve_channels=*/channel.has_value(),
                     sample_rate);
    if (channel.has_value()) {
        channels_ = decoder_->info().channels;
        if (*channel >= channels_) {
            throw DecodeError("the media has no audio channel " + std::to_string(*channel));
        }
    }
}

AudioAtRate::AudioAtRate(ByteStream& stream, const Tools& tools, uint32_t sample_rate,
                         std::stop_token stop)
    : sample_rate_(sample_rate) {
    demux_.emplace(tools.ffmpeg, tools.ffprobe, tools.inactivity);
    demux_->open_audio_from_pipe(stream, std::move(stop), std::nullopt, sample_rate);
}

AudioAtRate::AudioAtRate(ByteStream& completed, const Tools& tools, uint32_t sample_rate,
                         std::optional<uint32_t> channel, std::stop_token stop)
    : sample_rate_(sample_rate) {
    demux_.emplace(completed, tools.ffmpeg, tools.ffprobe, tools.inactivity);
    demux_->open_audio(std::move(stop), channel, sample_rate);
}

size_t AudioAtRate::read(float* out, size_t max_samples) {
    if (ended_ || max_samples == 0) {
        return 0;
    }
    size_t got = 0;
    if (demux_.has_value()) {
        got = demux_->read_audio(out, max_samples);
        if (got == 0) {
            // Reaps the child: an ffmpeg that gave up on the media part way
            // ends its output like one that finished, and says which only
            // in its exit code. What it complained about on the way to a
            // clean exit is the transcript decode's to report; it read the
            // same bytes.
            (void)demux_->close_audio();
        }
    } else if (!channel_.has_value()) {
        got = decoder_->read(out, max_samples);
    } else {
        interleaved_.resize(max_samples * channels_);
        got = decoder_->read_frames(interleaved_.data(), max_samples);
        for (size_t frame = 0; frame < got; frame++) {
            out[frame] = interleaved_[frame * channels_ + *channel_];
        }
    }
    if (got == 0) {
        ended_ = true;
    }
    return got;
}

}  // namespace asr::media
