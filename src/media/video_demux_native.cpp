// In-process FFmpeg demux over memory (GRPC_ASR_NATIVE_DEMUX, the default on
// macOS, which has no memfd for the ffmpeg-child demux). No files,
// subprocesses or URLs.
#include "media/video_demux.h"
#include "media/byte_stream.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <deque>
#include <thread>
#include <condition_variable>
#include "media/audio_decoder.h"
#include "media/pcm_scrub.h"
#include "media/native_memory_seek.h"
#include "cancellation.h"
#include <algorithm>
#include <cstdarg>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/channel_layout.h>
#include <libavutil/log.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

namespace asr::media {
namespace {
constexpr int64_t kMaxFramePixels = 16 * 1024 * 1024;
void check(int result, const char* message) {
    if (result < 0) throw DecodeError(message);
}
// What libav said at error level while it decoded audio it nevertheless
// finished. Like the ffmpeg program, the library skips what it cannot read
// (a corrupt packet, a frame the file ends inside), logs a line and carries
// on, so the PCM may be missing the audio around every line counted here.
// This is the in-process form of the child demux's count of ffmpeg's stderr
// lines, and fills the same AudioDecodeReport.
struct DecodeLog {
    uint32_t lines = 0;
    std::string first;
    // A message can arrive in pieces; a line ends at its newline.
    std::string partial;
};
// The decode running on this thread, if it wants its lines. libav's log
// callback is one per process, so the audio decoders here run their codec
// on the calling thread (thread_count 1) and their lines land in this.
thread_local DecodeLog* t_decode_log = nullptr;

// The "[matroska,webm @ 0x55d0c1e2f940] " prefix without the address, which
// differs on every run; bytes outside printable ASCII replaced; bounded.
std::string printable_line(std::string_view text) {
    constexpr size_t kMaxBytes = 512;
    std::string line;
    size_t pos = 0;
    if (text.starts_with('[')) {
        const size_t close = text.find(']');
        const size_t at = text.find(" @ 0x");
        if (close != std::string_view::npos && at < close) {
            line.append(text.substr(0, at));
            pos = close;
        }
    }
    for (; pos < text.size() && line.size() < kMaxBytes; ++pos) {
        const unsigned char c = static_cast<unsigned char>(text[pos]);
        line.push_back(c >= 0x20 && c < 0x7F ? static_cast<char>(c) : '?');
    }
    return line;
}

void log_callback(void* context, int level, const char* format, va_list arguments) {
    DecodeLog* log = t_decode_log;
    if (log == nullptr) {
        av_log_default_callback(context, level, format, arguments);
        return;
    }
    if (level > AV_LOG_ERROR) {
        return;
    }
    char text[1024];
    int print_prefix = log->partial.empty() ? 1 : 0;
    va_list copy;
    va_copy(copy, arguments);
    av_log_format_line2(context, level, format, copy, text, sizeof(text), &print_prefix);
    va_end(copy);
    log->partial += text;
    size_t newline;
    while ((newline = log->partial.find('\n')) != std::string::npos) {
        const std::string line = printable_line(std::string_view(log->partial).substr(0, newline));
        log->partial.erase(0, newline + 1);
        if (line.empty()) {
            continue;
        }
        if (log->lines < std::numeric_limits<uint32_t>::max()) {
            ++log->lines;
        }
        if (log->first.empty()) {
            log->first = line;
        }
    }
    if (log->partial.size() > 4096) {
        log->partial.clear();
    }
}

// Routes this thread's libav error lines into `log` for its lifetime.
class CaptureDecodeLog {
  public:
    explicit CaptureDecodeLog(DecodeLog* log) : previous_(t_decode_log) {
        static std::once_flag installed;
        std::call_once(installed, [] { av_log_set_callback(log_callback); });
        t_decode_log = log;
    }
    ~CaptureDecodeLog() { t_decode_log = previous_; }
    CaptureDecodeLog(const CaptureDecodeLog&) = delete;
    CaptureDecodeLog& operator=(const CaptureDecodeLog&) = delete;

  private:
    DecodeLog* previous_;
};

struct Input {
    std::span<const uint8_t> bytes;
    size_t position = 0;
    ByteStream* stream = nullptr;
    std::stop_token stop;
    std::chrono::milliseconds timeout;
    std::chrono::steady_clock::time_point deadline;
    AVIOContext* io = nullptr;
    AVFormatContext* format = nullptr;
    ~Input() {
        avformat_close_input(&format);
        if (io) av_freep(&io->buffer);
        avio_context_free(&io);
    }
    static int read(void* opaque, uint8_t* out, int size) {
        auto& s = *static_cast<Input*>(opaque);
        if (s.interrupted()) return AVERROR_EXIT;
        if (s.stream) {
            while (!s.interrupted()) {
                const auto result = s.stream->read_at_for(s.position, out, static_cast<size_t>(size),
                                                          std::chrono::milliseconds(20));
                if (result.timed_out) continue;
                if (s.stream->is_aborted()) return AVERROR_EXIT;
                s.position += result.bytes;
                return result.bytes ? static_cast<int>(result.bytes) : AVERROR_EOF;
            }
            return AVERROR_EXIT;
        }
        const auto count = std::min(s.bytes.size() - s.position, static_cast<size_t>(size));
        if (!count) return AVERROR_EOF;
        std::memcpy(out, s.bytes.data() + s.position, count);
        s.position += count;
        return static_cast<int>(count);
    }
    static int64_t seek(void* opaque, int64_t offset, int whence) {
        auto& s = *static_cast<Input*>(opaque);
        if (s.interrupted()) return AVERROR_EXIT;
        return native_memory_seek(s.bytes.size(), s.position, offset, whence);
    }
    bool interrupted() const { return stop.stop_requested() || std::chrono::steady_clock::now() >= deadline; }
    void begin_operation() { deadline = std::chrono::steady_clock::now() + timeout; cancelled(); }
    void cancelled() const {
        if (stop.stop_requested()) throw Cancelled("native media decode cancelled");
        if (std::chrono::steady_clock::now() >= deadline) throw ToolError("native media operation timed out");
    }
    void open(std::span<const uint8_t> data, std::stop_token token, std::chrono::milliseconds limit, ByteStream* source = nullptr) {
        stream = source; bytes = data; stop = token; timeout = limit; begin_operation();
        auto* buffer = static_cast<uint8_t*>(av_malloc(32768));
        if (!buffer) throw std::bad_alloc();
        io = avio_alloc_context(buffer, 32768, 0, this, read, nullptr, stream ? nullptr : seek);
        if (!io) { av_free(buffer); throw std::bad_alloc(); }
        format = avformat_alloc_context();
        if (!format) throw std::bad_alloc();
        format->pb = io; format->flags |= AVFMT_FLAG_CUSTOM_IO;
        format->max_streams = 64;
        format->interrupt_callback = {[](void* p) { return static_cast<Input*>(p)->interrupted() ? 1 : 0; }, this};
        format->io_open = [](AVFormatContext*, AVIOContext**, const char*, int, AVDictionary**) { return AVERROR(EPERM); };
        AVDictionary* options = nullptr;
        av_dict_set(&options, "format_whitelist", "wav,mp3,flac,ogg,mov,matroska,webm,mpegts,mpeg,aac,nut,avi,asf,amr", 0);
        const int opened = avformat_open_input(&format, nullptr, nullptr, &options);
        av_dict_free(&options);
        cancelled(); check(opened, "native media open failed");
        // Probing may itself decode frames, before Track opens its decoder.
        std::vector<AVDictionary*> probe_options(format->nb_streams, nullptr);
        for (unsigned i = 0; i < format->nb_streams; ++i) {
            const auto* p = format->streams[i]->codecpar;
            if (p->codec_type == AVMEDIA_TYPE_VIDEO && (p->width > 8192 || p->height > 8192 ||
                static_cast<int64_t>(p->width) * p->height > kMaxFramePixels)) {
                for (auto& option : probe_options) av_dict_free(&option);
                throw DecodeError("native video dimensions exceed limit before probing");
            }
            av_dict_set_int(&probe_options[i], "max_pixels", kMaxFramePixels, 0);
            av_dict_set(&probe_options[i], "threads", "2", 0);
        }
        // Live input must not wait for upload EOF merely to estimate duration.
        if (stream) format->max_analyze_duration = AV_TIME_BASE;
        const int probed = avformat_find_stream_info(format, probe_options.data());
        for (auto& option : probe_options) av_dict_free(&option);
        cancelled(); check(probed, "native media probe failed");
    }
};
struct Track {
    Input input;
    AVCodecContext* codec = nullptr;
    AVFrame* frame = av_frame_alloc();
    AVPacket* packet = av_packet_alloc();
    int index = -1;
    bool draining = false;
    // An audio track skips what it cannot decode, as the ffmpeg program
    // does: a corrupt packet or a frame the file ends inside is logged at
    // error level (which the decode's DecodeLog counts) and the decode goes
    // on with the next packet. A video track, read for stills, stays strict.
    bool skip_undecodable = false;
    ~Track() { avcodec_free_context(&codec); av_frame_free(&frame); av_packet_free(&packet); }
    void open(std::span<const uint8_t> data, std::stop_token stop, AVMediaType type, std::chrono::milliseconds timeout, ByteStream* source = nullptr) {
        if (!frame || !packet) throw std::bad_alloc();
        // An audio decoder stays on the calling thread, where its error
        // lines are counted (see t_decode_log).
        const int threads = type == AVMEDIA_TYPE_AUDIO ? 1 : 2;
        skip_undecodable = type == AVMEDIA_TYPE_AUDIO;
        input.open(data, stop, timeout, source);
        // Match probe and the established ffmpeg -map a:0 / v:0 contract.
        for (unsigned i = 0; i < input.format->nb_streams; ++i) {
            if (input.format->streams[i]->codecpar->codec_type == type) { index = static_cast<int>(i); break; }
        }
        check(index, "requested media track is missing");
        auto* params = input.format->streams[index]->codecpar;
        if (type == AVMEDIA_TYPE_VIDEO && (params->width < 0 || params->height < 0 ||
            params->width > 8192 || params->height > 8192 ||
            static_cast<int64_t>(params->width) * params->height > kMaxFramePixels))
            throw DecodeError("native video dimensions exceed limit");
        auto* decoder = avcodec_find_decoder(params->codec_id);
        if (!decoder) throw DecodeError("native codec unavailable");
        codec = avcodec_alloc_context3(decoder);
        if (!codec) throw std::bad_alloc();
        check(avcodec_parameters_to_context(codec, params), "native codec parameters failed");
        codec->thread_count = threads;
        codec->max_pixels = kMaxFramePixels;
        check(avcodec_open2(codec, decoder, nullptr), "native codec open failed");
        input.cancelled();
    }
    bool next() {
        input.begin_operation();
        while (true) {
            input.cancelled();
            const int received = avcodec_receive_frame(codec, frame);
            input.cancelled();
            if (received == 0) return true;
            if (received == AVERROR_EOF) return false;
            if (received != AVERROR(EAGAIN)) {
                if (!skip_undecodable) check(received, "native frame decode failed");
                // Each pass below takes one more packet from the input, so
                // skipping cannot spin.
                log_skipped("Error while decoding", received);
                if (draining) return false;
            } else if (draining) {
                throw DecodeError("native decoder stalled during drain");
            }
            int read_result;
            do {
                av_packet_unref(packet);
                read_result = av_read_frame(input.format, packet);
                input.cancelled();
            } while (read_result >= 0 && packet->stream_index != index);
            if (read_result < 0) {
                if (read_result != AVERROR_EOF) {
                    if (!skip_undecodable) check(read_result, "native packet read failed");
                    // The container cannot be read past this point: what
                    // was decoded so far is the audio, the rest is missing.
                    log_skipped("Error during demuxing", read_result);
                }
                draining = true;
                check(avcodec_send_packet(codec, nullptr), "native decoder drain failed");
            } else {
                const int sent = avcodec_send_packet(codec, packet);
                if (sent < 0) {
                    if (!skip_undecodable) check(sent, "native packet decode failed");
                    log_skipped("Error submitting packet to decoder", sent);
                }
            }
            input.cancelled();
        }
    }
    void log_skipped(const char* what, int error) {
        char text[AV_ERROR_MAX_STRING_SIZE] = {};
        av_strerror(error, text, sizeof(text));
        av_log(codec, AV_LOG_ERROR, "%s: %s\n", what, text);
    }
};
// All tracks share the container origin. Rebasing each track independently
// would erase an intentional audio/video offset. When the demuxer cannot
// supply a container start, use the earliest known A/V stream start; with no
// timestamp metadata at all, retain the conventional zero origin.
int64_t timestamp_us(int64_t timestamp, AVRational time_base) {
    const int64_t value = av_rescale_q(timestamp, time_base, AV_TIME_BASE_Q);
    if (value == INT64_MIN || value == INT64_MAX)
        throw DecodeError("native media timestamp exceeds range");
    return value;
}
int64_t media_origin_us(const AVFormatContext* format) {
    if (format->start_time != AV_NOPTS_VALUE) return format->start_time;
    int64_t origin = AV_NOPTS_VALUE;
    for (unsigned i = 0; i < format->nb_streams; ++i) {
        const auto* stream = format->streams[i];
        if ((stream->codecpar->codec_type != AVMEDIA_TYPE_AUDIO &&
             stream->codecpar->codec_type != AVMEDIA_TYPE_VIDEO) || stream->start_time == AV_NOPTS_VALUE) continue;
        const int64_t start = timestamp_us(stream->start_time, stream->time_base);
        if (origin == AV_NOPTS_VALUE || start < origin) origin = start;
    }
    return origin == AV_NOPTS_VALUE ? 0 : origin;
}
int64_t relative_time_us(int64_t timestamp, AVRational time_base, int64_t origin) {
    const int64_t time = timestamp_us(timestamp, time_base);
    if ((origin > 0 && time < INT64_MIN + origin) ||
        (origin < 0 && time > INT64_MAX + origin))
        throw DecodeError("native media relative timestamp exceeds range");
    return time - origin;
}
// Container duration tags are not uniformly relative to start_time (notably
// authored Matroska may store the absolute endpoint). For a nonzero origin,
// measure the packet endpoint on the common timeline rather than blindly
// subtracting start_time from a duration that may already be relative.
void measure_relative_duration(Input& input, int64_t origin, ProbeInfo& info) {
    auto free_packet = [](AVPacket* packet) { av_packet_free(&packet); };
    std::unique_ptr<AVPacket, decltype(free_packet)> packet(av_packet_alloc(), free_packet);
    if (!packet) throw std::bad_alloc();
    input.begin_operation(); // one deadline for the entire in-memory scan
    int64_t end_us = 0;
    bool timed = false, unknown = false;
    int result;
    while ((result = av_read_frame(input.format, packet.get())) >= 0) {
        input.cancelled();
        const auto* stream = input.format->streams[packet->stream_index];
        if (stream->codecpar->codec_type == AVMEDIA_TYPE_AUDIO || stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
            if (packet->pts == AV_NOPTS_VALUE) {
                unknown = true;
            } else {
                const int64_t start = relative_time_us(packet->pts, stream->time_base, origin);
                // A known PTS still establishes a lower bound when this
                // packet's duration is unavailable. Unknown packets cannot
                // erase endpoints established by other packets or streams.
                const int64_t duration = packet->duration > 0
                    ? timestamp_us(packet->duration, stream->time_base) : 0;
                unknown |= packet->duration <= 0;
                if (start > INT64_MAX - duration) throw DecodeError("native media duration exceeds range");
                end_us = std::max(end_us, start + duration);
                timed = true;
            }
        }
        av_packet_unref(packet.get());
    }
    input.cancelled();
    if (result != AVERROR_EOF) check(result, "native duration scan failed");
    // No fabricated endpoint when a packet's timing cannot be established.
    info.duration_lower_bound_ms = timed ? static_cast<uint64_t>(end_us / 1000) : 0;
    info.duration_ms = timed && !unknown ? info.duration_lower_bound_ms : 0;
}
struct Audio {
    Track track;
    SwrContext* swr = nullptr;
    std::vector<float> pending;
    size_t offset = 0;
    bool done = false;
    bool first_frame = true;
    int64_t origin_us = 0;
    uint64_t leading_silence = 0;
    uint64_t trim_samples = 0;
    // Output rate: the model rate, or the wider one a caller asked for.
    int rate = static_cast<int>(kModelSampleRate);
    // Error lines libav logged during this decode.
    DecodeLog log;
    ~Audio() { swr_free(&swr); }
    void open(std::span<const uint8_t> data, std::stop_token stop, std::chrono::milliseconds timeout,
              std::optional<uint32_t> channel, uint32_t sample_rate, ByteStream* source = nullptr) {
        if (sample_rate == 0 || sample_rate > 384000) throw DecodeError("invalid native output sample rate");
        rate = static_cast<int>(sample_rate);
        track.open(data, stop, AVMEDIA_TYPE_AUDIO, timeout, source);
        origin_us = media_origin_us(track.input.format);
        AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
        auto* c = track.codec;
        if (c->sample_rate <= 0) throw DecodeError("invalid native sample rate");
        check(swr_alloc_set_opts2(&swr, &mono, AV_SAMPLE_FMT_FLT, rate,
            &c->ch_layout, c->sample_fmt, c->sample_rate, 0, nullptr), "native resampler allocation failed");
        if (channel) {
            if (*channel >= static_cast<uint32_t>(c->ch_layout.nb_channels))
                throw DecodeError("native audio channel out of range");
            std::vector<double> matrix(static_cast<size_t>(c->ch_layout.nb_channels), 0.0);
            matrix[*channel] = 1.0;
            check(swr_set_matrix(swr, matrix.data(), c->ch_layout.nb_channels), "native channel selection failed");
        }
        check(swr_init(swr), "native resampler initialization failed");
    }
    bool fill() {
        if (done) return false;
        const bool frame = track.next();
        if (frame && (track.frame->sample_rate != track.codec->sample_rate ||
            track.frame->format != track.codec->sample_fmt ||
            av_channel_layout_compare(&track.frame->ch_layout, &track.codec->ch_layout) != 0))
            throw DecodeError("native audio format changed during decode");
        if (frame && first_frame) {
            first_frame = false;
            const auto* stream = track.input.format->streams[track.index];
            const int64_t pts = track.frame->best_effort_timestamp != AV_NOPTS_VALUE
                ? track.frame->best_effort_timestamp : stream->start_time;
            if (pts != AV_NOPTS_VALUE) {
                const int64_t start = av_rescale_q(relative_time_us(pts, stream->time_base, origin_us),
                                                  AV_TIME_BASE_Q, AVRational{1, rate});
                if (start >= 0) leading_silence = static_cast<uint64_t>(start);
                else trim_samples = static_cast<uint64_t>(-(start + 1)) + 1;
            }
        }
        const int samples = frame ? track.frame->nb_samples : 0;

        const int capacity = swr_get_out_samples(swr, samples);
        if (capacity < 0 || capacity > 16 * 1024 * 1024) throw DecodeError("native PCM frame exceeds bound");
        pending.resize(static_cast<size_t>(capacity)); offset = 0;
        auto* out = reinterpret_cast<uint8_t*>(pending.data());
        const uint8_t** source = frame ? const_cast<const uint8_t**>(track.frame->extended_data) : nullptr;
        const int converted = swr_convert(swr, &out, capacity, source, samples);
        track.input.cancelled();
        check(converted, "native audio resample failed");
        pending.resize(static_cast<size_t>(converted));
        scrub_pcm(pending);
        // Trim preroll before the shared origin; retain resampler continuity.
        offset = static_cast<size_t>(std::min<uint64_t>(trim_samples, pending.size()));
        trim_samples -= offset;
        if (!frame && converted == 0) done = true;
        return !done;
    }
};
}  // namespace

struct VideoDemux::Impl {
    std::vector<uint8_t> bytes;
    std::span<const uint8_t> data;
    void* mapping = MAP_FAILED;
    std::unique_ptr<Audio> audio;
    // open_audio() only records what to open: the media is opened by the
    // first read_audio(), so media libav cannot read is an error where the
    // audio would have been, as it is from an ffmpeg child.
    struct PendingAudio {
        std::stop_token stop;
        std::optional<uint32_t> channel;
        uint32_t sample_rate = kModelSampleRate;
    };
    std::optional<PendingAudio> pending_audio;
    // The finished decode's error lines, for close_audio().
    AudioDecodeReport report;
    std::chrono::milliseconds timeout;
    std::mutex mutex;
    std::condition_variable_any ready;
    std::deque<std::vector<float>> queue;
    size_t queue_offset = 0;
    bool finished = false;
    std::exception_ptr error;
    std::jthread worker;
    ~Impl() {
        worker.request_stop(); ready.notify_all();
        if (worker.joinable()) worker.join();
        if (mapping != MAP_FAILED) ::munmap(mapping, data.size());
    }
};
VideoDemux::VideoDemux(const uint8_t* data, size_t size, std::string, std::string,
                     std::chrono::milliseconds timeout) : impl_(std::make_unique<Impl>()) {
    if (!data || !size || size > static_cast<size_t>(INT64_MAX)) throw DecodeError("invalid media bytes");
    impl_->bytes.assign(data, data + size);
    impl_->data = impl_->bytes;
    if (timeout.count() <= 0) throw ToolError("native media timeout must be positive");
    impl_->timeout = timeout;
}
VideoDemux::VideoDemux(std::string, std::string, std::chrono::milliseconds timeout)
    : impl_(std::make_unique<Impl>()) {
    if (timeout.count() <= 0) throw ToolError("native media timeout must be positive");
    impl_->timeout = timeout;
}
VideoDemux::VideoDemux(int fd, std::string ffmpeg, std::string ffprobe,
                       std::chrono::milliseconds timeout)
    : VideoDemux(std::move(ffmpeg), std::move(ffprobe), timeout) {
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) != 0 || st.st_size <= 0)
        throw DecodeError("invalid completed media descriptor");
    impl_->mapping = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (impl_->mapping == MAP_FAILED) throw ToolError("mapping media failed");
    impl_->data = {static_cast<const uint8_t*>(impl_->mapping), static_cast<size_t>(st.st_size)};
}
VideoDemux::VideoDemux(ByteStream& stream, std::string ffmpeg, std::string ffprobe,
                       std::chrono::milliseconds timeout)
    : VideoDemux(std::move(ffmpeg), std::move(ffprobe), timeout) {
    if (!stream.is_complete() || stream.is_aborted()) throw DecodeError("media upload is incomplete");
    if (stream.is_memfd_backed()) {
        VideoDemux mapped(stream.memfd(), "", "", timeout);
        impl_.swap(mapped.impl_);
    } else {
        const auto& bytes = stream.completed_bytes();
        impl_->data = {reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size()};
    }
}
VideoDemux::VideoDemux(VideoDemux&&) noexcept = default;
VideoDemux& VideoDemux::operator=(VideoDemux&&) noexcept = default;
VideoDemux::~VideoDemux() = default;
ProbeInfo VideoDemux::probe(std::stop_token stop) {
    Input input; input.open(impl_->data, stop, impl_->timeout);
    ProbeInfo info;
    if (input.format->duration > 0) info.duration_ms = static_cast<uint64_t>(input.format->duration / 1000);
    for (unsigned i = 0; i < input.format->nb_streams; ++i) {
        const auto* p = input.format->streams[i]->codecpar;
        if (p->codec_type == AVMEDIA_TYPE_AUDIO && !info.has_audio) {
            info.has_audio = true; info.audio_codec = avcodec_get_name(p->codec_id);
            info.sample_rate_hz = static_cast<uint32_t>(std::max(0, p->sample_rate));
            info.channels = static_cast<uint32_t>(std::max(0, p->ch_layout.nb_channels));
            // The audio stream's own stated length, where the container
            // states one (ffprobe's stream=duration).
            const auto* stream = input.format->streams[i];
            if (stream->duration != AV_NOPTS_VALUE && stream->duration > 0) {
                const int64_t ms = av_rescale_q(stream->duration, stream->time_base,
                                                AVRational{1, 1000});
                if (ms > 0) info.audio_duration_ms = static_cast<uint64_t>(ms);
            }
        } else if (p->codec_type == AVMEDIA_TYPE_VIDEO && !info.has_video) {
            info.has_video = true; info.video_codec = avcodec_get_name(p->codec_id);
        }
    }
    const int64_t origin = media_origin_us(input.format);
    if ((origin != 0 || info.duration_ms == 0) && (info.has_audio || info.has_video))
        measure_relative_duration(input, origin, info);
    return info;
}
void VideoDemux::open_audio(std::stop_token stop, std::optional<uint32_t> channel,
                            uint32_t sample_rate) {
    cancel_audio();
    impl_->pending_audio = Impl::PendingAudio{std::move(stop), channel, sample_rate};
}
void VideoDemux::open_audio_from_pipe(ByteStream& stream, std::stop_token stop,
                                      std::optional<uint32_t> channel, uint32_t sample_rate) {
    cancel_audio();
    impl_->finished = false; impl_->error = nullptr;
    auto* p = impl_.get();
    p->worker = std::jthread([p, &stream, stop, channel, sample_rate](std::stop_token worker_stop) {
        std::stop_source combined;
        std::stop_callback caller(stop, [&] { combined.request_stop(); p->ready.notify_all(); });
        std::stop_callback owner(worker_stop, [&] { combined.request_stop(); p->ready.notify_all(); });
        Audio audio;
        const CaptureDecodeLog capture(&audio.log);
        try {
            audio.open({}, combined.get_token(), p->timeout, channel, sample_rate, &stream);
            while (true) {
                audio.track.input.begin_operation();
                while (!audio.leading_silence && audio.offset == audio.pending.size())
                    if (!audio.fill()) break;
                if (audio.done && !audio.leading_silence && audio.offset == audio.pending.size()) break;
                std::vector<float> block;
                if (audio.leading_silence) {
                    const auto count = std::min<uint64_t>(4096, audio.leading_silence);
                    block.assign(static_cast<size_t>(count), 0.0f); audio.leading_silence -= count;
                } else {
                    const auto count = std::min<size_t>(4096, audio.pending.size() - audio.offset);
                    block.assign(audio.pending.begin() + audio.offset, audio.pending.begin() + audio.offset + count);
                    audio.offset += count;
                }
                std::unique_lock lock(p->mutex);
                if (!p->ready.wait(lock, combined.get_token(), [&] { return p->queue.size() < 16; }))
                    throw Cancelled("native audio cancelled");
                p->queue.push_back(std::move(block)); p->ready.notify_all();
            }
        } catch (...) {
            std::lock_guard lock(p->mutex); p->error = std::current_exception();
        }
        std::lock_guard lock(p->mutex);
        p->report = {audio.log.lines, audio.log.first};
        p->finished = true; p->ready.notify_all();
    });
}
bool VideoDemux::has_buffered_audio() const {
    std::lock_guard lock(impl_->mutex);
    return !impl_->worker.joinable() || !impl_->queue.empty() || impl_->finished;
}
bool VideoDemux::wait_for_audio(std::chrono::milliseconds timeout, std::stop_token stop) const {
    std::unique_lock lock(impl_->mutex);
    return impl_->ready.wait_for(lock, stop, timeout, [&] {
        return !impl_->worker.joinable() || !impl_->queue.empty() || impl_->finished;
    });
}
size_t VideoDemux::read_audio(float* out, size_t size) {
    if (impl_->worker.joinable()) {
        std::unique_lock lock(impl_->mutex);
        impl_->ready.wait(lock, [&] { return !impl_->queue.empty() || impl_->finished; });
        if (impl_->error) std::rethrow_exception(impl_->error);
        if (impl_->queue.empty()) return 0;
        auto& block = impl_->queue.front();
        const auto count = std::min(size, block.size() - impl_->queue_offset);
        std::copy_n(block.data() + impl_->queue_offset, count, out);
        impl_->queue_offset += count;
        if (impl_->queue_offset == block.size()) { impl_->queue.pop_front(); impl_->queue_offset = 0; }
        impl_->ready.notify_all(); return count;
    }
    if (!impl_->audio) {
        if (!impl_->pending_audio) throw ToolError("native audio is not open");
        const Impl::PendingAudio pending = *std::exchange(impl_->pending_audio, std::nullopt);
        auto opening = std::make_unique<Audio>();
        const CaptureDecodeLog capture(&opening->log);
        opening->open(impl_->data, pending.stop, impl_->timeout, pending.channel,
                      pending.sample_rate);
        impl_->audio = std::move(opening);
    }
    auto& a = *impl_->audio;
    const CaptureDecodeLog capture(&a.log);
    a.track.input.begin_operation();
    while (!a.leading_silence && a.offset == a.pending.size()) if (!a.fill()) return 0;
    // Stream the initial A/V gap through the existing read boundary. Never
    // allocate proportional to an untrusted timestamp; stop/deadline and the
    // transcriber's duration cap also apply while consuming these zeros.
    if (a.leading_silence) {
        const size_t count = static_cast<size_t>(std::min<uint64_t>(size, a.leading_silence));
        std::fill_n(out, count, 0.0f); a.leading_silence -= count; return count;
    }

    const size_t count = std::min(size, a.pending.size() - a.offset);
    std::copy_n(a.pending.data() + a.offset, count, out); a.offset += count; return count;
}
// What libav logged at error level during a decode that still reached its
// end comes back in the report, as ffmpeg's stderr lines do from a child.
AudioDecodeReport VideoDemux::close_audio() {
    AudioDecodeReport report;
    if (impl_->worker.joinable()) {
        // Like the subprocess backend, close is used after PCM EOF.
        impl_->worker.request_stop(); impl_->ready.notify_all(); impl_->worker.join();
        if (impl_->error) std::rethrow_exception(impl_->error);
        report = std::exchange(impl_->report, {});
    } else if (impl_->audio) {
        report = {impl_->audio->log.lines, impl_->audio->log.first};
    }
    impl_->audio.reset();
    impl_->pending_audio.reset();
    return report;
}
void VideoDemux::cancel_audio() {
    impl_->worker.request_stop(); impl_->ready.notify_all();
    if (impl_->worker.joinable()) impl_->worker.join();
    impl_->audio.reset(); impl_->pending_audio.reset(); impl_->report = {};
    impl_->queue.clear(); impl_->queue_offset = 0;
}

void png_dimensions(const std::string& png, uint32_t* width, uint32_t* height) {
    if (png.size() < 24 || png.compare(0, 8, "\x89PNG\r\n\x1a\n", 8) != 0 || png.compare(12, 4, "IHDR") != 0)
        throw DecodeError("invalid PNG header");
    const auto read = [&](size_t offset) {
        uint32_t n = 0; for (size_t i = 0; i < 4; ++i) n = (n << 8) | static_cast<uint8_t>(png[offset + i]); return n;
    };
    *width = read(16); *height = read(20);
}

void VideoDemux::extract_keyframes(uint32_t interval,
    const std::function<bool(uint64_t, uint32_t, uint32_t, std::string)>& sink, std::stop_token stop) {
    if (!interval) throw DecodeError("keyframe interval must be positive");
    Track track; track.open(impl_->data, stop, AVMEDIA_TYPE_VIDEO, impl_->timeout);
    const int64_t origin_us = media_origin_us(track.input.format);
    uint64_t next_ms = 0;
    while (track.next()) {
        auto* frame = track.frame;
        if (frame->best_effort_timestamp == AV_NOPTS_VALUE) continue;
        const int64_t relative_us = relative_time_us(frame->best_effort_timestamp,
            track.input.format->streams[track.index]->time_base, origin_us);
        const int64_t ms = av_rescale_q(relative_us, AV_TIME_BASE_Q, AVRational{1, 1000});
        if (ms < 0 || static_cast<uint64_t>(ms) < next_ms) continue;
        if (frame->width <= 0 || frame->height <= 0 || frame->width > 8192 || frame->height > 8192 ||
            static_cast<int64_t>(frame->width) * frame->height > kMaxFramePixels)
            throw DecodeError("native keyframe dimensions exceed limit");
        struct Image {
            AVCodecContext* codec = nullptr; AVFrame* rgb = av_frame_alloc();
            AVPacket* packet = av_packet_alloc(); SwsContext* scale = nullptr;
            ~Image() { avcodec_free_context(&codec); av_frame_free(&rgb); av_packet_free(&packet); sws_freeContext(scale); }
        } image;
        image.codec = avcodec_alloc_context3(avcodec_find_encoder(AV_CODEC_ID_PNG));
        if (!image.codec || !image.rgb || !image.packet) throw std::bad_alloc();
        image.codec->width = frame->width; image.codec->height = frame->height;
        image.codec->pix_fmt = AV_PIX_FMT_RGB24; image.codec->time_base = {1, 1}; image.codec->thread_count = 1;
        check(avcodec_open2(image.codec, nullptr, nullptr), "PNG encoder unavailable");
        image.rgb->width = frame->width; image.rgb->height = frame->height; image.rgb->format = AV_PIX_FMT_RGB24;
        check(av_frame_get_buffer(image.rgb, 32), "PNG frame allocation failed");
        image.scale = sws_getContext(frame->width, frame->height, static_cast<AVPixelFormat>(frame->format),
            frame->width, frame->height, AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!image.scale) throw DecodeError("native keyframe conversion failed");
        check(sws_scale(image.scale, frame->data, frame->linesize, 0, frame->height,
            image.rgb->data, image.rgb->linesize), "native keyframe conversion failed");
        check(avcodec_send_frame(image.codec, image.rgb), "PNG encoding failed");
        check(avcodec_receive_packet(image.codec, image.packet), "PNG output failed");
        track.input.cancelled();
        if (!sink(static_cast<uint64_t>(ms), static_cast<uint32_t>(frame->width), static_cast<uint32_t>(frame->height),
            std::string(reinterpret_cast<char*>(image.packet->data), static_cast<size_t>(image.packet->size)))) return;
        next_ms = static_cast<uint64_t>(ms) + static_cast<uint64_t>(interval) * 1000;
    }
}
}  // namespace asr::media
