#include "socket_compat.h"
// End-to-end over gRPC loopback: upload → MediaInfo → partial/final
// segments → keyframes → TranscriptComplete, plus the full error-code
// matrix and the wire-level anti-batch proof (a final segment arrives
// while the client still holds the last media chunk).
//
// Needs GRPC_ASR_TEST_MODEL and GRPC_ASR_TEST_SAMPLE; skips with 77
// otherwise. Video cases additionally need ffmpeg/ffprobe on PATH.

#include "service/asr_service.h"

#include <arpa/inet.h>
#include <grpcpp/grpcpp.h>
#include <netinet/in.h>
#include <csignal>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <print>
#include <string_view>
#include <thread>
#include <vector>

#include "config.h"
#include "document/document_fold.h"
#include "engine/audio_model_catalog.h"
#include "engine/audio_models.h"
#include "engine/model_pool.h"
#include "fixture.h"
#include "ggml-backend.h"
#include "media/audio_at_rate.h"
#ifdef GRPC_ASR_TEST_NATIVE_DEMUX
#include "native_media_fixture.h"
#endif
#include "media/sniff.h"
#include "metrics.h"

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl_lite.h>
#include <google/protobuf/util/message_differencer.h>

namespace asrv1 = ai::pipestream::asr::v1;
namespace docv1 = ai::pipestream::document::v1;

namespace {

constexpr size_t kChunk = 64 * 1024;

// FNV-1a 64, written out here so the origin hash is checked against a
// second implementation rather than the server's own.
uint64_t content_hash(const std::string& bytes) {
    uint64_t hash = 14695981039346656037ULL;
    for (const unsigned char byte : bytes) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return text;
}

struct StreamResult {
    bool got_media_info = false;
    bool media_info_first = false;
    asrv1::MediaInfo media_info;
    std::vector<asrv1::Segment> partials;
    std::vector<asrv1::Segment> finals;
    size_t keyframes = 0;
    std::vector<uint64_t> keyframe_times;
    std::vector<asrv1::Keyframe> keyframe_samples;
    bool got_complete = false;
    bool complete_last = true;
    asrv1::TranscriptComplete complete;
    size_t documents = 0;
    ai::pipestream::document::v1::Document document;
    std::vector<asrv1::AudioEventWindow> audio_events;
    std::vector<asrv1::SpeakerEmbeddingWindow> speaker_embeddings;
    std::vector<asrv1::LanguageIdWindow> language_ids;
    std::vector<asrv1::AudioEmbeddingWindow> audio_embeddings;
    std::vector<asrv1::AudioCaptionWindow> audio_captions;
    // Set when a final segment was received before the upload finished —
    // the wire-level proof the server is not batching.
    bool final_before_upload_done = false;
    grpc::Status status;
};

void consume_event(StreamResult& result, const asrv1::TranscribeResponse& response,
                   bool upload_done, size_t events_seen) {
    if (result.got_complete) {
        result.complete_last = false;  // something followed the trailer
    }
    switch (response.event_case()) {
        case asrv1::TranscribeResponse::kMediaInfo:
            result.got_media_info = true;
            result.media_info_first = events_seen == 0;
            result.media_info = response.media_info();
            break;
        case asrv1::TranscribeResponse::kPartialSegment:
            result.partials.push_back(response.partial_segment());
            break;
        case asrv1::TranscribeResponse::kFinalSegment:
            if (!upload_done) {
                result.final_before_upload_done = true;
            }
            result.finals.push_back(response.final_segment());
            break;
        case asrv1::TranscribeResponse::kKeyframe:
            result.keyframes++;
            result.keyframe_times.push_back(response.keyframe().timestamp_ms());
            if (result.keyframe_samples.size() < 2) {
                result.keyframe_samples.push_back(response.keyframe());
            }
            break;
        case asrv1::TranscribeResponse::kComplete:
            result.got_complete = true;
            result.complete = response.complete();
            break;
        case asrv1::TranscribeResponse::kDocument:
            result.documents++;
            result.document = response.document();
            break;
        case asrv1::TranscribeResponse::kAudioEvents:
            result.audio_events.push_back(response.audio_events());
            break;
        case asrv1::TranscribeResponse::kSpeakerEmbedding:
            result.speaker_embeddings.push_back(response.speaker_embedding());
            break;
        case asrv1::TranscribeResponse::kLanguageId:
            result.language_ids.push_back(response.language_id());
            break;
        case asrv1::TranscribeResponse::kAudioEmbedding:
            result.audio_embeddings.push_back(response.audio_embedding());
            break;
        case asrv1::TranscribeResponse::kAudioCaption:
            result.audio_captions.push_back(response.audio_caption());
            break;
        default:
            break;
    }
}

// Drives one Transcribe stream. hold_back > 0 withholds that many bytes
// of the media tail until a final segment (or stream end) has been
// observed, proving transcription runs during the upload.
StreamResult transcribe(const std::shared_ptr<grpc::Channel>& channel,
                        const asrv1::TranscribeOptions& options, const std::string& media,
                        size_t hold_back = 0, bool skip_options = false) {
    StreamResult result;
    auto stub = asrv1::AsrService::NewStub(channel);
    grpc::ClientContext context;
    if (env_or_null("GRPC_ASR_TEST_MEDIA_TIMELINE_ONLY"))
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(90));
    auto stream = stub->Transcribe(&context);

    asrv1::TranscribeRequest request;
    if (!skip_options) {
        *request.mutable_options() = options;
        stream->Write(request);
    }
    size_t send_now = media.size() > hold_back ? media.size() - hold_back : 0;
    for (size_t offset = 0; offset < send_now; offset += kChunk) {
        request.Clear();
        request.mutable_chunk()->set_data(media.substr(offset, std::min(kChunk, send_now - offset)));
        if (!stream->Write(request)) {
            break;
        }
    }

    size_t events_seen = 0;
    asrv1::TranscribeResponse response;
    if (hold_back > 0) {
        // Read until the server proves it is transcribing what it has.
        while (!result.final_before_upload_done && stream->Read(&response)) {
            consume_event(result, response, /*upload_done=*/false, events_seen++);
        }
        request.Clear();
        request.mutable_chunk()->set_data(media.substr(send_now));
        stream->Write(request);
    }
    stream->WritesDone();
    while (stream->Read(&response)) {
        consume_event(result, response, /*upload_done=*/true, events_seen++);
    }
    result.status = stream->Finish();
    return result;
}

// Uploads the whole media, reads events until cancel_on says the server is
// mid-transcription, waits settle, and cancels the call from the client
// side. Returns the status the client saw.
grpc::Status transcribe_and_cancel(
    const std::shared_ptr<grpc::Channel>& channel, const asrv1::TranscribeOptions& options,
    const std::string& media,
    const std::function<bool(const asrv1::TranscribeResponse&)>& cancel_on,
    std::chrono::milliseconds settle = std::chrono::milliseconds(0)) {
    auto stub = asrv1::AsrService::NewStub(channel);
    grpc::ClientContext context;
    auto stream = stub->Transcribe(&context);
    asrv1::TranscribeRequest request;
    *request.mutable_options() = options;
    stream->Write(request);
    for (size_t offset = 0; offset < media.size(); offset += kChunk) {
        request.Clear();
        request.mutable_chunk()->set_data(
            media.substr(offset, std::min(kChunk, media.size() - offset)));
        if (!stream->Write(request)) {
            break;
        }
    }
    stream->WritesDone();
    asrv1::TranscribeResponse response;
    while (stream->Read(&response)) {
        if (cancel_on(response)) {
            break;
        }
    }
    std::this_thread::sleep_for(settle);
    context.TryCancel();
    while (stream->Read(&response)) {
    }
    return stream->Finish();
}

// Streams of this service whose handler has returned, whatever the
// status: it moves by one per finished stream.
long handlers_finished(const asr::AsrServiceImpl& service) {
    return service.transcribed.load() + service.rejected.load() + service.failed.load();
}

// Polls until condition holds; false when limit passed first.
bool eventually(const std::function<bool()>& condition, std::chrono::milliseconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!condition()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return true;
}

// Uploads the whole media under a client deadline and reads to the end.
grpc::Status transcribe_with_deadline(const std::shared_ptr<grpc::Channel>& channel,
                                      const asrv1::TranscribeOptions& options,
                                      const std::string& media,
                                      std::chrono::milliseconds deadline) {
    auto stub = asrv1::AsrService::NewStub(channel);
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + deadline);
    auto stream = stub->Transcribe(&context);
    asrv1::TranscribeRequest request;
    *request.mutable_options() = options;
    stream->Write(request);
    for (size_t offset = 0; offset < media.size(); offset += kChunk) {
        request.Clear();
        request.mutable_chunk()->set_data(
            media.substr(offset, std::min(kChunk, media.size() - offset)));
        if (!stream->Write(request)) {
            break;
        }
    }
    stream->WritesDone();
    asrv1::TranscribeResponse response;
    while (stream->Read(&response)) {
    }
    return stream->Finish();
}

// Keeps the pool's only state (the suite runs with concurrency 1) busy
// with a long speech-free transcription on its own thread until cancel().
class StateHolder {
  public:
    StateHolder(const std::shared_ptr<grpc::Channel>& channel, const std::string& hiss)
        : thread_([this, channel, &hiss] {
              auto stub = asrv1::AsrService::NewStub(channel);
              auto stream = stub->Transcribe(&context_);
              asrv1::TranscribeRequest request;
              request.mutable_options()->set_model("tiny.en");
              stream->Write(request);
              for (size_t offset = 0; offset < hiss.size(); offset += kChunk) {
                  request.Clear();
                  request.mutable_chunk()->set_data(
                      hiss.substr(offset, std::min(kChunk, hiss.size() - offset)));
                  if (!stream->Write(request)) {
                      break;
                  }
              }
              stream->WritesDone();
              asrv1::TranscribeResponse response;
              while (stream->Read(&response)) {
                  if (response.has_media_info()) {
                      started_ = true;
                  }
              }
              status_ = stream->Finish();
          }) {
        require(eventually([&] { return started_.load(); }, std::chrono::seconds(30)),
                "the holding stream started");
        // MediaInfo goes out just before the state is taken.
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }

    ~StateHolder() {
        if (thread_.joinable()) {
            cancel();
        }
    }

    grpc::Status cancel() {
        context_.TryCancel();
        thread_.join();
        return status_;
    }

  private:
    grpc::ClientContext context_;
    std::atomic<bool> started_{false};
    grpc::Status status_;
    std::thread thread_;
};

asrv1::TranscribeOptions options_for(const std::string& model) {
    asrv1::TranscribeOptions options;
    options.set_model(model);
    options.set_language("en");
    return options;
}

std::string final_text(const StreamResult& result) {
    std::string text;
    for (const asrv1::Segment& segment : result.finals) {
        text += segment.text();
    }
    return text;
}

bool have_ffmpeg() {
    const std::string generator = fixture_ffmpeg() + " -version >/dev/null 2>&1";
    return std::system("ffmpeg -version >/dev/null 2>&1") == 0 &&
           std::system("ffprobe -version >/dev/null 2>&1") == 0 &&
           std::system(generator.c_str()) == 0;
}

std::string generate_media(const std::string& args, const std::string& suffix) {
    std::string path = "/tmp/grpc-asr-e2e-XXXXXX" + suffix;
    int fd = mkstemps(path.data(), static_cast<int>(suffix.size()));
    require(fd >= 0, "temp fixture path");
    ::close(fd);
    std::string command =
        fixture_ffmpeg() + " -v error -y " + args + " " + path + " >/dev/null 2>&1";
    require(std::system(command.c_str()) == 0, "fixture generation: " + command);
    std::string bytes = slurp(path);
    std::remove(path.c_str());
    require(!bytes.empty(), "fixture has bytes");
    return bytes;
}

std::string http_get_metrics(uint16_t port) {
    const int fd = asr::cloexec_socket(AF_INET, SOCK_STREAM, 0);
    require(fd >= 0, "metrics client socket");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    require(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton 127.0.0.1");
    require(::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0,
            "connect to metrics HTTP server");
    const std::string req = "GET /metrics HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    size_t sent = 0;
    while (sent < req.size()) {
        const ssize_t n = asr::send_no_signal(fd, req.data() + sent, req.size() - sent);
        require(n > 0, "send GET /metrics");
        sent += static_cast<size_t>(n);
    }
    std::string raw;
    char buf[4096];
    while (true) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    require(raw.starts_with("HTTP/1.1 200 OK\r\n"), "GET /metrics returned 200 OK");
    const size_t sep = raw.find("\r\n\r\n");
    require(sep != std::string::npos, "HTTP header delimiter present");
    return raw.substr(sep + 4);
}

std::optional<double> scrape_metric_value(const std::string& body, std::string_view series_name) {
    const std::string needle = std::string(series_name) + " ";
    size_t pos = 0;
    while (pos < body.size()) {
        const size_t line_end = body.find('\n', pos);
        const std::string_view line =
            line_end == std::string::npos
                ? std::string_view(body).substr(pos)
                : std::string_view(body).substr(pos, line_end - pos);
        if (line.starts_with(needle)) {
            const std::string_view tail = line.substr(needle.size());
            double value = 0.0;
            const auto [ptr, ec] =
                std::from_chars(tail.data(), tail.data() + tail.size(), value);
            if (ec == std::errc{}) {
                return value;
            }
        }
        if (line_end == std::string::npos) {
            break;
        }
        pos = line_end + 1;
    }
    return std::nullopt;
}

// Extracts raw 16-bit mono PCM bytes from a RIFF WAVE container.
std::string extract_wav_pcm16_data(const std::string& wav) {
    require(wav.size() >= 44 && wav.compare(0, 4, "RIFF") == 0 && wav.compare(8, 4, "WAVE") == 0,
            "fixture is RIFF WAVE");
    auto read_u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(static_cast<uint8_t>(wav[off])) |
               (static_cast<uint32_t>(static_cast<uint8_t>(wav[off + 1])) << 8) |
               (static_cast<uint32_t>(static_cast<uint8_t>(wav[off + 2])) << 16) |
               (static_cast<uint32_t>(static_cast<uint8_t>(wav[off + 3])) << 24);
    };
    size_t off = 12;
    while (off + 8 <= wav.size()) {
        const std::string_view tag(wav.data() + off, 4);
        const uint32_t sz = read_u32(off + 4);
        off += 8;
        if (tag == "data") {
            const size_t avail = std::min<size_t>(sz, wav.size() - off);
            return wav.substr(off, avail & ~size_t{1});
        }
        off += sz + (sz & 1U);
    }
    throw std::runtime_error("FAIL: no data chunk in WAV");
}

std::string wrap_wav_pcm16(const std::string& pcm, uint16_t channels, uint32_t sample_rate = 16000) {
    const auto data_bytes = static_cast<uint32_t>(pcm.size());
    std::string out;
    out.reserve(44 + pcm.size());
    auto push_u32 = [&](uint32_t v) {
        for (int shift = 0; shift < 32; shift += 8) {
            out.push_back(static_cast<char>((v >> shift) & 0xFF));
        }
    };
    auto push_u16 = [&](uint16_t v) {
        out.push_back(static_cast<char>(v & 0xFF));
        out.push_back(static_cast<char>((v >> 8) & 0xFF));
    };
    out += "RIFF";
    push_u32(36 + data_bytes);
    out += "WAVEfmt ";
    push_u32(16);
    push_u16(1);
    push_u16(channels);
    push_u32(sample_rate);
    push_u32(sample_rate * channels * 2U);
    push_u16(static_cast<uint16_t>(channels * 2U));
    push_u16(16);
    out += "data";
    push_u32(data_bytes);
    out += pcm;
    return out;
}

// Builds a stereo 16 kHz WAV with mono `jfk` speech on channel 0 and digital
// silence on channel 1.
std::string make_stereo_jfk_ch0_wav(const std::string& jfk) {
    const std::string mono = extract_wav_pcm16_data(jfk);
    std::string stereo;
    stereo.reserve(mono.size() * 2);
    for (size_t i = 0; i + 1 < mono.size(); i += 2) {
        stereo.push_back(mono[i]);
        stereo.push_back(mono[i + 1]);
        stereo.push_back('\0');
        stereo.push_back('\0');
    }
    return wrap_wav_pcm16(stereo, /*channels=*/2, 16000);
}

// Builds a stereo 16 kHz WAV with mono `jfk` speech on both channels so
// concurrent PER_CHANNEL worker threads emit overlapping spoken segments.
std::string make_stereo_jfk_both_wav(const std::string& jfk) {
    const std::string mono = extract_wav_pcm16_data(jfk);
    std::string stereo;
    stereo.reserve(mono.size() * 2);
    for (size_t i = 0; i + 1 < mono.size(); i += 2) {
        stereo.push_back(mono[i]);
        stereo.push_back(mono[i + 1]);
        stereo.push_back(mono[i]);
        stereo.push_back(mono[i + 1]);
    }
    return wrap_wav_pcm16(stereo, /*channels=*/2, 16000);
}

std::string concat_jfk_twice_wav(const std::string& jfk) {
    const std::string mono = extract_wav_pcm16_data(jfk);
    return wrap_wav_pcm16(mono + mono, /*channels=*/1, 16000);
}

uint16_t pick_free_port() {
    const int fd = asr::cloexec_socket(AF_INET, SOCK_STREAM, 0);
    require(fd >= 0, "ephemeral port socket");
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    require(::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0, "bind :0");
    socklen_t len = sizeof(addr);
    require(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0, "getsockname :0");
    const uint16_t port = ntohs(addr.sin_port);
    ::close(fd);
    return port;
}

// ---- cases -------------------------------------------------------------

void verify_wav(const std::shared_ptr<grpc::Channel>& channel, const std::string& jfk) {
    StreamResult result = transcribe(channel, options_for("tiny.en"), jfk);
    require(result.status.ok(), "wav transcribes OK: " + result.status.error_message());
    require(result.got_media_info && result.media_info_first, "MediaInfo is the first event");
    require(result.media_info.duration_ms() > 10000 && result.media_info.duration_ms() < 12000,
            "MediaInfo duration close to 11s");
    require(!result.media_info.has_video(), "wav has no video");
    require(result.media_info.probe_state() == asrv1::MEDIA_PROBE_STATE_PROBED &&
                result.media_info.sample_rate_hz() == 16000 && result.media_info.channels() == 1,
            "a wav's header is read: its stream facts are probed facts");
    require(!result.partials.empty(), "partials streamed");
    require(!result.finals.empty(), "finals streamed");
    require(lower(final_text(result)).find("country") != std::string::npos,
            "transcript contains 'country', got: " + final_text(result));
    uint64_t last_start = 0;
    for (size_t i = 0; i < result.finals.size(); i++) {
        require(result.finals[i].index() == i, "final indexes dense and ordered");
        require(result.finals[i].start_ms() >= last_start, "timestamps monotonic");
        last_start = result.finals[i].start_ms();
    }
    require(result.got_complete && result.complete_last, "Complete is the last event");
    require(result.complete.segment_count() == result.finals.size(),
            "trailer counts the finals");
    require(result.complete.language() == "en", "language in the trailer");
    require(result.keyframes == 0 && result.complete.keyframe_count() == 0,
            "audio-only media never emits keyframes");
    require(result.documents == 0, "no document event unless emit_document was set");
}

void verify_document(const std::shared_ptr<grpc::Channel>& channel, const std::string& jfk) {
    asrv1::TranscribeOptions options = options_for("tiny.en");
    options.set_emit_document(true);
    options.set_word_timestamps(true);
    options.set_filename("/uploads/address.wav");
    StreamResult result = transcribe(channel, options, jfk);
    require(result.status.ok(), "document run transcribes OK: " + result.status.error_message());
    require(result.documents == 1, "exactly one document event");
    require(result.got_complete && result.complete_last,
            "the document precedes Complete, which stays the trailer");

    const docv1::Document& document = result.document;
    std::vector<std::string> errors = asr::doc::document_integrity_errors(document);
    require(errors.empty(), "document integrity: " + (errors.empty() ? "" : errors.front()));
    require(document.schema_name() == "docling_document_v2", "schema name");
    require(static_cast<size_t>(document.texts_size()) == result.finals.size(),
            "one text item per final segment");
    require(document.body().children_size() == document.texts_size(),
            "body children mirror the text arena");

    // Source identity: the client named the media, the server sniffed the
    // container, and the hash is over the bytes that arrived.
    require(document.name() == "address.wav" && document.origin().filename() == "address.wav",
            "the document is named after the upload, basename only");
    require(document.origin().mimetype() == "audio/wav", "origin mimetype from the sniff");
    require(document.origin().binary_hash() == content_hash(jfk),
            "origin hash is the content hash of the uploaded bytes");

    std::string all_text;
    double last_start = -1.0;
    size_t items_with_words = 0;
    for (size_t i = 0; i < static_cast<size_t>(document.texts_size()); i++) {
        const docv1::TextItemBase& base = document.texts(i).text().base();
        all_text += base.text() + " ";
        require(base.source_size() == 2, "every text item carries track + collector sources");
        require(base.source(0).has_track() && base.source(1).has_collector(),
                "source order is track then collector");
        const docv1::TrackSource& track = base.source(0).track();
        require(track.has_start_time() && track.has_end_time(),
                "every transcribed segment is timed (both times present)");
        require(track.start_time() >= last_start, "track times monotonic");
        require(track.end_time() > track.start_time(),
                "track range strictly positive (the upstream TrackSource validator)");
        last_start = track.start_time();
        const docv1::CollectorSource& collector = base.source(1).collector();
        require(collector.collector() == "asr" && collector.model() == "tiny.en",
                "collector attribution names asr and the model");
        require(collector.confidence() > 0.0 && collector.confidence() <= 1.0,
                "confidence derived from the segment's avg logprob");
        require(!base.meta().custom_fields().contains("pipestream__avg_logprob"),
                "the retired meta custom field is gone from a real transcription");

        // Time provenance: the segment entry, then one entry per word the
        // decoder aligned.
        const asrv1::Segment& segment = result.finals[i];

        // The raw decoder score is typed on the collector source and is the
        // typed stream's own number, byte for byte, not a rescale of it.
        require(collector.has_raw_score() == segment.has_avg_logprob(),
                "raw_score is set exactly when the decoder scored the segment");
        if (segment.has_avg_logprob()) {
            require(collector.raw_score() == static_cast<double>(segment.avg_logprob()),
                    "raw_score carries the typed segment's avg logprob verbatim");
            require(collector.raw_score_kind() == "avg_logprob",
                    "raw_score_kind names the engine's signal");
            require(collector.raw_score() <= 0.0, "a mean token logprob is at most zero");
        } else {
            require(!collector.has_raw_score_kind(),
                    "an unscored segment names no raw score kind");
        }
        require(base.prov_size() == 1 + segment.words_size(),
                "one provenance entry for the segment plus one per word");
        const docv1::ProvenanceItem& span = base.prov(0);
        require(span.time().start_ms() == static_cast<double>(segment.start_ms()) &&
                    span.time().end_ms() == static_cast<double>(segment.end_ms()),
                "segment provenance matches the typed segment, in milliseconds");
        require(span.charspan().start() == 0 && span.charspan().end() > 0,
                "segment charspan covers the item text");
        items_with_words += segment.words_size() > 0 ? 1 : 0;
        int32_t last_word_start = -1;
        for (int w = 0; w < segment.words_size(); w++) {
            const docv1::ProvenanceItem& word = base.prov(w + 1);
            require(word.time().start_ms() == static_cast<double>(segment.words(w).start_ms()),
                    "word provenance keeps the typed word timing");
            require(word.has_charspan(), "every aligned word is located in the item text");
            require(word.charspan().start() >= last_word_start &&
                        word.charspan().end() <= span.charspan().end(),
                    "word charspans advance and stay inside the item text");
            last_word_start = word.charspan().start();
        }
    }
    require(items_with_words > 0, "the run actually produced word timings to locate");
    require(lower(all_text).find("country") != std::string::npos,
            "document text matches the transcript, got: " + all_text);
    require(document.body().meta().language().code_raw() == "en" &&
                document.body().meta().language().code() == docv1::HUMAN_LANGUAGE_LABEL_EN,
            "trailer language folded into the body meta language slots");
    require(document.source_meta().language() == "en", "and into the document meta");
    require(document.media().duration_ms() > 10000.0 && document.media().duration_ms() < 12000.0,
            "media meta carries the decoded duration");
    // The media facts are typed (#40): the wav header was read, so its rate
    // and channels are facts, and nothing about the media hides in the
    // untyped custom_fields bag.
    const docv1::MediaMeta& media = document.media();
    require(media.codec() == result.media_info.audio_codec() && media.has_sample_rate_hz() &&
                media.sample_rate_hz() == result.media_info.sample_rate_hz() &&
                media.has_channels() && media.channels() == result.media_info.channels(),
            "Document.media carries the codec, rate and channels MediaInfo reported");
    require(media.has_has_video() && !media.has_video() && !media.has_video_codec(),
            "a probed wav is typed as having no video");
    require(media.has_declared_duration_ms() &&
                media.declared_duration_ms() ==
                    static_cast<double>(result.media_info.duration_ms()),
            "the duration the header states is typed as declared");
    require(media.has_token_count() && media.token_count() == result.complete.token_count() &&
                media.token_count() > 0,
            "the trailer's token count is typed");
    require(document.body().meta().custom_fields().empty(),
            "no asr.* key is left in body custom fields, got " +
                std::to_string(document.body().meta().custom_fields().size()));
    require(document.warnings_size() == 0, "a whole wav folds to a Document with no warnings");
}

void verify_streaming_during_upload(const std::shared_ptr<grpc::Channel>& channel,
                                    const std::string& jfk) {
    // Hold back the last ~0.5 seconds — the ~10.5s already sent overfill
    // the server's 10s window, which must transcribe and deliver a final
    // segment while we still hold the tail. Whoever makes the server
    // buffer the whole upload before transcribing breaks this test (it
    // deadlocks, visibly, under the ctest timeout).
    StreamResult result = transcribe(channel, options_for("tiny.en"), jfk, /*hold_back=*/16000);
    require(result.final_before_upload_done,
            "a final segment must arrive before the upload is finished");
    require(result.status.ok(), "streamed upload still completes OK");
    require(lower(final_text(result)).find("country") != std::string::npos,
            "held-back tail still transcribed");
}

void verify_silence(const std::shared_ptr<grpc::Channel>& channel) {
    StreamResult result = transcribe(channel, options_for("tiny.en"), make_wav(12.0, 0.0));
    require(result.status.ok(), "silence transcribes OK");
    require(result.got_complete, "silence reaches Complete");
    std::string transcript = final_text(result);
    for (char c : transcript) {
        require(!std::isalnum(static_cast<unsigned char>(c)) ||
                    transcript.find('[') != std::string::npos,
                "silence produced words: " + transcript);
    }
}

void verify_trailer_to_gone_client(const std::string& target,
                                   const asr::AsrServiceImpl& service) {
    // A client that leaves after the last segment fails only the trailer
    // write, and never sees TranscriptComplete: the stream must end
    // CANCELLED, not OK, and not count as transcribed. The Document event
    // goes out with the trailer and carries the filename, so a 1 MiB name
    // makes it far larger than the window a client that stops reading
    // grants with BDP probing off. The server then sits in that write,
    // past every earlier check for a gone call, until the cancel fails it.
    grpc::ChannelArguments arguments;
    arguments.SetInt(GRPC_ARG_HTTP2_BDP_PROBE, 0);
    auto channel =
        grpc::CreateCustomChannel(target, grpc::InsecureChannelCredentials(), arguments);
    asrv1::TranscribeOptions options = options_for("tiny.en");
    options.set_emit_document(true);
    options.set_filename(std::string(1 << 20, 'a') + ".wav");
    // No samples, so no whisper pass: the stream reaches its trailer at
    // once, whatever the weights.
    const std::string media = make_wav(0.0, 0.0);

    const long transcribed = service.transcribed.load();
    const long finished = handlers_finished(service);
    auto stub = asrv1::AsrService::NewStub(channel);
    grpc::ClientContext context;
    auto stream = stub->Transcribe(&context);
    asrv1::TranscribeRequest request;
    *request.mutable_options() = options;
    stream->Write(request);
    request.Clear();
    request.mutable_chunk()->set_data(media);
    stream->Write(request);
    stream->WritesDone();
    asrv1::TranscribeResponse response;
    while (stream->Read(&response) && !response.has_media_info()) {
    }
    // Long enough for the stream to park in the Document write.
    std::this_thread::sleep_for(std::chrono::seconds(1));
    require(handlers_finished(service) == finished,
            "the server waits on the client that stopped reading");
    context.TryCancel();
    while (stream->Read(&response)) {
    }
    stream->Finish();
    require(eventually([&] { return handlers_finished(service) > finished; },
                       std::chrono::seconds(10)),
            "the stream ends once its client is gone");
    require(service.transcribed.load() == transcribed,
            "a stream whose trailer never reached the client is not transcribed");
}

void verify_cancel_without_speech(const std::shared_ptr<grpc::Channel>& channel,
                                  const asr::AsrServiceImpl& service, const std::string& hiss,
                                  const std::string& jfk) {
    // A speech-free stretch commits no segment, so nothing is written and
    // a gone client never showed up as a failed write: whisper went on
    // decoding it for nobody, holding the only model state.
    const long finished = handlers_finished(service);
    grpc::Status status = transcribe_and_cancel(
        channel, options_for("tiny.en"), hiss,
        [](const asrv1::TranscribeResponse& response) { return response.has_media_info(); },
        std::chrono::milliseconds(500));
    require(status.error_code() == grpc::StatusCode::CANCELLED,
            "the client sees its own cancel, got " + status.error_message());
    require(eventually([&] { return handlers_finished(service) > finished; },
                       std::chrono::seconds(10)),
            "a cancel during a speech-free stretch stops the stream within seconds");
    StreamResult next = transcribe(channel, options_for("tiny.en"), jfk);
    require(next.status.ok() && lower(final_text(next)).find("country") != std::string::npos,
            "the state serves the next stream after that cancel: " +
                next.status.error_message());
}

void verify_deadline_without_speech(const std::shared_ptr<grpc::Channel>& channel,
                                    const asr::AsrServiceImpl& service, const std::string& hiss) {
    // The same for a client deadline, which is how gRParse bounds an ASR
    // call: once it passes the server stops too, rather than finishing a
    // transcription nobody waits for.
    const long finished = handlers_finished(service);
    grpc::Status status = transcribe_with_deadline(channel, options_for("tiny.en"), hiss,
                                                   std::chrono::seconds(4));
    require(status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED,
            "the client sees its deadline pass, got " + status.error_message());
    require(eventually([&] { return handlers_finished(service) > finished; },
                       std::chrono::seconds(10)),
            "the server stops the stream within seconds of its deadline");
}

void verify_cancel_while_queued(const std::shared_ptr<grpc::Channel>& channel,
                                const asr::AsrServiceImpl& service, const std::string& hiss,
                                const std::string& jfk) {
    StateHolder holder(channel, hiss);
    // This stream queues for the only state; its MediaInfo goes out before
    // it starts waiting. Cancelled there, it must leave the queue at once
    // rather than hold its RPC thread and upload until the holder is done.
    const long finished = handlers_finished(service);
    grpc::Status status = transcribe_and_cancel(
        channel, options_for("tiny.en"), jfk,
        [](const asrv1::TranscribeResponse& response) { return response.has_media_info(); },
        std::chrono::milliseconds(300));
    require(status.error_code() == grpc::StatusCode::CANCELLED,
            "the queued client sees its own cancel, got " + status.error_message());
    require(eventually([&] { return handlers_finished(service) > finished; },
                       std::chrono::seconds(10)),
            "a cancelled stream leaves the queue for a model state at once");
    require(handlers_finished(service) == finished + 1,
            "while the holder still has the state");
    holder.cancel();
    require(eventually([&] { return handlers_finished(service) > finished + 1; },
                       std::chrono::seconds(10)),
            "the holder stops on its own cancel");
}

void verify_queue_timeout(asr::Config config, asr::engine::ModelPool& pool,
                          const std::shared_ptr<grpc::Channel>& channel,
                          const std::string& hiss, const std::string& jfk,
                          uint16_t metrics_port) {
    // A second service over the same pool whose streams wait at most two
    // seconds for a state, long enough to observe grpc_asr_queue_depth == 1
    // on /metrics while queued.
    config.queue_timeout_seconds = 2;
    asr::engine::AudioModels impatient_audio(config, pool);
    asr::AsrServiceImpl impatient(config, pool, impatient_audio);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&impatient);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "queue timeout server started");
    auto impatient_channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                                 grpc::InsecureChannelCredentials());

    StateHolder holder(channel, hiss);
    const auto started = std::chrono::steady_clock::now();
    StreamResult result;
    std::thread waiter([&] { result = transcribe(impatient_channel, options_for("tiny.en"), jfk); });
    require(eventually(
                [&] {
                    const auto v = scrape_metric_value(http_get_metrics(metrics_port),
                                                       "grpc_asr_queue_depth{model=\"tiny.en\"}");
                    return v.has_value() && *v >= 1.0;
                },
                std::chrono::milliseconds(1800)),
            "grpc_asr_queue_depth reached 1 while stream waited");
    waiter.join();
    const auto waited = std::chrono::steady_clock::now() - started;
    require(result.status.error_code() == grpc::StatusCode::RESOURCE_EXHAUSTED,
            "a stream that waited out the queue timeout is RESOURCE_EXHAUSTED, got " +
                result.status.error_message());
    require(result.status.error_message().find("GRPC_ASR_QUEUE_TIMEOUT_SECONDS") !=
                std::string::npos,
            "the error names the knob");
    require(waited >= std::chrono::seconds(2) && waited < std::chrono::seconds(10),
            "the wait lasted about the queue timeout");
    holder.cancel();
    server->Shutdown();
}

// The model the suite loads is English-only. A request must not be able to
// get a transcript out of it that claims another language or a translation
// (see #36): what the model cannot do is INVALID_ARGUMENT before any media
// is read, and a request that names no language is transcribed as English,
// never "detected".
void verify_english_only_model(const std::shared_ptr<grpc::Channel>& channel,
                               const std::string& jfk) {
    for (const char* unnamed : {"", "auto"}) {
        asrv1::TranscribeOptions options = options_for("tiny.en");
        options.set_language(unnamed);
        StreamResult result = transcribe(channel, options, jfk);
        require(result.status.ok(), std::string("language \"") + unnamed +
                                        "\" transcribes: " + result.status.error_message());
        require(result.complete.language() == "en",
                "the trailer says English, got \"" + result.complete.language() + "\"");
        require(result.complete.languages_size() == 1 && result.complete.languages(0) == "en",
                "English is the only language seen");
        require(!result.finals.empty(), "segments arrive");
        for (const asrv1::Segment& segment : result.finals) {
            require(segment.language() == "en",
                    "every segment says English, got \"" + segment.language() + "\"");
        }
    }

    asrv1::TranscribeOptions german = options_for("tiny.en");
    german.set_language("de");
    StreamResult result = transcribe(channel, german, jfk);
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "German on an English-only model is INVALID_ARGUMENT, got " +
                std::to_string(result.status.error_code()) + " " +
                result.status.error_message());
    require(result.status.error_message().contains("tiny.en") &&
                result.status.error_message().contains("English-only"),
            "the status names the model and why: " + result.status.error_message());
    require(result.finals.empty() && !result.got_complete,
            "nothing is transcribed for a request the model cannot serve");

    asrv1::TranscribeOptions translate = options_for("tiny.en");
    translate.set_task(asrv1::TASK_TRANSLATE);
    result = transcribe(channel, translate, jfk);
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "translation on an English-only model is INVALID_ARGUMENT, got " +
                std::to_string(result.status.error_code()) + " " +
                result.status.error_message());

    asrv1::TranscribeOptions unknown = options_for("tiny.en");
    unknown.set_language("xx");
    result = transcribe(channel, unknown, jfk);
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.status.error_message().contains("xx"),
            "a language whisper does not know is INVALID_ARGUMENT: " +
                result.status.error_message());
}

// #41 F10: a wav decodes to the end of its data chunk, and the upload can
// still be going then (a trailing LIST chunk, a slow client). The Document
// was folded at that moment with a binary hash of 0, which reads as a hash.
// The fold now waits for the last byte, and the hash covers all of them.
void verify_document_hash_waits_for_upload(const std::shared_ptr<grpc::Channel>& channel,
                                           const std::string& jfk) {
    std::string tail = "LIST";
    const uint32_t tail_bytes = 4096;
    for (int shift = 0; shift < 32; shift += 8) {
        tail.push_back(static_cast<char>((tail_bytes >> shift) & 0xFF));
    }
    tail.append(tail_bytes, 'x');
    const std::string wav = jfk + tail;

    asrv1::TranscribeOptions options = options_for("tiny.en");
    options.set_emit_document(true);
    StreamResult whole = transcribe(channel, options, wav);
    require(whole.status.ok() && whole.documents == 1,
            "a wav with a trailing chunk transcribes: " + whole.status.error_message());
    require(whole.document.origin().binary_hash() == content_hash(wav),
            "the Document hash covers the trailing chunk too");

    // Now the trailing chunk is held back until the audio is done.
    StreamResult result;
    auto stub = asrv1::AsrService::NewStub(channel);
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(60));
    auto stream = stub->Transcribe(&context);
    asrv1::TranscribeRequest request;
    *request.mutable_options() = options;
    stream->Write(request);
    for (size_t offset = 0; offset < jfk.size(); offset += kChunk) {
        request.Clear();
        request.mutable_chunk()->set_data(jfk.substr(offset, std::min(kChunk, jfk.size() - offset)));
        require(stream->Write(request), "the audio part uploads");
    }
    size_t events_seen = 0;
    asrv1::TranscribeResponse response;
    while (result.finals.size() < whole.finals.size() && stream->Read(&response)) {
        consume_event(result, response, /*upload_done=*/false, events_seen++);
    }
    require(result.finals.size() == whole.finals.size(), "every final arrives before the tail");
    require(result.documents == 0, "no Document before the audio is done");
    // Nothing is left to decode. A server that does not wait for the rest
    // of the upload folds what it has within this pause.
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    request.Clear();
    request.mutable_chunk()->set_data(tail);
    stream->Write(request);
    stream->WritesDone();
    while (stream->Read(&response)) {
        consume_event(result, response, /*upload_done=*/true, events_seen++);
    }
    result.status = stream->Finish();
    require(result.status.ok(), "the held-back upload completes: " + result.status.error_message());
    require(result.documents == 1 && result.got_complete, "one Document, then the trailer");
    require(result.document.origin().binary_hash() == content_hash(wav),
            "the Document hash covers every uploaded byte, got " +
                std::to_string(result.document.origin().binary_hash()));
}

// The trailer's warning with this code, null when there is none. Fails when
// a code appears twice: per-channel runs decode the same media once per
// channel and must not repeat themselves.
const asrv1::DecodeWarning* warning_of(const StreamResult& result, asrv1::DecodeWarningCode code,
                                       const std::string& label) {
    const asrv1::DecodeWarning* found = nullptr;
    for (const asrv1::DecodeWarning& warning : result.complete.decode_warnings()) {
        require(warning.code() != asrv1::DECODE_WARNING_CODE_UNSPECIFIED,
                label + ": every decode warning carries a code");
        if (warning.code() == code) {
            require(found == nullptr, label + ": one decode warning per code");
            found = &warning;
        }
    }
    return found;
}

// #38: media cut short or corrupt in the middle used to come back as a
// shorter transcript with OK and nothing else. The readable part is still
// transcribed, and the trailer now says what was lost, in typed fields.
void verify_decode_warnings(const std::shared_ptr<grpc::Channel>& channel, const std::string& jfk,
                            const char* jfk_path) {
    const auto shorter = asrv1::DECODE_WARNING_CODE_SHORTER_THAN_DECLARED;
    const auto errors = asrv1::DECODE_WARNING_CODE_DECODER_ERRORS;
    auto require_shorter = [&](const StreamResult& result, const std::string& label,
                               uint64_t declared_low, uint64_t declared_high) {
        require(result.status.ok(), label + " still transcribes: " + result.status.error_message());
        require(result.got_complete, label + " ends with a trailer");
        const asrv1::DecodeWarning* warning = warning_of(result, shorter, label);
        require(warning != nullptr, label + " reports SHORTER_THAN_DECLARED");
        require(warning->declared_duration_ms() > declared_low &&
                    warning->declared_duration_ms() < declared_high,
                label + " states what the media declared, got " +
                    std::to_string(warning->declared_duration_ms()));
        require(warning->decoded_duration_ms() == result.complete.duration_ms(),
                label + " states what was decoded, got " +
                    std::to_string(warning->decoded_duration_ms()) + " against a trailer of " +
                    std::to_string(result.complete.duration_ms()));
        require(warning->decoded_duration_ms() + 1000 < warning->declared_duration_ms(),
                label + " decoded materially less than declared");
        require(!warning->message().empty(), label + " explains itself");
        require(warning->error_count() == 0, label + " counts no decoder errors in this warning");
    };

    {
        // The clean fixture: nothing to report.
        StreamResult result = transcribe(channel, options_for("tiny.en"), jfk);
        require(result.status.ok() && result.complete.decode_warnings_size() == 0,
                "a clean wav reports no decode warnings, got " +
                    std::to_string(result.complete.decode_warnings_size()));
    }
    {
        // The 11 s wav with its second half missing. The header still says
        // 11 s; whether the upload finished before the decoder opened used
        // to decide whether anyone could tell.
        asrv1::TranscribeOptions options = options_for("tiny.en");
        options.set_emit_document(true);
        StreamResult result = transcribe(channel, options, jfk.substr(0, jfk.size() / 2));
        require_shorter(result, "a cut wav", 10000, 12000);
        require(warning_of(result, errors, "a cut wav") == nullptr,
                "a cut wav has no decoder errors to report");
        require(!result.finals.empty(), "the readable half of a cut wav is transcribed");
        // The Document folded from a cut file says so itself: a consumer
        // that only keeps the Document must not take it for the whole talk.
        require(result.documents == 1 && result.document.warnings_size() == 1,
                "the cut wav's Document carries one warning, got " +
                    std::to_string(result.document.warnings_size()));
        const docv1::CollectorWarning& incomplete = result.document.warnings(0);
        require(incomplete.code() == docv1::WARNING_CODE_SOURCE_INPUT_INCOMPLETE &&
                    incomplete.source().collector() == "asr" && !incomplete.message().empty(),
                "typed as an incomplete source, from the asr collector");
        require(result.document.media().declared_duration_ms() >
                    result.document.media().duration_ms() + 1000.0,
                "and its typed durations show the gap: declared against decoded");
        require(incomplete.has_duration_kept_ms() && incomplete.has_duration_total_ms() &&
                    incomplete.duration_total_ms() > incomplete.duration_kept_ms() + 1000,
                "the warning itself states the cut: kept against total, in milliseconds");
    }
    {
        // Per channel: both channels read the same cut file, one warning.
        const std::string stereo = make_stereo_jfk_both_wav(jfk);
        asrv1::TranscribeOptions options = options_for("tiny.en");
        options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
        StreamResult result = transcribe(channel, options, stereo.substr(0, stereo.size() / 2));
        require_shorter(result, "a cut stereo wav per channel", 10000, 12000);
    }
    if (jfk_path == nullptr) {
        return;
    }
    const std::string source = jfk_path;
    {
        // flac states its length in its first block and decodes in process.
        const std::string flac = generate_media("-i " + source + " -c:a flac", ".flac");
        StreamResult clean = transcribe(channel, options_for("tiny.en"), flac);
        require(clean.status.ok() && clean.complete.decode_warnings_size() == 0,
                "a clean flac reports no decode warnings: " + clean.status.error_message());
        StreamResult result =
            transcribe(channel, options_for("tiny.en"), flac.substr(0, flac.size() / 2));
        require_shorter(result, "a cut flac", 10000, 12000);
    }
    const std::string webm = generate_media("-i " + source + " -c:a libopus", ".webm");
    {
        // Through the live pipe: ffmpeg says the file ended early and exits 0.
        asrv1::TranscribeOptions options = options_for("tiny.en");
        options.set_emit_document(true);
        StreamResult result = transcribe(channel, options, webm.substr(0, webm.size() * 6 / 10));
        require(result.status.ok(),
                "a cut webm still transcribes: " + result.status.error_message());
        const asrv1::DecodeWarning* warning = warning_of(result, errors, "a cut webm");
        require(warning != nullptr, "a cut webm reports DECODER_ERRORS");
        require(warning->error_count() >= 1, "a cut webm counts ffmpeg's error lines");
        require(!warning->message().empty() &&
                    warning->message().find(" @ 0x") == std::string::npos,
                "a cut webm carries ffmpeg's first error line: " + warning->message());
        require(warning->declared_duration_ms() == 0 && warning->decoded_duration_ms() == 0,
                "DECODER_ERRORS carries no durations");
        require(!result.finals.empty(), "the readable part of a cut webm is transcribed");
        require(result.documents == 1 && result.document.warnings_size() == 1,
                "the cut webm's Document carries one warning, got " +
                    std::to_string(result.document.warnings_size()));
        const docv1::CollectorWarning& malformed = result.document.warnings(0);
        require(malformed.code() == docv1::WARNING_CODE_SOURCE_STRUCTURE_MALFORMED &&
                    malformed.count() == warning->error_count() &&
                    malformed.source().collector() == "asr",
                "typed as a malformed source, counting the same error lines as the trailer");
    }
    {
        // Garbage over a fifth of the file, mid-stream.
        std::string corrupt = webm;
        for (size_t i = corrupt.size() / 2; i < corrupt.size() / 2 + corrupt.size() / 5; ++i) {
            corrupt[i] = static_cast<char>(0xA5 ^ (i * 31));
        }
        StreamResult result = transcribe(channel, options_for("tiny.en"), corrupt);
        require(result.status.ok(),
                "a webm with a corrupt middle still transcribes: " + result.status.error_message());
        const asrv1::DecodeWarning* warning = warning_of(result, errors, "a corrupt webm");
        require(warning != nullptr && warning->error_count() >= 1,
                "a webm with a corrupt middle reports DECODER_ERRORS");
    }
    {
        // A fast-start mp4 with its tail cut, probed (the per-channel path):
        // ffmpeg complains and the audio stream's stated 11 s is not met, so
        // both warnings are there, once each though two channels decoded.
        const std::string mp4 = generate_media(
            "-i " + source + " -ac 2 -c:a aac -movflags +faststart", ".mp4");
        asrv1::TranscribeOptions options = options_for("tiny.en");
        options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
        StreamResult result = transcribe(channel, options, mp4.substr(0, mp4.size() * 6 / 10));
        require_shorter(result, "a cut mp4", 10000, 12000);
        const asrv1::DecodeWarning* warning = warning_of(result, errors, "a cut mp4");
        require(warning != nullptr && warning->error_count() >= 1,
                "a cut mp4 reports DECODER_ERRORS too");
    }
}

void verify_error_matrix(const std::shared_ptr<grpc::Channel>& channel, asr::Config base_config,
                         asr::engine::ModelPool& pool) {
    StreamResult result =
        transcribe(channel, options_for("tiny.en"), make_truncated_mp3());
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "truncated mp3 is INVALID_ARGUMENT, got " + result.status.error_message());

    result = transcribe(channel, options_for("tiny.en"), "plain text, definitely not media");
    require(result.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "unknown container is UNIMPLEMENTED");

    if (have_ffmpeg()) {
        asrv1::TranscribeOptions ext_fallback = options_for("tiny.en");
        ext_fallback.set_filename("broken.wma");
        result = transcribe(channel, ext_fallback, "plain text, definitely not media");
        require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
                "routed extension fallback routes corrupt .wma to ffmpeg INVALID_ARGUMENT, got " +
                    result.status.error_message());
    }

    result = transcribe(channel, options_for("no-such-model"), make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "unknown model is INVALID_ARGUMENT");
    require(result.status.error_message().find("tiny.en") != std::string::npos,
            "the error names the loaded models");

    result = transcribe(channel, options_for("tiny.en"), make_wav(1.0, 440.0), 0,
                        /*skip_options=*/true);
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "missing options is INVALID_ARGUMENT");

    result = transcribe(channel, options_for("tiny.en"), "");
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "empty media is INVALID_ARGUMENT");

    // Local DecodingOptions validation (#14): beam_size > 8 and prompt > 1024 B
    // are rejected before any media is decoded.
    asrv1::TranscribeOptions bad_beam = options_for("tiny.en");
    bad_beam.mutable_decoding()->set_beam_size(64);
    result = transcribe(channel, bad_beam, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.finals.empty() && !result.got_media_info,
            "beam_size=64 is INVALID_ARGUMENT before decoding, got " +
                result.status.error_message());

    asrv1::TranscribeOptions long_prompt = options_for("tiny.en");
    long_prompt.mutable_decoding()->set_initial_prompt(std::string(1025, 'p'));
    result = transcribe(channel, long_prompt, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.finals.empty() && !result.got_media_info,
            "over-long initial_prompt is INVALID_ARGUMENT before decoding, got " +
                result.status.error_message());

    // Multi-channel cap (#15): 3 channels under default GRPC_ASR_MAX_CHANNELS=2
    // fails INVALID_ARGUMENT before MediaInfo or PCM decoding.
    asrv1::TranscribeOptions three_ch = options_for("tiny.en");
    three_ch.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
    result = transcribe(channel, three_ch, make_multichannel_wav(1.0, {440.0, 550.0, 660.0}));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.status.error_message().find("GRPC_ASR_MAX_CHANNELS=2") !=
                    std::string::npos &&
                result.finals.empty() && !result.got_media_info,
            "3-channel WAV under PER_CHANNEL is INVALID_ARGUMENT before decoding, got " +
                result.status.error_message());

    // Remote options (#19): malformed URL is INVALID_ARGUMENT; valid URL with no
    // allowlist is FAILED_PRECONDITION; unlisted host or loopback without an
    // explicit loopback pattern is PERMISSION_DENIED.
    asrv1::TranscribeOptions remote = options_for("");
    remote.mutable_remote()->set_url("file:///etc/passwd");
    result = transcribe(channel, remote, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.status.error_message().find("RemoteTranscriptionOptions.url") !=
                    std::string::npos,
            "a file:// remote url is INVALID_ARGUMENT, got " + result.status.error_message());
    remote.mutable_remote()->set_url("http://localhost:8000/v1/audio/transcriptions");
    result = transcribe(channel, remote, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION &&
                result.status.error_message().find("GRPC_ASR_REMOTE_ALLOWED_HOSTS") !=
                    std::string::npos,
            "remote with no allowlist is FAILED_PRECONDITION, got " +
                result.status.error_message());
    require(result.finals.empty() && !result.got_media_info,
            "disabled remote options never run the local pool");

    {
        asr::Config strict_cfg = base_config;
        strict_cfg.remote_allowed_hosts = {"allowed.example:8443"};
        asr::engine::AudioModels strict_svc_audio(strict_cfg, pool);
        asr::AsrServiceImpl strict_svc(strict_cfg, pool, strict_svc_audio);
        int strict_port = 0;
        grpc::ServerBuilder sb;
        sb.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &strict_port);
        sb.RegisterService(&strict_svc);
        auto strict_srv = sb.BuildAndStart();
        require(strict_srv != nullptr, "strict remote allowlist server started");
        auto strict_ch = grpc::CreateChannel("127.0.0.1:" + std::to_string(strict_port),
                                             grpc::InsecureChannelCredentials());

        remote.mutable_remote()->set_url("https://other.example:8443/v1/audio/transcriptions");
        result = transcribe(strict_ch, remote, make_wav(1.0, 440.0));
        require(result.status.error_code() == grpc::StatusCode::PERMISSION_DENIED,
                "unlisted remote host is PERMISSION_DENIED, got " +
                    result.status.error_message());
        strict_srv->Shutdown();
    }

    {
        asr::Config wildcard_cfg = base_config;
        wildcard_cfg.remote_allowed_hosts = {"*"};
        asr::engine::AudioModels wildcard_svc_audio(wildcard_cfg, pool);
        asr::AsrServiceImpl wildcard_svc(wildcard_cfg, pool, wildcard_svc_audio);
        int wildcard_port = 0;
        grpc::ServerBuilder wb;
        wb.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &wildcard_port);
        wb.RegisterService(&wildcard_svc);
        auto wildcard_srv = wb.BuildAndStart();
        require(wildcard_srv != nullptr, "wildcard remote allowlist server started");
        auto wildcard_ch = grpc::CreateChannel("127.0.0.1:" + std::to_string(wildcard_port),
                                               grpc::InsecureChannelCredentials());

        auto stub = asrv1::AsrService::NewStub(wildcard_ch);
        grpc::ClientContext info_ctx;
        asrv1::GetServiceInfoRequest info_req;
        asrv1::GetServiceInfoResponse info_resp;
        require(stub->GetServiceInfo(&info_ctx, info_req, &info_resp).ok() &&
                    info_resp.remote_enabled(),
                "GetServiceInfo reports remote_enabled=true when allowlist is set");

        remote.mutable_remote()->set_url("http://127.0.0.1:8000/v1/audio/transcriptions");
        result = transcribe(wildcard_ch, remote, make_wav(1.0, 440.0));
        require(result.status.error_code() == grpc::StatusCode::PERMISSION_DENIED,
                "loopback remote URL under wildcard without explicit loopback pattern is "
                "PERMISSION_DENIED, got " +
                    result.status.error_message());
        wildcard_srv->Shutdown();
    }

    // Docling-slim engine / model_type: unsupported arms are UNIMPLEMENTED
    // before any media is decoded; a whisper.cpp-servable preset fills model.
    asrv1::TranscribeOptions conflicting = options_for("tiny.en");
    conflicting.set_engine(asrv1::ASR_ENGINE_KIND_WHISPER_CPP);
    conflicting.mutable_remote()->set_url("https://example.invalid/transcriptions");
    result = transcribe(channel, conflicting, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.status.error_message().find("engine") != std::string::npos &&
                result.finals.empty() && !result.got_media_info,
            "conflicting remote engine rejected before decoding");

    asrv1::TranscribeOptions transformers = options_for("tiny.en");
    transformers.set_engine(asrv1::ASR_ENGINE_KIND_TRANSFORMERS);
    result = transcribe(channel, transformers, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::UNIMPLEMENTED &&
                result.status.error_message().find("TRANSFORMERS") != std::string::npos,
            "TRANSFORMERS engine is UNIMPLEMENTED, got " + result.status.error_message());

    asrv1::TranscribeOptions mlx = options_for("");
    mlx.set_model_type(asrv1::ASR_MODEL_TYPE_WHISPER_TINY_MLX);
    result = transcribe(channel, mlx, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::UNIMPLEMENTED &&
                result.status.error_message().find("model_type") != std::string::npos,
            "unmapped model_type is UNIMPLEMENTED, got " + result.status.error_message());

    asrv1::TranscribeOptions preset = options_for("");
    preset.set_model_type(asrv1::ASR_MODEL_TYPE_WHISPER_TINY);
    // This fixture loads tiny.en only; resolving the preset must name missing tiny.
    result = transcribe(channel, preset, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.status.error_message().find("model 'tiny' is not loaded") != std::string::npos,
            "whisper_tiny preset resolves to model tiny, got " + result.status.error_message());

    asrv1::TranscribeOptions bad_task_raw = options_for("tiny.en");
    bad_task_raw.set_task_raw("summarize");
    result = transcribe(channel, bad_task_raw, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.status.error_message().find("task_raw") != std::string::npos &&
                result.finals.empty() && !result.got_media_info,
            "unknown task_raw is INVALID_ARGUMENT before decoding, got " +
                result.status.error_message());

    asrv1::TranscribeOptions conflicting_task = options_for("tiny.en");
    conflicting_task.set_task(asrv1::TASK_TRANSCRIBE);
    conflicting_task.set_task_raw("translate");
    result = transcribe(channel, conflicting_task, make_wav(1.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                result.status.error_message().find("conflicts") != std::string::npos &&
                result.finals.empty() && !result.got_media_info,
            "conflicting task and task_raw is INVALID_ARGUMENT before decoding, got " +
                result.status.error_message());
}

void verify_window_stall_and_clamping(asr::Config config, asr::engine::ModelPool& pool,
                                      const std::string& jfk) {
    config.window_seconds = 60;
    config.min_window_seconds = 10;
    config.window_stall_ms = 250;
    asr::engine::AudioModels audio_models(config, pool);
    asr::AsrServiceImpl service(config, pool, audio_models);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "window clamping server started");
    auto ch =
        grpc::CreateChannel("127.0.0.1:" + std::to_string(port), grpc::InsecureChannelCredentials());

    // Client value above server max (60) is clamped, not rejected, and reported
    // on TranscriptComplete.window_seconds.
    asrv1::TranscribeOptions over = options_for("tiny.en");
    over.set_window_seconds(9999);
    StreamResult over_res = transcribe(ch, over, jfk);
    require(over_res.status.ok(), "over-max window_seconds clamped OK");
    require(over_res.complete.window_seconds() == 60,
            "TranscriptComplete reports clamped max window_seconds=60, got " +
                std::to_string(over_res.complete.window_seconds()));

    asrv1::TranscribeOptions under = options_for("tiny.en");
    under.set_window_seconds(2);
    StreamResult under_res = transcribe(ch, under, jfk);
    require(under_res.status.ok(), "under-min window_seconds clamped OK");
    require(under_res.complete.window_seconds() == 10,
            "TranscriptComplete reports clamped min window_seconds=10, got " +
                std::to_string(under_res.complete.window_seconds()));

    // Real-time paced upload (#13): stream ~22 s of 16 kHz mono WAV in 1 s
    // chunks with client window_seconds=10 and assert the first FinalSegment
    // arrives before 20 s of media has been uploaded.
    const std::string wav22 = concat_jfk_twice_wav(jfk);
    auto stub = asrv1::AsrService::NewStub(ch);
    grpc::ClientContext ctx;
    auto stream = stub->Transcribe(&ctx);

    asrv1::TranscribeOptions paced_opts = options_for("tiny.en");
    paced_opts.set_window_seconds(10);
    asrv1::TranscribeRequest req;
    *req.mutable_options() = paced_opts;
    require(stream->Write(req), "write paced options");

    std::atomic<bool> saw_first_final{false};
    StreamResult paced_res;
    std::thread reader([&] {
        asrv1::TranscribeResponse resp;
        size_t seen = 0;
        while (stream->Read(&resp)) {
            if (resp.has_final_segment()) {
                saw_first_final.store(true, std::memory_order_release);
            }
            consume_event(paced_res, resp, /*upload_done=*/true, seen++);
        }
    });

    // Send 44-byte WAV header, then 1 s chunks (32000 B at 16 kHz s16le) at
    // real-time 1 s/chunk pace until the first final segment arrives, then
    // flush the remaining bytes cleanly.
    constexpr size_t kOneSecondPcmBytes = 32000;
    req.Clear();
    req.mutable_chunk()->set_data(wav22.substr(0, 44));
    require(stream->Write(req), "write wav header");

    double uploaded_seconds_at_first_final = 999.0;
    size_t offset = 44;
    size_t seconds_sent = 0;
    while (offset < wav22.size()) {
        const size_t n = std::min(kOneSecondPcmBytes, wav22.size() - offset);
        req.Clear();
        req.mutable_chunk()->set_data(wav22.substr(offset, n));
        if (!stream->Write(req)) {
            break;
        }
        offset += n;
        seconds_sent++;

        if (saw_first_final.load(std::memory_order_acquire)) {
            if (uploaded_seconds_at_first_final > 900.0) {
                uploaded_seconds_at_first_final = static_cast<double>(seconds_sent);
            }
            continue;
        }
        // Real-time 1 s pacing in 25 ms slices so we notice the first final
        // immediately without unnecessary wall-clock delay.
        for (int slice = 0; slice < 40; ++slice) {
            if (saw_first_final.load(std::memory_order_acquire)) {
                uploaded_seconds_at_first_final = static_cast<double>(seconds_sent);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
    stream->WritesDone();
    reader.join();
    paced_res.status = stream->Finish();

    require(paced_res.status.ok(), "paced 22s upload OK: " + paced_res.status.error_message());
    require(saw_first_final.load() && uploaded_seconds_at_first_final < 20.0,
            "first FinalSegment arrived before 20 s uploaded, got at " +
                std::to_string(uploaded_seconds_at_first_final) + " s");
    require(paced_res.complete.window_seconds() == 10, "trailer reports window_seconds=10");
    require(lower(final_text(paced_res)).find("country") != std::string::npos,
            "paced transcript contains 'country'");
    server->Shutdown();
}

void verify_per_channel_stereo(const std::shared_ptr<grpc::Channel>& channel,
                               asr::Config base_config, const std::string& jfk) {
    const std::string stereo = make_stereo_jfk_ch0_wav(jfk);
    asrv1::TranscribeOptions options = options_for("tiny.en");
    options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
    options.set_task_raw("transcribe");
    options.set_emit_document(true);

    StreamResult result = transcribe(channel, options, stereo);
    require(result.status.ok(),
            "stereo PER_CHANNEL transcribes OK: " + result.status.error_message());
    require(result.media_info.channels() == 2, "MediaInfo reports 2 channels");
    require(result.complete.segment_count_by_channel_size() == 2,
            "TranscriptComplete reports segment_count_by_channel for both channels");

    size_t spoken_ch0 = 0;
    size_t spoken_ch1 = 0;
    for (const asrv1::Segment& seg : result.finals) {
        require(seg.channel() < 2, "every final segment under PER_CHANNEL has valid channel");
        bool has_word_char = false;
        for (unsigned char c : seg.text()) {
            if (std::isalnum(c)) {
                has_word_char = true;
                break;
            }
        }
        const bool is_spoken = has_word_char && seg.text().find('[') == std::string::npos;
        if (is_spoken) {
            if (seg.channel() == 0) {
                spoken_ch0++;
                require(seg.speaker_id() == "C1",
                        "channel 0 speech is attributed to speaker C1, got " + seg.speaker_id());
            } else {
                spoken_ch1++;
            }
        }
    }
    require(spoken_ch0 > 0, "channel 0 produced spoken segments");
    require(spoken_ch1 == 0, "silent channel 1 produced zero spoken segments");
    require(lower(final_text(result)).find("country") != std::string::npos,
            "stereo ch0 transcript contains 'country'");

    const std::vector<std::string> errors = asr::doc::document_integrity_errors(result.document);
    require(errors.empty(), "stereo Document integrity clean");
    require(result.document.media().speakers_size() == 1 &&
                result.document.media().speakers(0) == "C1",
            "Document registers only C1 when channel 1 did not speak, got " +
                std::to_string(result.document.media().speakers_size()) + " speaker(s)");

    // Dual-spoken-channel concurrency=2 determinism: both channel worker
    // threads run concurrently on distinct ModelPool states and fold into a
    // byte-identical Document with sorted ["C1", "C2"] speakers.
    base_config.concurrency = 2;
    base_config.threads = 2;
    // The Metal backend checks every graph's placement in the warmup pass and
    // refuses to start without it, so the dual pool keeps the warmup there.
    base_config.warmup = base_config.backend == "metal";
    asr::engine::ModelPool dual_pool(base_config);
    asr::engine::AudioModels dual_svc_audio(base_config, dual_pool);
    asr::AsrServiceImpl dual_svc(base_config, dual_pool, dual_svc_audio);
    int dual_port = 0;
    grpc::ServerBuilder sb;
    sb.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &dual_port);
    sb.RegisterService(&dual_svc);
    auto dual_srv = sb.BuildAndStart();
    require(dual_srv != nullptr, "dual-channel concurrency=2 server started");
    auto dual_ch = grpc::CreateChannel("127.0.0.1:" + std::to_string(dual_port),
                                       grpc::InsecureChannelCredentials());

    const std::string both_wav = make_stereo_jfk_both_wav(jfk);
    const StreamResult run1 = transcribe(dual_ch, options, both_wav);
    const StreamResult run2 = transcribe(dual_ch, options, both_wav);
    dual_srv->Shutdown();

    require(run1.status.ok() && run2.status.ok(),
            "dual-spoken stereo PER_CHANNEL runs completed OK");
    require(asr::doc::document_integrity_errors(run1.document).empty(),
            "dual-spoken stereo Document integrity clean");
    require(run1.document.media().speakers_size() == 2 &&
                run1.document.media().speakers(0) == "C1" &&
                run1.document.media().speakers(1) == "C2",
            "dual-spoken stereo Document registers canonical [C1, C2] speakers");
    auto deterministic_bytes = [](const google::protobuf::MessageLite& msg) {
        std::string out;
        {
            google::protobuf::io::StringOutputStream sink(&out);
            google::protobuf::io::CodedOutputStream coded(&sink);
            coded.SetSerializationDeterministic(true);
            require(msg.SerializeToCodedStream(&coded) && !coded.HadError(),
                    "deterministic protobuf serialization succeeded");
        }
        return out;
    };
    require(google::protobuf::util::MessageDifferencer::Equals(run1.document, run2.document),
            "concurrent PER_CHANNEL Document fold equals across runs");
    require(deterministic_bytes(run1.document) == deterministic_bytes(run2.document),
            "concurrent PER_CHANNEL Document fold is byte-identical across runs");
}

void verify_byte_cap(asr::Config config, asr::engine::ModelPool& pool) {
    // A dedicated server whose cap is smaller than the upload.
    config.max_media_bytes = 4096;
    asr::engine::AudioModels audio_models(config, pool);
    asr::AsrServiceImpl service(config, pool, audio_models);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "cap server started");
    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                       grpc::InsecureChannelCredentials());
    StreamResult result = transcribe(channel, options_for("tiny.en"), make_wav(4.0, 440.0));
    require(result.status.error_code() == grpc::StatusCode::RESOURCE_EXHAUSTED,
            "over-cap media is RESOURCE_EXHAUSTED");
    server->Shutdown();
}

void verify_video(const std::shared_ptr<grpc::Channel>& channel, const std::string& jfk_path) {
    // testsrc2 video muxed with the spoken fixture audio, generated at
    // test time.
    std::string media = generate_media(
        "-f lavfi -i testsrc2=duration=11:size=320x240:rate=10 -i " + jfk_path +
            " -shortest -pix_fmt yuv420p", ".mp4");

    asrv1::TranscribeOptions options = options_for("tiny.en");
    options.set_emit_keyframes(true);
    options.set_keyframe_interval_seconds(2);
    options.set_emit_document(true);
    StreamResult result = transcribe(channel, options, media);
    require(result.status.ok(), "video transcribes OK: " + result.status.error_message());
    require(result.got_media_info && result.media_info.has_video(), "MediaInfo reports video");
    require(lower(final_text(result)).find("country") != std::string::npos,
            "video audio track transcribed");
    require(result.keyframes >= 4 && result.keyframes <= 7,
            "keyframes match the 2s interval over 11s, got " +
                std::to_string(result.keyframes));
    require(result.complete.keyframe_count() == result.keyframes,
            "trailer counts the keyframes");
    for (const asrv1::Keyframe& frame : result.keyframe_samples) {
        require(frame.width() == 320 && frame.height() == 240, "keyframe dimensions");
        require(frame.png().starts_with("\x89PNG"), "keyframe is a PNG");
    }

    // #20: Document.body.children must be ordered by media time (prov[0].time.start_ms)
    // across interleaved keyframes and text segments, with integrity preserved.
    require(result.documents == 1, "video emitted folded Document");
    const std::vector<std::string> doc_errors =
        asr::doc::document_integrity_errors(result.document);
    require(doc_errors.empty(),
            "video Document integrity: " + (doc_errors.empty() ? "" : doc_errors.front()));
    double prev_start_ms = -1.0;
    size_t seen_texts = 0;
    size_t seen_pictures = 0;
    for (const auto& child : result.document.body().children()) {
        const std::string& ref = child.ref();
        double child_start_ms = 0.0;
        if (ref.starts_with("#/texts/")) {
            const int idx = std::stoi(ref.substr(8));
            child_start_ms = result.document.texts(idx).text().base().prov(0).time().start_ms();
            seen_texts++;
        } else if (ref.starts_with("#/pictures/")) {
            const int idx = std::stoi(ref.substr(11));
            child_start_ms = result.document.pictures(idx).prov(0).time().start_ms();
            seen_pictures++;
        } else {
            require(false, "unexpected body child ref: " + ref);
        }
        require(child_start_ms >= prev_start_ms,
                "video Document body children non-decreasing in start_ms: " +
                    std::to_string(child_start_ms) + " < " + std::to_string(prev_start_ms));
        prev_start_ms = child_start_ms;
    }
    require(seen_texts > 0 && seen_pictures == result.keyframes,
            "video Document body contains all text and picture items");

    // Same media without opting in: zero keyframes.
    StreamResult quiet = transcribe(channel, options_for("tiny.en"), media);
    require(quiet.status.ok(), "video without keyframes OK");
    require(quiet.keyframes == 0 && quiet.complete.keyframe_count() == 0,
            "no keyframes without opt-in");

    std::string video_only = generate_media(
        "-f lavfi -i testsrc2=duration=3:size=320x240:rate=10 -an -pix_fmt yuv420p", ".mp4");
    StreamResult no_audio = transcribe(channel, options_for("tiny.en"), video_only);
    require(no_audio.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "video without an audio track is INVALID_ARGUMENT");
}

#ifdef GRPC_ASR_TEST_NATIVE_DEMUX
void verify_native_duration_cap(asr::Config config, asr::engine::ModelPool& pool) {
    config.max_duration_seconds = 3;
    asr::engine::AudioModels audio_models(config, pool);
    asr::AsrServiceImpl service(config, pool, audio_models);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "duration cap server started");
    auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                       grpc::InsecureChannelCredentials());
    for (int origin : {10, -1}) for (bool absolute : {false, true}) {
        const auto bytes = unknown_duration_fixture(origin, absolute);
        verify_unknown_duration_fixture(bytes, origin, absolute);
        auto options = options_for("tiny.en");
        options.set_emit_keyframes(true); // require full container admission before decode
        const auto result = transcribe(channel, options, bytes);
        require(result.status.error_code() == grpc::StatusCode::RESOURCE_EXHAUSTED,
                "known 3500ms endpoint exceeds 3000ms cap despite unknown total; status=" +
                std::to_string(result.status.error_code()) + " " + result.status.error_message());
        require(!result.got_media_info && !result.got_complete && result.finals.empty(),
                "duration lower bound rejected before transcription events");
        std::println("duration_cap_rpc PASS origin={} absolute_metadata={} endpoint_ms=3500 cap_ms=3000 RESOURCE_EXHAUSTED", origin, absolute);
    }
    server->Shutdown();
}

void verify_native_media_timeline(const std::shared_ptr<grpc::Channel>& channel,
                                  const std::string& jfk_path) {
    // Quote the authored sample path; fixture generation is test-only.
    std::string quoted = "'";
    for (char c : jfk_path) quoted += c == '\'' ? "'\\''" : std::string(1, c);
    quoted += "'";
    // Identical trailing PCM padding keeps predicted word endpoints within
    // the authored media, without relaxing exact reference comparisons.
    uint64_t base_duration = 0;
    for (int delay_ms : {0, 500}) {
        const auto reference = generate_media("-threads 1 -i " + quoted +
            " -af adelay=" + std::to_string(delay_ms) +
            ":all=1,apad=pad_dur=2 -ar 16000 -ac 1 -c:a pcm_s16le", ".wav");
        auto options = options_for("tiny.en");
        options.set_word_timestamps(true);
        const auto expected = transcribe(channel, options, reference);
        require(expected.status.ok() && expected.got_complete && expected.complete_last,
                "timeline reference RPC completes");
        require(lower(final_text(expected)).find("country") != std::string::npos,
                "timeline reference contains known JFK speech");
        if (delay_ms == 0) base_duration = expected.complete.duration_ms();
        require(base_duration > 12000 && base_duration < 14000 &&
                expected.complete.duration_ms() == base_duration + delay_ms,
                "reference duration counts exactly the authored audio delay");

        const auto shifted = generate_media(
            "-threads 1 -f lavfi -i testsrc2=duration=15:size=64x48:rate=4 -i " + quoted +
            " -map 0:v -map 1:a -af apad=pad_dur=2,asetpts=PTS+" + std::to_string(delay_ms) +
            "/1000/TB -c:v mpeg4 -threads:v 1 -fps_mode passthrough"
            " -c:a pcm_s16le -ar 16000 -ac 1 -shortest"
            " -output_ts_offset 10 -avoid_negative_ts disabled", ".mkv");
        options.set_emit_keyframes(true);
        options.set_keyframe_interval_seconds(2);
        const auto actual = transcribe(channel, options, shifted);
        require(actual.status.ok(), "shifted timeline RPC status: " + actual.status.error_message());
        require(actual.got_media_info && actual.media_info_first && actual.media_info.has_video() &&
                actual.got_complete && actual.complete_last, "timeline RPC event order and trailer");
        require(actual.media_info.duration_ms() == expected.complete.duration_ms(),
                "MediaInfo duration excludes the absolute container origin: got " +
                    std::to_string(actual.media_info.duration_ms()));
        require(actual.complete.duration_ms() == expected.complete.duration_ms(),
                "shifted container duration equals padded PCM reference");
        require(final_text(actual) == final_text(expected) && actual.finals.size() == expected.finals.size(),
                "shifted container produces the reference transcript");
        for (size_t i = 0; i < expected.finals.size(); ++i) {
            const auto& a = actual.finals[i]; const auto& e = expected.finals[i];
            require(a.index() == e.index() && a.start_ms() == e.start_ms() && a.end_ms() == e.end_ms(),
                    "shifted transcript segment times equal the media-relative reference");
            require(a.end_ms() <= actual.complete.duration_ms() && a.words_size() == e.words_size(),
                    "transcript bounds: end_ms=" + std::to_string(a.end_ms()) + " duration_ms=" + std::to_string(actual.complete.duration_ms()) + " words=" + std::to_string(a.words_size()) + " reference_words=" + std::to_string(e.words_size()));
            for (int w = 0; w < a.words_size(); ++w) {
                require(a.words(w).text() == e.words(w).text() &&
                        a.words(w).start_ms() == e.words(w).start_ms() &&
                        a.words(w).end_ms() == e.words(w).end_ms(),
                        "word timestamps preserve the authored audio delay");
            }
        }
        const std::vector<uint64_t> expected_frames{0, 2000, 4000, 6000, 8000, 10000, 12000};
        require(actual.keyframe_times == expected_frames, "keyframes start at media zero, not container PTS 10000");
        require(actual.keyframe_times.back() < actual.complete.duration_ms() &&
                actual.complete.keyframe_count() == expected_frames.size() &&
                actual.complete.segment_count() == actual.finals.size(), "timeline trailer counts and time bounds");
        std::println("native_timeline_rpc PASS origin_ms=10000 audio_delay_ms={} duration_ms={} first_segment_ms={} keyframes={} text={}",
                     delay_ms, actual.complete.duration_ms(), actual.finals.front().start_ms(),
                     actual.keyframes, final_text(actual));
    }
    // Container duration can outlast PCM duration. All stills must precede
    // Complete, but a still need not be bounded by the PCM trailer duration.
    const auto extended_video = generate_media(
        "-threads 1 -f lavfi -i testsrc2=duration=3:size=64x48:rate=4"
        " -f lavfi -i sine=frequency=440:sample_rate=16000:duration=2"
        " -map 0:v -map 1:a -vf setpts=PTS+0.5/TB"
        " -c:v mpeg4 -threads:v 1 -fps_mode passthrough -c:a pcm_s16le"
        " -output_ts_offset 10 -avoid_negative_ts disabled", ".mkv");
    auto options = options_for("tiny.en");
    options.set_emit_keyframes(true);
    options.set_keyframe_interval_seconds(1);
    const auto result = transcribe(channel, options, extended_video);
    require(result.status.ok() && result.media_info_first && result.got_complete && result.complete_last,
            "video extending beyond audio emits every keyframe before Complete");
    require(result.media_info.duration_ms() == 3500 && result.complete.duration_ms() == 2000,
            "container duration and PCM trailer duration retain distinct meanings");
    require(result.keyframe_times == std::vector<uint64_t>{500, 1500, 2500} &&
            result.complete.keyframe_count() == 3, "extended video preserves its 500ms offset and all stills");
    std::println("native_timeline_rpc PASS extended_video media_duration_ms={} pcm_duration_ms={} keyframes=500,1500,2500 complete_last={}",
                 result.media_info.duration_ms(), result.complete.duration_ms(), result.complete_last);
}
#endif

void verify_pipe_streaming_and_mp4_layouts(const std::shared_ptr<grpc::Channel>& channel,
                                           const std::string& jfk_path) {
    // #11: Loop the 11 s spoken fixture twice (~22 s > 10 s window) into ogg,
    // webm, and fast-start mp4; hold back the final 4 KiB until a FinalSegment
    // arrives, proving ffmpeg demuxes from pipe:0 while the upload is in flight.
    struct PipeCase {
        const char* label;
        std::string args;
        const char* suffix;
        asr::media::MediaFamily family;
        const char* expected_codec;
    };
    const std::vector<PipeCase> pipe_cases = {
        {"ogg", "-stream_loop 1 -i " + jfk_path + " -c:a libopus", ".ogg",
         asr::media::MediaFamily::kOgg, "opus"},
        {"webm", "-stream_loop 1 -i " + jfk_path + " -c:a libopus", ".webm",
         asr::media::MediaFamily::kMkv, "opus"},
        {"faststart-mp4", "-stream_loop 1 -i " + jfk_path + " -c:a aac -movflags +faststart",
         ".mp4", asr::media::MediaFamily::kMp4, "aac"},
    };
    for (const PipeCase& c : pipe_cases) {
        const std::string bytes = generate_media(c.args, c.suffix);
        const asr::media::StreamLayout layout = asr::media::sniff_stream_layout(
            c.family, reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(),
            /*stream_complete=*/true);
        require(layout == asr::media::StreamLayout::kPipeable,
                std::string(c.label) + " classified as kPipeable");

        asrv1::TranscribeOptions opts = options_for("tiny.en");
        opts.set_emit_document(true);
        StreamResult res = transcribe(channel, opts, bytes, /*hold_back=*/4096);
        require(res.final_before_upload_done,
                std::string(c.label) + " emitted a FinalSegment before upload finished");
        require(res.status.ok(),
                std::string(c.label) + " live pipe stream completed OK: " +
                    res.status.error_message());
        require(res.complete.decode_warnings_size() == 0,
                std::string(c.label) + " is whole and reports no decode warnings");
        require(res.media_info.audio_codec() == c.expected_codec,
                std::string(c.label) + " MediaInfo.audio_codec expected " + c.expected_codec +
                    ", got '" + res.media_info.audio_codec() + "'");
        require(res.document.media().codec() == c.expected_codec,
                std::string(c.label) + " Document.media.codec expected " + c.expected_codec +
                    ", got '" + res.document.media().codec() + "'");
        // The live path never probes, and says so instead of reporting 0 Hz,
        // 0 channels and no video as facts (#37).
        require(res.media_info.probe_state() == asrv1::MEDIA_PROBE_STATE_NOT_PROBED,
                std::string(c.label) + " MediaInfo says the media was not probed");
        require(!res.document.media().has_sample_rate_hz() &&
                    !res.document.media().has_channels() &&
                    !res.document.media().has_has_video(),
                std::string(c.label) + " Document carries no made-up stream facts");
        require(res.document.body().meta().custom_fields().empty(),
                std::string(c.label) + " Document keeps no media fact in custom fields");
        require(lower(final_text(res)).find("country") != std::string::npos,
                std::string(c.label) + " transcript contains 'country'");
    }

    // Trailing-moov mp4 (default muxer order: mdat before moov) still
    // transcribes cleanly through the seekable memfd path and reports the
    // identical "aac" audio codec as fast-start mp4.
    const std::string trailing_mp4 = generate_media("-i " + jfk_path + " -c:a aac", ".mp4");
    const asr::media::StreamLayout trailing_layout = asr::media::sniff_stream_layout(
        asr::media::MediaFamily::kMp4, reinterpret_cast<const uint8_t*>(trailing_mp4.data()),
        trailing_mp4.size(), /*stream_complete=*/true);
    require(trailing_layout == asr::media::StreamLayout::kSeekableMemfd,
            "default mp4 fixture has trailing moov (kSeekableMemfd)");
    StreamResult trailing_res = transcribe(channel, options_for("tiny.en"), trailing_mp4);
    require(trailing_res.status.ok(),
            "trailing-moov mp4 transcribes OK: " + trailing_res.status.error_message());
    require(trailing_res.complete.decode_warnings_size() == 0,
            "a whole probed mp4 decodes what its audio track states: no decode warnings");
    require(trailing_res.media_info.audio_codec() == "aac",
            "trailing-moov mp4 MediaInfo.audio_codec matches fast-start ('aac')");
    require(trailing_res.media_info.probe_state() == asrv1::MEDIA_PROBE_STATE_PROBED &&
                trailing_res.media_info.sample_rate_hz() > 0 &&
                trailing_res.media_info.channels() > 0,
            "the same audio through ffprobe is probed and reports its real rate and channels");

    // A video sent without keyframes takes the live path too. It must not
    // be reported as having no video: it was simply never looked at.
    const std::string video_webm = generate_media(
        "-f lavfi -i testsrc2=duration=11:size=160x120:rate=5 -i " + jfk_path +
            " -shortest -c:v mpeg4 -c:a aac",
        ".mkv");
    require(asr::media::sniff_stream_layout(
                asr::media::MediaFamily::kMkv,
                reinterpret_cast<const uint8_t*>(video_webm.data()), video_webm.size(),
                /*stream_complete=*/true) == asr::media::StreamLayout::kPipeable,
            "the mkv video fixture is pipeable");
    asrv1::TranscribeOptions video_opts = options_for("tiny.en");
    video_opts.set_emit_document(true);
    StreamResult video_res = transcribe(channel, video_opts, video_webm);
    require(video_res.status.ok(), "mkv video without keyframes transcribes OK: " +
                                       video_res.status.error_message());
    require(video_res.media_info.probe_state() == asrv1::MEDIA_PROBE_STATE_NOT_PROBED,
            "a video on the live path is marked not probed, not as having no video");
    require(!video_res.document.media().has_has_video(),
            "and its Document does not say has_video: false");
    require(lower(final_text(trailing_res)).find("country") != std::string::npos,
            "trailing-moov mp4 transcript contains 'country'");
}

void verify_new_container_families(const std::shared_ptr<grpc::Channel>& channel,
                                   const std::string& jfk_path) {
    // #12: Author jfk in each newly supported container family and transcribe
    // end-to-end against the configured ffmpeg.
    struct ContainerCase {
        const char* label;
        std::string bytes;
        asrv1::ContainerFamily expected_container;
        const char* filename;
    };
    std::vector<ContainerCase> cases;
    cases.push_back({"avi-mp3", generate_media("-i " + jfk_path + " -c:a libmp3lame", ".avi"),
                     asrv1::CONTAINER_FAMILY_AVI, "clip.avi"});
    const std::string asf_wma = generate_media("-i " + jfk_path + " -c:a wmav2", ".asf");
    cases.push_back({"asf-wmav2", asf_wma, asrv1::CONTAINER_FAMILY_ASF, "clip.wma"});
    cases.push_back({"mpegps-mp2", generate_media("-i " + jfk_path + " -c:a mp2", ".mpg"),
                     asrv1::CONTAINER_FAMILY_MPEG_PS, "clip.mpg"});
    cases.push_back({"mpegts-aac", generate_media("-i " + jfk_path + " -c:a aac", ".ts"),
                     asrv1::CONTAINER_FAMILY_MPEG_TS, "clip.ts"});
    cases.push_back(
        {"adts-aac", generate_media("-i " + jfk_path + " -c:a aac -f adts", ".aac"),
         asrv1::CONTAINER_FAMILY_ADTS_AAC, "clip.aac"});

    // Resample jfk to 8 kHz mono s16le and encode AMR-NB in memory.
    const std::string raw_8k =
        generate_media("-i " + jfk_path + " -ac 1 -ar 8000 -f s16le", ".pcm");
    std::vector<int16_t> pcm_8k(raw_8k.size() / sizeof(int16_t));
    std::memcpy(pcm_8k.data(), raw_8k.data(), pcm_8k.size() * sizeof(int16_t));
    cases.push_back({"amr-nb", encode_amr_nb_8k(pcm_8k), asrv1::CONTAINER_FAMILY_AMR, "clip.amr"});

    for (const ContainerCase& c : cases) {
        asrv1::TranscribeOptions opts = options_for("tiny.en");
        opts.set_filename(c.filename);
        opts.set_emit_document(true);
        StreamResult res = transcribe(channel, opts, c.bytes);
        require(res.status.ok(),
                std::string(c.label) + " transcribes OK: " + res.status.error_message());
        require(res.media_info.container() == c.expected_container,
                std::string(c.label) + " reports expected MediaInfo.container");
        // Whole files of every family: a duration ffprobe measured or
        // estimated must never be held against the decode (#38).
        require(res.complete.decode_warnings_size() == 0,
                std::string(c.label) + " is whole and reports no decode warnings, got: " +
                    (res.complete.decode_warnings_size() == 0
                         ? std::string()
                         : res.complete.decode_warnings(0).message()));
        require(lower(final_text(res)).find("country") != std::string::npos,
                std::string(c.label) + " transcript contains 'country', got: " +
                    final_text(res));
        require(asr::doc::document_integrity_errors(res.document).empty(),
                std::string(c.label) + " folded Document passes integrity check");
    }
}

void verify_ogg(const std::shared_ptr<grpc::Channel>& channel, const std::string& jfk_path) {
    // Ogg was sniffed as in-process audio, but miniaudio decodes neither
    // Vorbis nor Opus here, so every .ogg/.opus upload failed
    // INVALID_ARGUMENT "cannot decode media". ffmpeg decodes both.
    for (const char* codec : {"libopus", "libvorbis"}) {
        const std::string ogg =
            generate_media("-i " + jfk_path + " -c:a " + std::string(codec), ".ogg");
        asrv1::TranscribeOptions options = options_for("tiny.en");
        options.set_emit_document(true);
        StreamResult result = transcribe(channel, options, ogg);
        const std::string expected = std::string(codec).substr(3);  // opus, vorbis
        require(result.status.ok(),
                expected + " in ogg transcribes OK: " + result.status.error_message());
        require(result.media_info.audio_codec() == expected && !result.media_info.has_video(),
                "MediaInfo names the " + expected + " codec, got " +
                    result.media_info.audio_codec());
        require(lower(final_text(result)).find("country") != std::string::npos,
                expected + " transcript contains 'country', got: " + final_text(result));
        require(result.document.origin().mimetype() == "audio/ogg",
                "the document origin keeps the sniffed ogg mimetype");
    }
}

void verify_cancel_video(const std::shared_ptr<grpc::Channel>& channel,
                         const asr::AsrServiceImpl& service, const std::string& jfk_path,
                         const std::string& jfk) {
    // Five minutes of the spoken fixture, looped under a moving picture, so
    // both ffmpeg children are still busy when the client cancels. That
    // path used to throw from the audio child's exit status past a running
    // keyframe thread: std::terminate, and every stream on the server gone.
    std::string media = generate_media(
        "-f lavfi -i testsrc2=duration=300:size=160x120:rate=5 -stream_loop -1 -i " +
            jfk_path + " -t 300 -pix_fmt yuv420p",
        ".mp4");
    asrv1::TranscribeOptions options = options_for("tiny.en");
    options.set_emit_keyframes(true);
    options.set_keyframe_interval_seconds(1);

    const long finished = handlers_finished(service);
    grpc::Status status = transcribe_and_cancel(
        channel, options, media,
        [](const asrv1::TranscribeResponse& response) { return response.has_final_segment(); });
    require(status.error_code() == grpc::StatusCode::CANCELLED,
            "the client sees its own cancel, got " + status.error_message());
    require(eventually([&] { return handlers_finished(service) > finished; },
                       std::chrono::seconds(30)),
            "the cancelled video stream ends long before its five minutes are transcribed");

    // The single model state came back: the next stream runs normally.
    StreamResult next = transcribe(channel, options_for("tiny.en"), jfk);
    require(next.status.ok() && lower(final_text(next)).find("country") != std::string::npos,
            "the server serves the next stream after the cancel: " + next.status.error_message());
}

// Whether `device` is where an audio model must load on the backend under
// test: the CPU device, or under GRPC_ASR_TEST_BACKEND=metal the Metal one.
bool on_tested_device(const asr::Config& config, const std::string& device) {
    return config.backend == "metal" ? device.starts_with("MTL") : device == "CPU";
}

// Sound event tags on the Transcribe stream (TranscribeOptions.audio_events).
//
// The refusals need no audio model: a server that loaded none says so, and
// AudioModels refuses ids it does not know and files that are not the
// pinned ones. The tagging cases run the published ced-tiny, which
// scripts/fetch-audio-models.sh puts under <models_dir>/audio/ced-tiny;
// they are skipped when it is absent, or fail under
// GRPC_ASR_TEST_REQUIRE_MODELS. Returns false when they did not run.
bool verify_audio_events(const std::shared_ptr<grpc::Channel>& channel, asr::Config config,
                         asr::engine::ModelPool& pool, const std::string& jfk,
                         uint16_t metrics_port) {
    // The suite's main server loaded no audio model.
    asrv1::TranscribeOptions tagged = options_for("tiny.en");
    tagged.mutable_audio_events();
    StreamResult result = transcribe(channel, tagged, jfk);
    require(result.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION &&
                result.status.error_message().find("GRPC_ASR_AUDIO_EVENT_MODELS") !=
                    std::string::npos,
            "audio_events on a server without an audio model is FAILED_PRECONDITION, got " +
                result.status.error_message());
    require(result.finals.empty() && result.audio_events.empty() && !result.got_complete,
            "a refused request for tags is not answered with a transcript");
    {
        asrv1::TranscribeOptions remote = tagged;
        remote.mutable_remote()->set_url("http://localhost:8000/v1/audio/transcriptions");
        result = transcribe(channel, remote, jfk);
        require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    result.status.error_message().find("remote") != std::string::npos,
                "audio_events with remote is INVALID_ARGUMENT, got " +
                    result.status.error_message());
    }
    {
        auto stub = asrv1::AsrService::NewStub(channel);
        grpc::ClientContext context;
        asrv1::GetServiceInfoResponse info;
        require(stub->GetServiceInfo(&context, {}, &info).ok() && info.audio_models_size() == 0,
                "a server without audio models reports none");
    }

    // Startup refusals. Each is a server that does not start.
    const auto startup_error = [&](const asr::Config& bad) {
        try {
            asr::engine::AudioModels models(bad, pool);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-audio-events-" + std::to_string(::getpid()));
    std::filesystem::create_directories(work / "audio" / "ced-tiny");
    asr::Config bad = config;
    bad.models_dir = work.string();
    bad.audio_event_models = {"ced-huge"};
    std::string message = startup_error(bad);
    require(message.find("'ced-huge' is not an audio event model") != std::string::npos &&
                message.find("ced-tiny") != std::string::npos,
            "an unknown audio model id stops startup and lists the known ids: " + message);
    bad.audio_event_models = {"ced-tiny"};
    message = startup_error(bad);
    require(message.find("has no file at") != std::string::npos &&
                message.find("scripts/fetch-audio-models.sh ced-tiny") != std::string::npos &&
                message.find("Apache-2.0") != std::string::npos,
            "missing weights stop startup and name the download script and licence: " + message);
    {
        // A file by the right name that is not the pinned one.
        std::ofstream(work / "audio" / "ced-tiny" / "model.safetensors") << "not the weights";
        std::ofstream(work / "audio" / "ced-tiny" / "config.json") << "{}";
    }
    message = startup_error(bad);
    std::filesystem::remove_all(work);
    require(message.find("is not the file this build pins") != std::string::npos,
            "weights that are not the pinned bytes stop startup: " + message);

    const asr::engine::AudioModelCatalogEntry* pin = asr::engine::find_audio_model("ced-tiny");
    require(pin != nullptr, "ced-tiny is in the catalogue");
    const std::string model_dir = asr::engine::audio_model_dir(config.models_dir, "ced-tiny");
    if (!std::filesystem::exists(model_dir + "/model.safetensors")) {
        return false;
    }

    config.audio_event_models = {"ced-tiny"};
    asr::engine::AudioModels audio_models(config, pool);
    asr::AsrServiceImpl service(config, pool, audio_models);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "audio event server started");
    auto tagging = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                       grpc::InsecureChannelCredentials());

    const auto windows_before = scrape_metric_value(http_get_metrics(metrics_port),
                                                    "grpc_asr_audio_event_windows_total");
    require(windows_before.has_value(), "grpc_asr_audio_event_windows_total is exported");

    // The transcript is what it is without tags, and the tags ride along.
    const StreamResult plain = transcribe(tagging, options_for("tiny.en"), jfk);
    require(plain.status.ok() && plain.audio_events.empty() &&
                !plain.complete.has_audio_event_summary(),
            "no tags and no summary unless audio_events was set");
    result = transcribe(tagging, tagged, jfk);
    require(result.status.ok(), "tagged wav transcribes OK: " + result.status.error_message());
    require(final_text(result) == final_text(plain), "tagging does not change the transcript");
    require(result.got_complete && result.complete_last,
            "every tag window arrives before the trailer");

    // jfk.wav is 11 s: one full 10.12 s window and the 0.88 s left.
    require(result.audio_events.size() == 2,
            "11 s are two windows, got " + std::to_string(result.audio_events.size()));
    const asrv1::AudioEventWindow& first = result.audio_events[0];
    const asrv1::AudioEventWindow& last = result.audio_events[1];
    require(first.index() == 0 && first.start_ms() == 0 && first.end_ms() == 10120 &&
                last.index() == 1 && last.start_ms() == 10120 && last.end_ms() == 11000,
            "windows tile the audio");
    require(first.model() == "ced-tiny" && !first.has_channel(), "a mixdown window");
    require(first.tags_size() >= 3 && first.tags_size() <= 10, "default top 10 above 0.1");
    require(first.tags(0).label() == "Speech" && first.tags(0).class_index() == 0 &&
                std::abs(first.tags(0).score() - 0.963f) < 0.02f,
            "a speech recording's first tag is Speech near 0.96, got " + first.tags(0).label() +
                " " + std::to_string(first.tags(0).score()));
    for (const asrv1::AudioEventWindow& window : result.audio_events) {
        for (int i = 0; i < window.tags_size(); i++) {
            require(window.tags(i).score() >= 0.1f && !window.tags(i).label().empty(),
                    "tags are named and at or above the default min_score");
            require(i == 0 || window.tags(i - 1).score() >= window.tags(i).score(),
                    "tags are ordered by score");
        }
    }
    const asrv1::AudioEventSummary& summary = result.complete.audio_event_summary();
    require(result.complete.has_audio_event_summary() && summary.model() == "ced-tiny" &&
                summary.window_count() == 2 && summary.tagged_duration_ms() == 11000,
            "the trailer's summary covers both windows and the whole audio");
    require(summary.classes_size() >= 3 && summary.classes(0).label() == "Speech" &&
                summary.classes(0).max_score() == first.tags(0).score() &&
                summary.classes(0).reported_window_count() == 2 &&
                summary.classes(0).reported_duration_ms() == 11000,
            "Speech leads the summary, reported in both windows");

    // Options: a named model, every class, one class, a threshold.
    asrv1::TranscribeOptions options = tagged;
    options.mutable_audio_events()->set_model("ced-tiny");
    options.mutable_audio_events()->set_top_k(527);
    options.mutable_audio_events()->set_min_score(0.0f);
    result = transcribe(tagging, options, jfk);
    require(result.status.ok() && result.audio_events.size() == 2 &&
                result.audio_events[0].tags_size() == 527 &&
                result.audio_events[1].tags_size() == 527,
            "top_k 527 with min_score 0 reports every class of every window");
    require(result.complete.audio_event_summary().classes_size() == 527,
            "and the summary lists every class");
    options.mutable_audio_events()->set_top_k(1);
    result = transcribe(tagging, options, jfk);
    require(result.status.ok() && result.audio_events[0].tags_size() == 1 &&
                result.audio_events[0].tags(0).label() == "Speech",
            "top_k 1 reports the best class");
    options.mutable_audio_events()->set_top_k(0);
    options.mutable_audio_events()->set_min_score(0.9f);
    result = transcribe(tagging, options, jfk);
    require(result.status.ok() && result.audio_events[0].tags_size() == 2 &&
                result.audio_events[1].tags_size() == 0,
            "min_score 0.9 keeps Speech and Male speech in the first window and nothing in the "
            "tail, which is still reported");

    // Bad options are refused before any media is read.
    const auto refused = [&](asrv1::TranscribeOptions bad_options, const std::string& word) {
        const StreamResult rejected = transcribe(tagging, bad_options, jfk);
        require(rejected.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    rejected.status.error_message().find(word) != std::string::npos,
                word + " is INVALID_ARGUMENT, got " + rejected.status.error_message());
        require(!rejected.got_media_info, "refused before the media is read");
    };
    options = tagged;
    options.mutable_audio_events()->set_model("ced-base");
    refused(options, "'ced-base' is not loaded (loaded: ced-tiny)");
    options = tagged;
    options.mutable_audio_events()->set_top_k(528);
    refused(options, "top_k");
    options = tagged;
    options.mutable_audio_events()->set_min_score(1.5f);
    refused(options, "min_score");

    // Per channel: each channel is tagged on its own, and says which it is.
    options = tagged;
    options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
    options.mutable_audio_events()->set_top_k(3);
    options.mutable_audio_events()->set_min_score(0.0f);
    result = transcribe(tagging, options, make_stereo_jfk_ch0_wav(jfk));
    require(result.status.ok(), "stereo per channel with tags: " + result.status.error_message());
    require(result.audio_events.size() == 4, "two windows for each of two channels, got " +
                                                 std::to_string(result.audio_events.size()));
    int per_channel[2] = {0, 0};
    for (const asrv1::AudioEventWindow& window : result.audio_events) {
        require(window.has_channel() && window.channel() < 2, "a per-channel window names it");
        require(window.index() == static_cast<uint32_t>(per_channel[window.channel()]++),
                "window indexes count per channel");
        if (window.index() == 0) {
            const bool speech_first = window.tags(0).label() == "Speech";
            require(speech_first == (window.channel() == 0),
                    "the spoken channel leads with Speech and the silent one does not: channel " +
                        std::to_string(window.channel()) + " leads with " +
                        window.tags(0).label());
        }
    }
    require(result.complete.audio_event_summary().window_count() == 4 &&
                result.complete.audio_event_summary().tagged_duration_ms() == 22000,
            "the summary adds the channels up");

    // Tags are live: the first window leaves while the client still holds
    // the end of the media, not after the whole upload was read.
    {
        const std::string tone = make_wav(30.0, 440.0);
        auto stub = asrv1::AsrService::NewStub(tagging);
        grpc::ClientContext context;
        auto stream = stub->Transcribe(&context);
        asrv1::TranscribeRequest request;
        *request.mutable_options() = tagged;
        stream->Write(request);
        const size_t send_now = tone.size() - kChunk;
        for (size_t offset = 0; offset < send_now; offset += kChunk) {
            request.Clear();
            request.mutable_chunk()->set_data(
                tone.substr(offset, std::min(kChunk, send_now - offset)));
            require(stream->Write(request), "the upload is accepted");
        }
        asrv1::TranscribeResponse response;
        bool window_during_upload = false;
        size_t windows = 0;
        while (!window_during_upload && stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kAudioEvents) {
                window_during_upload = true;
                windows++;
                require(response.audio_events().index() == 0 &&
                            response.audio_events().end_ms() == 10120,
                        "the first window covers the first 10.12 s");
            }
        }
        require(window_during_upload,
                "a tag window arrives while the client still holds the last media chunk");
        request.Clear();
        request.mutable_chunk()->set_data(tone.substr(send_now));
        stream->Write(request);
        stream->WritesDone();
        bool complete = false;
        while (stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kAudioEvents) {
                require(!complete, "no tag window after the trailer");
                windows++;
            } else if (response.event_case() == asrv1::TranscribeResponse::kComplete) {
                complete = true;
                require(response.complete().audio_event_summary().window_count() == 3 &&
                            response.complete().audio_event_summary().tagged_duration_ms() ==
                                30000,
                        "30 s are three windows");
            }
        }
        const grpc::Status status = stream->Finish();
        require(status.ok() && complete && windows == 3,
                "the live-tagged stream completes: " + status.error_message());
    }

    // A folded document still comes with the typed tag events beside it.
    options = tagged;
    options.set_emit_document(true);
    result = transcribe(tagging, options, jfk);
    require(result.status.ok() && result.documents == 1 && result.audio_events.size() == 2 &&
                result.complete.audio_event_summary().window_count() == 2,
            "emit_document and audio_events together: " + result.status.error_message());

    // GetServiceInfo: the model, where it runs, and what it is licensed as.
    {
        auto stub = asrv1::AsrService::NewStub(tagging);
        grpc::ClientContext context;
        asrv1::GetServiceInfoResponse info;
        require(stub->GetServiceInfo(&context, {}, &info).ok() && info.audio_models_size() == 1,
                "GetServiceInfo lists the audio model");
        const asrv1::AudioModelInfo& model = info.audio_models(0);
        require(model.id() == "ced-tiny" && model.task() == asrv1::AUDIO_MODEL_TASK_EVENT_TAGS &&
                    model.class_count() == 527 && model.window_ms() == 10120 &&
                    model.embedding_dimensions() == 0,
                "id, task, class count and window");
        require(on_tested_device(config, model.device()),
                "the " + config.backend + " backend's audio model is on its device: " +
                    model.device());
        require(model.compute_nodes() > 0 &&
                    model.compute_nodes_on_device() == model.compute_nodes(),
                "every compute node is on the device");
        require(model.weights_bytes() > 20'000'000 && model.compute_bytes() > 0,
                "memory is reported");
        require(model.license() == "Apache-2.0" && !model.non_commercial() &&
                    model.source_url() == pin->source_url() &&
                    model.weights_sha256() == pin->weights_sha256,
                "licence, origin and hash are the pinned ones");
    }

    const std::string metrics = http_get_metrics(metrics_port);
    const auto windows_after = scrape_metric_value(metrics, "grpc_asr_audio_event_windows_total");
    const auto off_device =
        scrape_metric_value(metrics, "grpc_asr_audio_model_off_device_nodes_total");
    const auto seconds =
        scrape_metric_value(metrics, "grpc_asr_audio_event_inference_seconds_total");
    require(windows_after.has_value() && *windows_after >= *windows_before + 17.0,
            "grpc_asr_audio_event_windows_total counts the windows");
    require(off_device.has_value() && *off_device == 0.0,
            "grpc_asr_audio_model_off_device_nodes_total stays 0");
    require(seconds.has_value() && *seconds > 0.0,
            "grpc_asr_audio_event_inference_seconds_total moves");
    server->Shutdown();
    return true;
}

double cosine_of(const asrv1::SpeakerEmbeddingWindow& a, const asrv1::SpeakerEmbeddingWindow& b) {
    double dot = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (int i = 0; i < a.values_size() && i < b.values_size(); i++) {
        dot += static_cast<double>(a.values(i)) * b.values(i);
        aa += static_cast<double>(a.values(i)) * a.values(i);
        bb += static_cast<double>(b.values(i)) * b.values(i);
    }
    return dot / std::sqrt(aa * bb);
}

// Speaker embeddings on the Transcribe stream
// (TranscribeOptions.speaker_embeddings), under the same rules as the sound
// event tags above: the refusals need no model, and the embedding cases run
// the published ecapa-voxceleb from <models_dir>/audio/ecapa-voxceleb.
// Returns false when they did not run.
bool verify_speaker_embeddings(const std::shared_ptr<grpc::Channel>& channel, asr::Config config,
                               asr::engine::ModelPool& pool, const std::string& jfk,
                               uint16_t metrics_port) {
    // The suite's main server loaded no audio model.
    asrv1::TranscribeOptions embedded = options_for("tiny.en");
    embedded.mutable_speaker_embeddings();
    StreamResult result = transcribe(channel, embedded, jfk);
    require(result.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION &&
                result.status.error_message().find("GRPC_ASR_SPEAKER_EMBEDDING_MODELS") !=
                    std::string::npos,
            "speaker_embeddings on a server without a model is FAILED_PRECONDITION, got " +
                result.status.error_message());
    require(result.finals.empty() && result.speaker_embeddings.empty() && !result.got_complete,
            "a refused request for embeddings is not answered with a transcript");
    {
        asrv1::TranscribeOptions remote = embedded;
        remote.mutable_remote()->set_url("http://localhost:8000/v1/audio/transcriptions");
        result = transcribe(channel, remote, jfk);
        require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    result.status.error_message().find("speaker_embeddings cannot be combined "
                                                       "with remote") != std::string::npos,
                "speaker_embeddings with remote is INVALID_ARGUMENT, got " +
                    result.status.error_message());
    }

    // Startup refusals. Each is a server that does not start.
    const auto startup_error = [&](const asr::Config& bad) {
        try {
            asr::engine::AudioModels models(bad, pool);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const std::string id = "ecapa-voxceleb";
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-speaker-embeddings-" + std::to_string(::getpid()));
    std::filesystem::create_directories(work / "audio" / id);
    asr::Config bad = config;
    bad.models_dir = work.string();
    bad.speaker_embedding_models = {"ecapa-huge"};
    std::string message = startup_error(bad);
    require(message.starts_with("GRPC_ASR_SPEAKER_EMBEDDING_MODELS") &&
                message.find("'ecapa-huge' is not a speaker embedding model") !=
                    std::string::npos &&
                message.find("(known: ecapa-voxceleb)") != std::string::npos,
            "an unknown speaker model id stops startup and lists the known ids: " + message);
    // A model of another task is not a speaker embedding model.
    bad.speaker_embedding_models = {"ced-tiny"};
    message = startup_error(bad);
    require(message.find("'ced-tiny' is not a speaker embedding model") != std::string::npos,
            "an audio event model named as a speaker model stops startup: " + message);
    bad.speaker_embedding_models = {id};
    message = startup_error(bad);
    require(message.find("has no file at") != std::string::npos &&
                message.find("scripts/fetch-audio-models.sh ecapa-voxceleb") !=
                    std::string::npos &&
                message.find("Apache-2.0") != std::string::npos,
            "missing weights stop startup and name the download script and licence: " + message);
    {
        // A file by the right name that is not the pinned one.
        std::ofstream(work / "audio" / id / "embedding_model.ckpt") << "not the weights";
    }
    message = startup_error(bad);
    std::filesystem::remove_all(work);
    require(message.find("is not the file this build pins") != std::string::npos,
            "weights that are not the pinned bytes stop startup: " + message);

    const asr::engine::AudioModelCatalogEntry* pin = asr::engine::find_audio_model(id);
    require(pin != nullptr, "ecapa-voxceleb is in the catalogue");
    if (!std::filesystem::exists(asr::engine::audio_model_dir(config.models_dir, id) +
                                 "/embedding_model.ckpt")) {
        return false;
    }
    // The tagger rides along when its model is provisioned too, to show the
    // two models hear the same stream.
    const bool with_tags = std::filesystem::exists(
        asr::engine::audio_model_dir(config.models_dir, "ced-tiny") + "/model.safetensors");

    config.speaker_embedding_models = {id};
    if (with_tags) {
        config.audio_event_models = {"ced-tiny"};
    }
    asr::engine::AudioModels audio_models(config, pool);
    asr::AsrServiceImpl service(config, pool, audio_models);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "speaker embedding server started");
    auto embedding = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                         grpc::InsecureChannelCredentials());

    const auto windows_before = scrape_metric_value(http_get_metrics(metrics_port),
                                                    "grpc_asr_speaker_embedding_windows_total");
    require(windows_before.has_value(), "grpc_asr_speaker_embedding_windows_total is exported");

    // The transcript is what it is without embeddings, and they ride along.
    const StreamResult plain = transcribe(embedding, options_for("tiny.en"), jfk);
    require(plain.status.ok() && plain.speaker_embeddings.empty() &&
                !plain.complete.has_speaker_embedding_summary(),
            "no embeddings and no summary unless speaker_embeddings was set");
    result = transcribe(embedding, embedded, jfk);
    require(result.status.ok(), "embedded wav transcribes OK: " + result.status.error_message());
    require(final_text(result) == final_text(plain), "embedding does not change the transcript");
    require(result.got_complete && result.complete_last,
            "every embedding arrives before the trailer");
    require(result.audio_events.empty() && !result.complete.has_audio_event_summary(),
            "a loaded tagger stays silent unless audio_events was set");

    // jfk.wav is 11 s: three full 3 s windows, and a fourth that ends with
    // the audio and starts 3 s before.
    require(result.speaker_embeddings.size() == 4,
            "11 s are four windows, got " + std::to_string(result.speaker_embeddings.size()));
    const uint64_t starts[] = {0, 3000, 6000, 8000};
    for (size_t i = 0; i < 4; i++) {
        const asrv1::SpeakerEmbeddingWindow& window = result.speaker_embeddings[i];
        require(window.index() == i && window.start_ms() == starts[i] &&
                    window.end_ms() == starts[i] + 3000,
                "window " + std::to_string(i) + " covers " + std::to_string(window.start_ms()) +
                    " to " + std::to_string(window.end_ms()) + " ms");
        require(window.model() == id && !window.has_channel() && window.values_size() == 192,
                "a mixdown window of 192 values names its model");
        for (const float value : window.values()) {
            require(std::isfinite(value), "an embedding holds finite values");
        }
    }
    // The first window is the reference's embedding of the first 3 s
    // (SpeechBrain's EncoderClassifier.encode_batch on the same samples).
    // A copy: `result` is reused by the cases below.
    const asrv1::SpeakerEmbeddingWindow first = result.speaker_embeddings[0];
    const float reference[] = {32.532372f, -33.735706f, 0.132940f, 18.453442f,
                               6.463708f,  4.697979f,   21.551483f, -22.148268f};
    for (int i = 0; i < 8; i++) {
        require(std::abs(first.values(i) - reference[i]) < 0.05f,
                "value " + std::to_string(i) + " of the first window is " +
                    std::to_string(first.values(i)) + ", reference " +
                    std::to_string(reference[i]));
    }
    // One speaker throughout: every window is well above 0.25, the cosine
    // SpeechBrain's verification takes as "same speaker".
    for (size_t i = 1; i < 4; i++) {
        const double similarity = cosine_of(first, result.speaker_embeddings[i]);
        require(similarity > 0.4 && similarity < 0.9999,
                "window " + std::to_string(i) + " is the same speaker as window 0 and not the "
                "same audio: cosine " + std::to_string(similarity));
    }
    const asrv1::SpeakerEmbeddingSummary summary = result.complete.speaker_embedding_summary();
    require(result.complete.has_speaker_embedding_summary() && summary.model() == id &&
                summary.window_count() == 4 && summary.dimensions() == 192 &&
                summary.embedded_duration_ms() == 11000 && summary.hop_ms() == 3000,
            "the trailer's summary states the windows, the size, the audio and the hop");

    // Options: a named model and a hop. A window starts every second while
    // a full one fits; the ninth ends with the audio, so there is no tenth.
    asrv1::TranscribeOptions options = embedded;
    options.mutable_speaker_embeddings()->set_model(id);
    options.mutable_speaker_embeddings()->set_hop_ms(1000);
    result = transcribe(embedding, options, jfk);
    require(result.status.ok() && result.speaker_embeddings.size() == 9,
            "a 1 s hop over 11 s is nine windows, got " +
                std::to_string(result.speaker_embeddings.size()));
    for (size_t i = 0; i < result.speaker_embeddings.size(); i++) {
        require(result.speaker_embeddings[i].start_ms() == i * 1000 &&
                    result.speaker_embeddings[i].end_ms() == i * 1000 + 3000,
                "hop 1000: window " + std::to_string(i) + " starts at its hop");
    }
    require(result.speaker_embeddings[0].SerializeAsString() == first.SerializeAsString() &&
                cosine_of(result.speaker_embeddings[3], first) < 0.9999,
            "the hop moves the windows, not what a window holds");
    require(result.complete.speaker_embedding_summary().window_count() == 9 &&
                result.complete.speaker_embedding_summary().hop_ms() == 1000 &&
                result.complete.speaker_embedding_summary().embedded_duration_ms() == 11000,
            "the summary states the hop and counts the audio once");

    // Bad options are refused before any media is read.
    const auto refused = [&](asrv1::TranscribeOptions bad_options, const std::string& word) {
        const StreamResult rejected = transcribe(embedding, bad_options, jfk);
        require(rejected.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    rejected.status.error_message().find(word) != std::string::npos,
                word + " is INVALID_ARGUMENT, got " + rejected.status.error_message());
        require(!rejected.got_media_info, "refused before the media is read");
    };
    options = embedded;
    options.mutable_speaker_embeddings()->set_model("ecapa-other");
    refused(options, "'ecapa-other' is not loaded (loaded: ecapa-voxceleb)");
    options = embedded;
    options.mutable_speaker_embeddings()->set_hop_ms(100);
    refused(options, "hop_ms 100 is not from 250 to 3000");
    options = embedded;
    options.mutable_speaker_embeddings()->set_hop_ms(3001);
    refused(options, "hop_ms 3001");

    // Per channel: each channel is embedded on its own, and says which it
    // is. Channel 0 is the speech; its windows are the mixdown's windows.
    options = embedded;
    options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
    result = transcribe(embedding, options, make_stereo_jfk_ch0_wav(jfk));
    require(result.status.ok(),
            "stereo per channel with embeddings: " + result.status.error_message());
    require(result.speaker_embeddings.size() == 8,
            "four windows for each of two channels, got " +
                std::to_string(result.speaker_embeddings.size()));
    int per_channel[2] = {0, 0};
    for (const asrv1::SpeakerEmbeddingWindow& window : result.speaker_embeddings) {
        require(window.has_channel() && window.channel() < 2, "a per-channel window names it");
        require(window.index() == static_cast<uint32_t>(per_channel[window.channel()]++),
                "window indexes count per channel");
        if (window.index() == 0) {
            const double similarity = cosine_of(window, first);
            require((similarity > 0.999) == (window.channel() == 0),
                    "the spoken channel's first window is the speech and the silent channel's "
                    "is not: channel " + std::to_string(window.channel()) + " has cosine " +
                        std::to_string(similarity));
        }
    }
    require(result.complete.speaker_embedding_summary().window_count() == 8 &&
                result.complete.speaker_embedding_summary().embedded_duration_ms() == 22000,
            "the summary adds the channels up");

    // Media shorter than a window: one window as long as the media.
    result = transcribe(embedding, embedded, make_wav(1.25, 440.0));
    require(result.status.ok() && result.speaker_embeddings.size() == 1 &&
                result.speaker_embeddings[0].start_ms() == 0 &&
                result.speaker_embeddings[0].end_ms() == 1250 &&
                result.speaker_embeddings[0].values_size() == 192,
            "1.25 s of audio is one window of 1.25 s: " + result.status.error_message());

    // Embeddings are live: the first window leaves while the client still
    // holds the end of the media, not after the whole upload was read.
    {
        const std::string tone = make_wav(30.0, 440.0);
        auto stub = asrv1::AsrService::NewStub(embedding);
        grpc::ClientContext context;
        auto stream = stub->Transcribe(&context);
        asrv1::TranscribeRequest request;
        *request.mutable_options() = embedded;
        stream->Write(request);
        const size_t send_now = tone.size() - kChunk;
        for (size_t offset = 0; offset < send_now; offset += kChunk) {
            request.Clear();
            request.mutable_chunk()->set_data(
                tone.substr(offset, std::min(kChunk, send_now - offset)));
            require(stream->Write(request), "the upload is accepted");
        }
        asrv1::TranscribeResponse response;
        bool window_during_upload = false;
        size_t windows = 0;
        while (!window_during_upload && stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kSpeakerEmbedding) {
                window_during_upload = true;
                windows++;
                require(response.speaker_embedding().index() == 0 &&
                            response.speaker_embedding().end_ms() == 3000,
                        "the first window covers the first 3 s");
            }
        }
        require(window_during_upload,
                "an embedding arrives while the client still holds the last media chunk");
        request.Clear();
        request.mutable_chunk()->set_data(tone.substr(send_now));
        stream->Write(request);
        stream->WritesDone();
        bool complete = false;
        while (stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kSpeakerEmbedding) {
                require(!complete, "no embedding after the trailer");
                windows++;
            } else if (response.event_case() == asrv1::TranscribeResponse::kComplete) {
                complete = true;
                require(response.complete().speaker_embedding_summary().window_count() == 10 &&
                            response.complete().speaker_embedding_summary().embedded_duration_ms() ==
                                30000,
                        "30 s are ten windows");
            }
        }
        const grpc::Status status = stream->Finish();
        require(status.ok() && complete && windows == 10,
                "the live-embedded stream completes: " + status.error_message());
    }

    // A folded document still comes with the typed embeddings beside it.
    options = embedded;
    options.set_emit_document(true);
    result = transcribe(embedding, options, jfk);
    require(result.status.ok() && result.documents == 1 && result.speaker_embeddings.size() == 4,
            "emit_document and speaker_embeddings together: " + result.status.error_message());

    // Tags and embeddings on one stream: each model hears the whole audio.
    size_t tag_windows = 0;
    if (with_tags) {
        options = embedded;
        options.mutable_audio_events();
        result = transcribe(embedding, options, jfk);
        require(result.status.ok() && result.audio_events.size() == 2 &&
                    result.speaker_embeddings.size() == 4 && result.complete_last,
                "audio_events and speaker_embeddings together: " +
                    result.status.error_message());
        require(result.speaker_embeddings[0].SerializeAsString() == first.SerializeAsString() &&
                    result.audio_events[0].tags(0).label() == "Speech" &&
                    final_text(result) == final_text(plain),
                "the tagger and the embedder do not disturb each other or the transcript");
        require(result.complete.audio_event_summary().window_count() == 2 &&
                    result.complete.speaker_embedding_summary().window_count() == 4,
                "the trailer carries both summaries");
        tag_windows = 2;
    }

    // GetServiceInfo: the model, where it runs, and what it is licensed as.
    {
        auto stub = asrv1::AsrService::NewStub(embedding);
        grpc::ClientContext context;
        asrv1::GetServiceInfoResponse info;
        require(stub->GetServiceInfo(&context, {}, &info).ok() &&
                    info.audio_models_size() == (with_tags ? 2 : 1),
                "GetServiceInfo lists the audio models");
        const asrv1::AudioModelInfo& model = info.audio_models(info.audio_models_size() - 1);
        require(model.id() == id && model.task() == asrv1::AUDIO_MODEL_TASK_SPEAKER_EMBEDDING &&
                    model.embedding_dimensions() == 192 && model.window_ms() == 3000 &&
                    model.class_count() == 0,
                "id, task, dimensions and window");
        require(on_tested_device(config, model.device()),
                "the " + config.backend + " backend's speaker model is on its device: " +
                    model.device());
        require(model.compute_nodes() > 0 &&
                    model.compute_nodes_on_device() == model.compute_nodes(),
                "every compute node is on the device");
        require(model.weights_bytes() > 80'000'000 && model.compute_bytes() > 0,
                "memory is reported");
        require(model.license() == "Apache-2.0" && !model.non_commercial() &&
                    model.source_url() == pin->source_url() &&
                    model.weights_sha256() == pin->weights_sha256,
                "licence, origin and hash are the pinned ones");
    }

    const std::string metrics = http_get_metrics(metrics_port);
    const auto windows_after =
        scrape_metric_value(metrics, "grpc_asr_speaker_embedding_windows_total");
    const auto off_device =
        scrape_metric_value(metrics, "grpc_asr_audio_model_off_device_nodes_total");
    const auto seconds =
        scrape_metric_value(metrics, "grpc_asr_speaker_embedding_inference_seconds_total");
    const double expected_windows = 4 + 9 + 8 + 1 + 10 + 4 + (tag_windows > 0 ? 4 : 0);
    require(windows_after.has_value() && *windows_after == *windows_before + expected_windows,
            "grpc_asr_speaker_embedding_windows_total counts every window: " +
                std::to_string(*windows_after - *windows_before) + " of " +
                std::to_string(expected_windows));
    require(off_device.has_value() && *off_device == 0.0,
            "grpc_asr_audio_model_off_device_nodes_total stays 0");
    require(seconds.has_value() && *seconds > 0.0,
            "grpc_asr_speaker_embedding_inference_seconds_total moves");
    server->Shutdown();
    return true;
}

// Spoken language identification on the Transcribe stream
// (TranscribeOptions.language_id), under the same rules again: the refusals
// need no model, and the language cases run the published
// voxlingua107-ecapa from <models_dir>/audio/voxlingua107-ecapa. `spanish`
// is a recording in Spanish, or empty when the suite was given none.
// Returns false when the language cases did not run.
bool verify_language_id(const std::shared_ptr<grpc::Channel>& channel, asr::Config config,
                        asr::engine::ModelPool& pool, const std::string& jfk,
                        const std::string& spanish, uint16_t metrics_port) {
    // The suite's main server loaded no audio model.
    asrv1::TranscribeOptions heard = options_for("tiny.en");
    heard.mutable_language_id();
    StreamResult result = transcribe(channel, heard, jfk);
    require(result.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION &&
                result.status.error_message().find("GRPC_ASR_LANGUAGE_ID_MODELS") !=
                    std::string::npos,
            "language_id on a server without a model is FAILED_PRECONDITION, got " +
                result.status.error_message());
    require(result.finals.empty() && result.language_ids.empty() && !result.got_complete,
            "a refused request for the spoken language is not answered with a transcript");
    {
        asrv1::TranscribeOptions remote = heard;
        remote.mutable_remote()->set_url("http://localhost:8000/v1/audio/transcriptions");
        result = transcribe(channel, remote, jfk);
        require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    result.status.error_message().find("language_id cannot be combined with "
                                                       "remote") != std::string::npos,
                "language_id with remote is INVALID_ARGUMENT, got " +
                    result.status.error_message());
    }

    // Startup refusals. Each is a server that does not start.
    const auto startup_error = [&](const asr::Config& bad) {
        try {
            asr::engine::AudioModels models(bad, pool);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const std::string id = "voxlingua107-ecapa";
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-language-id-" + std::to_string(::getpid()));
    std::filesystem::create_directories(work / "audio" / id);
    asr::Config bad = config;
    bad.models_dir = work.string();
    bad.language_id_models = {"voxlingua-huge"};
    std::string message = startup_error(bad);
    require(message.starts_with("GRPC_ASR_LANGUAGE_ID_MODELS") &&
                message.find("'voxlingua-huge' is not a language identification model") !=
                    std::string::npos &&
                message.find("(known: voxlingua107-ecapa)") != std::string::npos,
            "an unknown language model id stops startup and lists the known ids: " + message);
    // A model of another task is not a language identification model, even
    // one with the same encoder.
    bad.language_id_models = {"ecapa-voxceleb"};
    message = startup_error(bad);
    require(message.find("'ecapa-voxceleb' is not a language identification model") !=
                std::string::npos,
            "a speaker model named as a language model stops startup: " + message);
    bad.language_id_models = {id};
    message = startup_error(bad);
    require(message.find("has no file at") != std::string::npos &&
                message.find("embedding_model.ckpt") != std::string::npos &&
                message.find("scripts/fetch-audio-models.sh voxlingua107-ecapa") !=
                    std::string::npos &&
                message.find("Apache-2.0") != std::string::npos,
            "missing weights stop startup and name the download script and licence: " + message);

    const asr::engine::AudioModelCatalogEntry* pin = asr::engine::find_audio_model(id);
    require(pin != nullptr, "voxlingua107-ecapa is in the catalogue");
    const std::filesystem::path provisioned = asr::engine::audio_model_dir(config.models_dir, id);
    if (!std::filesystem::exists(provisioned / "embedding_model.ckpt")) {
        std::filesystem::remove_all(work);
        return false;
    }
    // The model is three files, and each is held to its pin: the encoder
    // alone does not start a server.
    std::filesystem::create_symlink(provisioned / "embedding_model.ckpt",
                                    work / "audio" / id / "embedding_model.ckpt");
    message = startup_error(bad);
    require(message.find("has no file at") != std::string::npos &&
                message.find("label_encoder.txt") != std::string::npos,
            "an encoder without its label file stops startup: " + message);
    std::filesystem::create_symlink(provisioned / "label_encoder.txt",
                                    work / "audio" / id / "label_encoder.txt");
    message = startup_error(bad);
    require(message.find("has no file at") != std::string::npos &&
                message.find("classifier.ckpt") != std::string::npos,
            "an encoder without its classifier stops startup: " + message);
    {
        std::ofstream(work / "audio" / id / "classifier.ckpt") << "not the classifier";
    }
    message = startup_error(bad);
    std::filesystem::remove_all(work);
    require(message.find("classifier.ckpt is not the file this build pins") != std::string::npos,
            "a classifier that is not the pinned bytes stops startup: " + message);

    // The other two models ride along when they are provisioned, to show
    // the three hear the same stream.
    const bool with_others =
        std::filesystem::exists(asr::engine::audio_model_dir(config.models_dir, "ced-tiny") +
                                "/model.safetensors") &&
        std::filesystem::exists(asr::engine::audio_model_dir(config.models_dir, "ecapa-voxceleb") +
                                "/embedding_model.ckpt");

    config.language_id_models = {id};
    if (with_others) {
        config.audio_event_models = {"ced-tiny"};
        config.speaker_embedding_models = {"ecapa-voxceleb"};
    }
    asr::engine::AudioModels audio_models(config, pool);
    asr::AsrServiceImpl service(config, pool, audio_models);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "language identification server started");
    auto listening = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                         grpc::InsecureChannelCredentials());

    const auto windows_before = scrape_metric_value(http_get_metrics(metrics_port),
                                                    "grpc_asr_language_id_windows_total");
    require(windows_before.has_value(), "grpc_asr_language_id_windows_total is exported");

    // The transcript is what it is without the second reading, which rides
    // along and changes nothing the speech model says.
    const StreamResult plain = transcribe(listening, options_for("tiny.en"), jfk);
    require(plain.status.ok() && plain.language_ids.empty() &&
                !plain.complete.has_language_id_summary(),
            "no language windows and no summary unless language_id was set");
    result = transcribe(listening, heard, jfk);
    require(result.status.ok(), "wav with language_id transcribes OK: " +
                                    result.status.error_message());
    require(final_text(result) == final_text(plain) &&
                result.complete.language() == plain.complete.language() &&
                result.finals.size() == plain.finals.size() &&
                result.finals[0].language() == plain.finals[0].language(),
            "language_id changes neither the transcript nor the language it was decoded in");
    require(result.got_complete && result.complete_last,
            "every language window arrives before the trailer");
    require(result.audio_events.empty() && result.speaker_embeddings.empty(),
            "the other audio models stay silent unless they were asked for");

    // jfk.wav is 11 s: three full 3 s windows, and a fourth that ends with
    // the audio and starts 3 s before.
    require(result.language_ids.size() == 4,
            "11 s are four windows, got " + std::to_string(result.language_ids.size()));
    const uint64_t starts[] = {0, 3000, 6000, 8000};
    double english_sum = 0.0;
    float english_max = 0.0f;
    for (size_t i = 0; i < 4; i++) {
        const asrv1::LanguageIdWindow& window = result.language_ids[i];
        require(window.index() == i && window.start_ms() == starts[i] &&
                    window.end_ms() == starts[i] + 3000,
                "window " + std::to_string(i) + " covers " + std::to_string(window.start_ms()) +
                    " to " + std::to_string(window.end_ms()) + " ms");
        require(window.model() == id && !window.has_channel() && window.languages_size() == 5,
                "a mixdown window of the five most probable languages names its model");
        double total = 0.0;
        for (int k = 0; k < window.languages_size(); k++) {
            const asrv1::LanguageScore& language = window.languages(k);
            require(language.class_index() < 107 && !language.language().empty() &&
                        !language.name().empty() && language.score() > 0.0f &&
                        language.score() <= 1.0f,
                    "a language carries its index, code, name and a probability");
            require(k == 0 || window.languages(k - 1).score() >= language.score(),
                    "the languages are ordered, most probable first");
            total += static_cast<double>(language.score());
        }
        require(total <= 1.0 + 1e-5, "five probabilities of one window sum to at most 1");
        require(window.languages(0).language() == "en" && window.languages(0).name() == "English" &&
                    window.languages(0).class_index() == 20,
                "window " + std::to_string(i) + " of an English speech is English first, got " +
                    window.languages(0).language());
        english_sum += static_cast<double>(window.languages(0).score());
        english_max = std::max(english_max, window.languages(0).score());
    }
    // The reference's probabilities for the same samples (SpeechBrain's
    // modules with the published weights): the first window, a window the
    // model is unsure about, and the last.
    // A copy: `result` is reused by the cases below.
    const asrv1::LanguageIdWindow first = result.language_ids[0];
    require(std::abs(first.languages(0).score() - 0.750615f) < 0.01f &&
                first.languages(1).language() == "la" &&
                std::abs(first.languages(1).score() - 0.093651f) < 0.01f,
            "the first window is the reference's: en " +
                std::to_string(first.languages(0).score()) + ", then " +
                first.languages(1).language() + " " + std::to_string(first.languages(1).score()));
    require(std::abs(result.language_ids[1].languages(0).score() - 0.252116f) < 0.01f &&
                result.language_ids[1].languages(1).language() == "ro" &&
                std::abs(result.language_ids[1].languages(1).score() - 0.236114f) < 0.01f,
            "the second window is the reference's, English barely ahead of Romanian");
    require(std::abs(result.language_ids[3].languages(0).score() - 0.809664f) < 0.01f,
            "the last window is the reference's: en " +
                std::to_string(result.language_ids[3].languages(0).score()));

    const asrv1::LanguageIdSummary summary = result.complete.language_id_summary();
    require(result.complete.has_language_id_summary() && summary.model() == id &&
                summary.window_count() == 4 && summary.scored_duration_ms() == 11000,
            "the trailer's summary states the model, the windows and the audio");
    require(summary.languages_size() >= 5 && summary.languages(0).language() == "en" &&
                summary.languages(0).name() == "English" &&
                summary.languages(0).class_index() == 20 &&
                summary.languages(0).top_window_count() == 4,
            "the summary names English first, the leader of all four windows");
    require(std::abs(static_cast<double>(summary.languages(0).mean_score()) - english_sum / 4.0) <
                    1e-5 &&
                summary.languages(0).max_score() == english_max,
            "English's mean and highest probability are those of its four windows");
    for (int k = 1; k < summary.languages_size(); k++) {
        require(summary.languages(k - 1).mean_score() >= summary.languages(k).mean_score() &&
                    summary.languages(k).top_window_count() == 0,
                "the other languages follow by mean and led no window");
    }

    // Options: a named model and the most probable language alone.
    asrv1::TranscribeOptions options = heard;
    options.mutable_language_id()->set_model(id);
    options.mutable_language_id()->set_top_k(1);
    result = transcribe(listening, options, jfk);
    require(result.status.ok() && result.language_ids.size() == 4,
            "top_k 1: " + result.status.error_message());
    for (size_t i = 0; i < 4; i++) {
        require(result.language_ids[i].languages_size() == 1 &&
                    result.language_ids[i].languages(0).language() == "en",
                "top_k 1 reports the most probable language alone");
    }
    require(result.language_ids[0].languages(0).SerializeAsString() ==
                first.languages(0).SerializeAsString(),
            "top_k changes how many languages are reported, not their probabilities");
    require(result.complete.language_id_summary().languages_size() == 1 &&
                result.complete.language_id_summary().languages(0).mean_score() ==
                    summary.languages(0).mean_score(),
            "with top_k 1 the summary lists the languages that led a window, with the same mean");
    // Every language: the probabilities of a window sum to 1.
    options.mutable_language_id()->set_top_k(107);
    result = transcribe(listening, options, jfk);
    require(result.status.ok() && result.language_ids.size() == 4 &&
                result.language_ids[2].languages_size() == 107,
            "top_k 107 reports every language: " + result.status.error_message());
    {
        double total = 0.0;
        for (const asrv1::LanguageScore& language : result.language_ids[2].languages()) {
            total += static_cast<double>(language.score());
        }
        require(std::abs(total - 1.0) < 1e-4,
                "the probabilities of every language sum to 1, got " + std::to_string(total));
        double means = 0.0;
        for (const asrv1::LanguageSummary& language :
             result.complete.language_id_summary().languages()) {
            means += static_cast<double>(language.mean_score());
        }
        require(result.complete.language_id_summary().languages_size() == 107 &&
                    std::abs(means - 1.0) < 1e-4,
                "and so do the summary's means");
    }

    // Bad options are refused before any media is read.
    const auto refused = [&](asrv1::TranscribeOptions bad_options, const std::string& word) {
        const StreamResult rejected = transcribe(listening, bad_options, jfk);
        require(rejected.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    rejected.status.error_message().find(word) != std::string::npos,
                word + " is INVALID_ARGUMENT, got " + rejected.status.error_message());
        require(!rejected.got_media_info, "refused before the media is read");
    };
    options = heard;
    options.mutable_language_id()->set_model("voxlingua-other");
    refused(options, "'voxlingua-other' is not loaded (loaded: voxlingua107-ecapa)");
    options = heard;
    options.mutable_language_id()->set_top_k(108);
    refused(options, "top_k 108 is more than the model's 107 languages");

    // Per channel: each channel is heard on its own, and says which it is.
    // Channel 0 is the speech.
    options = heard;
    options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
    result = transcribe(listening, options, make_stereo_jfk_ch0_wav(jfk));
    require(result.status.ok(),
            "stereo per channel with language_id: " + result.status.error_message());
    require(result.language_ids.size() == 8,
            "four windows for each of two channels, got " +
                std::to_string(result.language_ids.size()));
    int per_channel[2] = {0, 0};
    for (const asrv1::LanguageIdWindow& window : result.language_ids) {
        require(window.has_channel() && window.channel() < 2, "a per-channel window names it");
        require(window.index() == static_cast<uint32_t>(per_channel[window.channel()]++),
                "window indexes count per channel");
        if (window.channel() == 0 && window.index() == 0) {
            require(window.languages(0).language() == "en" &&
                        std::abs(window.languages(0).score() - first.languages(0).score()) < 0.01f,
                    "the spoken channel's first window is the speech");
        }
    }
    require(result.complete.language_id_summary().window_count() == 8 &&
                result.complete.language_id_summary().scored_duration_ms() == 22000,
            "the summary adds the channels up");

    // Media shorter than a window: one window as long as the media.
    result = transcribe(listening, heard, make_wav(1.25, 440.0));
    require(result.status.ok() && result.language_ids.size() == 1 &&
                result.language_ids[0].start_ms() == 0 &&
                result.language_ids[0].end_ms() == 1250 &&
                result.language_ids[0].languages_size() == 5,
            "1.25 s of audio is one window of 1.25 s: " + result.status.error_message());

    // The windows are live: the first leaves while the client still holds
    // the end of the media, not after the whole upload was read.
    {
        const std::string tone = make_wav(30.0, 440.0);
        auto stub = asrv1::AsrService::NewStub(listening);
        grpc::ClientContext context;
        auto stream = stub->Transcribe(&context);
        asrv1::TranscribeRequest request;
        *request.mutable_options() = heard;
        stream->Write(request);
        const size_t send_now = tone.size() - kChunk;
        for (size_t offset = 0; offset < send_now; offset += kChunk) {
            request.Clear();
            request.mutable_chunk()->set_data(
                tone.substr(offset, std::min(kChunk, send_now - offset)));
            require(stream->Write(request), "the upload is accepted");
        }
        asrv1::TranscribeResponse response;
        bool window_during_upload = false;
        size_t windows = 0;
        while (!window_during_upload && stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kLanguageId) {
                window_during_upload = true;
                windows++;
                require(response.language_id().index() == 0 &&
                            response.language_id().end_ms() == 3000,
                        "the first window covers the first 3 s");
            }
        }
        require(window_during_upload,
                "a language window arrives while the client still holds the last media chunk");
        request.Clear();
        request.mutable_chunk()->set_data(tone.substr(send_now));
        stream->Write(request);
        stream->WritesDone();
        bool complete = false;
        while (stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kLanguageId) {
                require(!complete, "no language window after the trailer");
                windows++;
            } else if (response.event_case() == asrv1::TranscribeResponse::kComplete) {
                complete = true;
                require(response.complete().language_id_summary().window_count() == 10 &&
                            response.complete().language_id_summary().scored_duration_ms() ==
                                30000,
                        "30 s are ten windows");
            }
        }
        const grpc::Status status = stream->Finish();
        require(status.ok() && complete && windows == 10,
                "the live stream with language windows completes: " + status.error_message());
    }

    // A folded document is the same document: the second reading stays on
    // the typed stream and is not written over the transcript's language.
    {
        asrv1::TranscribeOptions folded = options_for("tiny.en");
        folded.set_emit_document(true);
        const StreamResult without = transcribe(listening, folded, jfk);
        folded.mutable_language_id();
        result = transcribe(listening, folded, jfk);
        require(result.status.ok() && without.status.ok() && result.documents == 1 &&
                    result.language_ids.size() == 4,
                "emit_document and language_id together: " + result.status.error_message());
        require(result.document.SerializeAsString() == without.document.SerializeAsString(),
                "the Document is the one a request without language_id gets");
    }

    // A recording in Spanish, from a telephone line (8 kHz, upsampled by the
    // decoder). Sound alone does not settle it: single windows go to
    // Galician, Catalan or Spanish, and so does the mean, in an order that
    // depends on the resampler. What holds is the family: the three most
    // likely languages of the summary are those three, well ahead of
    // anything else. The speech model here is English-only and keeps saying
    // "en"; the two readings are independent.
    size_t spanish_windows = 0;
    if (!spanish.empty()) {
        result = transcribe(listening, heard, spanish);
        require(result.status.ok() && !result.language_ids.empty(),
                "a Spanish recording with language_id: " + result.status.error_message());
        spanish_windows = result.language_ids.size();
        const asrv1::LanguageIdSummary spoken = result.complete.language_id_summary();
        require(spoken.window_count() == spanish_windows && spoken.languages_size() >= 3,
                "the summary of a Spanish recording counts its windows");
        std::string leaders;
        float together = 0.0f;
        for (int k = 0; k < 3; k++) {
            leaders += (k == 0 ? "" : " ") + spoken.languages(k).language();
            together += spoken.languages(k).mean_score();
        }
        for (const char* code : {"es", "gl", "ca"}) {
            require((" " + leaders + " ").find(std::string(" ") + code + " ") != std::string::npos,
                    "Spanish, Galician and Catalan lead the summary of a Spanish telephone "
                    "recording, got " + leaders);
        }
        require(together > 0.6f,
                "and hold most of the probability between them, got " + std::to_string(together));
        require(result.complete.language() == "en",
                "the English-only speech model's own language is untouched: " +
                    result.complete.language());
    }

    // All three audio models on one stream: each hears the whole audio.
    size_t together = 0;
    if (with_others) {
        options = heard;
        options.mutable_audio_events();
        options.mutable_speaker_embeddings();
        result = transcribe(listening, options, jfk);
        require(result.status.ok() && result.audio_events.size() == 2 &&
                    result.speaker_embeddings.size() == 4 && result.language_ids.size() == 4 &&
                    result.complete_last,
                "audio_events, speaker_embeddings and language_id together: " +
                    result.status.error_message());
        require(result.language_ids[0].SerializeAsString() == first.SerializeAsString() &&
                    result.audio_events[0].tags(0).label() == "Speech" &&
                    result.speaker_embeddings[0].values_size() == 192 &&
                    final_text(result) == final_text(plain),
                "the three models do not disturb each other or the transcript");
        require(result.complete.audio_event_summary().window_count() == 2 &&
                    result.complete.speaker_embedding_summary().window_count() == 4 &&
                    result.complete.language_id_summary().window_count() == 4,
                "the trailer carries all three summaries");
        together = 4;
    }

    // GetServiceInfo: the model, where it runs, and what it is licensed as.
    {
        auto stub = asrv1::AsrService::NewStub(listening);
        grpc::ClientContext context;
        asrv1::GetServiceInfoResponse info;
        require(stub->GetServiceInfo(&context, {}, &info).ok() &&
                    info.audio_models_size() == (with_others ? 3 : 1),
                "GetServiceInfo lists the audio models");
        const asrv1::AudioModelInfo& model = info.audio_models(info.audio_models_size() - 1);
        require(model.id() == id && model.task() == asrv1::AUDIO_MODEL_TASK_LANGUAGE_ID &&
                    model.class_count() == 107 && model.window_ms() == 3000 &&
                    model.embedding_dimensions() == 0,
                "id, task, languages and window");
        require(on_tested_device(config, model.device()),
                "the " + config.backend + " backend's language model is on its device: " +
                    model.device());
        require(model.compute_nodes() > 0 &&
                    model.compute_nodes_on_device() == model.compute_nodes(),
                "every compute node is on the device");
        require(model.weights_bytes() > 80'000'000 && model.compute_bytes() > 0,
                "memory is reported");
        require(model.license() == "Apache-2.0" && !model.non_commercial() &&
                    model.source_url() == pin->source_url() &&
                    model.weights_sha256() == pin->weights_sha256,
                "licence, origin and hash are the pinned ones");
    }

    const std::string metrics = http_get_metrics(metrics_port);
    const auto windows_after = scrape_metric_value(metrics, "grpc_asr_language_id_windows_total");
    const auto off_device =
        scrape_metric_value(metrics, "grpc_asr_audio_model_off_device_nodes_total");
    const auto seconds =
        scrape_metric_value(metrics, "grpc_asr_language_id_inference_seconds_total");
    const double expected_windows =
        4 + 4 + 4 + 8 + 1 + 10 + 4 + static_cast<double>(spanish_windows + together);
    require(windows_after.has_value() && *windows_after == *windows_before + expected_windows,
            "grpc_asr_language_id_windows_total counts every window: " +
                std::to_string(*windows_after - *windows_before) + " of " +
                std::to_string(expected_windows));
    require(off_device.has_value() && *off_device == 0.0,
            "grpc_asr_audio_model_off_device_nodes_total stays 0");
    require(seconds.has_value() && *seconds > 0.0,
            "grpc_asr_language_id_inference_seconds_total moves");
    server->Shutdown();
    return true;
}

// General audio embeddings on the Transcribe stream
// (TranscribeOptions.audio_embeddings), under the same rules once more: the
// refusals need no model, and the embedding cases run the published
// clap-htsat-unfused from <models_dir>/audio/clap-htsat-unfused. This model
// does not hear the transcript's 16 kHz audio: every case checks that what
// it embedded is the media decoded at 48 kHz, by decoding the same bytes
// the same way here and asking the same model. `jfk_path` is the sample's
// file, for the cases ffmpeg authors media from; empty without ffmpeg.
// Returns false when the embedding cases did not run.
bool verify_audio_embeddings(const std::shared_ptr<grpc::Channel>& channel, asr::Config config,
                             asr::engine::ModelPool& pool, const std::string& jfk,
                             const std::string& jfk_path, uint16_t metrics_port) {
    // The suite's main server loaded no audio model.
    asrv1::TranscribeOptions embedded = options_for("tiny.en");
    embedded.mutable_audio_embeddings();
    StreamResult result = transcribe(channel, embedded, jfk);
    require(result.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION &&
                result.status.error_message().find("GRPC_ASR_AUDIO_EMBEDDING_MODELS") !=
                    std::string::npos,
            "audio_embeddings on a server without a model is FAILED_PRECONDITION, got " +
                result.status.error_message());
    require(result.finals.empty() && result.audio_embeddings.empty() && !result.got_complete,
            "a refused request for audio embeddings is not answered with a transcript");
    {
        asrv1::TranscribeOptions remote = embedded;
        remote.mutable_remote()->set_url("http://localhost:8000/v1/audio/transcriptions");
        result = transcribe(channel, remote, jfk);
        require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    result.status.error_message().find("audio_embeddings cannot be combined "
                                                       "with remote") != std::string::npos,
                "audio_embeddings with remote is INVALID_ARGUMENT, got " +
                    result.status.error_message());
    }

    // Startup refusals. Each is a server that does not start.
    const auto startup_error = [&](const asr::Config& bad) {
        try {
            asr::engine::AudioModels models(bad, pool);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const std::string id = "clap-htsat-unfused";
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-audio-embedding-" + std::to_string(::getpid()));
    std::filesystem::create_directories(work / "audio" / id);
    asr::Config bad = config;
    bad.models_dir = work.string();
    bad.audio_embedding_models = {"clap-huge"};
    std::string message = startup_error(bad);
    require(message.starts_with("GRPC_ASR_AUDIO_EMBEDDING_MODELS") &&
                message.find("'clap-huge' is not an audio embedding model") !=
                    std::string::npos &&
                message.find("(known: clap-htsat-unfused)") != std::string::npos,
            "an unknown audio embedding model id stops startup and lists the known ids: " +
                message);
    // An embedding model of another task is not an audio embedding model.
    bad.audio_embedding_models = {"ecapa-voxceleb"};
    message = startup_error(bad);
    require(message.find("'ecapa-voxceleb' is not an audio embedding model") != std::string::npos,
            "a speaker model named as an audio embedding model stops startup: " + message);
    bad.audio_embedding_models = {id};
    message = startup_error(bad);
    require(message.find("has no file at") != std::string::npos &&
                message.find("pytorch_model.bin") != std::string::npos &&
                message.find("scripts/fetch-audio-models.sh clap-htsat-unfused") !=
                    std::string::npos &&
                message.find("Apache-2.0") != std::string::npos,
            "missing weights stop startup and name the download script and licence: " + message);
    {
        std::ofstream(work / "audio" / id / "pytorch_model.bin") << "not the weights";
    }
    message = startup_error(bad);
    std::filesystem::remove_all(work);
    require(message.find("is not the file this build pins") != std::string::npos,
            "weights that are not the pinned bytes stop startup: " + message);

    const asr::engine::AudioModelCatalogEntry* pin = asr::engine::find_audio_model(id);
    require(pin != nullptr, "clap-htsat-unfused is in the catalogue");
    if (!std::filesystem::exists(asr::engine::audio_model_dir(config.models_dir, id) +
                                 "/pytorch_model.bin")) {
        return false;
    }

    // The other three models ride along when they are provisioned, to show
    // the four share a stream.
    const bool with_others =
        std::filesystem::exists(asr::engine::audio_model_dir(config.models_dir, "ced-tiny") +
                                "/model.safetensors") &&
        std::filesystem::exists(asr::engine::audio_model_dir(config.models_dir, "ecapa-voxceleb") +
                                "/embedding_model.ckpt") &&
        std::filesystem::exists(
            asr::engine::audio_model_dir(config.models_dir, "voxlingua107-ecapa") +
            "/classifier.ckpt");

    config.audio_embedding_models = {id};
    if (with_others) {
        config.audio_event_models = {"ced-tiny"};
        config.speaker_embedding_models = {"ecapa-voxceleb"};
        config.language_id_models = {"voxlingua107-ecapa"};
    }
    asr::engine::AudioModels audio_models(config, pool);
    asr::AsrServiceImpl service(config, pool, audio_models);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "audio embedding server started");
    auto embedding = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                         grpc::InsecureChannelCredentials());
    asr::engine::AudioEmbeddingModel* model = audio_models.embedding_model("");
    require(model != nullptr && model->id() == id && model->sample_rate() == 48000 &&
                model->window_samples() == 480000 && model->dimensions() == 512,
            "the loaded model hears 48 kHz in 10 s windows and gives 512 values");

    const auto windows_before = scrape_metric_value(http_get_metrics(metrics_port),
                                                    "grpc_asr_audio_embedding_windows_total");
    require(windows_before.has_value(), "grpc_asr_audio_embedding_windows_total is exported");
    // Windows the service sent, and windows this test embedded itself to
    // compare: the counter sees both.
    double service_windows = 0;
    double own_windows = 0;

    constexpr uint32_t kWide = 48000;
    constexpr uint64_t kWindow = 480000;
    const asr::media::AudioAtRate::Tools tools{.ffmpeg = config.ffmpeg,
                                               .ffprobe = config.ffprobe,
                                               .inactivity = std::chrono::milliseconds(60000)};
    const auto read_all = [](asr::media::AudioAtRate& audio) {
        std::vector<float> pcm;
        std::vector<float> buffer(48000);
        while (const size_t got = audio.read(buffer.data(), buffer.size())) {
            pcm.insert(pcm.end(), buffer.begin(),
                       buffer.begin() + static_cast<std::ptrdiff_t>(got));
        }
        return pcm;
    };
    // The media at 48 kHz, decoded here the way the service's path for it
    // decodes it.
    enum class Path { kInProcess, kPipe, kMemfd };
    const auto wide_audio = [&](const std::string& bytes, Path path,
                                std::optional<uint32_t> source_channel) {
        asr::media::ByteStream stream;
        if (path == Path::kMemfd) {
            stream.append(bytes.data(), 1024);
            stream.switch_to_memfd();
            stream.append(bytes.data() + 1024, bytes.size() - 1024);
        } else {
            stream.append(bytes.data(), bytes.size());
        }
        stream.complete();
        if (path == Path::kInProcess) {
            asr::media::AudioAtRate audio(stream, true, kWide, source_channel);
            return read_all(audio);
        }
        if (path == Path::kPipe) {
            asr::media::AudioAtRate audio(stream, tools, kWide, {});
            return read_all(audio);
        }
        asr::media::AudioAtRate audio(stream, tools, kWide, source_channel, {});
        return read_all(audio);
    };
    // The windows of `got` (one channel's, in order) are the model's
    // embeddings of `pcm` cut every `hop` samples, the end covered as
    // engine/window_hops.h says.
    const auto require_embeddings_of = [&](const std::vector<asrv1::AudioEmbeddingWindow>& got,
                                           const std::vector<float>& pcm, uint64_t hop,
                                           std::optional<uint32_t> source_channel,
                                           const std::string& what) {
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        uint64_t covered = 0;
        for (uint64_t start = 0; start + kWindow <= pcm.size(); start += hop) {
            spans.emplace_back(start, start + kWindow);
            covered = start + kWindow;
        }
        if (covered < pcm.size()) {
            spans.emplace_back(pcm.size() < kWindow ? 0 : pcm.size() - kWindow, pcm.size());
        }
        require(got.size() == spans.size(),
                what + ": " + std::to_string(pcm.size()) + " samples at 48 kHz are " +
                    std::to_string(spans.size()) + " windows, got " + std::to_string(got.size()));
        for (size_t i = 0; i < spans.size(); i++) {
            const asrv1::AudioEmbeddingWindow& window = got[i];
            const std::string name = what + " window " + std::to_string(i);
            require(window.index() == i && window.start_ms() == spans[i].first * 1000 / kWide &&
                        window.end_ms() == spans[i].second * 1000 / kWide,
                    name + " covers " + std::to_string(window.start_ms()) + " to " +
                        std::to_string(window.end_ms()) + " ms, expected " +
                        std::to_string(spans[i].first * 1000 / kWide) + " to " +
                        std::to_string(spans[i].second * 1000 / kWide));
            require(window.model() == id && window.values_size() == 512,
                    name + " names its model and has 512 values");
            require(window.has_channel() == source_channel.has_value() &&
                        (!source_channel.has_value() || window.channel() == *source_channel),
                    name + " names its channel only when channels are heard apart");
            const std::vector<float> expected = model->embed(
                std::span<const float>(pcm).subspan(spans[i].first,
                                                    spans[i].second - spans[i].first));
            own_windows++;
            double squares = 0.0;
            float worst = 0.0f;
            for (int v = 0; v < 512; v++) {
                squares += static_cast<double>(window.values(v)) * window.values(v);
                worst = std::max(worst, std::abs(window.values(v) -
                                                 expected[static_cast<size_t>(v)]));
            }
            require(std::abs(squares - 1.0) < 1e-5, name + " has unit length");
            require(worst == 0.0f, name + " is the model's embedding of the media's 48 kHz "
                                          "audio, off by " + std::to_string(worst));
        }
    };
    const auto of_channel = [](const StreamResult& from, uint32_t source_channel) {
        std::vector<asrv1::AudioEmbeddingWindow> windows;
        for (const asrv1::AudioEmbeddingWindow& window : from.audio_embeddings) {
            if (window.has_channel() && window.channel() == source_channel) {
                windows.push_back(window);
            }
        }
        return windows;
    };

    // The transcript is what it is without the embeddings, which ride along
    // on a decode of their own.
    const StreamResult plain = transcribe(embedding, options_for("tiny.en"), jfk);
    require(plain.status.ok() && plain.audio_embeddings.empty() &&
                !plain.complete.has_audio_embedding_summary(),
            "no audio embeddings and no summary unless audio_embeddings was set");
    result = transcribe(embedding, embedded, jfk);
    require(result.status.ok(), "wav with audio_embeddings transcribes OK: " +
                                    result.status.error_message());
    require(final_text(result) == final_text(plain) && result.finals.size() == plain.finals.size() &&
                result.complete.duration_ms() == plain.complete.duration_ms(),
            "audio_embeddings changes nothing about the transcript");
    require(result.got_complete && result.complete_last,
            "every embedding window arrives before the trailer");
    require(result.audio_events.empty() && result.speaker_embeddings.empty() &&
                result.language_ids.empty(),
            "the other audio models stay silent unless they were asked for");
    service_windows += static_cast<double>(result.audio_embeddings.size());

    // jfk.wav is 11 s: one full 10 s window, and a second that ends with the
    // audio and starts 10 s before.
    const std::vector<float> jfk_wide = wide_audio(jfk, Path::kInProcess, std::nullopt);
    require(jfk_wide.size() == 528000, "11 s at 48 kHz, got " + std::to_string(jfk_wide.size()));
    require_embeddings_of(result.audio_embeddings, jfk_wide, kWindow, std::nullopt, "jfk.wav");
    require(result.audio_embeddings.size() == 2 && result.audio_embeddings[1].start_ms() == 1000 &&
                result.audio_embeddings[1].end_ms() == 11000,
            "the second window covers the last 10 s");
    // A copy: `result` is reused by the cases below.
    const asrv1::AudioEmbeddingWindow first = result.audio_embeddings[0];
    const asrv1::AudioEmbeddingSummary summary = result.complete.audio_embedding_summary();
    require(result.complete.has_audio_embedding_summary() && summary.model() == id &&
                summary.window_count() == 2 && summary.dimensions() == 512 &&
                summary.embedded_duration_ms() == 11000 && summary.hop_ms() == 10000 &&
                summary.sample_rate_hz() == 48000,
            "the trailer's summary states the model, the windows, the hop and the rate the "
            "model heard");
    require(result.media_info.sample_rate_hz() == 16000,
            "MediaInfo still states the media's own rate, which is lower");

    // A recording that has a band above 8 kHz: the model hears it. The tone
    // is at 12 kHz, which the transcript's 16 kHz audio cannot carry at all.
    {
        const std::string high = make_wav(10.0, 12000.0, kWide);
        result = transcribe(embedding, embedded, high);
        require(result.status.ok(), "a 48 kHz wav: " + result.status.error_message());
        const std::vector<float> high_wide = wide_audio(high, Path::kInProcess, std::nullopt);
        require(high_wide.size() == kWindow &&
                    tone_power(high_wide, 12000.0, kWide) > 0.01,
                "the 12 kHz tone is in the 48 kHz decode");
        require_embeddings_of(result.audio_embeddings, high_wide, kWindow, std::nullopt,
                              "a 12 kHz tone");
        service_windows += static_cast<double>(result.audio_embeddings.size());
        // Had the model been given the transcript's audio, this would be
        // the embedding of near silence.
        const std::vector<float> silence(kWindow, 0.0f);
        const std::vector<float> of_silence = model->embed(silence);
        own_windows++;
        double dot = 0.0;
        for (int v = 0; v < 512; v++) {
            dot += static_cast<double>(result.audio_embeddings[0].values(v)) *
                   of_silence[static_cast<size_t>(v)];
        }
        std::println("asr-service-test: cosine between a 12 kHz tone and silence {:.3f}", dot);
        require(dot < 0.9, "a 12 kHz tone is not embedded as silence, cosine " +
                               std::to_string(dot));
        require(result.complete.audio_embedding_summary().sample_rate_hz() == 48000 &&
                    result.media_info.sample_rate_hz() == 48000,
                "here the media's rate is the model's");
    }

    // Options: a named model and overlapping windows. 30 s at a 5 s hop are
    // five windows; at the default hop, three.
    const std::string tone = make_wav(30.0, 440.0);
    const std::vector<float> tone_wide = wide_audio(tone, Path::kInProcess, std::nullopt);
    asrv1::TranscribeOptions options = embedded;
    options.mutable_audio_embeddings()->set_model(id);
    options.mutable_audio_embeddings()->set_hop_ms(5000);
    result = transcribe(embedding, options, tone);
    require(result.status.ok() && result.audio_embeddings.size() == 5,
            "hop_ms 5000 over 30 s: " + result.status.error_message() + ", " +
                std::to_string(result.audio_embeddings.size()) + " windows");
    require_embeddings_of(result.audio_embeddings, tone_wide, 240000, std::nullopt, "hop 5000");
    require(result.complete.audio_embedding_summary().window_count() == 5 &&
                result.complete.audio_embedding_summary().hop_ms() == 5000 &&
                result.complete.audio_embedding_summary().embedded_duration_ms() == 30000,
            "the summary states the hop that was used and counts the overlap once");
    service_windows += 5;

    // Bad options are refused before any media is read.
    const auto refused = [&](asrv1::TranscribeOptions bad_options, const std::string& word) {
        const StreamResult rejected = transcribe(embedding, bad_options, jfk);
        require(rejected.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    rejected.status.error_message().find(word) != std::string::npos,
                word + " is INVALID_ARGUMENT, got " + rejected.status.error_message());
        require(!rejected.got_media_info, "refused before the media is read");
    };
    options = embedded;
    options.mutable_audio_embeddings()->set_model("clap-other");
    refused(options, "'clap-other' is not loaded (loaded: clap-htsat-unfused)");
    options = embedded;
    options.mutable_audio_embeddings()->set_hop_ms(999);
    refused(options, "hop_ms 999 is not from 1000 to 10000");
    options.mutable_audio_embeddings()->set_hop_ms(10001);
    refused(options, "hop_ms 10001 is not from 1000 to 10000");

    // Per channel: each channel is decoded and embedded on its own, and
    // says which it is. Channel 0 is the speech, channel 1 is silent.
    {
        const std::string stereo = make_stereo_jfk_ch0_wav(jfk);
        options = embedded;
        options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
        result = transcribe(embedding, options, stereo);
        require(result.status.ok(),
                "stereo per channel with audio_embeddings: " + result.status.error_message());
        require(result.audio_embeddings.size() == 4,
                "two windows for each of two channels, got " +
                    std::to_string(result.audio_embeddings.size()));
        for (const uint32_t source_channel : {0U, 1U}) {
            require_embeddings_of(of_channel(result, source_channel),
                                  wide_audio(stereo, Path::kInProcess, source_channel), kWindow,
                                  source_channel, "channel " + std::to_string(source_channel));
        }
        require(of_channel(result, 0)[0].values(0) == first.values(0) &&
                    of_channel(result, 0)[0].values(511) == first.values(511) &&
                    of_channel(result, 1)[0].values(0) != first.values(0),
                "the spoken channel is embedded as the speech and the silent one is not");
        require(result.complete.audio_embedding_summary().window_count() == 4 &&
                    result.complete.audio_embedding_summary().embedded_duration_ms() == 22000,
                "the summary adds the channels up");
        service_windows += 4;
    }

    // Media shorter than a window: one window as long as the media.
    {
        const std::string brief = make_wav(1.25, 440.0);
        result = transcribe(embedding, embedded, brief);
        require(result.status.ok() && result.audio_embeddings.size() == 1 &&
                    result.audio_embeddings[0].start_ms() == 0 &&
                    result.audio_embeddings[0].end_ms() == 1250,
                "1.25 s of audio is one window of 1.25 s: " + result.status.error_message());
        require_embeddings_of(result.audio_embeddings,
                              wide_audio(brief, Path::kInProcess, std::nullopt), kWindow,
                              std::nullopt, "1.25 s");
        service_windows += 1;
    }

    // The windows are live: the first leaves while the client still holds
    // the end of the media, not after the whole upload was read.
    {
        auto stub = asrv1::AsrService::NewStub(embedding);
        grpc::ClientContext context;
        auto stream = stub->Transcribe(&context);
        asrv1::TranscribeRequest request;
        *request.mutable_options() = embedded;
        stream->Write(request);
        const size_t send_now = tone.size() - kChunk;
        for (size_t offset = 0; offset < send_now; offset += kChunk) {
            request.Clear();
            request.mutable_chunk()->set_data(
                tone.substr(offset, std::min(kChunk, send_now - offset)));
            require(stream->Write(request), "the upload is accepted");
        }
        asrv1::TranscribeResponse response;
        bool window_during_upload = false;
        size_t windows = 0;
        while (!window_during_upload && stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kAudioEmbedding) {
                window_during_upload = true;
                windows++;
                require(response.audio_embedding().index() == 0 &&
                            response.audio_embedding().end_ms() == 10000,
                        "the first window covers the first 10 s");
            }
        }
        require(window_during_upload,
                "an embedding window arrives while the client still holds the last media chunk");
        request.Clear();
        request.mutable_chunk()->set_data(tone.substr(send_now));
        stream->Write(request);
        stream->WritesDone();
        bool complete = false;
        while (stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kAudioEmbedding) {
                require(!complete, "no embedding window after the trailer");
                windows++;
            } else if (response.event_case() == asrv1::TranscribeResponse::kComplete) {
                complete = true;
                require(response.complete().audio_embedding_summary().window_count() == 3 &&
                            response.complete().audio_embedding_summary().embedded_duration_ms() ==
                                30000,
                        "30 s are three windows");
            }
        }
        const grpc::Status status = stream->Finish();
        require(status.ok() && complete && windows == 3,
                "the live stream with embedding windows completes: " + status.error_message());
        service_windows += 3;
    }

    // A folded document is the same document: the vectors stay on the typed
    // stream.
    {
        asrv1::TranscribeOptions folded = options_for("tiny.en");
        folded.set_emit_document(true);
        const StreamResult without = transcribe(embedding, folded, jfk);
        folded.mutable_audio_embeddings();
        result = transcribe(embedding, folded, jfk);
        require(result.status.ok() && without.status.ok() && result.documents == 1 &&
                    result.audio_embeddings.size() == 2,
                "emit_document and audio_embeddings together: " + result.status.error_message());
        require(result.document.SerializeAsString() == without.document.SerializeAsString(),
                "the Document is the one a request without audio_embeddings gets");
        service_windows += 2;
    }

    // The containers ffmpeg reads: a second ffmpeg decodes the same upload
    // at 48 kHz, from the pipe while it arrives or from the memfd, and one
    // per channel.
    if (!jfk_path.empty()) {
        struct Case {
            const char* label;
            std::string bytes;
            Path path;
        };
        // Opus is 48 kHz inside, whatever went in; the Matroska file holds a
        // 12 kHz tone on a 48 kHz track.
        const std::vector<Case> cases = {
            {"ogg opus over the pipe",
             generate_media("-i " + jfk_path + " -c:a libopus", ".ogg"), Path::kPipe},
            {"12 kHz tone in mkv over the pipe",
             generate_media("-f lavfi -i sine=frequency=12000:sample_rate=48000:duration=12 "
                            "-c:a flac",
                            ".mkv"),
             Path::kPipe},
            {"trailing-moov mp4 from the memfd",
             generate_media("-i " + jfk_path + " -ar 48000 -c:a aac", ".mp4"), Path::kMemfd},
        };
        for (const Case& c : cases) {
            const std::string label = c.label;
            const StreamResult without = transcribe(embedding, options_for("tiny.en"), c.bytes);
            result = transcribe(embedding, embedded, c.bytes);
            require(result.status.ok() && without.status.ok(),
                    label + " with audio_embeddings: " + result.status.error_message());
            require((result.media_info.probe_state() == asrv1::MEDIA_PROBE_STATE_NOT_PROBED) ==
                        (c.path == Path::kPipe),
                    label + " took the decode path the case is about");
            require(final_text(result) == final_text(without) &&
                        result.complete.duration_ms() == without.complete.duration_ms() &&
                        result.complete.decode_warnings_size() == 0,
                    label + ": the transcript is the one without audio_embeddings");
            const std::vector<float> wide = wide_audio(c.bytes, c.path, std::nullopt);
            require(wide.size() > 10 * kWide && wide.size() < 13 * kWide,
                    label + " is 11 or 12 s at 48 kHz, got " + std::to_string(wide.size()));
            if (label.contains("12 kHz")) {
                require(tone_power(wide, 12000.0, kWide) > 1e-4,
                        label + ": the tone is in the 48 kHz decode");
            }
            require_embeddings_of(result.audio_embeddings, wide, kWindow, std::nullopt, label);
            require(result.complete.audio_embedding_summary().window_count() == 2 &&
                        result.complete.audio_embedding_summary().sample_rate_hz() == 48000 &&
                        result.complete_last,
                    label + ": two windows and their summary before the trailer");
            service_windows += 2;
        }

        // Per channel through ffmpeg: the speech on the left of a stereo
        // mp4, a 12 kHz tone on the right.
        const std::string stereo = generate_media(
            "-i " + jfk_path + " -f lavfi -i sine=frequency=12000:sample_rate=48000:duration=11 "
            "-filter_complex '[0:a]aresample=48000[l];[l][1:a]join=inputs=2:"
            "channel_layout=stereo[a]' -map '[a]' -c:a aac -b:a 256k",
            ".mp4");
        options = embedded;
        options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
        result = transcribe(embedding, options, stereo);
        require(result.status.ok(),
                "stereo mp4 per channel with audio_embeddings: " + result.status.error_message());
        for (const uint32_t source_channel : {0U, 1U}) {
            const std::vector<float> wide = wide_audio(stereo, Path::kMemfd, source_channel);
            require((tone_power(wide, 12000.0, kWide) > 1e-4) == (source_channel == 1),
                    "the tone is on channel 1 of the 48 kHz decode only");
            require_embeddings_of(of_channel(result, source_channel), wide, kWindow,
                                  source_channel,
                                  "mp4 channel " + std::to_string(source_channel));
        }
        require(result.audio_embeddings.size() == 4 &&
                    result.complete.audio_embedding_summary().window_count() == 4,
                "two windows for each channel of the mp4");
        service_windows += 4;
    }

    // All four audio models on one stream: each hears the whole audio.
    if (with_others) {
        options = embedded;
        options.mutable_audio_events();
        options.mutable_speaker_embeddings();
        options.mutable_language_id();
        result = transcribe(embedding, options, jfk);
        require(result.status.ok() && result.audio_events.size() == 2 &&
                    result.speaker_embeddings.size() == 4 && result.language_ids.size() == 4 &&
                    result.audio_embeddings.size() == 2 && result.complete_last,
                "audio_events, speaker_embeddings, language_id and audio_embeddings together: " +
                    result.status.error_message());
        require(result.audio_embeddings[0].SerializeAsString() == first.SerializeAsString() &&
                    result.audio_events[0].tags(0).label() == "Speech" &&
                    result.speaker_embeddings[0].values_size() == 192 &&
                    result.language_ids[0].languages(0).language() == "en" &&
                    final_text(result) == final_text(plain),
                "the four models do not disturb each other or the transcript");
        require(result.complete.audio_event_summary().window_count() == 2 &&
                    result.complete.speaker_embedding_summary().window_count() == 4 &&
                    result.complete.language_id_summary().window_count() == 4 &&
                    result.complete.audio_embedding_summary().window_count() == 2,
                "the trailer carries all four summaries");
        service_windows += 2;
    }

    // GetServiceInfo: the model, where it runs, what it hears, and what it
    // is licensed as.
    {
        auto stub = asrv1::AsrService::NewStub(embedding);
        grpc::ClientContext context;
        asrv1::GetServiceInfoResponse info;
        require(stub->GetServiceInfo(&context, {}, &info).ok() &&
                    info.audio_models_size() == (with_others ? 4 : 1),
                "GetServiceInfo lists the audio models");
        const asrv1::AudioModelInfo& described = info.audio_models(info.audio_models_size() - 1);
        require(described.id() == id &&
                    described.task() == asrv1::AUDIO_MODEL_TASK_AUDIO_EMBEDDING &&
                    described.embedding_dimensions() == 512 && described.window_ms() == 10000 &&
                    described.sample_rate_hz() == 48000 && described.class_count() == 0,
                "id, task, dimensions, window and the rate the model hears");
        for (int i = 0; i + 1 < info.audio_models_size(); i++) {
            require(info.audio_models(i).sample_rate_hz() == 16000,
                    info.audio_models(i).id() + " hears the transcript's 16 kHz audio");
        }
        require(on_tested_device(config, described.device()),
                "the " + config.backend + " backend's audio embedding model is on its device: " +
                    described.device());
        require(described.compute_nodes() > 0 &&
                    described.compute_nodes_on_device() == described.compute_nodes(),
                "every compute node is on the device");
        require(described.weights_bytes() > 110'000'000 && described.compute_bytes() > 0,
                "memory is reported");
        require(described.license() == "Apache-2.0" && !described.non_commercial() &&
                    described.source_url() == pin->source_url() &&
                    described.weights_sha256() == pin->weights_sha256,
                "licence, origin and hash are the pinned ones");
    }

    const std::string metrics = http_get_metrics(metrics_port);
    const auto windows_after =
        scrape_metric_value(metrics, "grpc_asr_audio_embedding_windows_total");
    const auto off_device =
        scrape_metric_value(metrics, "grpc_asr_audio_model_off_device_nodes_total");
    const auto seconds =
        scrape_metric_value(metrics, "grpc_asr_audio_embedding_inference_seconds_total");
    require(windows_after.has_value() &&
                *windows_after == *windows_before + service_windows + own_windows,
            "grpc_asr_audio_embedding_windows_total counts every window: " +
                std::to_string(*windows_after - *windows_before) + " of " +
                std::to_string(service_windows + own_windows));
    require(off_device.has_value() && *off_device == 0.0,
            "grpc_asr_audio_model_off_device_nodes_total stays 0");
    require(seconds.has_value() && *seconds > 0.0,
            "grpc_asr_audio_embedding_inference_seconds_total moves");
    server->Shutdown();
    return true;
}

// Descriptions in words on the Transcribe stream
// (TranscribeOptions.audio_captions), under the same rules as the other
// audio models: the refusals need no model, and the caption cases run
// qwen3-asr-0.6b from <models_dir>/audio/qwen3-asr-0.6b, the small model of
// the same construction as the captioner that this build's catalogue marks
// as a stand-in. It writes what is spoken, which is what makes its output
// checkable: jfk.wav has one well-known sentence in it. Returns false when
// the caption cases did not run.
bool verify_audio_captions(const std::shared_ptr<grpc::Channel>& channel, asr::Config config,
                           asr::engine::ModelPool& pool, const std::string& jfk,
                           uint16_t metrics_port) {
    // The suite's main server loaded no audio model.
    asrv1::TranscribeOptions captioned = options_for("tiny.en");
    captioned.mutable_audio_captions();
    StreamResult result = transcribe(channel, captioned, jfk);
    require(result.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION &&
                result.status.error_message().find("GRPC_ASR_AUDIO_CAPTION_MODELS") !=
                    std::string::npos,
            "audio_captions on a server without a model is FAILED_PRECONDITION, got " +
                result.status.error_message());
    require(result.finals.empty() && result.audio_captions.empty() && !result.got_complete,
            "a refused request for captions is not answered with a transcript");
    {
        asrv1::TranscribeOptions remote = captioned;
        remote.mutable_remote()->set_url("http://localhost:8000/v1/audio/transcriptions");
        result = transcribe(channel, remote, jfk);
        require(result.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    result.status.error_message().find("audio_captions cannot be combined "
                                                       "with remote") != std::string::npos,
                "audio_captions with remote is INVALID_ARGUMENT, got " +
                    result.status.error_message());
    }

    // Startup refusals. Each is a server that does not start.
    const auto startup_error = [&](const asr::Config& bad) {
        try {
            asr::engine::AudioModels models(bad, pool);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const std::string id = "qwen3-asr-0.6b";
    const asr::engine::AudioModelCatalogEntry* pin = asr::engine::find_audio_model(id);
    require(pin != nullptr && pin->stand_in, "qwen3-asr-0.6b is in the catalogue as a stand-in");
    const std::filesystem::path work = std::filesystem::temp_directory_path() /
                                       ("grpc-asr-audio-caption-" + std::to_string(::getpid()));
    std::filesystem::create_directories(work / "audio" / id);
    asr::Config bad = config;
    bad.models_dir = work.string();
    bad.audio_caption_models = {"qwen-huge"};
    std::string message = startup_error(bad);
    require(message.starts_with("GRPC_ASR_AUDIO_CAPTION_MODELS") &&
                message.find("'qwen-huge' is not an audio caption model") != std::string::npos &&
                message.find("(known: qwen3-omni-captioner, qwen3-asr-0.6b)") !=
                    std::string::npos,
            "an unknown caption model id stops startup and lists the known ids: " + message);
    // A model of another task is not a caption model.
    bad.audio_caption_models = {"clap-htsat-unfused"};
    message = startup_error(bad);
    require(message.find("'clap-htsat-unfused' is not an audio caption model") !=
                std::string::npos,
            "an embedding model named as a caption model stops startup: " + message);
    bad.audio_caption_models = {id};
    message = startup_error(bad);
    require(message.find("has no file at") != std::string::npos &&
                message.find(std::string(pin->weights_file)) != std::string::npos &&
                message.find("scripts/fetch-audio-models.sh qwen3-asr-0.6b") !=
                    std::string::npos &&
                message.find("Apache-2.0") != std::string::npos,
            "missing weights stop startup and name the download script and licence: " + message);
    {
        std::ofstream(work / "audio" / id / std::string(pin->weights_file)) << "not the weights";
    }
    message = startup_error(bad);
    std::filesystem::remove_all(work);
    require(message.find("is not the file this build pins") != std::string::npos,
            "weights that are not the pinned bytes stop startup: " + message);

    const std::string model_dir = asr::engine::audio_model_dir(config.models_dir, id);
    if (!std::filesystem::exists(model_dir + "/" + std::string(pin->weights_file)) ||
        !std::filesystem::exists(model_dir + "/" + std::string(pin->head_file))) {
        return false;
    }

    // The sound event tagger rides along when it is provisioned, to show a
    // caption model shares a stream with a model of the other kind.
    const bool with_events = std::filesystem::exists(
        asr::engine::audio_model_dir(config.models_dir, "ced-tiny") + "/model.safetensors");
    config.audio_caption_models = {id};
    if (with_events) {
        config.audio_event_models = {"ced-tiny"};
    }
    asr::engine::AudioModels audio_models(config, pool);
    asr::AsrServiceImpl service(config, pool, audio_models);
    int port = 0;
    grpc::ServerBuilder builder;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    require(server != nullptr, "audio caption server started");
    auto captioning = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                          grpc::InsecureChannelCredentials());
    asr::engine::AudioCaptionModel* model = audio_models.caption_model("");
    require(model != nullptr && model->id() == id && model->sample_rate() == 16000 &&
                audio_models.caption_model(id) == model &&
                audio_models.caption_model("other") == nullptr,
            "the loaded caption model hears the transcript's 16 kHz audio");

    const auto windows_before = scrape_metric_value(http_get_metrics(metrics_port),
                                                    "grpc_asr_audio_caption_windows_total");
    const auto tokens_before = scrape_metric_value(http_get_metrics(metrics_port),
                                                   "grpc_asr_audio_caption_tokens_total");
    require(windows_before.has_value() && tokens_before.has_value(),
            "the caption counters are exported");
    // Captions the service sent, and captions this test asked the model for
    // itself to compare: the counters see only the service's.
    double service_windows = 0;
    double service_tokens = 0;
    const auto count = [&](const StreamResult& from) {
        service_windows += static_cast<double>(from.audio_captions.size());
        for (const asrv1::AudioCaptionWindow& window : from.audio_captions) {
            service_tokens += window.generated_tokens();
        }
    };

    // The media's 16 kHz audio, decoded here the way the service decodes a
    // WAV, one channel or the mixdown.
    const auto pcm_of = [](const std::string& bytes, std::optional<uint32_t> source_channel) {
        asr::media::ByteStream stream;
        stream.append(bytes.data(), bytes.size());
        stream.complete();
        asr::media::AudioAtRate audio(stream, true, 16000, source_channel);
        std::vector<float> pcm;
        std::vector<float> buffer(16000);
        while (const size_t got = audio.read(buffer.data(), buffer.size())) {
            pcm.insert(pcm.end(), buffer.begin(),
                       buffer.begin() + static_cast<std::ptrdiff_t>(got));
        }
        return pcm;
    };
    const auto of_channel = [](const StreamResult& from, uint32_t source_channel) {
        std::vector<asrv1::AudioCaptionWindow> windows;
        for (const asrv1::AudioCaptionWindow& window : from.audio_captions) {
            if (window.has_channel() && window.channel() == source_channel) {
                windows.push_back(window);
            }
        }
        return windows;
    };
    const std::string sentence = "ask not what your country can do for you";

    // The transcript is what it is without captions, and they ride along.
    const StreamResult plain = transcribe(captioning, options_for("tiny.en"), jfk);
    require(plain.status.ok() && plain.audio_captions.empty() &&
                !plain.complete.has_audio_caption_summary(),
            "no captions and no summary unless audio_captions was set");
    result = transcribe(captioning, captioned, jfk);
    require(result.status.ok(), "wav with audio_captions transcribes OK: " +
                                    result.status.error_message());
    require(final_text(result) == final_text(plain),
            "audio_captions changes nothing about the transcript");
    require(result.got_complete && result.complete_last,
            "every caption arrives before the trailer");
    require(result.audio_events.empty() && !result.complete.has_audio_event_summary(),
            "a loaded tagger stays silent unless audio_events was set");
    count(result);

    // jfk.wav is 11 s and the default window is 30 s: one caption of all of
    // it, and it is what the model writes about the media's own audio.
    require(result.audio_captions.size() == 1,
            "11 s are one caption, got " + std::to_string(result.audio_captions.size()));
    const asrv1::AudioCaptionWindow first = result.audio_captions[0];
    require(first.index() == 0 && first.start_ms() == 0 && first.end_ms() == 11000 &&
                first.model() == id && !first.has_channel(),
            "the caption covers the 11 s of the mixdown and names its model");
    require(first.text().find(sentence) != std::string::npos,
            "the caption is of this audio: " + first.text());
    require(first.prompt_tokens() > 140 && first.prompt_tokens() < 180 &&
                first.generated_tokens() > 10 && first.generated_tokens() < 64 &&
                !first.truncated(),
            "the caption carries its token counts: " + std::to_string(first.prompt_tokens()) +
                " prompt, " + std::to_string(first.generated_tokens()) + " generated");
    const std::vector<float> jfk_pcm = pcm_of(jfk, std::nullopt);
    require(jfk_pcm.size() == 176000, "jfk.wav is 11 s at 16 kHz");
    {
        const asr::engine::AudioCaption own = model->caption(jfk_pcm, 512);
        require(own.text == first.text() && own.prompt_tokens == first.prompt_tokens() &&
                    own.generated_tokens == first.generated_tokens(),
                "the caption is the model's description of the media's 16 kHz audio");
    }
    const asrv1::AudioCaptionSummary summary = result.complete.audio_caption_summary();
    require(result.complete.has_audio_caption_summary() && summary.model() == id &&
                summary.window_count() == 1 && summary.captioned_duration_ms() == 11000 &&
                summary.window_ms() == 30000 && summary.max_tokens() == 512 &&
                summary.generated_tokens() == first.generated_tokens() &&
                summary.truncated_count() == 0,
            "the summary states the window and the limit that were used and adds up the "
            "captions");

    // A shorter window and a tight token limit: 5 s, 5 s and a last second,
    // each cut where the limit says.
    asrv1::TranscribeOptions options = captioned;
    options.mutable_audio_captions()->set_model(id);
    options.mutable_audio_captions()->set_window_ms(5000);
    options.mutable_audio_captions()->set_max_tokens(16);
    result = transcribe(captioning, options, jfk);
    require(result.status.ok() && result.audio_captions.size() == 3,
            "5 s windows over 11 s are three captions: " + result.status.error_message() + ", " +
                std::to_string(result.audio_captions.size()) + " captions");
    count(result);
    {
        const uint64_t starts[] = {0, 5000, 10000};
        const uint64_t ends[] = {5000, 10000, 11000};
        uint32_t truncated = 0;
        uint64_t generated = 0;
        for (uint32_t i = 0; i < 3; i++) {
            const asrv1::AudioCaptionWindow& window = result.audio_captions[i];
            require(window.index() == i && window.start_ms() == starts[i] &&
                        window.end_ms() == ends[i],
                    "caption " + std::to_string(i) + " covers " +
                        std::to_string(window.start_ms()) + " to " +
                        std::to_string(window.end_ms()) + " ms");
            require(window.generated_tokens() <= 16 &&
                        window.truncated() == (window.generated_tokens() == 16),
                    "a caption stops at the request's token limit and says so");
            truncated += window.truncated() ? 1 : 0;
            generated += window.generated_tokens();
        }
        const std::span<const float> second(jfk_pcm.data() + 80000, 80000);
        const asr::engine::AudioCaption own = model->caption(second, 16);
        require(own.text == result.audio_captions[1].text() &&
                    own.truncated == result.audio_captions[1].truncated(),
                "the second caption is the model's description of seconds 5 to 10");
        const asrv1::AudioCaptionSummary& short_summary = result.complete.audio_caption_summary();
        require(short_summary.window_count() == 3 &&
                    short_summary.captioned_duration_ms() == 11000 &&
                    short_summary.window_ms() == 5000 && short_summary.max_tokens() == 16 &&
                    short_summary.generated_tokens() == generated &&
                    short_summary.truncated_count() == truncated,
                "the summary counts the captions, their tokens and the ones cut short");
        require(truncated >= 1, "16 tokens cut at least one 5 s caption short");
    }

    // Bad options are refused before any media is read.
    const auto refused = [&](asrv1::TranscribeOptions bad_options, const std::string& word) {
        const StreamResult rejected = transcribe(captioning, bad_options, jfk);
        require(rejected.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    rejected.status.error_message().find(word) != std::string::npos,
                word + " is INVALID_ARGUMENT, got " + rejected.status.error_message());
        require(!rejected.got_media_info, "refused before the media is read");
    };
    options = captioned;
    options.mutable_audio_captions()->set_model("qwen-other");
    refused(options, "'qwen-other' is not loaded (loaded: qwen3-asr-0.6b)");
    options = captioned;
    options.mutable_audio_captions()->set_window_ms(4999);
    refused(options, "window_ms 4999 is not from 5000 to 60000");
    options.mutable_audio_captions()->set_window_ms(60001);
    refused(options, "window_ms 60001 is not from 5000 to 60000");
    options = captioned;
    options.mutable_audio_captions()->set_max_tokens(15);
    refused(options, "max_tokens 15 is not from 16 to 1024");
    options.mutable_audio_captions()->set_max_tokens(1025);
    refused(options, "max_tokens 1025 is not from 16 to 1024");

    // Per channel: each channel is described on its own and says which it
    // is. Channel 0 is the speech, channel 1 is silent.
    {
        const std::string stereo = make_stereo_jfk_ch0_wav(jfk);
        options = captioned;
        options.set_channel_mode(asrv1::CHANNEL_MODE_PER_CHANNEL);
        options.mutable_audio_captions()->set_max_tokens(64);
        result = transcribe(captioning, options, stereo);
        require(result.status.ok(),
                "stereo per channel with audio_captions: " + result.status.error_message());
        count(result);
        require(result.audio_captions.size() == 2 && of_channel(result, 0).size() == 1 &&
                    of_channel(result, 1).size() == 1,
                "one caption for each of two channels, got " +
                    std::to_string(result.audio_captions.size()));
        require(of_channel(result, 0)[0].text().find(sentence) != std::string::npos &&
                    of_channel(result, 1)[0].text().find(sentence) == std::string::npos,
                "the spoken channel is described as the speech and the silent one is not: '" +
                    of_channel(result, 0)[0].text() + "' and '" +
                    of_channel(result, 1)[0].text() + "'");
        require(of_channel(result, 0)[0].index() == 0 && of_channel(result, 1)[0].index() == 0 &&
                    of_channel(result, 1)[0].end_ms() == 11000,
                "each channel numbers its own captions");
        require(result.complete.audio_caption_summary().window_count() == 2 &&
                    result.complete.audio_caption_summary().captioned_duration_ms() == 22000,
                "the summary adds the channels up");
    }

    // Media of under a second gets no caption, and a summary that says so.
    {
        options = captioned;
        result = transcribe(captioning, options, make_wav(0.9, 440.0));
        require(result.status.ok() && result.audio_captions.empty() &&
                    result.complete.has_audio_caption_summary() &&
                    result.complete.audio_caption_summary().window_count() == 0 &&
                    result.complete.audio_caption_summary().captioned_duration_ms() == 0,
                "0.9 s of audio is transcribed and not described: " +
                    result.status.error_message());
    }

    // The captions are live: the first leaves while the client still holds
    // the end of the media, not after the whole upload was read.
    {
        const std::string tone = make_wav(20.0, 440.0);
        options = captioned;
        options.mutable_audio_captions()->set_window_ms(10000);
        options.mutable_audio_captions()->set_max_tokens(16);
        auto stub = asrv1::AsrService::NewStub(captioning);
        grpc::ClientContext context;
        auto stream = stub->Transcribe(&context);
        asrv1::TranscribeRequest request;
        *request.mutable_options() = options;
        stream->Write(request);
        const size_t send_now = tone.size() - kChunk;
        for (size_t offset = 0; offset < send_now; offset += kChunk) {
            request.Clear();
            request.mutable_chunk()->set_data(
                tone.substr(offset, std::min(kChunk, send_now - offset)));
            require(stream->Write(request), "the upload is accepted");
        }
        asrv1::TranscribeResponse response;
        bool caption_during_upload = false;
        size_t captions = 0;
        while (!caption_during_upload && stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kAudioCaption) {
                caption_during_upload = true;
                captions++;
                service_tokens += response.audio_caption().generated_tokens();
                require(response.audio_caption().index() == 0 &&
                            response.audio_caption().end_ms() == 10000,
                        "the first caption covers the first 10 s");
            }
        }
        require(caption_during_upload,
                "a caption arrives while the client still holds the last media chunk");
        request.Clear();
        request.mutable_chunk()->set_data(tone.substr(send_now));
        stream->Write(request);
        stream->WritesDone();
        bool complete = false;
        while (stream->Read(&response)) {
            if (response.event_case() == asrv1::TranscribeResponse::kAudioCaption) {
                require(!complete, "no caption after the trailer");
                captions++;
                service_tokens += response.audio_caption().generated_tokens();
            } else if (response.event_case() == asrv1::TranscribeResponse::kComplete) {
                complete = true;
                require(response.complete().audio_caption_summary().window_count() == 2 &&
                            response.complete().audio_caption_summary().captioned_duration_ms() ==
                                20000,
                        "20 s are two captions");
            }
        }
        const grpc::Status status = stream->Finish();
        require(status.ok() && complete && captions == 2,
                "the live stream with captions completes: " + status.error_message());
        service_windows += 2;
    }

    // A folded document is the same document: captions stay on the typed
    // stream.
    {
        asrv1::TranscribeOptions folded = options_for("tiny.en");
        folded.set_emit_document(true);
        const StreamResult without = transcribe(captioning, folded, jfk);
        folded.mutable_audio_captions()->set_max_tokens(16);
        result = transcribe(captioning, folded, jfk);
        require(result.status.ok() && without.status.ok() && result.documents == 1 &&
                    result.audio_captions.size() == 1,
                "emit_document and audio_captions together: " + result.status.error_message());
        require(result.document.SerializeAsString() == without.document.SerializeAsString(),
                "the Document is the one a request without audio_captions gets");
        count(result);
    }

    // A caption model and a tagger on one stream: each hears the whole
    // audio.
    if (with_events) {
        options = captioned;
        options.mutable_audio_events();
        result = transcribe(captioning, options, jfk);
        require(result.status.ok() && result.audio_events.size() == 2 &&
                    result.audio_captions.size() == 1 && result.complete_last,
                "audio_events and audio_captions together: " + result.status.error_message());
        require(result.audio_captions[0].SerializeAsString() == first.SerializeAsString() &&
                    result.audio_events[0].tags(0).label() == "Speech" &&
                    final_text(result) == final_text(plain),
                "the two models do not disturb each other or the transcript");
        require(result.complete.audio_event_summary().window_count() == 2 &&
                    result.complete.audio_caption_summary().window_count() == 1,
                "the trailer carries both summaries");
        count(result);
    }

    // GetServiceInfo: the model, where it runs, what it hears, and what it
    // is licensed as.
    {
        auto stub = asrv1::AsrService::NewStub(captioning);
        grpc::ClientContext context;
        asrv1::GetServiceInfoResponse info;
        require(stub->GetServiceInfo(&context, {}, &info).ok() &&
                    info.audio_models_size() == (with_events ? 2 : 1),
                "GetServiceInfo lists the audio models");
        const asrv1::AudioModelInfo& described = info.audio_models(info.audio_models_size() - 1);
        require(described.id() == id &&
                    described.task() == asrv1::AUDIO_MODEL_TASK_AUDIO_CAPTION &&
                    described.stand_in() && described.window_ms() == 60000 &&
                    described.sample_rate_hz() == 16000 && described.class_count() == 0 &&
                    described.embedding_dimensions() == 0,
                "id, task, the stand-in mark, the longest window and the rate the model hears");
        require(on_tested_device(config, described.device()),
                "the " + config.backend + " backend's caption model is on its device: " +
                    described.device());
        require(described.compute_nodes() > 0 &&
                    described.compute_nodes_on_device() == described.compute_nodes(),
                "every compute node is on the device");
        require(described.weights_bytes() > 900'000'000 && described.compute_bytes() > 0,
                "memory is reported");
        require(described.license() == "Apache-2.0" && !described.non_commercial() &&
                    described.source_url() == pin->source_url() &&
                    described.weights_sha256() == pin->weights_sha256,
                "licence, origin and hash are the pinned ones");
        if (with_events) {
            require(!info.audio_models(0).stand_in() && info.audio_models(0).host_bytes() == 0,
                    "a model that is what it says is not marked as a stand-in");
        }
    }

    const std::string metrics = http_get_metrics(metrics_port);
    const auto windows_after = scrape_metric_value(metrics, "grpc_asr_audio_caption_windows_total");
    const auto tokens_after = scrape_metric_value(metrics, "grpc_asr_audio_caption_tokens_total");
    const auto off_device =
        scrape_metric_value(metrics, "grpc_asr_audio_model_off_device_nodes_total");
    const auto seconds =
        scrape_metric_value(metrics, "grpc_asr_audio_caption_inference_seconds_total");
    require(windows_after.has_value() && *windows_after == *windows_before + service_windows,
            "grpc_asr_audio_caption_windows_total counts every caption the service wrote: " +
                std::to_string(*windows_after - *windows_before) + " of " +
                std::to_string(service_windows));
    require(tokens_after.has_value() && *tokens_after == *tokens_before + service_tokens,
            "grpc_asr_audio_caption_tokens_total counts every token the service wrote: " +
                std::to_string(*tokens_after - *tokens_before) + " of " +
                std::to_string(service_tokens));
    require(off_device.has_value() && *off_device == 0.0,
            "grpc_asr_audio_model_off_device_nodes_total stays 0");
    require(seconds.has_value() && *seconds > 0.0,
            "grpc_asr_audio_caption_inference_seconds_total moves");
    server->Shutdown();
    return true;
}

void verify_service_info(const std::shared_ptr<grpc::Channel>& channel, const asr::Config& config) {
    auto stub = asrv1::AsrService::NewStub(channel);
    grpc::ClientContext context;
    asrv1::GetServiceInfoRequest request;
    asrv1::GetServiceInfoResponse info;
    require(stub->GetServiceInfo(&context, request, &info).ok(), "GetServiceInfo OK");
    require(!info.version().empty(), "version reported");
    require(!info.whisper_version().empty(), "whisper version reported");
    // The backend the pool was started on (GRPC_ASR_TEST_BACKEND), as text and
    // as the typed enum.
    require(info.backend() == config.backend,
            "backend reported as " + config.backend + ", got " + info.backend());
    const auto expected_backend = asr::parse_compute_backend(config.backend);
    require(expected_backend.has_value() && info.has_backend_enum() &&
                info.backend_enum() == *expected_backend,
            "backend_enum reported for " + config.backend);
    {
        asrv1::GetServiceInfoResponse metal_info;
        asr::populate_service_info_backend("metal", &metal_info);
        require(metal_info.backend() == "metal" && metal_info.has_backend_enum() &&
                    metal_info.backend_enum() == asrv1::COMPUTE_BACKEND_METAL,
                "metal maps to COMPUTE_BACKEND_METAL");

        asrv1::GetServiceInfoResponse cuda_info;
        asr::populate_service_info_backend("cuda", &cuda_info);
        require(cuda_info.backend() == "cuda" && cuda_info.has_backend_enum() &&
                    cuda_info.backend_enum() == asrv1::COMPUTE_BACKEND_CUDA,
                "cuda maps to COMPUTE_BACKEND_CUDA");

        asrv1::GetServiceInfoResponse ov_info;
        asr::populate_service_info_backend("openvino", &ov_info);
        require(ov_info.backend() == "openvino" && ov_info.has_backend_enum() &&
                    ov_info.backend_enum() == asrv1::COMPUTE_BACKEND_OPENVINO,
                "openvino maps to COMPUTE_BACKEND_OPENVINO");

        asrv1::GetServiceInfoResponse unknown_info;
        asr::populate_service_info_backend("vulkan", &unknown_info);
        require(unknown_info.backend() == "vulkan" && !unknown_info.has_backend_enum(),
                "unknown compute backend leaves backend_enum unset and preserves raw");
    }
    require(info.models_size() == 1 && info.models(0) == "tiny.en", "models reported");
    require(info.max_media_bytes() > 0 && info.max_duration_ms() > 0, "caps reported");
    require(info.ui().title() == "ASR" && info.ui().path() == "/ui/asr" &&
                !info.ui().description().empty(),
            "ui advertisement reported for the demo shell");
    require(info.min_window_seconds() == std::min(config.min_window_seconds, config.window_seconds) &&
                info.max_window_seconds() == config.window_seconds,
            "window bounds reported on GetServiceInfo");
    require(info.warmed_up(), "warmed_up=true reported on GetServiceInfo");
    require(!info.remote_enabled(), "remote_enabled=false reported when allowlist is unset");
}

void verify_prometheus_metrics(uint16_t metrics_port, const std::string& backend) {
    const std::string body = http_get_metrics(metrics_port);
    auto expect_ge = [&](std::string_view series, double min_val) {
        const auto got = scrape_metric_value(body, series);
        require(got.has_value() && *got >= min_val,
                "metric " + std::string(series) + " >= " + std::to_string(min_val) +
                    ", got " + (got.has_value() ? std::to_string(*got) : "missing"));
    };
    auto expect_eq = [&](std::string_view series, double expected) {
        const auto got = scrape_metric_value(body, series);
        require(got.has_value() && *got == expected,
                "metric " + std::string(series) + " == " + std::to_string(expected) +
                    ", got " + (got.has_value() ? std::to_string(*got) : "missing"));
    };

    expect_ge("grpc_asr_stream_end_total{result=\"ok\"}", 1.0);
    expect_ge("grpc_asr_stream_end_total{result=\"unknown_container\"}", 1.0);
    expect_eq("grpc_asr_states_total{model=\"tiny.en\"}", 1.0);
    expect_eq("grpc_asr_states_busy{model=\"tiny.en\"}", 0.0);
    expect_eq("grpc_asr_streams_active", 0.0);
    expect_eq("grpc_asr_upload_bytes_resident", 0.0);
    expect_eq("grpc_asr_memfd_bytes_resident", 0.0);
    expect_ge("grpc_asr_first_segment_seconds_count{model=\"tiny.en\",path=\"live\"}", 1.0);
    expect_ge("grpc_asr_realtime_factor_count{model=\"tiny.en\",backend=\"" + backend + "\"}", 1.0);
    expect_ge("grpc_asr_windows_total", 1.0);
    expect_ge("grpc_asr_audio_seconds_total{model=\"tiny.en\"}", 1.0);
    expect_ge("grpc_asr_warmup_seconds", 0.0);
    // The cut wav and the cut stereo wav of verify_decode_warnings; the
    // ffmpeg cases only run where ffmpeg is installed.
    expect_ge("grpc_asr_decode_warnings_total{code=\"shorter_than_declared\"}", 2.0);
    expect_ge("grpc_asr_decode_warnings_total{code=\"decoder_errors\"}", 0.0);
}

std::string run_server_until_listening(const std::string& binary, const std::string& models_dir,
                                       bool warmup) {
    std::string log_path = "/tmp/grpc-asr-boot-XXXXXX.log";
    const int log_fd = mkstemps(log_path.data(), 4);
    require(log_fd >= 0, "temp boot log");
    const uint16_t listen_port = pick_free_port();

    const pid_t pid = ::fork();
    require(pid >= 0, "fork server subprocess");
    if (pid == 0) {
        ::dup2(log_fd, STDOUT_FILENO);
        ::dup2(log_fd, STDERR_FILENO);
        ::close(log_fd);
        ::setenv("GRPC_ASR_BACKEND", "cpu", 1);
        ::setenv("GRPC_ASR_MODELS_DIR", models_dir.c_str(), 1);
        ::setenv("GRPC_ASR_MODELS", "tiny.en", 1);
        ::setenv("GRPC_ASR_CONCURRENCY", "1", 1);
        ::setenv("GRPC_ASR_THREADS", "2", 1);
        const std::string addr = "127.0.0.1:" + std::to_string(listen_port);
        ::setenv("GRPC_ASR_LISTEN_ADDRESS", addr.c_str(), 1);
        ::setenv("GRPC_ASR_WARMUP", warmup ? "1" : "0", 1);
        ::execl(binary.c_str(), binary.c_str(), static_cast<char*>(nullptr));
        ::_exit(127);
    }
    ::close(log_fd);

    const bool ready = eventually(
        [&] { return slurp(log_path).find("grpc-asr listening on") != std::string::npos; },
        std::chrono::seconds(30));

    if (ready) {
        auto ch = grpc::CreateChannel("127.0.0.1:" + std::to_string(listen_port),
                                      grpc::InsecureChannelCredentials());
        auto stub = asrv1::AsrService::NewStub(ch);
        grpc::ClientContext ctx;
        asrv1::GetServiceInfoRequest req;
        asrv1::GetServiceInfoResponse info;
        require(stub->GetServiceInfo(&ctx, req, &info).ok(), "subprocess GetServiceInfo OK");
        require(info.warmed_up() == warmup, "subprocess GetServiceInfo.warmed_up matches env");
    }

    ::kill(pid, SIGTERM);
    int status = 0;
    ::waitpid(pid, &status, 0);
    const std::string output = slurp(log_path);
    std::remove(log_path.c_str());
    require(ready, "server reached listening state; log:\n" + output);
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "server exited cleanly on SIGTERM");
    return output;
}

void verify_startup_fails_loud(const std::string& models_dir) {
    const char* binary = env_or_null("GRPC_ASR_SERVER_BINARY");
    require(binary != nullptr, "GRPC_ASR_SERVER_BINARY set by ctest");

    // A missing model must stop the process at startup, whatever the
    // backend.
    std::string command = std::string("timeout 30 ") + binary +
                          " >/dev/null 2>&1";
    std::string env = "GRPC_ASR_BACKEND=cpu GRPC_ASR_MODELS_DIR=" + models_dir +
                      " GRPC_ASR_MODELS=no-such-model ";
    int code = std::system((env + command).c_str());
    require(WIFEXITED(code) && WEXITSTATUS(code) == 1,
            "missing model exits 1 at startup, got " + std::to_string(WEXITSTATUS(code)));

    // #18: Corrupt/stub model weights fail fast with exit 1 before listening.
    std::string bad_dir_tpl = "/tmp/grpc-asr-bad-model-XXXXXX";
    char* bad_dir_raw = ::mkdtemp(bad_dir_tpl.data());
    require(bad_dir_raw != nullptr, "mkdtemp for corrupt model dir");
    const std::filesystem::path bad_dir(bad_dir_raw);
    const std::filesystem::path bad_file = bad_dir / "ggml-bad.bin";
    {
        std::ofstream out(bad_file, std::ios::binary);
        out << "not a valid ggml whisper weight file";
    }
    std::string bad_log = (bad_dir / "boot.log").string();
    env = "GRPC_ASR_BACKEND=cpu GRPC_ASR_MODELS_DIR=" + bad_dir.string() +
          " GRPC_ASR_MODELS=bad ";
    code = std::system((env + "timeout 30 " + binary + " >" + bad_log + " 2>&1").c_str());
    const std::string bad_output = slurp(bad_log);
    std::filesystem::remove_all(bad_dir);
    require(WIFEXITED(code) && WEXITSTATUS(code) == 1,
            "corrupt model exits 1 at startup, got " + std::to_string(WEXITSTATUS(code)));
    require(bad_output.find("grpc-asr listening on") == std::string::npos,
            "corrupt model fails before listening");

    // #18: Startup warmup enabled logs one warmup line per state before
    // listening; GRPC_ASR_WARMUP=0 logs none.
    const std::string warm_log = run_server_until_listening(binary, models_dir, /*warmup=*/true);
    const size_t warm_pos = warm_log.find("grpc-asr warmup: tiny.en state 0 ");
    const size_t listen_pos = warm_log.find("grpc-asr listening on");
    require(warm_pos != std::string::npos && warm_pos < listen_pos,
            "warmup=1 logs warmup line before listening; log:\n" + warm_log);
    require(warm_log.find("grpc-asr warmup:", warm_pos + 1) == std::string::npos,
            "warmup=1 logs exactly one warmup line for concurrency=1");

    const std::string cold_log = run_server_until_listening(binary, models_dir, /*warmup=*/false);
    require(cold_log.find("grpc-asr warmup:") == std::string::npos,
            "GRPC_ASR_WARMUP=0 suppresses warmup log lines; log:\n" + cold_log);

    // When this build has no CUDA backend, asking for it must also die at
    // startup, before any RPC.
    if (ggml_backend_reg_by_name("CUDA") == nullptr) {
        env = "GRPC_ASR_BACKEND=cuda GRPC_ASR_MODELS_DIR=" + models_dir +
              " GRPC_ASR_MODELS=tiny.en ";
        code = std::system((env + command).c_str());
        require(WIFEXITED(code) && WEXITSTATUS(code) == 1,
                "unavailable backend exits 1 at startup");
    } else {
        std::println("note: CUDA backend present in this build; skipping the "
                     "missing-backend sub-case");
    }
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

    asr::Config config;
    config.backend = "cpu";
    if (const char* backend = env_or_null("GRPC_ASR_TEST_BACKEND")) {
        config.backend = backend;
        // The two backends this test is registered for. The cases below
        // name the device each one must report.
        require(config.backend == "cpu" || config.backend == "metal",
                "GRPC_ASR_TEST_BACKEND must be cpu or metal");
    }
    config.models_dir = std::filesystem::path(model).parent_path().string();
    config.models = {"tiny.en"};
    config.concurrency = 1;
    // A window smaller than the fixture makes the during-upload assertion
    // possible.
    // The media timeline cases (GRPC_ASR_TEST_MEDIA_TIMELINE_ONLY) compare
    // times against a reference decoded in one window.
    config.window_seconds = env_or_null("GRPC_ASR_TEST_MEDIA_TIMELINE_ONLY") ? 30 : 10;
    config.threads = 4;

    try {
        asr::MetricsHttpServer metrics("127.0.0.1:0");
        asr::engine::ModelPool pool(config);
        asr::engine::AudioModels audio_models(config, pool);
        asr::AsrServiceImpl service(config, pool, audio_models);

        int port = 0;
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(&service);
        auto server = builder.BuildAndStart();
        require(server != nullptr, "server started");
        auto channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                           grpc::InsecureChannelCredentials());

        if (env_or_null("GRPC_ASR_TEST_MEDIA_TIMELINE_ONLY")) {
#ifdef GRPC_ASR_TEST_NATIVE_DEMUX
            require(have_ffmpeg(), "timeline fixtures require ffmpeg");
            verify_native_duration_cap(config, pool);
            verify_native_media_timeline(channel, sample);
            verify_service_info(channel, config);
            server->Shutdown();
            std::println("asr-service-test native timeline passed (loopback TCP RPC)");
            return 0;
#else
            throw std::runtime_error("timeline mode requires GRPC_ASR_NATIVE_DEMUX");
#endif
        }
        verify_wav(channel, jfk);
        verify_streaming_during_upload(channel, jfk);
        verify_document(channel, jfk);
        verify_document_hash_waits_for_upload(channel, jfk);
        verify_silence(channel);
        verify_per_channel_stereo(channel, config, jfk);
        verify_window_stall_and_clamping(config, pool, jfk);
        verify_trailer_to_gone_client("127.0.0.1:" + std::to_string(port), service);
        {
            // Forty minutes of low hiss: whisper decodes it into no segment
            // at all, so nothing is ever written, and a server that ignored
            // the call would decode it for half a minute or more after the
            // client left, well past the bounds asserted below.
            const std::string hiss = make_hiss_wav(2400.0);
            verify_cancel_without_speech(channel, service, hiss, jfk);
            verify_deadline_without_speech(channel, service, hiss);
            verify_cancel_while_queued(channel, service, hiss, jfk);
            verify_queue_timeout(config, pool, channel, hiss, jfk, metrics.port());
        }
        verify_error_matrix(channel, config, pool);
        verify_english_only_model(channel, jfk);
        verify_decode_warnings(channel, jfk, have_ffmpeg() ? sample : nullptr);
        verify_byte_cap(config, pool);
        verify_service_info(channel, config);
        if (!verify_audio_events(channel, config, pool, jfk, metrics.port())) {
            const int missing =
                missing_model_input("no ced-tiny weights under " + config.models_dir + "/audio");
            if (missing != 77) {
                return missing;
            }
            std::println("note: ced-tiny not provisioned; the tagging cases were not run");
        }
        if (!verify_speaker_embeddings(channel, config, pool, jfk, metrics.port())) {
            const int missing = missing_model_input("no ecapa-voxceleb weights under " +
                                                    config.models_dir + "/audio");
            if (missing != 77) {
                return missing;
            }
            std::println(
                "note: ecapa-voxceleb not provisioned; the speaker embedding cases were not run");
        }
        {
            // A human recording in Spanish (streaming/tests/fixtures), when
            // the suite names one and ffmpeg can decode its mu-law.
            const char* es_sample = env_or_null("GRPC_ASR_TEST_ES_SAMPLE");
            const std::string spanish =
                es_sample == nullptr || !have_ffmpeg() ? std::string() : slurp(es_sample);
            require(es_sample == nullptr || !have_ffmpeg() || !spanish.empty(),
                    "no Spanish recording at $GRPC_ASR_TEST_ES_SAMPLE");
            if (!verify_language_id(channel, config, pool, jfk, spanish, metrics.port())) {
                const int missing = missing_model_input("no voxlingua107-ecapa weights under " +
                                                        config.models_dir + "/audio");
                if (missing != 77) {
                    return missing;
                }
                std::println("note: voxlingua107-ecapa not provisioned; the language "
                             "identification cases were not run");
            }
        }
        if (!verify_audio_embeddings(channel, config, pool, jfk,
                                     have_ffmpeg() ? std::string(sample) : std::string(),
                                     metrics.port())) {
            const int missing = missing_model_input("no clap-htsat-unfused weights under " +
                                                    config.models_dir + "/audio");
            if (missing != 77) {
                return missing;
            }
            std::println("note: clap-htsat-unfused not provisioned; the audio embedding cases "
                         "were not run");
        }
        if (!verify_audio_captions(channel, config, pool, jfk, metrics.port())) {
            const int missing = missing_model_input("no qwen3-asr-0.6b files under " +
                                                    config.models_dir + "/audio");
            if (missing != 77) {
                return missing;
            }
            std::println("note: qwen3-asr-0.6b not provisioned; the audio caption cases were "
                         "not run");
        }
        if (have_ffmpeg()) {
            verify_video(channel, sample);
            verify_ogg(channel, sample);
            verify_pipe_streaming_and_mp4_layouts(channel, sample);
            verify_new_container_families(channel, sample);
            verify_cancel_video(channel, service, sample, jfk);
        } else {
            std::println("note: ffmpeg not on PATH; video cases not run");
        }
        verify_prometheus_metrics(metrics.port(), config.backend);
        verify_startup_fails_loud(config.models_dir);

        require(service.transcribed.load() > 0, "transcribed counter moved");
        require(service.rejected.load() > 0, "rejected counter moved");
        server->Shutdown();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("asr-service-test passed");
    return 0;
}
