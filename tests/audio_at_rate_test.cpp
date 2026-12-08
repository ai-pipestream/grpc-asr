// The second decode of a media at a rate other than the model rate: what
// comes out is the media's own audio at that rate (to the sample when no
// resampling is needed), with the band above 8 kHz that the transcript's
// 16 kHz decode cannot carry; one channel or the mixdown; from an upload
// still arriving; and through ffmpeg for the containers it reads, whose
// failures are errors and whose children are reaped.
//
// The in-process cases need nothing. The ffmpeg cases need ffmpeg and
// ffprobe on PATH and are skipped as a whole (exit 77) without them, like
// video-demux-test.

#include "media/audio_at_rate.h"

#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <print>
#include <thread>
#include <vector>

#include "fixture.h"

using asr::media::AudioAtRate;
using asr::media::AudioDecoder;
using asr::media::ByteStream;
using asr::media::DecodeError;

namespace {

constexpr uint32_t kWide = 48000;

void fill(ByteStream& stream, const std::string& bytes) {
    stream.append(bytes.data(), bytes.size());
    stream.complete();
}

std::vector<float> read_all(AudioAtRate& audio, size_t chunk = 4096) {
    std::vector<float> pcm;
    std::vector<float> buffer(chunk);
    while (const size_t got = audio.read(buffer.data(), buffer.size())) {
        pcm.insert(pcm.end(), buffer.begin(), buffer.begin() + static_cast<std::ptrdiff_t>(got));
    }
    require(audio.ended(), "a decode that returned 0 has ended");
    require(audio.read(buffer.data(), buffer.size()) == 0, "and stays ended");
    return pcm;
}

// The 16-bit samples of a mono WAV from make_wav, as the floats a decoder
// gives for them.
std::vector<float> wav_samples(const std::string& wav) {
    std::vector<float> samples((wav.size() - 44) / 2);
    for (size_t i = 0; i < samples.size(); i++) {
        int16_t value = 0;
        std::memcpy(&value, wav.data() + 44 + i * 2, 2);
        samples[i] = static_cast<float>(value) / 32768.0f;
    }
    return samples;
}

void verify_same_rate_is_the_media() {
    // A 48 kHz recording read at 48 kHz is its own samples: nothing is
    // resampled, so nothing is lost or invented.
    const std::string wav = make_wav(2.0, 1000.0, kWide);
    ByteStream stream;
    fill(stream, wav);
    AudioAtRate audio(stream, /*header_declares_duration=*/true, kWide, std::nullopt);
    require(audio.sample_rate() == kWide, "the rate asked for");
    require(!audio.ended(), "not ended before the first read");
    const std::vector<float> pcm = read_all(audio, 1000);
    const std::vector<float> expected = wav_samples(wav);
    require(pcm.size() == expected.size() && pcm.size() == 2 * kWide,
            "two seconds at 48 kHz are 96000 samples, got " + std::to_string(pcm.size()));
    for (size_t i = 0; i < pcm.size(); i++) {
        require(pcm[i] == expected[i], "sample " + std::to_string(i) + " is the media's");
    }
}

void verify_wide_band_survives() {
    // 15 kHz is above what 16 kHz audio can carry: the transcript's decode
    // has none of it, the wide decode all of it.
    const std::string wav = make_wav(1.0, 15000.0, kWide);
    ByteStream wide_stream;
    fill(wide_stream, wav);
    AudioAtRate audio(wide_stream, true, kWide, std::nullopt);
    const std::vector<float> wide = read_all(audio);
    const double wide_power = tone_power(wide, 15000.0, kWide);
    require(wide_power > 0.01, "the 15 kHz tone is in the 48 kHz decode, power " +
                                   std::to_string(wide_power));

    ByteStream narrow_stream;
    fill(narrow_stream, wav);
    AudioDecoder narrow(narrow_stream, true);
    std::vector<float> at_model_rate(2 * asr::media::kModelSampleRate);
    size_t total = 0;
    while (const size_t got = narrow.read(at_model_rate.data() + total, 4096)) {
        total += got;
    }
    at_model_rate.resize(total);
    double energy = 0.0;
    for (const float sample : at_model_rate) {
        energy += static_cast<double>(sample) * sample;
    }
    energy /= static_cast<double>(std::max<size_t>(total, 1));
    // The tone's mean square is 0.25^2 / 2 = 0.031.
    require(total > 15000 && energy < 0.001,
            "the 16 kHz decode of the same file holds almost none of it, mean square " +
                std::to_string(energy));
}

void verify_upsampled_narrow_media() {
    // A 16 kHz recording is still decoded at the rate asked for: three
    // times the samples, the same tone, and nothing above its own band.
    const std::string wav = make_wav(2.0, 440.0, 16000);
    ByteStream stream;
    fill(stream, wav);
    AudioAtRate audio(stream, true, kWide, std::nullopt);
    const std::vector<float> pcm = read_all(audio);
    require(pcm.size() > 2 * kWide - 480 && pcm.size() < 2 * kWide + 480,
            "two seconds of 16 kHz audio are about 96000 samples at 48 kHz, got " +
                std::to_string(pcm.size()));
    require(tone_power(pcm, 440.0, kWide) > 0.01, "the tone is there");
    require(tone_power(pcm, 15000.0, kWide) < 1e-6, "and nothing was added high up");
}

void verify_channels() {
    const std::string wav = make_multichannel_wav(1.0, {1000.0, 3000.0}, kWide);
    const auto decode = [&](std::optional<uint32_t> channel) {
        ByteStream stream;
        fill(stream, wav);
        AudioAtRate audio(stream, true, kWide, channel);
        return read_all(audio, 777);
    };
    const std::vector<float> left = decode(0);
    const std::vector<float> right = decode(1);
    const std::vector<float> both = decode(std::nullopt);
    require(left.size() == kWide && right.size() == kWide && both.size() == kWide,
            "one second per channel");
    require(tone_power(left, 1000.0, kWide) > 0.01 && tone_power(left, 3000.0, kWide) < 1e-6,
            "channel 0 holds its own tone only");
    require(tone_power(right, 3000.0, kWide) > 0.01 && tone_power(right, 1000.0, kWide) < 1e-6,
            "channel 1 holds its own tone only");
    require(tone_power(both, 1000.0, kWide) > 0.001 && tone_power(both, 3000.0, kWide) > 0.001,
            "the mixdown holds both");

    ByteStream stream;
    fill(stream, wav);
    bool refused = false;
    try {
        AudioAtRate audio(stream, true, kWide, 2);
    } catch (const DecodeError& error) {
        refused = std::string(error.what()).contains("no audio channel 2");
    }
    require(refused, "a channel the media does not have is refused");
}

void verify_streaming_upload() {
    // Audio comes out while the rest of the upload is still on its way.
    const std::string wav = make_wav(4.0, 440.0, kWide);
    ByteStream stream;
    const size_t half = wav.size() / 2;
    stream.append(wav.data(), half);
    AudioAtRate audio(stream, true, kWide, std::nullopt);
    std::vector<float> buffer(kWide);
    const size_t early = audio.read(buffer.data(), buffer.size());
    require(early > 0, "the first half decodes before the second arrives");
    std::thread producer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        stream.append(wav.data() + half, wav.size() - half);
        stream.complete();
    });
    size_t total = early;
    while (const size_t got = audio.read(buffer.data(), buffer.size())) {
        total += got;
    }
    producer.join();
    require(total == 4 * kWide, "every sample of the upload was decoded, got " +
                                    std::to_string(total));

    // An upload that is cut off ends the audio, it does not hang.
    ByteStream cut;
    cut.append(wav.data(), half);
    AudioAtRate cut_audio(cut, true, kWide, std::nullopt);
    std::thread aborter([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        cut.abort();
    });
    size_t before_cut = 0;
    while (const size_t got = cut_audio.read(buffer.data(), buffer.size())) {
        before_cut += got;
    }
    aborter.join();
    require(before_cut > 0 && before_cut < 4 * kWide, "an aborted upload ends the decode");
}

bool have_ffmpeg() {
    const std::string generator = fixture_ffmpeg() + " -version >/dev/null 2>&1";
    return std::system("ffmpeg -version >/dev/null 2>&1") == 0 &&
           std::system("ffprobe -version >/dev/null 2>&1") == 0 &&
           std::system(generator.c_str()) == 0;
}

// A fixture authored through ffmpeg into a temp file, read back, deleted.
std::string generate_media(const std::string& args, const std::string& suffix) {
    std::string path = "/tmp/grpc-asr-fixture-XXXXXX" + suffix;
    const int fd = mkstemps(path.data(), static_cast<int>(suffix.size()));
    require(fd >= 0, "temp fixture path");
    ::close(fd);
    const std::string command =
        fixture_ffmpeg() + " -v error -y " + args + " " + path + " >/dev/null 2>&1";
    require(std::system(command.c_str()) == 0, "fixture generation: " + command);
    std::string bytes = slurp(path);
    std::remove(path.c_str());
    require(!bytes.empty(), "fixture has bytes");
    return bytes;
}

bool no_children_left() {
    int status = 0;
    return ::waitpid(-1, &status, WNOHANG) == -1 && errno == ECHILD;
}

void verify_ffmpeg() {
    const AudioAtRate::Tools tools{.ffmpeg = "ffmpeg",
                                   .ffprobe = "ffprobe",
                                   .inactivity = std::chrono::milliseconds(60000)};
    // Three seconds of 48 kHz stereo in Matroska: 12 kHz on the left, 2 kHz
    // on the right.
    const std::string mkv = generate_media(
        "-f lavfi -i sine=frequency=12000:sample_rate=48000:duration=3 "
        "-f lavfi -i sine=frequency=2000:sample_rate=48000:duration=3 "
        "-filter_complex '[0:a][1:a]join=inputs=2:channel_layout=stereo[a]' -map '[a]' "
        "-c:a pcm_s16le",
        ".mkv");

    // Over the sealed memfd, as the service's seekable path holds it.
    ByteStream memfd_stream;
    memfd_stream.append(mkv.data(), 4096);
    memfd_stream.switch_to_memfd();
    memfd_stream.append(mkv.data() + 4096, mkv.size() - 4096);
    memfd_stream.complete();
    {
        AudioAtRate audio(memfd_stream.memfd(), tools, kWide, std::nullopt, {});
        const std::vector<float> both = read_all(audio);
        require(both.size() > 3 * kWide - 2400 && both.size() < 3 * kWide + 2400,
                "three seconds through ffmpeg are about 144000 samples, got " +
                    std::to_string(both.size()));
        require(tone_power(both, 12000.0, kWide) > 1e-5 && tone_power(both, 2000.0, kWide) > 1e-5,
                "the mixdown holds both tones, the 12 kHz one included");
    }
    require(no_children_left(), "the memfd decode's child was reaped at the end of the audio");
    {
        AudioAtRate left(memfd_stream.memfd(), tools, kWide, 0, {});
        const std::vector<float> pcm = read_all(left);
        require(tone_power(pcm, 12000.0, kWide) > 1e-5 && tone_power(pcm, 2000.0, kWide) < 1e-8,
                "channel 0 through ffmpeg holds its own tone only");
        AudioAtRate right(memfd_stream.memfd(), tools, kWide, 1, {});
        const std::vector<float> other = read_all(right);
        require(tone_power(other, 2000.0, kWide) > 1e-5 &&
                    tone_power(other, 12000.0, kWide) < 1e-8,
                "channel 1 through ffmpeg holds its own tone only");
    }

    // Over a pipe while the upload is still arriving, beside another
    // reader of the same bytes.
    {
        ByteStream stream;
        const size_t half = mkv.size() / 2;
        stream.append(mkv.data(), half);
        AudioAtRate audio(stream, tools, kWide, {});
        std::vector<float> buffer(4800);
        const size_t early = audio.read(buffer.data(), buffer.size());
        require(early > 0, "the piped decode gives audio before the upload is done");
        stream.append(mkv.data() + half, mkv.size() - half);
        stream.complete();
        size_t total = early;
        while (const size_t got = audio.read(buffer.data(), buffer.size())) {
            total += got;
        }
        require(total > 3 * kWide - 2400 && total < 3 * kWide + 2400,
                "the piped decode read the whole upload, got " + std::to_string(total));
    }
    require(no_children_left(), "the piped decode's child was reaped");

    // A decode left part way is killed with its owner, not waited for.
    {
        AudioAtRate audio(memfd_stream.memfd(), tools, kWide, std::nullopt, {});
        std::vector<float> buffer(1024);
        require(audio.read(buffer.data(), buffer.size()) > 0, "some audio");
    }
    require(no_children_left(), "an abandoned decode leaves no child");

    // Media ffmpeg cannot read is an error where the audio would have
    // ended, not a silent end.
    {
        std::string garbage(64 * 1024, '\x42');
        ByteStream stream;
        stream.append(garbage.data(), 4096);
        stream.switch_to_memfd();
        stream.append(garbage.data() + 4096, garbage.size() - 4096);
        stream.complete();
        AudioAtRate audio(stream.memfd(), tools, kWide, std::nullopt, {});
        std::vector<float> buffer(1024);
        bool refused = false;
        try {
            while (audio.read(buffer.data(), buffer.size()) > 0) {
            }
        } catch (const DecodeError&) {
            refused = true;
        }
        require(refused, "ffmpeg's refusal of the media is a DecodeError");
    }
    require(no_children_left(), "the failed decode's child was reaped");
}

}  // namespace

int main() {
    try {
        verify_same_rate_is_the_media();
        verify_wide_band_survives();
        verify_upsampled_narrow_media();
        verify_channels();
        verify_streaming_upload();
        if (!have_ffmpeg()) {
            return skip("in-process cases passed; ffmpeg/ffprobe not on PATH for the rest");
        }
        verify_ffmpeg();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("audio-at-rate-test: ok");
    return 0;
}
