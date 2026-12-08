// The safetensors reader: what it hands out for a well-formed file, and that
// every structural lie a header can tell is refused before a byte of tensor
// data is read. Files are authored here; needs no model.

#include "engine/safetensors.h"

#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixture.h"

using asr::engine::SafetensorsFile;
using asr::engine::SafetensorsTensor;

namespace {

std::filesystem::path g_work;

std::string write_file(const std::string& name, const std::string& header,
                       const std::string& data, int64_t stated_length = -1) {
    const std::string path = (g_work / name).string();
    std::ofstream out(path, std::ios::binary);
    const uint64_t length = stated_length >= 0 ? static_cast<uint64_t>(stated_length) : header.size();
    out.write(reinterpret_cast<const char*>(&length), sizeof(length));
    out << header << data;
    return path;
}

std::string floats(const std::vector<float>& values) {
    std::string bytes(values.size() * sizeof(float), '\0');
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

std::string refusal(const std::string& path) {
    try {
        SafetensorsFile file(path);
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}

void verify_well_formed() {
    std::string header =
        R"({"__metadata__":{"format":"pt"},)"
        R"("a.weight":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
        R"("b":{"dtype":"F32","shape":[],"data_offsets":[24,28]},)"
        R"("ids":{"dtype":"I64","shape":[2],"data_offsets":[28,44]}})";
    // Writers pad the header with spaces so the data starts aligned.
    while (header.size() % 8 != 0) {
        header.push_back(' ');
    }
    std::string data = floats({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.5f});
    data += std::string(16, '\x01');
    const std::string path = write_file("good.safetensors", header, data);

    const SafetensorsFile file(path);
    require(file.path() == path, "path");
    require(file.tensor_count() == 3, "metadata is not a tensor");
    require(file.has("a.weight") && file.has("b") && !file.has("c") && !file.has("__metadata__"),
            "has()");
    require(file.bytes().size() == 8 + header.size() + data.size(), "bytes() is the whole file");

    const size_t shape[] = {2, 3};
    const std::span<const float> a = file.f32("a.weight", shape);
    require(a.size() == 6 && a[0] == 1.0f && a[5] == 6.0f, "F32 values are read in file order");
    const std::span<const float> b = file.f32("b", {});
    require(b.size() == 1 && b[0] == 7.5f, "a scalar has one element");

    const SafetensorsTensor& ids = file.tensor("ids");
    require(ids.dtype == "I64" && ids.shape == std::vector<size_t>{2} && ids.data.size() == 16 &&
                ids.element_count() == 2,
            "other dtypes are described");

    const auto throws = [&](auto&& run) {
        try {
            run();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    const size_t wrong[] = {3, 2};
    require(throws([&] { (void)file.f32("a.weight", wrong); }), "a different shape is refused");
    const size_t two[] = {2};
    require(throws([&] { (void)file.f32("ids", two); }), "a different dtype is refused");
    require(throws([&] { (void)file.tensor("absent"); }), "an absent tensor is refused");
}

void verify_refusals() {
    const std::string four = floats({1.0f});
    const auto refused = [&](const std::string& name, const std::string& header,
                             const std::string& data, const std::string& why,
                             int64_t stated_length = -1) {
        const std::string message = refusal(write_file(name, header, data, stated_length));
        require(!message.empty(), why + " is refused");
        require(message.contains(name), why + ": the message names the file: " + message);
    };
    require(!refusal((g_work / "absent.safetensors").string()).empty(), "a missing file");
    {
        std::ofstream out(g_work / "short.safetensors", std::ios::binary);
        out << "abc";
    }
    require(!refusal((g_work / "short.safetensors").string()).empty(), "a file under 8 bytes");

    const std::string one = R"({"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
    refused("header-past-end.safetensors", one, four, "a header longer than the file",
            static_cast<int64_t>(one.size() + 100));
    refused("header-huge.safetensors", one, four, "a header length of 2^62", int64_t{1} << 62);
    refused("not-json.safetensors", "{\"t\":", four, "a header that is not JSON");
    refused("array.safetensors", "[1,2,3]", four, "a header that is not an object");
    refused("no-offsets.safetensors", R"({"t":{"dtype":"F32","shape":[1]}})", four,
            "a tensor without data_offsets");
    refused("past-end.safetensors", R"({"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})",
            four, "a range past the end of the file");
    refused("reversed.safetensors", R"({"t":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})",
            four, "a range that ends before it begins");
    refused("wrong-size.safetensors", R"({"t":{"dtype":"F32","shape":[3],"data_offsets":[0,4]}})",
            four, "a range that is not dtype size times shape");
    refused("overflow.safetensors",
            R"({"t":{"dtype":"F32","shape":[4294967296,4294967296,4294967296],)"
            R"("data_offsets":[0,4]}})",
            four, "a shape whose size overflows");
    refused("negative.safetensors", R"({"t":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})",
            four, "a negative extent");
    refused("fraction.safetensors", R"({"t":{"dtype":"F32","shape":[1.5],"data_offsets":[0,4]}})",
            four, "a fractional extent");
    refused("dtype.safetensors", R"({"t":{"dtype":"F7","shape":[1],"data_offsets":[0,4]}})", four,
            "an unknown dtype");
}

}  // namespace

int main() {
    g_work = std::filesystem::temp_directory_path() /
             ("grpc-asr-safetensors-test-" + std::to_string(::getpid()));
    std::filesystem::create_directories(g_work);
    int result = 0;
    try {
        verify_well_formed();
        verify_refusals();
        std::println("safetensors-test: ok");
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        result = 1;
    }
    std::filesystem::remove_all(g_work);
    return result;
}
