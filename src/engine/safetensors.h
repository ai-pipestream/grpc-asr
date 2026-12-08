#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace asr::engine {

// One tensor of a safetensors file: its shape as the file states it
// (PyTorch order, outermost dimension first) and its little-endian bytes,
// which point into the SafetensorsFile that returned it.
struct SafetensorsTensor {
    std::string dtype;
    std::vector<size_t> shape;
    std::span<const std::byte> data;

    // Product of the shape; 1 for a scalar.
    size_t element_count() const;
};

// A read-only view of a .safetensors file, the format Hugging Face
// publishes weights in: an 8-byte little-endian header length, a JSON
// header naming every tensor with its dtype, shape and byte range, then the
// raw tensor bytes. The file is mapped, not copied, so a model's weights are
// resident once: in the backend buffer they are uploaded to.
//
// Every structural claim of the header is checked before a tensor is handed
// out: the header fits the file, each byte range lies inside the data
// section, and each range's length is exactly dtype size times shape. A
// file that fails any of these throws std::invalid_argument naming the file
// and the tensor; nothing is read past the mapping on a malformed file.
class SafetensorsFile {
  public:
    // Maps `path` and parses the header. Throws std::invalid_argument when
    // the file cannot be opened or is not a well-formed safetensors file.
    explicit SafetensorsFile(const std::string& path);
    ~SafetensorsFile();

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    // The tensor called `name`. Throws std::invalid_argument when the file
    // has no such tensor.
    const SafetensorsTensor& tensor(std::string_view name) const;

    // The tensor called `name`, checked to be F32 with exactly `shape`.
    // Throws std::invalid_argument naming what the file holds instead.
    std::span<const float> f32(std::string_view name, std::span<const size_t> shape) const;

    bool has(std::string_view name) const;
    size_t tensor_count() const { return tensors_.size(); }
    const std::string& path() const { return path_; }

    // The whole file, for hashing.
    std::span<const std::byte> bytes() const { return {mapping_, size_}; }

  private:
    std::string path_;
    const std::byte* mapping_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, SafetensorsTensor, std::less<>> tensors_;
};

}  // namespace asr::engine
