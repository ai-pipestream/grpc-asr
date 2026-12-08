#include "engine/safetensors.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

#include "util/json.h"

namespace asr::engine {

namespace {

// The safetensors reference implementation refuses headers above 100 MB.
constexpr uint64_t kMaxHeaderBytes = 100ULL * 1024 * 1024;

std::optional<size_t> dtype_size(std::string_view dtype) {
    if (dtype == "F64" || dtype == "I64" || dtype == "U64") {
        return 8;
    }
    if (dtype == "F32" || dtype == "I32" || dtype == "U32") {
        return 4;
    }
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") {
        return 2;
    }
    if (dtype == "I8" || dtype == "U8" || dtype == "BOOL") {
        return 1;
    }
    return std::nullopt;
}

// A JSON number that is a whole, non-negative count that fits size_t.
std::optional<size_t> as_count(const json::JsonValue& value) {
    if (!value.is_number()) {
        return std::nullopt;
    }
    const double number = value.as_number();
    // 2^53: above it a double no longer holds every integer, and no file
    // this reader can map is that large.
    if (number < 0.0 || number > 9007199254740992.0 || number != std::floor(number)) {
        return std::nullopt;
    }
    return static_cast<size_t>(number);
}

std::string shape_text(std::span<const size_t> shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); i++) {
        text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
    }
    return text + "]";
}

}  // namespace

size_t SafetensorsTensor::element_count() const {
    size_t count = 1;
    for (const size_t dim : shape) {
        count *= dim;
    }
    return count;
}

SafetensorsFile::SafetensorsFile(const std::string& path) : path_(path) {
    static_assert(std::endian::native == std::endian::little,
                  "safetensors tensors are little-endian and are read in place");
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::invalid_argument("cannot open weights file " + path + ": " +
                                    std::strerror(errno));
    }
    struct stat info {};
    if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode)) {
        ::close(fd);
        throw std::invalid_argument("weights file " + path + " is not a regular file");
    }
    size_ = static_cast<size_t>(info.st_size);
    if (size_ < 8) {
        ::close(fd);
        throw std::invalid_argument("weights file " + path +
                                    " is too short to be a safetensors file");
    }
    void* mapped = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int map_errno = errno;
    ::close(fd);
    if (mapped == MAP_FAILED) {
        throw std::invalid_argument("cannot map weights file " + path + ": " +
                                    std::strerror(map_errno));
    }
    mapping_ = static_cast<const std::byte*>(mapped);

    try {
        uint64_t header_bytes = 0;
        std::memcpy(&header_bytes, mapping_, sizeof(header_bytes));
        if (header_bytes == 0 || header_bytes > kMaxHeaderBytes || header_bytes > size_ - 8) {
            throw std::invalid_argument("weights file " + path +
                                        " is not a safetensors file: header length " +
                                        std::to_string(header_bytes) + " does not fit its " +
                                        std::to_string(size_) + " bytes");
        }
        const std::string_view header(reinterpret_cast<const char*>(mapping_) + 8,
                                      static_cast<size_t>(header_bytes));
        const std::optional<json::JsonValue> root = json::JsonParser(header).parse();
        if (!root.has_value() || !root->is_object()) {
            throw std::invalid_argument("weights file " + path +
                                        " is not a safetensors file: its header is not a JSON "
                                        "object");
        }
        const size_t data_start = 8 + static_cast<size_t>(header_bytes);
        const size_t data_bytes = size_ - data_start;
        for (const auto& [name, entry] : root->as_object()) {
            if (name == "__metadata__") {
                continue;
            }
            const auto fail = [&](const std::string& why) {
                return std::invalid_argument("weights file " + path + ": tensor '" + name +
                                             "' " + why);
            };
            const json::JsonValue* dtype = entry.find("dtype");
            const json::JsonValue* shape = entry.find("shape");
            const json::JsonValue* offsets = entry.find("data_offsets");
            if (dtype == nullptr || !dtype->is_string() || shape == nullptr ||
                !shape->is_array() || offsets == nullptr || !offsets->is_array() ||
                offsets->as_array().size() != 2) {
                throw fail("has no dtype, shape and data_offsets");
            }
            SafetensorsTensor tensor;
            tensor.dtype = dtype->as_string();
            const std::optional<size_t> element_bytes = dtype_size(tensor.dtype);
            if (!element_bytes.has_value()) {
                throw fail("has the unknown dtype " + tensor.dtype);
            }
            size_t elements = 1;
            for (const json::JsonValue& dim : shape->as_array()) {
                const std::optional<size_t> extent = as_count(dim);
                if (!extent.has_value()) {
                    throw fail("has a shape entry that is not a whole number");
                }
                if (*extent != 0 && elements > std::numeric_limits<size_t>::max() / *extent) {
                    throw fail("has a shape whose size overflows");
                }
                elements *= *extent;
                tensor.shape.push_back(*extent);
            }
            const std::optional<size_t> begin = as_count(offsets->as_array()[0]);
            const std::optional<size_t> end = as_count(offsets->as_array()[1]);
            if (!begin.has_value() || !end.has_value() || *begin > *end || *end > data_bytes) {
                throw fail("has a byte range outside the file");
            }
            if (elements > std::numeric_limits<size_t>::max() / *element_bytes ||
                *end - *begin != elements * *element_bytes) {
                throw fail("has " + std::to_string(*end - *begin) + " bytes, but its dtype " +
                           tensor.dtype + " and shape " + shape_text(tensor.shape) + " need " +
                           std::to_string(elements) + " x " + std::to_string(*element_bytes));
            }
            tensor.data = {mapping_ + data_start + *begin, *end - *begin};
            tensors_.emplace(name, std::move(tensor));
        }
        if (tensors_.empty()) {
            throw std::invalid_argument("weights file " + path + " holds no tensors");
        }
    } catch (...) {
        ::munmap(mapped, size_);
        throw;
    }
}

SafetensorsFile::~SafetensorsFile() {
    if (mapping_ != nullptr) {
        ::munmap(const_cast<std::byte*>(mapping_), size_);
    }
}

bool SafetensorsFile::has(std::string_view name) const {
    return tensors_.find(name) != tensors_.end();
}

const SafetensorsTensor& SafetensorsFile::tensor(std::string_view name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) {
        throw std::invalid_argument("weights file " + path_ + " has no tensor '" +
                                    std::string(name) + "'");
    }
    return found->second;
}

std::span<const float> SafetensorsFile::f32(std::string_view name,
                                            std::span<const size_t> shape) const {
    const SafetensorsTensor& found = tensor(name);
    if (found.dtype != "F32" || found.shape.size() != shape.size() ||
        !std::equal(shape.begin(), shape.end(), found.shape.begin())) {
        throw std::invalid_argument("weights file " + path_ + ": tensor '" + std::string(name) +
                                    "' is " + found.dtype + " " + shape_text(found.shape) +
                                    ", expected F32 " + shape_text(shape));
    }
    // mmap returns page-aligned memory and the header length of a
    // safetensors file pads the data section to 8 bytes, but nothing in the
    // format promises each tensor starts float-aligned.
    if (reinterpret_cast<uintptr_t>(found.data.data()) % alignof(float) != 0) {
        throw std::invalid_argument("weights file " + path_ + ": tensor '" + std::string(name) +
                                    "' does not start on a 4-byte boundary");
    }
    return {reinterpret_cast<const float*>(found.data.data()), found.data.size() / sizeof(float)};
}

}  // namespace asr::engine
