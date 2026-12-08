#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace asr::engine {

// One tensor of a PyTorch checkpoint: its shape (outermost dimension
// first) and its little-endian bytes, which point into the
// TorchCheckpointFile that returned it. The bytes are not aligned: copy
// them out before reading them as numbers.
struct TorchTensor {
    // "F32" or "I64".
    std::string dtype;
    std::vector<size_t> shape;
    std::span<const std::byte> data;

    // Product of the shape; 1 for a scalar.
    size_t element_count() const;
};

// A read-only view of the tensors in a PyTorch checkpoint written by
// torch.save(state_dict): a zip archive holding data.pkl, a pickle that
// lists each tensor's name, shape and storage, and one stored (never
// compressed) entry of raw numbers per storage.
//
// A pickle is a program for Python's unpickler and can run code; this
// reader does not unpickle. It walks data.pkl with a fixed set of opcodes
// that can only build integers, strings, tuples and dictionaries, and it
// knows three names: collections.OrderedDict (the state_dict),
// torch._utils._rebuild_tensor_v2 (a tensor over a storage) and the torch
// storage classes of the dtypes above. Any other opcode, name or call is a
// std::invalid_argument naming the file and what was found; nothing is
// imported, called or executed. Every claim the pickle makes is checked
// against the archive before a tensor is handed out: the storage entry
// exists, is stored uncompressed, holds exactly the stated number of
// elements, and the tensor's offset and shape lie inside it.
class TorchCheckpointFile {
  public:
    // Maps `path` and reads its index. Throws std::invalid_argument when the
    // file cannot be opened or is not a checkpoint this reader accepts.
    explicit TorchCheckpointFile(const std::string& path);
    ~TorchCheckpointFile();

    TorchCheckpointFile(const TorchCheckpointFile&) = delete;
    TorchCheckpointFile& operator=(const TorchCheckpointFile&) = delete;

    // The tensor called `name`. Throws std::invalid_argument when the file
    // has no such tensor.
    const TorchTensor& tensor(std::string_view name) const;

    // A copy of the tensor called `name`, checked to be F32 with exactly
    // `shape`. Throws std::invalid_argument naming what the file holds
    // instead.
    std::vector<float> f32(std::string_view name, std::span<const size_t> shape) const;

    bool has(std::string_view name) const;
    size_t tensor_count() const { return tensors_.size(); }
    const std::string& path() const { return path_; }

  private:
    std::string path_;
    const std::byte* mapping_ = nullptr;
    size_t size_ = 0;
    std::map<std::string, TorchTensor, std::less<>> tensors_;
};

}  // namespace asr::engine
