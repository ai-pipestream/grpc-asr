// Writes PyTorch checkpoints the way torch.save(state_dict) lays them out,
// for tests: a zip of stored entries holding "archive/data.pkl" (a protocol
// 2 pickle naming each tensor's storage, shape and stride) and one
// "archive/data/<key>" entry of raw little-endian numbers per tensor.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace synthetic_torch {

// A tensor of 32-bit floats (`values`), or of 64-bit integers when
// `integers` is not empty.
struct Tensor {
    std::string name;
    std::vector<size_t> shape;
    std::vector<float> values;
    std::vector<int64_t> integers = {};
};

inline void put16(std::string& out, uint16_t value) {
    out.push_back(static_cast<char>(value & 0xFF));
    out.push_back(static_cast<char>(value >> 8));
}

inline void put32(std::string& out, uint32_t value) {
    put16(out, static_cast<uint16_t>(value & 0xFFFF));
    put16(out, static_cast<uint16_t>(value >> 16));
}

// A zip archive of stored entries, in order. `method` is written as each
// entry's compression method: 0 is what torch.save writes.
inline std::string zip_stored(const std::vector<std::pair<std::string, std::string>>& entries,
                              uint16_t method = 0) {
    std::string out;
    std::string directory;
    for (const auto& [name, data] : entries) {
        const uint32_t offset = static_cast<uint32_t>(out.size());
        const auto header = [&](std::string& to, bool central) {
            put32(to, central ? 0x02014b50U : 0x04034b50U);
            if (central) {
                put16(to, 20);  // version made by
            }
            put16(to, 20);      // version needed
            put16(to, 0);       // flags
            put16(to, method);
            put16(to, 0);       // time
            put16(to, 0);       // date
            put32(to, 0);       // crc-32, not checked by the reader
            put32(to, static_cast<uint32_t>(data.size()));
            put32(to, static_cast<uint32_t>(data.size()));
            put16(to, static_cast<uint16_t>(name.size()));
            put16(to, 0);       // extra length
            if (central) {
                put16(to, 0);   // comment length
                put16(to, 0);   // disk
                put16(to, 0);   // internal attributes
                put32(to, 0);   // external attributes
                put32(to, offset);
            }
            to += name;
        };
        header(out, false);
        out += data;
        header(directory, true);
    }
    const uint32_t directory_offset = static_cast<uint32_t>(out.size());
    out += directory;
    put32(out, 0x06054b50U);
    put16(out, 0);
    put16(out, 0);
    put16(out, static_cast<uint16_t>(entries.size()));
    put16(out, static_cast<uint16_t>(entries.size()));
    put32(out, static_cast<uint32_t>(directory.size()));
    put32(out, directory_offset);
    put16(out, 0);
    return out;
}

inline void pickle_string(std::string& out, const std::string& text) {
    out.push_back('X');
    put32(out, static_cast<uint32_t>(text.size()));
    out += text;
}

inline void pickle_int(std::string& out, uint32_t value) {
    out.push_back('J');
    put32(out, value);
}

inline void pickle_int_tuple(std::string& out, const std::vector<size_t>& values) {
    out.push_back('(');
    for (const size_t value : values) {
        pickle_int(out, static_cast<uint32_t>(value));
    }
    out.push_back('t');
}

// One "name: tensor" pair of a state_dict pickle, the tensor over the
// whole of the storage called `key` holding `elements` numbers of
// `storage_type` ("FloatStorage", "LongStorage").
inline void pickle_tensor(std::string& out, const std::string& name, const std::string& key,
                          size_t elements, const std::vector<size_t>& shape,
                          const std::string& storage_type = "FloatStorage") {
    pickle_string(out, name);
    out += "ctorch._utils\n_rebuild_tensor_v2\n";
    out.push_back('(');
    out.push_back('(');
    pickle_string(out, "storage");
    out += "ctorch\n" + storage_type + "\n";
    pickle_string(out, key);
    pickle_string(out, "cpu");
    pickle_int(out, static_cast<uint32_t>(elements));
    out.push_back('t');
    out.push_back('Q');  // BINPERSID
    pickle_int(out, 0);  // offset
    pickle_int_tuple(out, shape);
    std::vector<size_t> stride(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; i--) {
        stride[i - 2] = stride[i - 1] * shape[i - 1];
    }
    pickle_int_tuple(out, stride);
    out.push_back('\x89');  // requires_grad: False
    out += "ccollections\nOrderedDict\n)R";  // backward hooks
    out.push_back('t');
    out.push_back('R');
}

inline std::string pickle_begin() {
    return std::string("\x80\x02", 2) + "ccollections\nOrderedDict\n)R(";
}

inline std::string pickle_end() {
    return "u.";
}

inline std::string float_bytes(const std::vector<float>& values) {
    std::string bytes(values.size() * sizeof(float), '\0');
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

// The bytes of a checkpoint holding `tensors`.
inline std::string checkpoint(const std::vector<Tensor>& tensors) {
    std::string pickle = pickle_begin();
    std::vector<std::pair<std::string, std::string>> entries;
    entries.emplace_back("archive/data.pkl", "");
    for (size_t i = 0; i < tensors.size(); i++) {
        const std::string key = std::to_string(1000 + i);
        if (!tensors[i].integers.empty()) {
            const std::vector<int64_t>& integers = tensors[i].integers;
            pickle_tensor(pickle, tensors[i].name, key, integers.size(), tensors[i].shape,
                          "LongStorage");
            std::string bytes(integers.size() * sizeof(int64_t), '\0');
            std::memcpy(bytes.data(), integers.data(), bytes.size());
            entries.emplace_back("archive/data/" + key, std::move(bytes));
            continue;
        }
        pickle_tensor(pickle, tensors[i].name, key, tensors[i].values.size(), tensors[i].shape);
        entries.emplace_back("archive/data/" + key, float_bytes(tensors[i].values));
    }
    pickle += pickle_end();
    entries[0].second = pickle;
    entries.emplace_back("archive/version", "3\n");
    return zip_stored(entries);
}

inline void write_file(const std::string& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw std::runtime_error("cannot write " + path);
    }
}

}  // namespace synthetic_torch
