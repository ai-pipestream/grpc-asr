#include "engine/torch_checkpoint.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <variant>

namespace asr::engine {

namespace {

// data.pkl of a state_dict is a few dozen bytes per tensor; a pickle this
// large is not one.
constexpr size_t kMaxPickleBytes = 64ULL * 1024 * 1024;
constexpr size_t kMaxStackDepth = 1 << 20;
constexpr size_t kMaxDimensions = 8;

std::string shape_text(std::span<const size_t> shape) {
    std::string text = "[";
    for (size_t i = 0; i < shape.size(); i++) {
        text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
    }
    return text + "]";
}

// --- zip -------------------------------------------------------------------

uint16_t le16(const std::byte* at) {
    return static_cast<uint16_t>(static_cast<uint16_t>(at[0]) |
                                 static_cast<uint16_t>(static_cast<uint16_t>(at[1]) << 8));
}

uint32_t le32(const std::byte* at) {
    return static_cast<uint32_t>(le16(at)) | (static_cast<uint32_t>(le16(at + 2)) << 16);
}

uint64_t le64(const std::byte* at) {
    return static_cast<uint64_t>(le32(at)) | (static_cast<uint64_t>(le32(at + 4)) << 32);
}

// The stored entries of a zip archive by name. Throws std::invalid_argument
// (prefixed by `origin`) on anything that is not a plain archive of stored
// entries: compression, encryption, several disks, or a directory that
// points outside the file.
std::map<std::string, std::span<const std::byte>, std::less<>> read_stored_zip(
    std::span<const std::byte> file, const std::string& origin) {
    const auto bad = [&](const std::string& what) {
        return std::invalid_argument(origin + ": not a PyTorch checkpoint archive: " + what);
    };
    constexpr size_t kEndSize = 22;
    if (file.size() < kEndSize) {
        throw bad("the file is shorter than a zip end record");
    }
    // The end record is the last thing in the file but for a comment of at
    // most 65535 bytes.
    size_t end = file.size() - kEndSize;
    const size_t lowest = file.size() > kEndSize + 65535 ? file.size() - kEndSize - 65535 : 0;
    while (le32(file.data() + end) != 0x06054b50U) {
        if (end == lowest) {
            throw bad("no zip end record");
        }
        end--;
    }
    uint64_t entry_count = le16(file.data() + end + 10);
    uint64_t directory_size = le32(file.data() + end + 12);
    uint64_t directory_offset = le32(file.data() + end + 16);
    if (le16(file.data() + end + 4) != 0 || le16(file.data() + end + 6) != 0) {
        throw bad("the archive spans several disks");
    }
    if (entry_count == 0xFFFF || directory_size == 0xFFFFFFFFU ||
        directory_offset == 0xFFFFFFFFU) {
        // zip64: a locator of 20 bytes sits just before the end record and
        // points at the zip64 end record.
        if (end < 20 || le32(file.data() + end - 20) != 0x07064b50U) {
            throw bad("zip64 sizes without a zip64 locator");
        }
        const uint64_t zip64_end = le64(file.data() + end - 20 + 8);
        if (zip64_end > file.size() || file.size() - zip64_end < 56 ||
            le32(file.data() + zip64_end) != 0x06064b50U) {
            throw bad("the zip64 end record is not where the locator says");
        }
        entry_count = le64(file.data() + zip64_end + 32);
        directory_size = le64(file.data() + zip64_end + 40);
        directory_offset = le64(file.data() + zip64_end + 48);
    }
    if (directory_offset > file.size() || directory_size > file.size() - directory_offset) {
        throw bad("the central directory lies outside the file");
    }

    std::map<std::string, std::span<const std::byte>, std::less<>> entries;
    size_t at = directory_offset;
    const size_t directory_end = directory_offset + directory_size;
    for (uint64_t i = 0; i < entry_count; i++) {
        if (directory_end - at < 46 || le32(file.data() + at) != 0x02014b50U) {
            throw bad("central directory entry " + std::to_string(i) + " is malformed");
        }
        const std::byte* entry = file.data() + at;
        const uint16_t flags = le16(entry + 8);
        const uint16_t method = le16(entry + 10);
        uint64_t compressed = le32(entry + 20);
        uint64_t uncompressed = le32(entry + 24);
        const size_t name_length = le16(entry + 28);
        const size_t extra_length = le16(entry + 30);
        const size_t comment_length = le16(entry + 32);
        uint64_t local_offset = le32(entry + 42);
        if (directory_end - at - 46 < name_length + extra_length + comment_length) {
            throw bad("central directory entry " + std::to_string(i) + " is cut short");
        }
        std::string name(reinterpret_cast<const char*>(entry + 46), name_length);
        // zip64 extra field (id 1): the values that did not fit, in order.
        const std::byte* extra = entry + 46 + name_length;
        for (size_t offset = 0; offset + 4 <= extra_length;) {
            const uint16_t id = le16(extra + offset);
            const size_t length = le16(extra + offset + 2);
            if (length > extra_length - offset - 4) {
                throw bad("entry '" + name + "' has a malformed extra field");
            }
            if (id == 1) {
                size_t field = offset + 4;
                const size_t field_end = field + length;
                const auto take = [&](uint64_t& value) {
                    if (field_end - field < 8) {
                        throw bad("entry '" + name + "' has a short zip64 field");
                    }
                    value = le64(extra + field);
                    field += 8;
                };
                if (uncompressed == 0xFFFFFFFFU) {
                    take(uncompressed);
                }
                if (compressed == 0xFFFFFFFFU) {
                    take(compressed);
                }
                if (local_offset == 0xFFFFFFFFU) {
                    take(local_offset);
                }
            }
            offset += 4 + length;
        }
        at += 46 + name_length + extra_length + comment_length;

        if ((flags & 0x1U) != 0) {
            throw bad("entry '" + name + "' is encrypted");
        }
        if (method != 0 || compressed != uncompressed) {
            throw bad("entry '" + name + "' is compressed; torch.save stores entries as they are");
        }
        if (local_offset > file.size() || file.size() - local_offset < 30 ||
            le32(file.data() + local_offset) != 0x04034b50U) {
            throw bad("entry '" + name + "' has no local header where the directory says");
        }
        const uint64_t data_offset = local_offset + 30 + le16(file.data() + local_offset + 26) +
                                     le16(file.data() + local_offset + 28);
        if (data_offset > file.size() || uncompressed > file.size() - data_offset) {
            throw bad("entry '" + name + "' lies outside the file");
        }
        if (!entries.emplace(std::move(name), file.subspan(data_offset, uncompressed)).second) {
            throw bad("an entry name appears twice");
        }
    }
    return entries;
}

// --- pickle ----------------------------------------------------------------

struct Value;
using ValuePtr = std::shared_ptr<Value>;

struct Mark {};
struct None {};
struct Global {
    std::string module;
    std::string name;
};
struct Tuple {
    std::vector<ValuePtr> items;
};
struct Dict {
    std::vector<std::pair<ValuePtr, ValuePtr>> items;
};
struct Storage {
    std::string dtype;
    size_t element_size = 0;
    std::string key;
    uint64_t elements = 0;
};
struct Tensor {
    Storage storage;
    uint64_t offset = 0;
    std::vector<size_t> shape;
    std::vector<uint64_t> stride;
};
struct Value {
    std::variant<Mark, None, bool, int64_t, std::string, Global, Tuple, Dict, Storage, Tensor>
        data;
};

template <typename T>
ValuePtr make(T value) {
    auto out = std::make_shared<Value>();
    out->data = std::move(value);
    return out;
}

// Walks a state_dict pickle without executing anything, as the class
// comment in the header describes.
class PickleReader {
  public:
    PickleReader(std::span<const std::byte> pickle, std::string origin)
        : pickle_(pickle), origin_(std::move(origin)) {}

    // The dictionary the pickle builds: tensor name to tensor.
    Dict read() {
        while (true) {
            const uint8_t op = byte();
            switch (op) {
                case 0x80:  // PROTO
                    if (const uint8_t version = byte(); version < 2 || version > 5) {
                        throw bad("pickle protocol " + std::to_string(version));
                    }
                    break;
                case 'c': {  // GLOBAL: two lines, never imported
                    std::string module = line();
                    std::string name = line();
                    push(make(Global{std::move(module), std::move(name)}));
                    break;
                }
                case 'q':  // BINPUT
                    memo_[byte()] = top();
                    break;
                case 'r':  // LONG_BINPUT
                    memo_[u32()] = top();
                    break;
                case 'h':  // BINGET
                    push(remembered(byte()));
                    break;
                case 'j':  // LONG_BINGET
                    push(remembered(u32()));
                    break;
                case '(':  // MARK
                    push(make(Mark{}));
                    break;
                case ')':  // EMPTY_TUPLE
                    push(make(Tuple{}));
                    break;
                case 't':  // TUPLE
                    push(make(Tuple{pop_to_mark()}));
                    break;
                case 0x85:  // TUPLE1
                    tuple_of(1);
                    break;
                case 0x86:  // TUPLE2
                    tuple_of(2);
                    break;
                case 0x87:  // TUPLE3
                    tuple_of(3);
                    break;
                case '}':  // EMPTY_DICT
                    push(make(Dict{}));
                    break;
                case 'N':  // NONE
                    push(make(None{}));
                    break;
                case 0x88:  // NEWTRUE
                    push(make(true));
                    break;
                case 0x89:  // NEWFALSE
                    push(make(false));
                    break;
                case 'K':  // BININT1
                    push(make(static_cast<int64_t>(byte())));
                    break;
                case 'M': {  // BININT2
                    const std::span<const std::byte> raw = bytes(2);
                    push(make(static_cast<int64_t>(le16(raw.data()))));
                    break;
                }
                case 'J':  // BININT: signed 32 bits
                    push(make(static_cast<int64_t>(static_cast<int32_t>(u32()))));
                    break;
                case 'X': {  // BINUNICODE
                    const std::span<const std::byte> raw = bytes(u32());
                    push(make(std::string(reinterpret_cast<const char*>(raw.data()), raw.size())));
                    break;
                }
                case 'Q':  // BINPERSID: a storage
                    push(make(storage_from(pop())));
                    break;
                case 'R': {  // REDUCE: one of two known constructors
                    const ValuePtr arguments = pop();
                    const ValuePtr callable = pop();
                    push(construct(callable, arguments));
                    break;
                }
                case 's': {  // SETITEM
                    ValuePtr value = pop();
                    ValuePtr key = pop();
                    dict_on_top().items.emplace_back(std::move(key), std::move(value));
                    break;
                }
                case 'u': {  // SETITEMS
                    std::vector<ValuePtr> flat = pop_to_mark();
                    if (flat.size() % 2 != 0) {
                        throw bad("SETITEMS over an odd number of values");
                    }
                    Dict& dict = dict_on_top();
                    for (size_t i = 0; i < flat.size(); i += 2) {
                        dict.items.emplace_back(std::move(flat[i]), std::move(flat[i + 1]));
                    }
                    break;
                }
                case 'b': {  // BUILD: the state_dict's _metadata, which holds no tensor
                    const ValuePtr state = pop();
                    if (!std::holds_alternative<Dict>(state->data)) {
                        throw bad("BUILD with a state that is not a dictionary");
                    }
                    (void)dict_on_top();
                    break;
                }
                case '.': {  // STOP
                    const ValuePtr result = pop();
                    if (!stack_.empty()) {
                        throw bad("values left on the stack at the end");
                    }
                    if (Dict* dict = std::get_if<Dict>(&result->data)) {
                        return std::move(*dict);
                    }
                    throw bad("the pickle is not a dictionary of tensors");
                }
                default:
                    throw bad("pickle opcode 0x" + hex(op) + " at byte " +
                              std::to_string(at_ - 1) +
                              ", which a state_dict does not need; nothing is unpickled");
            }
        }
    }

  private:
    std::invalid_argument bad(const std::string& what) const {
        return std::invalid_argument(origin_ + ": " + what);
    }

    static std::string hex(uint8_t value) {
        constexpr char digits[] = "0123456789abcdef";
        return {digits[value >> 4], digits[value & 0xF]};
    }

    uint8_t byte() { return static_cast<uint8_t>(bytes(1)[0]); }

    uint32_t u32() { return le32(bytes(4).data()); }

    std::span<const std::byte> bytes(size_t count) {
        if (count > pickle_.size() - at_) {
            throw bad("the pickle ends in the middle of a value");
        }
        const std::span<const std::byte> out = pickle_.subspan(at_, count);
        at_ += count;
        return out;
    }

    std::string line() {
        std::string out;
        while (true) {
            const char c = static_cast<char>(byte());
            if (c == '\n') {
                return out;
            }
            if (out.size() >= 256) {
                throw bad("a name longer than 256 bytes");
            }
            out.push_back(c);
        }
    }

    void push(ValuePtr value) {
        if (stack_.size() >= kMaxStackDepth) {
            throw bad("the pickle stack is deeper than a state_dict needs");
        }
        stack_.push_back(std::move(value));
    }

    const ValuePtr& top() const {
        if (stack_.empty()) {
            throw bad("the pickle reads an empty stack");
        }
        return stack_.back();
    }

    ValuePtr pop() {
        ValuePtr value = top();
        if (std::holds_alternative<Mark>(value->data)) {
            throw bad("the pickle pops a mark as a value");
        }
        stack_.pop_back();
        return value;
    }

    std::vector<ValuePtr> pop_to_mark() {
        size_t mark = stack_.size();
        while (mark > 0 && !std::holds_alternative<Mark>(stack_[mark - 1]->data)) {
            mark--;
        }
        if (mark == 0) {
            throw bad("the pickle has no mark to pop to");
        }
        std::vector<ValuePtr> items(stack_.begin() + static_cast<std::ptrdiff_t>(mark),
                                    stack_.end());
        stack_.resize(mark - 1);
        return items;
    }

    void tuple_of(size_t count) {
        Tuple tuple;
        tuple.items.resize(count);
        for (size_t i = count; i > 0; i--) {
            tuple.items[i - 1] = pop();
        }
        push(make(std::move(tuple)));
    }

    ValuePtr remembered(uint32_t index) const {
        const auto found = memo_.find(index);
        if (found == memo_.end()) {
            throw bad("the pickle reads memo slot " + std::to_string(index) + " before writing it");
        }
        return found->second;
    }

    Dict& dict_on_top() {
        if (Dict* dict = std::get_if<Dict>(&top()->data)) {
            return *dict;
        }
        throw bad("the pickle sets an item on something that is not a dictionary");
    }

    uint64_t count_of(const ValuePtr& value, const std::string& what) const {
        const int64_t* number = std::get_if<int64_t>(&value->data);
        if (number == nullptr || *number < 0) {
            throw bad(what + " is not a count");
        }
        return static_cast<uint64_t>(*number);
    }

    // ('storage', <storage class>, key, location, element count)
    Storage storage_from(const ValuePtr& id) const {
        const Tuple* tuple = std::get_if<Tuple>(&id->data);
        if (tuple == nullptr || tuple->items.size() != 5) {
            throw bad("a persistent id that is not a storage");
        }
        const std::string* tag = std::get_if<std::string>(&tuple->items[0]->data);
        const Global* type = std::get_if<Global>(&tuple->items[1]->data);
        const std::string* key = std::get_if<std::string>(&tuple->items[2]->data);
        if (tag == nullptr || *tag != "storage" || type == nullptr || key == nullptr) {
            throw bad("a persistent id that is not a storage");
        }
        Storage storage;
        if (type->module == "torch" && type->name == "FloatStorage") {
            storage.dtype = "F32";
            storage.element_size = 4;
        } else if (type->module == "torch" && type->name == "LongStorage") {
            storage.dtype = "I64";
            storage.element_size = 8;
        } else {
            throw bad("storage type " + type->module + "." + type->name +
                      "; this reader takes torch.FloatStorage and torch.LongStorage");
        }
        if (key->empty() || key->size() > 64 ||
            key->find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyz_") != std::string::npos) {
            throw bad("a storage key that is not a plain name");
        }
        storage.key = *key;
        storage.elements = count_of(tuple->items[4], "a storage's element count");
        return storage;
    }

    ValuePtr construct(const ValuePtr& callable, const ValuePtr& arguments) const {
        const Global* global = std::get_if<Global>(&callable->data);
        const Tuple* args = std::get_if<Tuple>(&arguments->data);
        if (global == nullptr || args == nullptr) {
            throw bad("the pickle calls something that is not a known constructor");
        }
        if (global->module == "collections" && global->name == "OrderedDict" &&
            args->items.empty()) {
            return make(Dict{});
        }
        if (global->module == "torch._utils" && global->name == "_rebuild_tensor_v2" &&
            args->items.size() >= 6 && args->items.size() <= 7) {
            // (storage, offset, size, stride, requires_grad, backward_hooks[, metadata])
            const Storage* storage = std::get_if<Storage>(&args->items[0]->data);
            const Tuple* size = std::get_if<Tuple>(&args->items[2]->data);
            const Tuple* stride = std::get_if<Tuple>(&args->items[3]->data);
            if (storage == nullptr || size == nullptr || stride == nullptr ||
                size->items.size() != stride->items.size() ||
                size->items.size() > kMaxDimensions) {
                throw bad("a tensor whose storage, size or stride is malformed");
            }
            Tensor tensor;
            tensor.storage = *storage;
            tensor.offset = count_of(args->items[1], "a tensor's offset");
            for (size_t i = 0; i < size->items.size(); i++) {
                tensor.shape.push_back(count_of(size->items[i], "a tensor's dimension"));
                tensor.stride.push_back(count_of(stride->items[i], "a tensor's stride"));
            }
            return make(std::move(tensor));
        }
        throw bad("the pickle calls " + global->module + "." + global->name +
                  "; this reader builds collections.OrderedDict and tensors, and calls nothing");
    }

    std::span<const std::byte> pickle_;
    std::string origin_;
    size_t at_ = 0;
    std::vector<ValuePtr> stack_;
    std::unordered_map<uint32_t, ValuePtr> memo_;
};

}  // namespace

size_t TorchTensor::element_count() const {
    size_t count = 1;
    for (const size_t dim : shape) {
        count *= dim;
    }
    return count;
}

TorchCheckpointFile::TorchCheckpointFile(const std::string& path) : path_(path) {
    static_assert(std::endian::native == std::endian::little,
                  "checkpoint tensors are little-endian and are copied as they are");
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::invalid_argument("cannot open weights file " + path + ": " +
                                    std::strerror(errno));
    }
    struct stat info {};
    if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0) {
        ::close(fd);
        throw std::invalid_argument("weights file " + path + " is not a readable, non-empty file");
    }
    size_ = static_cast<size_t>(info.st_size);
    void* mapped = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        throw std::invalid_argument("cannot map weights file " + path + ": " +
                                    std::strerror(errno));
    }
    mapping_ = static_cast<const std::byte*>(mapped);

    try {
        const std::string origin = "weights file " + path;
        const auto entries = read_stored_zip({mapping_, size_}, origin);
        // torch.save puts everything under one directory named after the
        // file it wrote: "<name>/data.pkl", "<name>/data/<key>".
        std::string root;
        const std::span<const std::byte>* pickle = nullptr;
        for (const auto& [name, data] : entries) {
            if (name == "data.pkl" || name.ends_with("/data.pkl")) {
                if (pickle != nullptr) {
                    throw std::invalid_argument(origin + ": more than one data.pkl");
                }
                pickle = &data;
                root = name.substr(0, name.size() - std::string_view("data.pkl").size());
            }
        }
        if (pickle == nullptr) {
            throw std::invalid_argument(origin + ": no data.pkl; not a torch.save archive");
        }
        if (pickle->size() > kMaxPickleBytes) {
            throw std::invalid_argument(origin + ": data.pkl is larger than a tensor index");
        }
        if (const auto order = entries.find(root + "byteorder"); order != entries.end()) {
            const std::string_view text(reinterpret_cast<const char*>(order->second.data()),
                                        order->second.size());
            if (text != "little") {
                throw std::invalid_argument(origin + ": tensors are not little-endian");
            }
        }

        PickleReader reader(*pickle, origin);
        const Dict index = reader.read();
        for (const auto& [key, value] : index.items) {
            const std::string* name = std::get_if<std::string>(&key->data);
            const Tensor* tensor = std::get_if<Tensor>(&value->data);
            if (name == nullptr || tensor == nullptr) {
                throw std::invalid_argument(origin +
                                            ": the checkpoint is not a dictionary of tensors");
            }
            const auto storage = entries.find(root + "data/" + tensor->storage.key);
            if (storage == entries.end()) {
                throw std::invalid_argument(origin + ": tensor '" + *name +
                                            "' names a storage the archive does not hold");
            }
            const size_t element_size = tensor->storage.element_size;
            if (storage->second.size() / element_size != tensor->storage.elements ||
                storage->second.size() % element_size != 0) {
                throw std::invalid_argument(
                    origin + ": tensor '" + *name + "': its storage holds " +
                    std::to_string(storage->second.size()) + " bytes, not " +
                    std::to_string(tensor->storage.elements) + " elements of " +
                    tensor->storage.dtype);
            }
            // Row-major and dense: each stride is the product of the
            // dimensions after it. state_dict tensors are saved that way.
            uint64_t elements = 1;
            for (size_t i = tensor->shape.size(); i > 0; i--) {
                if (tensor->stride[i - 1] != elements && tensor->shape[i - 1] > 1) {
                    throw std::invalid_argument(origin + ": tensor '" + *name +
                                                "' is not stored contiguously");
                }
                if (tensor->shape[i - 1] != 0 &&
                    elements > std::numeric_limits<uint64_t>::max() / tensor->shape[i - 1]) {
                    throw std::invalid_argument(origin + ": tensor '" + *name +
                                                "' has an impossible shape " +
                                                shape_text(tensor->shape));
                }
                elements *= tensor->shape[i - 1];
            }
            if (tensor->offset > tensor->storage.elements ||
                elements > tensor->storage.elements - tensor->offset) {
                throw std::invalid_argument(origin + ": tensor '" + *name + "' " +
                                            shape_text(tensor->shape) +
                                            " does not fit its storage of " +
                                            std::to_string(tensor->storage.elements) +
                                            " elements");
            }
            TorchTensor out;
            out.dtype = tensor->storage.dtype;
            out.shape = tensor->shape;
            out.data = storage->second.subspan(tensor->offset * element_size,
                                               elements * element_size);
            if (!tensors_.emplace(*name, std::move(out)).second) {
                throw std::invalid_argument(origin + ": tensor '" + *name + "' appears twice");
            }
        }
        if (tensors_.empty()) {
            throw std::invalid_argument(origin + ": the checkpoint holds no tensor");
        }
    } catch (...) {
        ::munmap(const_cast<std::byte*>(mapping_), size_);
        throw;
    }
}

TorchCheckpointFile::~TorchCheckpointFile() {
    if (mapping_ != nullptr) {
        ::munmap(const_cast<std::byte*>(mapping_), size_);
    }
}

bool TorchCheckpointFile::has(std::string_view name) const {
    return tensors_.find(name) != tensors_.end();
}

const TorchTensor& TorchCheckpointFile::tensor(std::string_view name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) {
        throw std::invalid_argument("weights file " + path_ + " has no tensor '" +
                                    std::string(name) + "'");
    }
    return found->second;
}

std::vector<float> TorchCheckpointFile::f32(std::string_view name,
                                            std::span<const size_t> shape) const {
    const TorchTensor& found = tensor(name);
    if (found.dtype != "F32" || !std::equal(found.shape.begin(), found.shape.end(), shape.begin(),
                                            shape.end())) {
        throw std::invalid_argument("weights file " + path_ + ": tensor '" + std::string(name) +
                                    "' is " + found.dtype + " " + shape_text(found.shape) +
                                    ", expected F32 " + shape_text(shape));
    }
    std::vector<float> values(found.element_count());
    std::memcpy(values.data(), found.data.data(), found.data.size());
    return values;
}

}  // namespace asr::engine
