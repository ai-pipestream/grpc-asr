// The PyTorch checkpoint reader: it hands out the tensors of a
// torch.save(state_dict) archive, checks every claim the archive makes, and
// executes nothing a pickle asks for. Needs no model; when
// GRPC_ASR_TEST_AUDIO_MODELS_DIR holds audio/ecapa-voxceleb the published
// checkpoint is read too.

#include "engine/torch_checkpoint.h"

#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine/audio_model_catalog.h"
#include "fixture.h"
#include "synthetic_torch.h"

using asr::engine::TorchCheckpointFile;

namespace {

std::string scratch;

std::string write(const std::string& name, const std::string& bytes) {
    const std::string path = scratch + "/" + name;
    synthetic_torch::write_file(path, bytes);
    return path;
}

// The message of the std::invalid_argument opening `bytes` throws; empty
// when it opens.
std::string refusal(const std::string& name, const std::string& bytes) {
    const std::string path = write(name, bytes);
    try {
        const TorchCheckpointFile file(path);
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
    return {};
}

void require_refused(const std::string& name, const std::string& bytes, const std::string& words) {
    const std::string message = refusal(name, bytes);
    require(message.find(words) != std::string::npos,
            name + " is refused with '" + words + "', got '" + message + "'");
}

std::string archive_of(const std::string& pickle,
                       const std::vector<std::pair<std::string, std::string>>& storages) {
    std::vector<std::pair<std::string, std::string>> entries{{"archive/data.pkl", pickle}};
    for (const auto& [key, bytes] : storages) {
        entries.emplace_back("archive/data/" + key, bytes);
    }
    return synthetic_torch::zip_stored(entries);
}

void verify_reads_tensors() {
    const std::vector<synthetic_torch::Tensor> tensors{
        {"conv.weight", {2, 3, 2}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}},
        {"conv.bias", {2}, {-1.5f, 2.25f}},
        {"scale", {}, {7.0f}},
    };
    const std::string path = write("good.ckpt", synthetic_torch::checkpoint(tensors));
    const TorchCheckpointFile file(path);
    require(file.tensor_count() == 3, "three tensors");
    require(file.has("conv.bias") && !file.has("conv.missing"), "has()");
    const std::vector<size_t> weight_shape{2, 3, 2};
    const std::vector<float> weight = file.f32("conv.weight", weight_shape);
    require(weight == tensors[0].values, "values are read in file order");
    const std::vector<size_t> bias_shape{2};
    require(file.f32("conv.bias", bias_shape) == tensors[1].values, "a second tensor");
    require(file.tensor("scale").shape.empty() && file.tensor("scale").element_count() == 1,
            "a scalar has an empty shape");
    require(file.tensor("conv.weight").dtype == "F32", "dtype");

    bool refused = false;
    try {
        const std::vector<size_t> wrong{3, 2, 2};
        (void)file.f32("conv.weight", wrong);
    } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("is F32 [2, 3, 2], expected F32 [3, 2, 2]") !=
                  std::string::npos;
    }
    require(refused, "a different shape is refused with both shapes named");
    refused = false;
    try {
        (void)file.tensor("nope");
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a missing tensor is refused");
}

void verify_refuses_code() {
    using synthetic_torch::pickle_begin;
    using synthetic_torch::pickle_end;
    using synthetic_torch::pickle_string;

    // What a malicious checkpoint looks like: a global that names a
    // function, and a REDUCE that calls it.
    std::string system_call = pickle_begin();
    pickle_string(system_call, "x");
    system_call += "cos\nsystem\n(";
    pickle_string(system_call, "touch " + scratch + "/executed");
    system_call += "tR";
    system_call += pickle_end();
    require_refused("system.ckpt", archive_of(system_call, {}),
                    "the pickle calls os.system");
    require(!std::filesystem::exists(scratch + "/executed"), "nothing was executed");

    // builtins.eval through the protocol 4 opcodes a state_dict never uses.
    std::string stack_global = std::string("\x80\x04", 2);
    stack_global += std::string("\x8c\x08", 2) + "builtins" + std::string("\x8c\x04", 2) + "eval";
    stack_global += "\x93.";
    require_refused("stack_global.ckpt", archive_of(stack_global, {}), "pickle opcode 0x8c");

    // A storage class this reader does not know is not looked up.
    std::string storage = pickle_begin();
    pickle_string(storage, "w");
    storage += "ctorch._utils\n_rebuild_tensor_v2\n((";
    pickle_string(storage, "storage");
    storage += "cnumpy\nndarray\n";
    pickle_string(storage, "0");
    pickle_string(storage, "cpu");
    storage += std::string("K\x01", 2) + "tQ";
    require_refused("storage.ckpt", archive_of(storage, {}), "storage type numpy.ndarray");

    // An object rebuilt by BUILD with a state must be the dictionary.
    std::string build = std::string("\x80\x02", 2) + "cos\nenviron\n}b.";
    require_refused("build.ckpt", archive_of(build, {}), "not a dictionary");
}

void verify_refuses_malformed() {
    using synthetic_torch::Tensor;
    const std::vector<Tensor> one{{"w", {2, 2}, {1, 2, 3, 4}}};
    const std::string good = synthetic_torch::checkpoint(one);

    require_refused("empty.ckpt", "x", "shorter than a zip end record");
    require_refused("not_zip.ckpt", std::string(4096, 'a'), "no zip end record");
    require_refused("cut.ckpt", good.substr(0, good.size() - 30), "no zip end record");

    // Deflated entries: torch.save never writes them.
    std::string pickle = synthetic_torch::pickle_begin();
    synthetic_torch::pickle_tensor(pickle, "w", "0", 4, {2, 2});
    pickle += synthetic_torch::pickle_end();
    const std::string floats = synthetic_torch::float_bytes({1, 2, 3, 4});
    require_refused("deflated.ckpt",
                    synthetic_torch::zip_stored(
                        {{"archive/data.pkl", pickle}, {"archive/data/0", floats}}, 8),
                    "is compressed");

    // The pickle names a storage the archive lacks, a larger storage than
    // the archive holds, and a tensor larger than its storage.
    require_refused("no_storage.ckpt", archive_of(pickle, {}), "names a storage the archive does not hold");
    require_refused("short_storage.ckpt", archive_of(pickle, {{"0", floats.substr(0, 12)}}),
                    "its storage holds 12 bytes, not 4 elements of F32");
    std::string large = synthetic_torch::pickle_begin();
    synthetic_torch::pickle_tensor(large, "w", "0", 4, {3, 2});
    large += synthetic_torch::pickle_end();
    require_refused("large_tensor.ckpt", archive_of(large, {{"0", floats}}),
                    "does not fit its storage of 4 elements");

    // A pickle that stops early, and one that is not a dictionary.
    require_refused("truncated.ckpt", archive_of(pickle.substr(0, pickle.size() - 5), {{"0", floats}}),
                    "ends in the middle of a value");
    require_refused("not_dict.ckpt", archive_of(std::string("\x80\x02", 2) + "K\x05.", {}),
                    "not a dictionary of tensors");
    require_refused("no_pickle.ckpt", synthetic_torch::zip_stored({{"archive/version", "3\n"}}),
                    "no data.pkl");
    require_refused("big_endian.ckpt",
                    synthetic_torch::zip_stored({{"archive/data.pkl", pickle},
                                                 {"archive/data/0", floats},
                                                 {"archive/byteorder", "big"}}),
                    "not little-endian");

    bool refused = false;
    try {
        const TorchCheckpointFile file(scratch + "/does-not-exist.ckpt");
    } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("cannot open weights file") != std::string::npos;
    }
    require(refused, "a missing file is refused");
}

void verify_published_checkpoint(const std::string& models_dir) {
    const std::string path =
        asr::engine::audio_model_dir(models_dir, "ecapa-voxceleb") + "/embedding_model.ckpt";
    if (!std::filesystem::exists(path)) {
        std::println("torch-checkpoint-test: {} is absent; the published checkpoint is not read",
                     path);
        return;
    }
    const TorchCheckpointFile file(path);
    require(file.tensor_count() == 231, "the published checkpoint holds 231 tensors, got " +
                                            std::to_string(file.tensor_count()));
    const std::vector<size_t> conv_shape{1024, 80, 5};
    const std::vector<float> conv = file.f32("blocks.0.conv.conv.weight", conv_shape);
    require(conv.size() == 409600, "the first convolution is read whole");
    require(file.tensor("blocks.0.norm.norm.num_batches_tracked").dtype == "I64",
            "an int64 scalar is indexed");
    const std::vector<size_t> fc_shape{192, 6144, 1};
    require(file.f32("fc.conv.weight", fc_shape).size() == 192 * 6144, "the last layer is read");
    std::println("torch-checkpoint-test: read {} tensors from {}", file.tensor_count(), path);
}

}  // namespace

int main() {
    try {
        scratch = (std::filesystem::temp_directory_path() /
                   ("grpc-asr-torch-checkpoint-test-" + std::to_string(getpid())))
                      .string();
        std::filesystem::create_directories(scratch);
        verify_reads_tensors();
        verify_refuses_code();
        verify_refuses_malformed();
        if (const char* models_dir = std::getenv("GRPC_ASR_TEST_AUDIO_MODELS_DIR")) {
            verify_published_checkpoint(models_dir);
        }
        std::filesystem::remove_all(scratch);
    } catch (const std::exception& error) {
        std::println(stderr, "FAIL: {}", error.what());
        return 1;
    }
    std::println("torch-checkpoint-test: ok");
    return 0;
}
