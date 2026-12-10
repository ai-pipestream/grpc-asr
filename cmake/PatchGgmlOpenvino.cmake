# Five edits to ggml's OpenVINO backend, in the pinned whisper.cpp's ggml.
# The first three are also kept as diffs for the backend's maintainers, with
# write-ups, under docs/upstream/. Keep the two forms in step. The fourth and
# fifth have no diff there yet.
# Applied in place like the other patches: idempotent, and a changed upstream
# source stops the configure instead of building unpatched.
#
# 1. Q5_0 weights (docs/upstream/ggml-openvino-q5_0.patch). The backend accepts
#    Q4_0, Q4_1, Q5_1, Q8_0 and the K types as weights, and not Q5_0: a tensor
#    of that type is handed to the CPU backend, and whisper.cpp aborts when a
#    state is built over it. Q5_0 is what most published whisper.cpp
#    quantizations are stored as.
#    A Q5_0 block is an fp16 scale d, 32 high bits and 32 low nibbles, and a
#    weight is d * (q - 16) with q in [0, 31]. It is symmetric, like Q8_0, and
#    takes the layout the backend already has for Q8_0: signed i8 weights
#    (q - 16), one f16 scale per group of 32, no zero point. Only the unpacking
#    of the 5-bit values is new.
#
# 2. A compiled graph outliving the KV buffer it was compiled for
#    (docs/upstream/ggml-openvino-flat-kv-reuse.patch). whisper.cpp keeps its
#    KV caches as flat buffers, which the backend compiles as inputs of a
#    fixed size, with the offsets of every layer's view fixed in the graph.
#    When a decode needs more decoders than the state has room for (beam
#    search, or the temperature fallback of a greedy decode, which samples
#    with five), whisper.cpp frees kv_self and allocates a larger one. Each
#    backend instance remembers the last graph it ran under a key of node
#    count and end names, which the decoder graph before and after the
#    reallocation share; when the two run back to back, as they do in a
#    temperature fallback, the backend reused the request compiled for the
#    small buffer, OpenVINO refused the larger tensor ("Can't set the input
#    tensor with index: 4, because the model input (shape=[1,1,1,786432])
#    and the tensor (shape=(1.1.1.5505024)) are incompatible") and the decode
#    failed. Seen on the Arc B70 as a warmup that failed on one boot and not
#    on another: silence decodes near the fallback threshold. The sizes of
#    the flat KV buffers are now part of what must match before a compiled
#    graph is reused; a change sends the graph down the cold path, whose key
#    already includes every tensor shape and the identity of the weights.
#
# 3. Cache blobs that carry their weights
#    (docs/upstream/ggml-openvino-cache-mode.patch). With a cache directory
#    the backend asks OpenVINO for CacheMode::OPTIMIZE_SIZE, the weightless
#    cache: a blob holds the compiled kernels, and the weights are taken from
#    the model again when the blob is loaded. On the Arc B70 a server started
#    from such a cache did not behave like the one that wrote it: the first
#    state of each model decoded the warmup silence differently (far enough
#    to take the temperature fallback, which is how edit 2 was found), and
#    compile_model crashed in the GPU plugin while it copied weights from
#    host memory (SIGSEGV in memcpy under libigdrcl) for some sets of models.
#    A server without a cache directory, and one with OPTIMIZE_SPEED, boot the
#    same way every time. The backend now asks for OPTIMIZE_SPEED: a blob
#    holds its weights, costs about as much disk as the graph's weights, and
#    loads several times faster than the weightless one did.
#
# 4. What a caption model's text graph needs (no diff under docs/upstream/
#    yet). The backend's own notes say it runs text-only models; llama.cpp's
#    audio input and its sampling on the device were refused or mistranslated.
#    Together with cmake/PatchLlamaFixedGraphs.cmake, which makes llama.cpp
#    build one graph for every step, three things make it run:
#    - ARGMAX, over the last axis: the largest value of the row, the positions
#      equal to it, and the smallest of those (first of equal maxima, as ggml
#      has it). It is what llama.cpp's greedy sampler adds to the graph, so
#      the next token is chosen on the device; without it llama.cpp falls
#      back to copying every score to host memory, which grpc-asr refuses.
#      Not a TopK of one: its index output as the graph's result runs on
#      OpenVINO's CPU device and is refused by the GPU plugin on the Arc B70
#      (2026.4.1: "Unexpected layout of input memory for result", the result
#      typed f16 like TopK's values while the memory is i32), also with a
#      Convert or a Reshape behind the TopK.
#    - The reshape in front of that ARGMAX keeps one row of any length. The
#      backend's shape rules for RESHAPE fixed the row to the size it had in
#      the step that was translated, a step that asked for no token.
#    - The embedding input of the one-input graph (token rows times a blend
#      value, plus this input) is declared with two free dimensions: one
#      value in a token step, a row per audio token in an audio step.
#
# 5. What a text model needs beside the process's other graphs on an Intel
#    GPU (no diff under docs/upstream/ yet). asr_ggml_openvino_set_text_model
#    is a switch the application sets before it creates a text model, for the
#    life of the process. Measured on the Arc B70 with OpenVINO 2026.4.1,
#    tiny.en and the small caption model in one server:
#    - The backend hands the text model's attention cache (on a GPU, remote
#      tensors on the card) to every step cut to the positions in use, and
#      has the step write its part back through remote tensors. The server's
#      card memory then rose by 169.1 MiB per 11 s caption, the same clip or
#      not, and never came back; a handful of captions took the card from
#      4.4 GiB free to 0.3. With the cache at its full size and the outputs
#      not remote (the backend's GGML_OPENVINO_DISABLE_KV_SLICE and
#      GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS, which it reads from the
#      environment once) it is flat: 2,321 MiB at startup, 2,370 MiB after 24
#      captions of 12 lengths, at 36 to 39 tokens per second against 25 to
#      31. The full-size cache alone is worse (3.7 GiB at startup), the
#      outputs alone change nothing. The switch does what the two variables
#      do together. Whisper's cache tensors are not of the kind either rule
#      touches (the cut needs a layer number in the tensor's name, the remote
#      outputs a buffer on the card, which only llama.cpp's cache gets).
#    - A text step and a Whisper step inside the GPU plugin at the same time
#      stopped for good, both in ov::InferRequest::infer inside the Intel
#      OpenCL driver (one spinning on sched_yield, one in pthread_cond_wait),
#      with gigabytes of the card free. A request with more than one caption
#      window does that: its captions are written on a worker thread while
#      Whisper decodes on. With the switch set, graph runs of the whole
#      process go one at a time.
#    The backend's stateful execution (the cache inside the compiled model)
#    was tried first, in commit 2de1b8d, and reverted: correct on OpenVINO's
#    CPU device, on the B70 it took card memory at about 2.6 GiB per second
#    during the first caption. The edit takes a tree patched by that commit
#    back to the text before it.
set(ggml_ov_directory "${whisper_SOURCE_DIR}/ggml/src/ggml-openvino")
set(q5_0_marker "GGML_TYPE_Q5_0")

# Replaces the one occurrence of `old` in ${ggml_ov_text}; anything but exactly
# one is a pin change that needs a person.
function(asr_ggml_ov_replace old new what)
  string(FIND "${ggml_ov_text}" "${old}" first)
  string(FIND "${ggml_ov_text}" "${old}" last REVERSE)
  if(first EQUAL -1 OR NOT first EQUAL last)
    message(FATAL_ERROR "Pinned ggml OpenVINO patch no longer matches: ${what}")
  endif()
  string(REPLACE "${old}" "${new}" ggml_ov_text "${ggml_ov_text}")
  set(ggml_ov_text "${ggml_ov_text}" PARENT_SCOPE)
endfunction()

# --- 1. Q5_0: ggml-quants.cpp unpacks the blocks and routes the type ----------
file(READ "${ggml_ov_directory}/ggml-quants.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "${q5_0_marker}" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[// Extracts (weight, scales, zp) from Q8_0 tensors.
]=]
    [=[// Extracts (weight, scales) from Q5_0 tensors.
// Data layout is: |16 bit scale|32 bit qh (5th bits)|32 x 4bit low nibbles|.
// Reconstructed quant q in [0,31]: q = (low nibble) | (qh_bit << 4). Dequant: (q - 16) * d.
// Q5_0 is symmetric, so the weights are stored as signed i8 (q - 16, in [-16, 15]) with no
// zero point: the same i8 weights * f16 scale layout as symmetric Q8_0, group size 32.
void extract_q5_0_data(const ggml_tensor * tensor, ov::Tensor & weights_arr, ov::Tensor & scales_arr) {
    const uint64_t bytes_per_block = 22;  // 2 scale + 4 qh + 16 (32x0.5) weights
    const int qk = 32;

    GGML_ASSERT(tensor->type == GGML_TYPE_Q5_0);
    GGML_ASSERT(weights_arr.get_element_type() == ov::element::i8);

    const auto * data = static_cast<const uint8_t *>(tensor->data);
    auto * weights = static_cast<int8_t *>(weights_arr.data());  // i8 weights, one byte per weight
    auto * scales = scales_arr.data<ov::element_type_traits<ov::element::f16>::value_type>();

    ov::parallel_for(scales_arr.get_size(), [&](size_t i) {
        const uint8_t * block = data + i * bytes_per_block;
        uint16_t d;
        uint32_t qh;
        memcpy(&d, block, sizeof(d));
        memcpy(&qh, block + 2, sizeof(qh));
        scales[i] = ov::float16::from_bits(d);

        const uint8_t * qs = block + 6;
        int8_t * dst = weights + i * qk;
        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t lo = qs[j] & 0x0F;
            const uint8_t hi = qs[j] >> 4;
            const uint8_t bit_lo = (qh >> j) & 1;
            const uint8_t bit_hi = (qh >> (j + qk / 2)) & 1;
            dst[j] = static_cast<int8_t>((lo | (bit_lo << 4)) - 16);           // first 16 weights
            dst[j + qk / 2] = static_cast<int8_t>((hi | (bit_hi << 4)) - 16);  // last 16 weights
        }
    });
}

// Extracts (weight, scales, zp) from Q8_0 tensors.
]=]
    "extractor")
  asr_ggml_ov_replace(
    [=[    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q5_K:
        is_u4 = false;
]=]
    [=[    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q5_0:
    case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q5_K:
        is_u4 = false;
]=]
    "block size switch")
  asr_ggml_ov_replace(
    [=[    case GGML_TYPE_Q5_1:
        extract_q5_1_data(&temp_tensor, weights, scales, zp, use_bias);
        break;
]=]
    [=[    case GGML_TYPE_Q5_0:
        extract_q5_0_data(&temp_tensor, weights, scales);
        break;
    case GGML_TYPE_Q5_1:
        extract_q5_1_data(&temp_tensor, weights, scales, zp, use_bias);
        break;
]=]
    "extraction switch")
  file(WRITE "${ggml_ov_directory}/ggml-quants.cpp" "${ggml_ov_text}")
endif()

# --- 1. Q5_0: ggml-openvino-extra.cpp, buffer layout --------------------------
file(READ "${ggml_ov_directory}/ggml-openvino-extra.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "${q5_0_marker}" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[    case GGML_TYPE_Q8_0:
        layout.is_symmetric = true;
        break;
]=]
    [=[    case GGML_TYPE_Q8_0:
    case GGML_TYPE_Q5_0:
        // i8 weights, symmetric (scale only). Q5_0's 5-bit values are stored as q - 16.
        layout.is_symmetric = true;
        break;
]=]
    "extracted layout")
  # 3D expert weights in a grouped 8-bit layout are requantized to 4 bits on
  # GPU (a plugin bug the backend works around); Q5_0 has that layout now.
  asr_ggml_ov_replace(
    [=[    if (tensor->ne[2] > 1 && (tensor->type == GGML_TYPE_Q5_1 || tensor->type == GGML_TYPE_Q8_0)) {]=]
    [=[    if (tensor->ne[2] > 1 &&
        (tensor->type == GGML_TYPE_Q5_0 || tensor->type == GGML_TYPE_Q5_1 || tensor->type == GGML_TYPE_Q8_0)) {]=]
    "expert weight requantization")
  asr_ggml_ov_replace(
    [=[stored as Q5_1/Q8_0 are the expert-side]=]
    [=[stored as Q5_0/Q5_1/Q8_0 are the expert-side]=]
    "expert weight comment")
  file(WRITE "${ggml_ov_directory}/ggml-openvino-extra.cpp" "${ggml_ov_text}")
endif()

# --- 1. Q5_0: ggml-openvino.cpp, the type is one the device runs --------------
file(READ "${ggml_ov_directory}/ggml-openvino.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "${q5_0_marker}" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[        GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K,
        GGML_TYPE_MXFP4};]=]
    [=[        GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0,
        GGML_TYPE_Q6_K, GGML_TYPE_MXFP4};]=]
    "supported types")
  file(WRITE "${ggml_ov_directory}/ggml-openvino.cpp" "${ggml_ov_text}")
endif()

# --- 1. Q5_0: ggml-decoder.cpp, the type is a weight --------------------------
file(READ "${ggml_ov_directory}/ggml-decoder.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "${q5_0_marker}" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[                                                     GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1, GGML_TYPE_Q4_K,
                                                     GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4};]=]
    [=[                                                     GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
                                                     GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_MXFP4};]=]
    "weight types")
  file(WRITE "${ggml_ov_directory}/ggml-decoder.cpp" "${ggml_ov_text}")
endif()

# --- 2. flat KV buffer sizes decide reuse -------------------------------------
set(flat_kv_marker "flat_kv_sizes")
file(READ "${ggml_ov_directory}/ggml-decoder.h" ggml_ov_text)
string(FIND "${ggml_ov_text}" "${flat_kv_marker}" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[    size_t kv_buffer_ctx_id = 0;
]=]
    [=[    size_t kv_buffer_ctx_id = 0;
    // Element counts of the flat KV buffers ([N, 1, 1, 1], whisper.cpp), in the order the
    // attention layers use them. A flat buffer is compiled with a static shape and the layers'
    // views into it have fixed offsets (see get_graph_input_shape), and whisper.cpp replaces
    // kv_self with a larger buffer when a decode needs more decoders. A compiled model is only
    // reusable while these are unchanged.
    std::vector<int64_t> flat_kv_sizes;
]=]
    "model params field")
  asr_ggml_ov_replace(
    [=[        return same_rope_params(other) && n_rs_slots == other.n_rs_slots &&
               has_rs_rollback == other.has_rs_rollback;
    }

    bool can_reuse_statically(const ModelParams & other) const {
        return same_rope_params(other) && ctx == other.ctx && n_rs_slots == other.n_rs_slots &&
               has_rs_rollback == other.has_rs_rollback;
    }]=]
    [=[        return same_rope_params(other) && n_rs_slots == other.n_rs_slots &&
               has_rs_rollback == other.has_rs_rollback && flat_kv_sizes == other.flat_kv_sizes;
    }

    bool can_reuse_statically(const ModelParams & other) const {
        return same_rope_params(other) && ctx == other.ctx && n_rs_slots == other.n_rs_slots &&
               has_rs_rollback == other.has_rs_rollback && flat_kv_sizes == other.flat_kv_sizes;
    }]=]
    "reuse rules")
  file(WRITE "${ggml_ov_directory}/ggml-decoder.h" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/ggml-decoder.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "${flat_kv_marker}" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[                auto * cache_k_view = node->src[1];  // VIEW_3D of kv_self.k or kv_cross.k`
]=]
    [=[                auto * cache_k_view = node->src[1];  // VIEW_3D of kv_self.k or kv_cross.k`
                model_params.flat_kv_sizes.push_back(ggml_nelements(cache_k_view->view_src));
]=]
    "flat KV sizes")
  file(WRITE "${ggml_ov_directory}/ggml-decoder.cpp" "${ggml_ov_text}")
endif()

# --- 3. cache blobs carry their weights ---------------------------------------
# NPU keeps its own setting (NPUW_CACHE_DIR, a few lines above this one).
set(cache_mode_marker "grpc-asr: cache blobs carry their weights")
file(READ "${ggml_ov_directory}/ggml-openvino-extra.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "${cache_mode_marker}" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[    } else if (cache_dir && strlen(cache_dir) > 0) {
        compile_config.insert(ov::cache_dir(cache_dir));
        compile_config.insert(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));
    }]=]
    "    } else if (cache_dir && strlen(cache_dir) > 0) {
        compile_config.insert(ov::cache_dir(cache_dir));
        // ${cache_mode_marker} (cmake/PatchGgmlOpenvino.cmake)
        compile_config.insert(ov::cache_mode(ov::CacheMode::OPTIMIZE_SPEED));
    }"
    "cache mode")
  file(WRITE "${ggml_ov_directory}/ggml-openvino-extra.cpp" "${ggml_ov_text}")
endif()

# --- 4. a caption model's text graph ------------------------------------------
# The ARGMAX translation is at its second form. A tree patched with the first
# one (a TopK whose index output was the graph's result, which OpenVINO's GPU
# plugin refuses) is taken back to the upstream text first.
file(READ "${ggml_ov_directory}/openvino/op/argsort.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "ARGMAX v2" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  string(FIND "${ggml_ov_text}" "translate_argmax" ggml_ov_first_form)
  if(NOT ggml_ov_first_form EQUAL -1)
    asr_ggml_ov_replace(
      [=[// grpc-asr (cmake/PatchWhisperOpenvinoCaption.cmake): ARGMAX, so a greedy
// sampler's choice of the next token is part of the device's graph. ggml takes
// the first of equal maxima along its axis 0, which is the last axis here.
OutputVector translate_argmax(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto input = process_view_input_new(context, 0);

    auto k = ov::op::v0::Constant::create(ov::element::i64, {}, {1});
    auto topk = std::make_shared<ov::op::v11::TopK>(input, k, -1, ov::op::v11::TopK::Mode::MAX,
                                                    ov::op::v11::TopK::SortType::SORT_VALUES,
                                                    context.get_output_type(), true);

    return rename_outputs_with_suffix({topk->output(1)}, context.get_name());
}

]=]
      ""
      "first ARGMAX translation")
  endif()
  asr_ggml_ov_replace(
    [=[#include <openvino/op/constant.hpp>
]=]
    [=[#include <openvino/op/constant.hpp>
#include <openvino/op/equal.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/range.hpp>
#include <openvino/op/reduce_max.hpp>
#include <openvino/op/reduce_min.hpp>
#include <openvino/op/select.hpp>
#include <openvino/op/shape_of.hpp>
]=]
    "ARGMAX includes")
  asr_ggml_ov_replace(
    [=[#include <openvino/op/squeeze.hpp>
]=]
    [=[#include <openvino/op/squeeze.hpp>
#include <openvino/op/subtract.hpp>
]=]
    "ARGMAX includes, subtract")
  asr_ggml_ov_replace(
    [=[


}  // namespace op
]=]
    [=[


// grpc-asr (cmake/PatchGgmlOpenvino.cmake, ARGMAX v2): a greedy sampler's choice
// of the next token is part of the device's graph. ggml takes the first of
// equal maxima along its axis 0, which is the last axis here: the largest
// value of the row, the positions that hold it, and the smallest of those.
// Every operation has one output. A TopK of one, with the model's result on
// its index output, is refused by OpenVINO's GPU plugin, which gives that
// result the type of TopK's value output ("Unexpected layout of input memory
// for result"); a Convert or a Reshape in between does not change that. A row
// with no largest value (NaN) gives the last position, which is still a valid
// index.
OutputVector translate_argmax(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto input = process_view_input_new(context, 0);
    const auto index_type = context.get_output_type();

    auto last_axis = ov::op::v0::Constant::create(ov::element::i64, {1}, {-1});
    auto zero = ov::op::v0::Constant::create(index_type, {}, {0});
    auto one = ov::op::v0::Constant::create(index_type, {}, {1});

    auto row_length = std::make_shared<ov::op::v0::Squeeze>(
        std::make_shared<ov::op::v8::Gather>(std::make_shared<ov::op::v3::ShapeOf>(input, index_type), last_axis,
                                             ov::op::v0::Constant::create(ov::element::i64, {}, {0})),
        ov::op::v0::Constant::create(ov::element::i64, {1}, {0}));
    auto positions = std::make_shared<ov::op::v4::Range>(zero, row_length, one, index_type);
    auto last_position = std::make_shared<ov::op::v1::Subtract>(row_length, one);

    auto largest = std::make_shared<ov::op::v1::ReduceMax>(input, last_axis, true);
    auto is_largest = std::make_shared<ov::op::v1::Equal>(input, largest);
    auto candidates = std::make_shared<ov::op::v1::Select>(is_largest, positions, last_position);
    auto first = std::make_shared<ov::op::v1::ReduceMin>(candidates, last_axis, true);

    return rename_outputs_with_suffix({first}, context.get_name());
}

}  // namespace op
]=]
    "ARGMAX translation")
  file(WRITE "${ggml_ov_directory}/openvino/op/argsort.cpp" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/openvino/op_table.h" ggml_ov_text)
string(FIND "${ggml_ov_text}" "translate_argmax" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[GGML_OP_CONVERTER(translate_argsort);
GGML_OP_CONVERTER(translate_flash_attn_ext);
]=]
    [=[GGML_OP_CONVERTER(translate_argsort);
GGML_OP_CONVERTER(translate_argmax);
GGML_OP_CONVERTER(translate_flash_attn_ext);
]=]
    "converter declaration")
  file(WRITE "${ggml_ov_directory}/openvino/op_table.h" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/openvino/op_table.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "GGML_OP_ARGMAX" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[        {"GGML_OP_ARGSORT",         op::translate_argsort                          },
        {"GGML_OP_SUB",             op::translate_1to1_match_2_inputs<v1::Subtract>},
]=]
    [=[        {"GGML_OP_ARGSORT",         op::translate_argsort                          },
        {"GGML_OP_ARGMAX",          op::translate_argmax                           },
        {"GGML_OP_SUB",             op::translate_1to1_match_2_inputs<v1::Subtract>},
]=]
    "op table entry")
  file(WRITE "${ggml_ov_directory}/openvino/op_table.cpp" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/openvino/op/reshape.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "case 10:" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[        break;
    default:
]=]
    [=[        break;
    case 10:
        // grpc-asr: one row of any length, see GgmlOvDecoder::compute_op_case
        shape = {1, 1, 1, -1};
        break;
    default:
]=]
    "reshape case 10")
  file(WRITE "${ggml_ov_directory}/openvino/op/reshape.cpp" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/ggml-decoder.h" ggml_ov_text)
string(FIND "${ggml_ov_text}" "is_inp_embd_any" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[

    static bool is_inp_mask(const ggml_tensor * tensor, const ggml_tensor * op) {
]=]
    [=[

    // grpc-asr one-input graph (llama.cpp patched by cmake/PatchLlamaOneInput.cmake):
    // inp_embd = token_rows * blend + embd, with embd a graph input
    static bool is_inp_embd_any(const ggml_tensor * tensor, const ggml_tensor * op) {
        return tensor != nullptr && op->op == GGML_OP_ADD && tensor == op->src[1] && tensor->op == GGML_OP_NONE &&
               (tensor->flags & GGML_TENSOR_FLAG_INPUT) && tensor->type == GGML_TYPE_F32 &&
               op->src[0] != nullptr && op->src[0]->op == GGML_OP_MUL && op->src[0]->src[0] != nullptr &&
               op->src[0]->src[0]->op == GGML_OP_GET_ROWS;
    }

    static bool is_inp_mask(const ggml_tensor * tensor, const ggml_tensor * op) {
]=]
    "embedding input test")
  file(WRITE "${ggml_ov_directory}/ggml-decoder.h" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/ggml-decoder.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "is_inp_embd_any(input, op)" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[            const auto * consumer = m_cgraph->nodes[i];
            if (consumer->op == GGML_OP_MUL_MAT_ID && consumer->src[1] == node) {
]=]
    [=[            const auto * consumer = m_cgraph->nodes[i];
            if (consumer->op == GGML_OP_ARGMAX && consumer->src[0] == node && node->ne[1] == 1 && node->ne[2] == 1 &&
                node->ne[3] == 1) {
                // grpc-asr: the logits as one row in front of ARGMAX, whatever number
                // of rows this step asked for when the model was compiled
                return 10;
            }
            if (consumer->op == GGML_OP_MUL_MAT_ID && consumer->src[1] == node) {
]=]
    "row in front of ARGMAX")
  asr_ggml_ov_replace(
    [=[        input_shape = ov::PartialShape{1, 1, 1, m_is_static ? m_compute_params.output_len : -1};

]=]
    [=[        input_shape = ov::PartialShape{1, 1, 1, m_is_static ? m_compute_params.output_len : -1};

    } else if (is_inp_embd_any(input, op)) {
        // grpc-asr: one input for token steps ([1, 1], zero) and embedding steps
        // ([n_embd, n_tokens]) alike, so one compiled model serves both
        input_shape = ov::PartialShape{1, 1, -1, -1};

]=]
    "embedding input shape")
  file(WRITE "${ggml_ov_directory}/ggml-decoder.cpp" "${ggml_ov_text}")
endif()

# --- 5. a text model beside the process's other graphs --------------------------
# Commit 2de1b8d patched the backend for stateful execution (reverted: it
# takes card memory without end on the Arc B70). A tree that carries those
# edits is taken back to the text before them first.
file(READ "${ggml_ov_directory}/openvino/op/pad.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "a stateful model drops the leading size-1 dim, so the input" ggml_ov_stateful)
if(NOT ggml_ov_stateful EQUAL -1)
  asr_ggml_ov_replace(
    [=[

    std::vector<int64_t> pads_begin = {pads[6], pads[4], pads[2], pads[0]};
    std::vector<int64_t> pads_end = {pads[7], pads[5], pads[3], pads[1]};
    // grpc-asr: a stateful model drops the leading size-1 dim, so the input
    // has rank 3 there (as in argsort.cpp); the pads follow it
    const auto input_rank = input.get_partial_shape().rank();
    if (input_rank.is_static() && input_rank.get_length() < 4) {
        const auto drop = 4 - input_rank.get_length();
        pads_begin.erase(pads_begin.begin(), pads_begin.begin() + drop);
        pads_end.erase(pads_end.begin(), pads_end.begin() + drop);
    }

]=]
    [=[

    const std::vector<int64_t> pads_begin = {pads[6], pads[4], pads[2], pads[0]};
    const std::vector<int64_t> pads_end = {pads[7], pads[5], pads[3], pads[1]};

]=]
    "stateful edit taken back, openvino/op/pad.cpp part 1")
  file(WRITE "${ggml_ov_directory}/openvino/op/pad.cpp" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/utils.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "asr_has_inp_pos" ggml_ov_stateful)
if(NOT ggml_ov_stateful EQUAL -1)
  asr_ggml_ov_replace(
    [=[

// grpc-asr: whether the graph has an LLM's position input (get_inp_pos_tensor
// throws when there is none)
static bool asr_has_inp_pos(ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const auto * op = cgraph->nodes[i];
        for (int j = 0; j < GGML_MAX_SRC && op->src[j] != nullptr; ++j) {
            if (GgmlOvDecoder::is_inp_pos(op->src[j], op)) {
                return true;
            }
        }
    }
    return false;
}

enum ggml_status ov_graph_compute_dynamic(ggml_cgraph * cgraph, const std::shared_ptr<ov_runtime_context> & r_ctx) {
]=]
    [=[

enum ggml_status ov_graph_compute_dynamic(ggml_cgraph * cgraph, const std::shared_ptr<ov_runtime_context> & r_ctx) {
]=]
    "stateful edit taken back, utils.cpp part 1")
  asr_ggml_ov_replace(
    [=[    const bool cache_enabled = !model_is_splitted && !cache_disabled;
    // grpc-asr: stateful execution is for a text model's graph, the one with a
    // position input and a KV cache. Every other graph this process runs on
    // the backend (Whisper, the audio models, a caption model's audio encoder)
    // keeps the stateless translation, whose ranks it was written for.
    const bool graph_stateful = r_ctx->stateful && asr_has_inp_pos(cgraph);
    const bool stateful_recurrent = graph_stateful && m_params.state_size >= 0;
    const bool stateful_kv_only = graph_stateful && !stateful_recurrent;
    if (graph_stateful &&
        (m_params.n_seq > 1 || c_params.n_seq_active > 1 || m_params.n_rs_slots > 1 || m_params.has_rs_rollback)) {
]=]
    [=[    const bool cache_enabled = !model_is_splitted && !cache_disabled;
    const bool stateful_recurrent = r_ctx->stateful && m_params.state_size >= 0;
    const bool stateful_kv_only = r_ctx->stateful && !stateful_recurrent;
    if (r_ctx->stateful &&
        (m_params.n_seq > 1 || c_params.n_seq_active > 1 || m_params.n_rs_slots > 1 || m_params.has_rs_rollback)) {
]=]
    "stateful edit taken back, utils.cpp part 2")
  asr_ggml_ov_replace(
    [=[            ggml_decoder = std::make_shared<GgmlOvDecoder>(cgraph, m_params, c_params, weight_names,
                                                          is_static, graph_stateful, model_is_splitted);
            const std::string model_cache_dir = ggml_openvino_model_cache_dir();
]=]
    [=[            ggml_decoder = std::make_shared<GgmlOvDecoder>(cgraph, m_params, c_params, weight_names,
                                                          is_static, r_ctx->stateful, model_is_splitted);
            const std::string model_cache_dir = ggml_openvino_model_cache_dir();
]=]
    "stateful edit taken back, utils.cpp part 3")
  asr_ggml_ov_replace(
    [=[                const uint64_t extra_cfg =
                    ggml_openvino_model_cache_extra_cfg(graph_stateful, stateful_recurrent);
                model_fp =
]=]
    [=[                const uint64_t extra_cfg =
                    ggml_openvino_model_cache_extra_cfg(r_ctx->stateful, stateful_recurrent);
                model_fp =
]=]
    "stateful edit taken back, utils.cpp part 4")
  asr_ggml_ov_replace(
    [=[                ggml_decoder = std::make_shared<GgmlOvDecoder>(cgraph, m_params, c_params, model_weights, is_static,
                                                               graph_stateful, model_is_splitted);
                decoder_end_time = ggml_time_us();
]=]
    [=[                ggml_decoder = std::make_shared<GgmlOvDecoder>(cgraph, m_params, c_params, model_weights, is_static,
                                                               r_ctx->stateful, model_is_splitted);
                decoder_end_time = ggml_time_us();
]=]
    "stateful edit taken back, utils.cpp part 5")
  file(WRITE "${ggml_ov_directory}/utils.cpp" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/ggml-openvino.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "asr_ggml_openvino_set_stateful" ggml_ov_stateful)
if(NOT ggml_ov_stateful EQUAL -1)
  asr_ggml_ov_replace(
    [=[

// grpc-asr (cmake/PatchGgmlOpenvino.cmake, edit 5): the application asks for
// stateful execution itself, before it creates the text model's backends; the
// environment is read once, when the backend first starts, which can be long
// before a caption model is loaded.
static std::atomic<bool> g_asr_stateful_requested{false};

extern "C" void asr_ggml_openvino_set_stateful(int on) {
    g_asr_stateful_requested.store(on != 0);
}

static bool is_stateful_enabled() {
    return g_asr_stateful_requested.load() || ggml_openvino_getenv_int("GGML_OPENVINO_STATEFUL_EXECUTION") != 0;
}
]=]
    [=[

static bool is_stateful_enabled() {
    return ggml_openvino_getenv_int("GGML_OPENVINO_STATEFUL_EXECUTION") != 0;
}
]=]
    "stateful edit taken back, ggml-openvino.cpp part 1")
  file(WRITE "${ggml_ov_directory}/ggml-openvino.cpp" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/ggml-openvino-extra.h" ggml_ov_text)
string(FIND "${ggml_ov_text}" "asr_ggml_openvino_text_model" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[

// Largest single memory object the device can allocate, SIZE_MAX when there is no known limit
]=]
    [=[

// grpc-asr (cmake/PatchGgmlOpenvino.cmake, edit 5): set by the application
// while it runs a text model (llama.cpp) on the backend beside its other
// graphs. See asr_ggml_openvino_set_text_model in ggml-openvino-extra.cpp.
bool asr_ggml_openvino_text_model();

// Largest single memory object the device can allocate, SIZE_MAX when there is no known limit
]=]
    "text model switch, declaration, part 1")
  file(WRITE "${ggml_ov_directory}/ggml-openvino-extra.h" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/ggml-openvino-extra.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "asr_ggml_openvino_set_text_model" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[#include <algorithm>
#include <cstdlib>
]=]
    [=[#include <algorithm>
#include <atomic>
#include <cstdlib>
]=]
    "text model switch, part 1")
  asr_ggml_ov_replace(
    [=[    return ggml_openvino_get_device_config().is_npu;
}
]=]
    [=[    return ggml_openvino_get_device_config().is_npu;
}

// grpc-asr (cmake/PatchGgmlOpenvino.cmake, edit 5). With a text model in the
// process, on the Arc B70 (OpenVINO 2026.4.1):
// - its KV tensors, handed to every step cut to the positions in use, cost
//   169 MiB of card memory per 11 s caption that never came back; at their
//   full size, with the outputs not written through remote tensors, the
//   server's card memory is flat (GGML_OPENVINO_DISABLE_KV_SLICE and
//   GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS, which the backend reads from the
//   environment; either one alone is not enough);
// - a text step and a Whisper step inside the GPU plugin at the same time
//   stopped for good in the Intel OpenCL driver, so graph runs go one at a
//   time.
// Both are asked for by the application, for the process, before the text
// model is created. Neither changes a graph without llama.cpp's KV tensors.
static std::atomic<bool> g_asr_text_model{false};

extern "C" void asr_ggml_openvino_set_text_model(int on) {
    g_asr_text_model.store(on != 0);
}

bool asr_ggml_openvino_text_model() {
    return g_asr_text_model.load();
}
]=]
    "text model switch, part 2")
  file(WRITE "${ggml_ov_directory}/ggml-openvino-extra.cpp" "${ggml_ov_text}")
endif()

file(READ "${ggml_ov_directory}/utils.cpp" ggml_ov_text)
string(FIND "${ggml_ov_text}" "asr_ggml_openvino_text_model" ggml_ov_done)
if(ggml_ov_done EQUAL -1)
  asr_ggml_ov_replace(
    [=[    static const bool kv_slice_disabled = ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_KV_SLICE");
    if (kv_slice_disabled) {
        return std::nullopt;
]=]
    [=[    static const bool kv_slice_disabled = ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_KV_SLICE");
    if (kv_slice_disabled || asr_ggml_openvino_text_model()) {
        return std::nullopt;
]=]
    "text model rules, part 1")
  asr_ggml_ov_replace(
    [=[    // The sliced path above covers eligible KV outputs. This also covers recurrent state and full-size KV fallbacks.
    if (!ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS") && !ggml_decoder->is_static() &&
        !ggml_decoder->is_splited_model() && ggml_openvino_buffer_is_remote(ggml_tensor) &&
]=]
    [=[    // The sliced path above covers eligible KV outputs. This also covers recurrent state and full-size KV fallbacks.
    if (!ggml_openvino_getenv_int("GGML_OPENVINO_DISABLE_REMOTE_OUTPUTS") && !asr_ggml_openvino_text_model() &&
        !ggml_decoder->is_static() &&
        !ggml_decoder->is_splited_model() && ggml_openvino_buffer_is_remote(ggml_tensor) &&
]=]
    "text model rules, part 2")
  asr_ggml_ov_replace(
    [=[        std::shared_ptr<ov_runtime_context> r_ctx = std::static_pointer_cast<ov_runtime_context>(ctx->runtime_context);
        std::lock_guard<std::mutex> execution_lock(r_ctx->execution_mutex);
]=]
    [=[        std::shared_ptr<ov_runtime_context> r_ctx = std::static_pointer_cast<ov_runtime_context>(ctx->runtime_context);
        // grpc-asr: one graph run at a time in a process with a text model,
        // see asr_ggml_openvino_set_text_model
        static std::mutex asr_one_at_a_time;
        std::unique_lock<std::mutex> asr_serial;
        if (asr_ggml_openvino_text_model()) {
            asr_serial = std::unique_lock<std::mutex>(asr_one_at_a_time);
        }
        std::lock_guard<std::mutex> execution_lock(r_ctx->execution_mutex);
]=]
    "text model rules, part 3")
  file(WRITE "${ggml_ov_directory}/utils.cpp" "${ggml_ov_text}")
endif()
