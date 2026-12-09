# Edits to the pinned llama.cpp so that the audio captioner runs on ggml's
# OpenVINO backend, with every node on the device and its weights there once.
#
# The backend translates a graph once, compiles the translation for the
# device, and runs it again for every later graph with the same node count,
# leaf count and end names. A compiled model holds its own copy of the
# graph's weights on the device, and the shapes of its inputs are fixed at
# the first translation unless the backend knows the input by its role.
# llama.cpp and libmtmd build a different graph for every kind of step, so a
# caption model there either failed at the second kind of step ("Can't set
# the input tensor ... are incompatible") or would have needed a compiled
# model, and a copy of the weights, per kind. Three switches, off unless
# src/engine/audio_caption_model.cpp turns them on for an OpenVINO device,
# make it one graph for the text model and one for the audio encoder. With
# the switches off the text model's graphs are llama.cpp's own.
#
# 1. The one-input graph (asr_llama_set_one_input_graph). llama.cpp builds
#    the token input, the embedding input and the mixed input of the text
#    model side by side and selects one per step. With the switch on there
#    is one path: the token rows times `blend`, plus the embedding rows. A
#    token step sends its ids, blend 1 and a single zero for the embeddings
#    (four bytes); an audio step sends its rows, blend 0, and ids that are
#    multiplied away. The graph the buffers are sized from is the larger
#    kind, an audio step.
#
# 2. The sampler in every step, same switch. llama.cpp computes the device
#    sampler only in steps that ask for a token, and selects the scores as
#    the graph's end otherwise. With the switch on the sampler is computed
#    in every step (from llama.cpp's dummy row when no token is asked for),
#    so both kinds of step are one graph.
#
# 3. The fixed audio window (asr_mtmd_set_fixed_audio_window). libmtmd's
#    Qwen3 audio encoder takes up to 800 frames (8 s) at a time, in chunks
#    of 100, and builds a graph for the number of chunks it was given: eight
#    graphs, eight compiled models, eight copies of the encoder's weights.
#    With the switch on the graph always has eight chunks. clip_encode pads
#    the frames with zero chunks, an attention mask keeps the padded tokens
#    out of every real token's attention, and only the real chunks' tokens
#    are returned, so the tokens are the ones the exact graph gives.
#
# Two more edits to the encoder's graph apply on every backend, because the
# OpenVINO backend mistranslates the originals and the replacements are the
# same arithmetic: the frames are cut into chunks by a reshape and a
# permute instead of a strided view of the input, and the position rows are
# added to every chunk by broadcast instead of a REPEAT of a view of the
# weight.
#
# The backend's side is edits 4 and 5 of cmake/PatchGgmlOpenvino.cmake.
#
# Applied in place like the other patches: idempotent, and a changed
# upstream source stops the configure instead of building unpatched.
set(llama_fixed_marker "grpc-asr llama fixed graphs patch v1")

function(asr_llama_fixed_patch file)
  file(READ "${file}" text)
  string(FIND "${text}" "${llama_fixed_marker}" done)
  if(NOT done EQUAL -1)
    return()
  endif()
  string(FIND "${text}" "grpc-asr llama fixed graphs patch" stale)
  if(NOT stale EQUAL -1)
    message(FATAL_ERROR "The fetched llama.cpp carries an older fixed graphs patch; "
      "delete ${llama_SOURCE_DIR} and configure again")
  endif()
  math(EXPR last_arg "${ARGC} - 1")
  set(index 1)
  while(index LESS last_arg)
    math(EXPR next "${index} + 1")
    set(old "${ARGV${index}}")
    set(new "${ARGV${next}}")
    string(FIND "${text}" "${old}" first)
    string(FIND "${text}" "${old}" last REVERSE)
    if(first EQUAL -1 OR NOT first EQUAL last)
      message(FATAL_ERROR
        "Pinned llama.cpp fixed graphs patch no longer matches in ${file}: ${old}")
    endif()
    string(REPLACE "${old}" "${new}" text "${text}")
    math(EXPR index "${index} + 2")
  endwhile()
  file(WRITE "${file}" "${text}")
endfunction()

asr_llama_fixed_patch("${llama_SOURCE_DIR}/src/llama-graph.h"
  [=[    ggml_tensor * scale_rows   = nullptr; // F32 [1, n_batch], per-row scale: scale_tok for token rows, 1 for embd rows

]=]
  [=[    ggml_tensor * scale_rows   = nullptr; // F32 [1, n_batch], per-row scale: scale_tok for token rows, 1 for embd rows
    // grpc-asr llama fixed graphs patch v1 (cmake/PatchLlamaFixedGraphs.cmake)
    ggml_tensor * blend        = nullptr; // F32 [1, 1], one-input graph: 1 for a token step, 0 for an embd step

]=])

asr_llama_fixed_patch("${llama_SOURCE_DIR}/src/llama-graph.cpp"
  [=[

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
]=]
  [=[

// grpc-asr llama fixed graphs patch v1 (cmake/PatchLlamaFixedGraphs.cmake): the one-input
// graph, see build_inp_embd
static bool g_asr_llama_one_input_graph = false;
static bool g_asr_llama_one_input_reserve = false;
extern "C" void asr_llama_set_one_input_graph(int on) {
    g_asr_llama_one_input_graph = on != 0;
}
// set while llama_context::graph_reserve builds the graph it sizes its buffers from
extern "C" void asr_llama_one_input_reserve(int on) {
    g_asr_llama_one_input_reserve = on != 0;
}

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (blend) {
        // grpc-asr one-input graph: a token step sends its ids, one zero and
        // a one; an embd step sends its rows, a zero, and ids that are
        // multiplied away
        GGML_ASSERT(!ubatch->is_mixed() && "the one-input graph takes tokens or embeddings, not both");
        const float is_tok = ubatch->token ? 1.0f : 0.0f;
        ggml_backend_tensor_set(blend, &is_tok, 0, sizeof(float));
        if (ubatch->token) {
            const float zero = 0.0f;
            ggml_backend_tensor_set(embd, &zero, 0, sizeof(float));
        } else {
            const std::vector<int32_t> ids(ubatch->n_tokens, 0);
            ggml_backend_tensor_set(tokens, ids.data(), 0, ggml_nbytes(tokens));
        }
    }

    if (ubatch->token) {
]=]
  [=[    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;

]=]
  [=[    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;
    // grpc-asr one-input graph: a token step's graph has a one-value embd
    res &= (!blend) || (tokens->ne[0] == params.ubatch.n_tokens &&
                        (embd->ne[1] == 1 && embd->ne[0] == 1) == (params.ubatch.token != nullptr));

]=]
  [=[

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
    cb(inp->embd, "inp_embd", -1);
    ggml_set_input(inp->embd);

]=]
  [=[

    // grpc-asr one-input graph: llama.cpp builds the token path, the embd
    // path and the mixed path and selects one per step, which a backend that
    // translates the graph once (OpenVINO) cannot follow. With the switch on
    // there is one path for every step: token rows times `blend`, plus embd
    // rows. A token step gives blend 1 and a single zero for embd; an embd
    // step gives blend 0, its rows, and token ids that are multiplied away.
    const bool one_input = g_asr_llama_one_input_graph;
    // The graph the buffers are sized from is the larger kind of step, an embd step.
    if (one_input && ubatch.token && !g_asr_llama_one_input_reserve) {
        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, 1);
    } else {
        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
    }
    cb(inp->embd, "inp_embd", -1);
    ggml_set_input(inp->embd);
    if (one_input) {
        inp->blend = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, 1);
        cb(inp->blend, "inp_blend", -1);
        ggml_set_input(inp->blend);
    }

]=]
  [=[    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
    if (has_mixed) {
]=]
  [=[    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = !one_input && llm_arch_supports_mixed_batch(arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
    if (has_mixed) {
]=]
  [=[

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

]=]
  [=[

    assert(one_input || ggml_are_same_shape (inps[0], inps[1]));
    assert(one_input || ggml_are_same_stride(inps[0], inps[1]));

]=]
  [=[

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

]=]
  [=[

    ggml_tensor * cur = one_input
        ? ggml_add(ctx0, ggml_mul(ctx0, inps[0], inp->blend), inp->embd)
        : ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

]=]
  [=[        const auto & rows = active ? it->second : dummy_row;
        const int i_out   = active ? 1          : 0;

]=]
  [=[        const auto & rows = active ? it->second : dummy_row;
        // grpc-asr one-input graph: the sampler is computed in every step, a step
        // that asks for no token included (it chooses from the dummy row), so the
        // steps with and without an output are one graph
        const int i_out   = active || g_asr_llama_one_input_graph ? 1 : 0;

]=])

asr_llama_fixed_patch("${llama_SOURCE_DIR}/src/llama-context.cpp"
  [=[

ggml_cgraph * llama_context::graph_reserve(
]=]
  [=[

// grpc-asr llama fixed graphs patch v1 (cmake/PatchLlamaFixedGraphs.cmake)
extern "C" void asr_llama_one_input_reserve(int on);

ggml_cgraph * llama_context::graph_reserve(
]=]
  [=[

    auto * gf = model.build_graph(gparams);

]=]
  [=[

    // grpc-asr one-input graph: the buffers are sized from the larger kind of step
    asr_llama_one_input_reserve(1);
    auto * gf = model.build_graph(gparams);
    asr_llama_one_input_reserve(0);

]=])

asr_llama_fixed_patch("${llama_SOURCE_DIR}/tools/mtmd/clip.cpp"
  [=[extern "C" void asr_llama_observe_graph(const char * stage, ggml_backend_sched_t sched, struct ggml_cgraph * graph);

#include <algorithm>
]=]
  [=[extern "C" void asr_llama_observe_graph(const char * stage, ggml_backend_sched_t sched, struct ggml_cgraph * graph);

// grpc-asr llama fixed graphs patch v1 (cmake/PatchLlamaFixedGraphs.cmake): the fixed
// audio window, one encoder graph for every audio length, see models/qwen3a.cpp
static bool g_asr_mtmd_fixed_audio_window = false;
extern "C" void asr_mtmd_set_fixed_audio_window(int on) { g_asr_mtmd_fixed_audio_window = on != 0; }
extern "C" int asr_mtmd_fixed_audio_window(void) { return g_asr_mtmd_fixed_audio_window ? 1 : 0; }

#include <algorithm>
]=]
  [=[        GGML_ASSERT((size_t)n_step * n_mel == buf.size());

        set_input_f32("inp_raw", buf);
    }

]=]
  [=[        GGML_ASSERT((size_t)n_step * n_mel == buf.size());

        if (g_asr_mtmd_fixed_audio_window && ctx->model.proj_type == PROJECTOR_TYPE_QWEN3A) {
            // grpc-asr fixed audio window: the frames padded with zero frames to
            // the graph's whole window, and the padded tokens kept out of every
            // real token's attention
            const ggml_tensor * raw = get_inp_tensor("inp_raw");
            const int n_fixed = (int) raw->ne[0];
            GGML_ASSERT(n_step <= n_fixed && raw->ne[1] == n_mel);
            std::vector<float> padded((size_t) n_fixed * n_mel, 0.0f);
            for (int m = 0; m < n_mel; m++) {
                std::copy(buf.begin() + (size_t) m * n_step, buf.begin() + (size_t) (m + 1) * n_step,
                          padded.begin() + (size_t) m * n_fixed);
            }
            set_input_f32("inp_raw", padded);

            const ggml_tensor * mask_inp = get_inp_tensor("asr_audio_attn_mask");
            const int n_all  = (int) mask_inp->ne[0];
            const int n_real = clip_n_output_tokens(ctx, &mel_inp);
            GGML_ASSERT(n_real > 0 && n_real <= n_all);
            std::vector<float> mask((size_t) n_all * n_all, 0.0f);
            for (int q = 0; q < n_all; q++) {
                for (int k = n_real; k < n_all; k++) {
                    mask[(size_t) q * n_all + k] = -INFINITY;
                }
            }
            set_input_f32("asr_audio_attn_mask", mask);
        } else {
            set_input_f32("inp_raw", buf);
        }
    }

]=]
  [=[        const int n_tokens_out = embeddings->ne[1];
        const int expected_n_tokens_out = clip_n_output_tokens(ctx, &imgs.entries[0]);
        if (n_tokens_out != expected_n_tokens_out) {
            LOG_ERR("%s: expected output %d tokens, got %d\n", __func__, expected_n_tokens_out, n_tokens_out);
]=]
  [=[        const int n_tokens_out = embeddings->ne[1];
        const int expected_n_tokens_out = clip_n_output_tokens(ctx, &imgs.entries[0]);
        // grpc-asr fixed audio window: the graph has the tokens of a whole
        // window, the first of them are the audio's
        const bool asr_fixed_out = g_asr_mtmd_fixed_audio_window && imgs.is_audio &&
                                   ctx->model.proj_type == PROJECTOR_TYPE_QWEN3A &&
                                   n_tokens_out >= expected_n_tokens_out;
        if (asr_fixed_out) {
            auto & out_fixed = *params->out_embd;
            if (out_fixed.size() != (size_t) expected_n_tokens_out * (size_t) embeddings->ne[0]) {
                GGML_ABORT("Output buffer size mismatch");
            }
            ggml_backend_tensor_get(embeddings, out_fixed.data(), 0, out_fixed.size() * sizeof(float));
        } else {
        if (n_tokens_out != expected_n_tokens_out) {
            LOG_ERR("%s: expected output %d tokens, got %d\n", __func__, expected_n_tokens_out, n_tokens_out);
]=]
  [=[            LOG_WRN("%s: output buffer is empty, skipping copy\n", __func__);
        }
    }
]=]
  [=[            LOG_WRN("%s: output buffer is empty, skipping copy\n", __func__);
        }
        } // grpc-asr fixed audio window
    }
]=])

asr_llama_fixed_patch("${llama_SOURCE_DIR}/tools/mtmd/models/qwen3a.cpp"
  [=[#include "models.h"

]=]
  [=[#include "models.h"

// grpc-asr llama fixed graphs patch v1 (cmake/PatchLlamaFixedGraphs.cmake):
// the fixed audio window, defined in clip.cpp
extern "C" int asr_mtmd_fixed_audio_window(void);

]=]
  [=[

    // inp_raw: [n_frames, n_mel, 1]  (nx=n_frames, ny=n_mel)
    ggml_tensor * inp = build_inp_raw(1);

]=]
  [=[

    const int64_t chunk_size = 100;        // n_window * 2 (n_window=50 from model config)

    // inp_raw: [n_frames, n_mel, 1]  (nx=n_frames, ny=n_mel)
    // grpc-asr fixed audio window (cmake/PatchLlamaFixedGraphs.cmake): the graph
    // always has the eight chunks of a whole window (n_window_infer = 800
    // frames); clip_encode pads the frames, masks the padded tokens out of the
    // attention and returns the tokens of the real chunks only
    const bool fixed_window = asr_mtmd_fixed_audio_window() != 0;
    ggml_tensor * inp;
    if (fixed_window) {
        GGML_ASSERT(img.nx() <= 8 * chunk_size);
        inp = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 8 * chunk_size, img.ny(), 1, 1);
        ggml_set_name(inp, "inp_raw");
        ggml_set_input(inp);
    } else {
        inp = build_inp_raw(1);
    }

]=]
  [=[    const int64_t n_mel      = inp->ne[1]; // 128
    const int64_t chunk_size = 100;        // n_window * 2 (n_window=50 from model config)
    const int64_t n_chunks   = n_frames / chunk_size;
]=]
  [=[    const int64_t n_mel      = inp->ne[1]; // 128
    const int64_t n_chunks   = n_frames / chunk_size;
]=]
  [=[    // View mel spectrogram as batched 100-frame chunks: [chunk_size, n_mel, 1, n_chunks]
    inp = ggml_view_4d(ctx0, inp,
        chunk_size, n_mel, 1, n_chunks,
        n_frames   * (int64_t)sizeof(float), // nb[1]: stride over mel bins
        chunk_size * (int64_t)sizeof(float), // nb[2]: stride for C=1 (unused)
        chunk_size * (int64_t)sizeof(float), // nb[3]: stride over chunks
        0);
    inp = ggml_cont(ctx0, inp);
    cb(inp, "inp_chunks", -1);
]=]
  [=[    // View mel spectrogram as batched 100-frame chunks: [chunk_size, n_mel, 1, n_chunks]
    // grpc-asr: as a reshape and a permute. ggml's OpenVINO backend reads a
    // strided view of a graph input as a dynamic dimension and rejects it.
    inp = ggml_reshape_4d(ctx0, inp, chunk_size, n_chunks, n_mel, 1);
    inp = ggml_cont(ctx0, ggml_permute(ctx0, inp, 0, 3, 1, 2));
    cb(inp, "inp_chunks", -1);
]=]
  [=[        const int64_t tokens_per_chunk = n_pos / n_chunks; // 13
        ggml_tensor * pos_tmp = ggml_view_2d(ctx0, model.position_embeddings,
            model.position_embeddings->ne[0], tokens_per_chunk,
            model.position_embeddings->nb[1], 0);
        ggml_tensor * tgt = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,
            model.position_embeddings->ne[0], n_pos);
        inp = ggml_add(ctx0, inp, ggml_repeat(ctx0, pos_tmp, tgt));
    }
]=]
  [=[        const int64_t tokens_per_chunk = n_pos / n_chunks; // 13
        // grpc-asr: the rows are added to every chunk by broadcast. ggml's
        // OpenVINO backend does not cut a view out of a weight, and its
        // REPEAT of one gave a tile of the whole table.
        ggml_tensor * pos_all = ggml_cont(ctx0, model.position_embeddings);
        ggml_tensor * pos_tmp = ggml_view_2d(ctx0, pos_all,
            pos_all->ne[0], tokens_per_chunk,
            pos_all->nb[1], 0);
        inp = ggml_reshape_3d(ctx0, inp, inp->ne[0], tokens_per_chunk, n_chunks);
        inp = ggml_add(ctx0, inp, pos_tmp);
        inp = ggml_reshape_2d(ctx0, inp, inp->ne[0], n_pos);
    }

    build_vit_opts vit_opts;
    if (fixed_window) {
        // [keys, queries]: 0 for the keys of real chunks, -inf for padded ones
        vit_opts.attn_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_pos, n_pos);
        ggml_set_name(vit_opts.attn_mask, "asr_audio_attn_mask");
        ggml_set_input(vit_opts.attn_mask);
    }
]=]
  [=[        nullptr,  // pos embd already added above
        nullptr);
    cb(cur, "after_transformer", -1);
]=]
  [=[        nullptr,  // pos embd already added above
        nullptr,
        vit_opts);
    cb(cur, "after_transformer", -1);
]=])
