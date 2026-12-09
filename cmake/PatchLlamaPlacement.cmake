# Three edits to the pinned llama.cpp, so that the audio captioner runs on the
# device it was asked for, all of it, and can prove that (the same receipt
# cmake/PatchWhisperPlacement.cmake takes from whisper.cpp).
#
# 1. The observer. ggml's scheduler gives an op the selected device does
#    not support to the CPU backend without a word, and llama.cpp reports
#    only how many layers it was asked to offload. The scheduler's own
#    choice is readable between a graph's compute and the scheduler's next
#    reset, inside llama.cpp, so the two places that compute a graph hand
#    (stage, scheduler, graph) to an observer there: the text model's graph
#    in llama_context::graph_compute ("text") and the audio encoder's in
#    libmtmd's clip.cpp ("audio"). src/engine/audio_caption_model.cpp
#    installs the observer around each of its inferences, under the lock
#    that serializes them.
#
# 2. The token table. llama.cpp always keeps a model's input layer (the
#    token table) in host memory, whatever was offloaded, so every step
#    looks its tokens up on the CPU backend and sends the rows to the
#    device. Here the input layer goes where layer 0 goes: with every layer
#    on a device the table is on that device and the lookup runs there, and
#    with no layer offloaded nothing changes.
#
# 3. The scores stay on the device. With the greedy choice of the next token
#    in the device's graph (llama.cpp's backend sampling), llama.cpp still
#    copies the row of scores the choice was made from to host memory in
#    every step, one float per token of the vocabulary, for callers that
#    want to look at them. Nothing here does, so the greedy sampler no
#    longer offers them and the token id is all that comes back.
#
# Applied in place like the other patches: idempotent, and a changed
# upstream source stops the configure instead of building unpatched.
set(llama_placement_marker "grpc-asr llama placement patch v1")

function(asr_llama_patch file)
  file(READ "${file}" text)
  string(FIND "${text}" "${llama_placement_marker}" done)
  if(NOT done EQUAL -1)
    return()
  endif()
  string(FIND "${text}" "grpc-asr llama placement patch" stale)
  if(NOT stale EQUAL -1)
    message(FATAL_ERROR "The fetched llama.cpp carries an older placement patch; "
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
        "Pinned llama.cpp placement patch no longer matches in ${file}: ${old}")
    endif()
    string(REPLACE "${old}" "${new}" text "${text}")
    math(EXPR index "${index} + 2")
  endwhile()
  file(WRITE "${file}" "${text}")
endfunction()

asr_llama_patch("${llama_SOURCE_DIR}/src/llama-context.cpp"
  [=[#include "llama.h"

]=]
  "#include \"llama.h\"\n\n// ${llama_placement_marker} (cmake/PatchLlamaPlacement.cmake)\ntypedef void (*asr_llama_placement_fn)(void * user, const char * stage, ggml_backend_sched_t sched, struct ggml_cgraph * graph);\nstatic asr_llama_placement_fn g_asr_llama_placement_fn = nullptr;\nstatic void * g_asr_llama_placement_user = nullptr;\nextern \"C\" void asr_llama_set_placement_observer(asr_llama_placement_fn fn, void * user) {\n    g_asr_llama_placement_fn = fn;\n    g_asr_llama_placement_user = user;\n}\nextern \"C\" void asr_llama_observe_graph(const char * stage, ggml_backend_sched_t sched, struct ggml_cgraph * graph) {\n    if (g_asr_llama_placement_fn != nullptr) {\n        g_asr_llama_placement_fn(g_asr_llama_placement_user, stage, sched, graph);\n    }\n}\n\n"
  [=[        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }
]=]
  [=[        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    } else {
        // grpc-asr: the scheduler's node placement is gone after its next reset
        asr_llama_observe_graph("text", sched.get(), gf);
    }
]=])

asr_llama_patch("${llama_SOURCE_DIR}/tools/mtmd/clip.cpp"
  [=[#include "gguf.h"

]=]
  "#include \"gguf.h\"\n\n// ${llama_placement_marker} (cmake/PatchLlamaPlacement.cmake)\nextern \"C\" void asr_llama_observe_graph(const char * stage, ggml_backend_sched_t sched, struct ggml_cgraph * graph);\n\n"
  [=[        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }
]=]
  [=[        LOG_ERR("%s: ggml_backend_sched_graph_compute failed with error %d\n", __func__, status);
        return false;
    }
    // grpc-asr: the scheduler's node placement is gone after its next reset
    asr_llama_observe_graph("audio", ctx->sched.get(), gf);
]=])

asr_llama_patch("${llama_SOURCE_DIR}/src/llama-model.cpp"
  [=[    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };
]=]
  "    // ${llama_placement_marker} (cmake/PatchLlamaPlacement.cmake): the token\n    // table lives where layer 0 lives, so its lookups run there too\n    pimpl->dev_input = get_layer_buft_list(0);\n")

asr_llama_patch("${llama_SOURCE_DIR}/src/llama-sampler.cpp"
  [=[    data->sampled = curl;
}
]=]
  [=[    data->sampled = curl;
    // grpc-asr llama placement patch v1 (cmake/PatchLlamaPlacement.cmake): the
    // choice is all that leaves the device; llama.cpp otherwise also copies the
    // row of scores it was made from to host memory in every step
    data->logits = nullptr;
}
]=])
