# The placement receipt of cmake/PatchWhisperPlacement.cmake, for Parakeet's
# graphs in the pinned whisper.cpp's src/parakeet.cpp (#35). ggml's scheduler
# gives an op the selected device does not support to the CPU backend without
# a word, and parakeet.cpp carries on with the CPU alone when the selected GPU
# fails to initialize. So:
#   - the compute helper hands (stage, scheduler, graph) to an observer
#     before the scheduler is reset; the three graphs report as "encoder",
#     "predictor" and "joint" (src/engine/placement.cpp installs the
#     observer, src/service/streaming_runtime.cpp checks a warmup with it);
#   - asr_parakeet_state_has_device reports whether a state opened the
#     selected device;
#   - the gate of each conformer layer's GLU is a strided view, and ggml's
#     CUDA backend runs SIGMOID on contiguous input only, so on an RTX 4080
#     the 24 gate sigmoids went to the CPU (encoder 1517 of 1541 compute
#     nodes on CUDA0). The gate is copied into a contiguous tensor first:
#     the same values, and the copy runs on the device too.
# Applied in place like the other patches: idempotent, and a changed upstream
# source stops the configure instead of building unpatched.
set(parakeet_placement_source "${whisper_SOURCE_DIR}/src/parakeet.cpp")
file(READ "${parakeet_placement_source}" parakeet_placement_text)
set(parakeet_placement_marker "grpc-asr parakeet placement patch v2")

function(asr_parakeet_replace old new what)
  string(FIND "${parakeet_placement_text}" "${old}" first)
  string(FIND "${parakeet_placement_text}" "${old}" last REVERSE)
  if(first EQUAL -1 OR NOT first EQUAL last)
    message(FATAL_ERROR "Pinned Parakeet placement patch no longer matches: ${what}")
  endif()
  string(REPLACE "${old}" "${new}" parakeet_placement_text "${parakeet_placement_text}")
  set(parakeet_placement_text "${parakeet_placement_text}" PARENT_SCOPE)
endfunction()

string(FIND "${parakeet_placement_text}" "${parakeet_placement_marker}" parakeet_placement_done)
if(parakeet_placement_done EQUAL -1)
  string(FIND "${parakeet_placement_text}" "grpc-asr parakeet placement patch" parakeet_placement_stale)
  if(NOT parakeet_placement_stale EQUAL -1)
    message(FATAL_ERROR "The fetched whisper.cpp carries an older Parakeet placement patch; "
      "delete ${whisper_SOURCE_DIR} and configure again")
  endif()

  asr_parakeet_replace(
    [=[//
// ggml helpers
//
]=]
    "//\n// ggml helpers\n//\n\n// ${parakeet_placement_marker} (cmake/PatchParakeetPlacement.cmake)\ntypedef void (*asr_parakeet_placement_fn)(void * user, const char * stage, ggml_backend_sched_t sched, struct ggml_cgraph * graph);\nstatic asr_parakeet_placement_fn g_asr_parakeet_placement_fn = nullptr;\nstatic void * g_asr_parakeet_placement_user = nullptr;\n"
    "observer storage")
  asr_parakeet_replace(
    [=[                      bool   sched_reset = true) {]=]
    [=[                      bool   sched_reset = true,
                const char * asr_stage = nullptr) {]=]
    "compute helper signature")
  asr_parakeet_replace(
    [=[    if (!t || sched_reset) {]=]
    [=[    // grpc-asr: the scheduler's node placement is gone after the reset below
    if (t && asr_stage != nullptr && g_asr_parakeet_placement_fn != nullptr) {
        g_asr_parakeet_placement_fn(g_asr_parakeet_placement_user, asr_stage, sched, graph);
    }

    if (!t || sched_reset) {]=]
    "observer call")
  asr_parakeet_replace(
    [=[                cur = ggml_mul(ctx0, signal, ggml_sigmoid(ctx0, gate));]=]
    [=[                // grpc-asr: contiguous, so the CUDA backend runs the sigmoid
                cur = ggml_mul(ctx0, signal, ggml_sigmoid(ctx0, ggml_cont(ctx0, gate)));]=]
    "contiguous GLU gate")
  # The three Parakeet graphs call the helper with identical text, in this
  # order: parakeet_encode_internal, parakeet_predict, parakeet_joint.
  set(call "ggml_graph_compute_helper(sched, gf, n_threads)")
  string(LENGTH "${call}" call_length)
  foreach(stage encoder predictor joint)
    string(FIND "${parakeet_placement_text}" "${call}" position)
    if(position EQUAL -1)
      message(FATAL_ERROR "Pinned Parakeet placement patch no longer matches: ${stage} call site")
    endif()
    string(SUBSTRING "${parakeet_placement_text}" 0 ${position} before)
    math(EXPR after_position "${position} + ${call_length}")
    string(SUBSTRING "${parakeet_placement_text}" ${after_position} -1 after)
    set(parakeet_placement_text
      "${before}ggml_graph_compute_helper(sched, gf, n_threads, true, \"${stage}\")${after}")
  endforeach()
  string(FIND "${parakeet_placement_text}" "${call}" position)
  if(NOT position EQUAL -1)
    message(FATAL_ERROR "Pinned Parakeet placement patch no longer matches: a fourth graph call site")
  endif()

  string(APPEND parakeet_placement_text [=[

// grpc-asr: see cmake/PatchParakeetPlacement.cmake
extern "C" void asr_parakeet_set_placement_observer(asr_parakeet_placement_fn fn, void * user) {
    g_asr_parakeet_placement_fn = fn;
    g_asr_parakeet_placement_user = user;
}

extern "C" bool asr_parakeet_state_has_device(struct parakeet_state * state, ggml_backend_dev_t device) {
    for (auto backend : state->backends) {
        if (ggml_backend_get_device(backend) == device) {
            return true;
        }
    }
    return false;
}
]=])
  file(WRITE "${parakeet_placement_source}" "${parakeet_placement_text}")
endif()
