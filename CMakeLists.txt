cmake_minimum_required(VERSION 3.20)
project(grpc-asr VERSION 0.1.0 LANGUAGES C CXX)

include(CTest)

# C++23 for first-party code (gRParse parity). ggml pins its own targets to
# C++17 at directory scope ("don't bump" upstream), so nvcc never sees this
# value. The CUDA image stays on the ubuntu24.04 base, whose newest GCC is
# 14, so it builds with g++-14 while the CPU/OpenVINO images use the
# ubuntu:26.04 default GCC 15.
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# gRPC's CMake flips BUILD_SHARED_LIBS-adjacent defaults between releases;
# pin static explicitly so a green build cannot produce an unbootable image.
set(BUILD_SHARED_LIBS OFF)

option(GRPC_ASR_WERROR "Treat warnings as errors for first-party targets" OFF)
option(GRPC_ASR_CUDA "Build whisper.cpp with the CUDA (GGML) backend" OFF)
option(GRPC_ASR_METAL "Build whisper.cpp with Apple Metal (native arm64 only)" OFF)
if(GRPC_ASR_METAL AND (NOT APPLE OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$"))
  message(FATAL_ERROR "GRPC_ASR_METAL requires a native Apple Silicon build")
endif()
option(GRPC_ASR_OPENVINO "Build whisper.cpp with ggml's OpenVINO backend and the OpenVINO encoder" OFF)
set(GRPC_ASR_SANITIZE "" CACHE STRING "Comma list for -fsanitize on first-party targets")

# Warnings apply to first-party targets only; fetched dependencies use -I
# (not -isystem) includes and would poison a global -Werror.
add_library(asr_flags INTERFACE)
target_compile_options(asr_flags INTERFACE -Wall -Wextra -Wnon-virtual-dtor)
if(GRPC_ASR_WERROR)
  target_compile_options(asr_flags INTERFACE -Werror -Wno-error=deprecated-declarations)
endif()
if(GRPC_ASR_SANITIZE)
  target_compile_options(asr_flags INTERFACE -fsanitize=${GRPC_ASR_SANITIZE} -fno-omit-frame-pointer -g)
  target_link_options(asr_flags INTERFACE -fsanitize=${GRPC_ASR_SANITIZE})
endif()

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(CURL 7.86 REQUIRED)

include(FetchContent)

option(GRPC_ASR_SYSTEM_GRPC "Use installed protobuf and gRPC" OFF)
if(GRPC_ASR_SYSTEM_GRPC)
  # Homebrew's protobuf is only usable through its CMake package (it pulls
  # abseil in); Ubuntu's apt protobuf ships no package and needs the module.
  find_package(Protobuf CONFIG QUIET)
  if(NOT Protobuf_FOUND)
    find_package(Protobuf REQUIRED)
  endif()
  find_package(gRPC CONFIG REQUIRED)
  add_executable(protoc ALIAS protobuf::protoc)
  add_executable(grpc_cpp_plugin ALIAS gRPC::grpc_cpp_plugin)
  add_library(grpc++ ALIAS gRPC::grpc++)
  add_library(grpc++_reflection ALIAS gRPC::grpc++_reflection)
  get_target_property(ASR_PROTOBUF_INCLUDE protobuf::libprotobuf INTERFACE_INCLUDE_DIRECTORIES)
  list(GET ASR_PROTOBUF_INCLUDE 0 ASR_PROTOBUF_INCLUDE)
  set(protobuf_SOURCE_DIR "${ASR_PROTOBUF_INCLUDE}/..")
else()
set(gRPC_SSL_PROVIDER package CACHE STRING "" FORCE)
set(gRPC_INSTALL OFF CACHE BOOL "" FORCE)
set(gRPC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(protobuf_INSTALL OFF CACHE BOOL "" FORCE)
set(ABSL_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(grpc
  GIT_REPOSITORY https://github.com/grpc/grpc.git
  GIT_TAG v1.83.0
  GIT_SHALLOW TRUE
  GIT_SUBMODULES_RECURSE TRUE)
FetchContent_MakeAvailable(grpc)
include(cmake/PatchGrpcOpenSSL.cmake)

  set(ASR_PROTOBUF_INCLUDE "${protobuf_SOURCE_DIR}/src")
endif()

# whisper.cpp is the ASR system of record. Examples/tests/server are the
# upstream demo surface, not this service.
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CUDA ${GRPC_ASR_CUDA} CACHE BOOL "" FORCE)
set(GGML_METAL ${GRPC_ASR_METAL} CACHE BOOL "" FORCE)
set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
if(APPLE)
  # On Apple ggml also builds an Accelerate BLAS device by default and gives
  # it the MUL_MAT nodes, so GRPC_ASR_BACKEND=cpu would run on two ggml
  # devices: the "full graph on CPU" line would be untrue and placement-test's
  # CPU case fails ("every encoder node ran on the CPU device"). Linux builds
  # have no BLAS device; the Apple build matches them.
  set(GGML_BLAS OFF CACHE BOOL "" FORCE)
endif()
set(WHISPER_OPENVINO ${GRPC_ASR_OPENVINO} CACHE BOOL "" FORCE)
set(GGML_OPENVINO ${GRPC_ASR_OPENVINO} CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
if(GRPC_ASR_CUDA)
  set(GGML_CUDA ON CACHE BOOL "" FORCE)
  # The CUDA-linked tests need the driver library (libcuda.so.1) at load
  # time. A container build has the toolkit but no driver, so the loader
  # kills them before main() can exit 77 to skip; gate at configure time
  # instead. Deliberately exclude the toolkit stub directory: the stub
  # links but never runs.
  find_library(GRPC_ASR_CUDA_DRIVER
    NAMES cuda libcuda.so.1
    PATHS /usr/lib/x86_64-linux-gnu /usr/lib64 /lib64 /usr/lib/wsl/lib)
endif()
if(GRPC_ASR_OPENVINO)
  # Two OpenVINO paths, one per GRPC_ASR_OPENVINO_MODE: ggml's OpenVINO
  # backend runs the whole Whisper graph (full, the default), whisper.cpp's
  # own OpenVINO encoder runs a converted encoder IR (encoder). ggml's
  # backend needs OpenVINO 2026 or newer, the OpenCL headers and ICD loader,
  # and the TBB that ships with OpenVINO.
  set(WHISPER_OPENVINO ON CACHE BOOL "" FORCE)
  set(GGML_OPENVINO ON CACHE BOOL "" FORCE)
  # For src/engine/openvino_devices.cpp, which asks the runtime what it can
  # open before ggml is told to use it.
  find_package(OpenVINO REQUIRED COMPONENTS Runtime)
  # The OpenVINO-linked tests need the OpenVINO runtime (libopenvino.so)
  # at load time: they reference whisper symbols, so the linker pulls the
  # OpenVINO encoder objects and the loader resolves libopenvino before
  # main() can exit 77 to skip. A container build installs the toolkit, but
  # a build tree configured against headers alone would fail the in-build
  # ctest gate at load time; gate at configure time instead, same as the
  # CUDA driver probe above.
  find_library(GRPC_ASR_OPENVINO_RUNTIME
    NAMES openvino libopenvino.so
    PATHS /usr/lib/x86_64-linux-gnu /usr/lib64
      /opt/intel/openvino/runtime/lib/intel64)
endif()
FetchContent_Declare(whisper
  URL https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/d1be6fde11ac6e0407606b4e42fe72d34add8037
  URL_HASH SHA256=645445da884df6dbd52b30f82d7be7c01d1767c938714e477e786b88d529e9f4)
FetchContent_MakeAvailable(whisper)
include(streaming/cmake/PatchWhisperVad.cmake)
include(cmake/PatchWhisperPlacement.cmake)
include(cmake/PatchGgmlOpenvino.cmake)
include(streaming/cmake/PatchGgmlDepthwise.cmake)
include(streaming/cmake/PatchParakeetContext.cmake)
include(cmake/PatchParakeetPlacement.cmake)

# llama.cpp runs the audio captioner (an audio encoder in front of a text
# model), on the ggml whisper.cpp already brought: llama.cpp builds its own
# ggml only when no `ggml` target exists, and this tag is the one the pinned
# whisper.cpp pairs itself with (examples/talk-llama), so both carry the same
# ggml. One ggml means one set of backends: the captioner runs on the device
# Whisper runs on. Only the library and libmtmd (the audio front end) are
# built; no server, no tools, no HTTP.
set(GRPC_ASR_LLAMA_COMMIT d81235049384534c167caea52b85a694f6103d14)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
FetchContent_Declare(llama
  GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
  GIT_TAG v0.6.0
  GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(llama)
# A tag can be moved; the commit cannot. A source tree without git metadata
# (FETCHCONTENT_SOURCE_DIR_LLAMA pointing at an unpacked archive) is taken as
# the builder's own choice.
if(EXISTS "${llama_SOURCE_DIR}/.git")
  execute_process(
    COMMAND git -C "${llama_SOURCE_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE llama_head OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE llama_head_result)
  if(NOT llama_head_result EQUAL 0 OR NOT llama_head STREQUAL GRPC_ASR_LLAMA_COMMIT)
    message(FATAL_ERROR
      "llama.cpp is at '${llama_head}', expected ${GRPC_ASR_LLAMA_COMMIT} (tag v0.6.0)")
  endif()
endif()
include(cmake/PatchLlamaPlacement.cmake)
include(cmake/PatchLlamaFixedGraphs.cmake)
include(cmake/PatchLlamaBuild.cmake)
option(GRPC_ASR_QUALIFY_MODELS "Require the full speech qualification model set" OFF)
if(GRPC_ASR_QUALIFY_MODELS)
  set(MEDIA_TEST_MODEL "${PROJECT_SOURCE_DIR}/models/ggml-tiny.en.bin" CACHE FILEPATH "" FORCE)
  set(MEDIA_TEST_MULTILINGUAL_MODEL "${PROJECT_SOURCE_DIR}/models/ggml-base.bin" CACHE FILEPATH "" FORCE)
  set(MEDIA_TEST_VAD_MODEL "${PROJECT_SOURCE_DIR}/models/ggml-silero-v5.1.2.bin" CACHE FILEPATH "" FORCE)
  set(MEDIA_TEST_PARAKEET_MODEL "${PROJECT_SOURCE_DIR}/models/ggml-parakeet-tdt-0.6b-v3-q8_0.bin" CACHE FILEPATH "" FORCE)
  foreach(model MEDIA_TEST_MODEL MEDIA_TEST_MULTILINGUAL_MODEL MEDIA_TEST_VAD_MODEL MEDIA_TEST_PARAKEET_MODEL)
    if(NOT EXISTS "${${model}}")
      message(FATAL_ERROR "Missing qualification weights: ${${model}}; run scripts/fetch-test-models.sh")
    endif()
  endforeach()
endif()
add_subdirectory(streaming)

# ---------------------------------------------------------------------------
# Generated proto code. protoc and grpc_cpp_plugin are the fetched targets,
# so no host protoc is required (buf handles lint only).
# ---------------------------------------------------------------------------
set(GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(PROTO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/proto")
set(ASR_PROTO "${PROTO_DIR}/ai/pipestream/asr/v1/asr_service.proto")
# Vendored verbatim from gRParse (the canonical copy); message-only, but one
# protoc run generates both files so the grpc plugin emits its (empty) stubs
# for it too rather than needing a second command.
set(DOC_PROTO "${PROTO_DIR}/ai/pipestream/document/v1/document.proto")
# Vendored verbatim from gRParse beside document.proto, which imports them for
# Document.analyses (the OpenNLP analyses; this service never fills them).
set(OPENNLP_PROTOS
  "${PROTO_DIR}/org/apache/opennlp/grpc/v1/opennlp_document.proto"
  "${PROTO_DIR}/org/apache/opennlp/grpc/v1/opennlp_annotations.proto")

add_custom_command(
  OUTPUT
    "${GENERATED_DIR}/ai/pipestream/asr/v1/asr_service.pb.cc"
    "${GENERATED_DIR}/ai/pipestream/asr/v1/asr_service.pb.h"
    "${GENERATED_DIR}/ai/pipestream/asr/v1/asr_service.grpc.pb.cc"
    "${GENERATED_DIR}/ai/pipestream/asr/v1/asr_service.grpc.pb.h"
    "${GENERATED_DIR}/ai/pipestream/document/v1/document.pb.cc"
    "${GENERATED_DIR}/ai/pipestream/document/v1/document.pb.h"
    "${GENERATED_DIR}/ai/pipestream/document/v1/document.grpc.pb.cc"
    "${GENERATED_DIR}/ai/pipestream/document/v1/document.grpc.pb.h"
    "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_document.pb.cc"
    "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_document.pb.h"
    "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_document.grpc.pb.cc"
    "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_document.grpc.pb.h"
    "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_annotations.pb.cc"
    "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_annotations.pb.h"
    "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_annotations.grpc.pb.cc"
    "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_annotations.grpc.pb.h"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${GENERATED_DIR}"
  COMMAND $<TARGET_FILE:protoc>
  ARGS --proto_path=${PROTO_DIR}
       --proto_path=${ASR_PROTOBUF_INCLUDE}
       --cpp_out=${GENERATED_DIR}
       --grpc_out=${GENERATED_DIR}
       --plugin=protoc-gen-grpc=$<TARGET_FILE:grpc_cpp_plugin>
       ${ASR_PROTO} ${DOC_PROTO} ${OPENNLP_PROTOS}
  DEPENDS ${ASR_PROTO} ${DOC_PROTO} ${OPENNLP_PROTOS} protoc grpc_cpp_plugin
  VERBATIM)

add_library(asr_proto STATIC
  "${GENERATED_DIR}/ai/pipestream/asr/v1/asr_service.pb.cc"
  "${GENERATED_DIR}/ai/pipestream/asr/v1/asr_service.grpc.pb.cc"
  "${GENERATED_DIR}/ai/pipestream/document/v1/document.pb.cc"
  "${GENERATED_DIR}/ai/pipestream/document/v1/document.grpc.pb.cc"
  "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_document.pb.cc"
  "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_document.grpc.pb.cc"
  "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_annotations.pb.cc"
  "${GENERATED_DIR}/org/apache/opennlp/grpc/v1/opennlp_annotations.grpc.pb.cc")
target_include_directories(asr_proto PUBLIC "${GENERATED_DIR}")
target_link_libraries(asr_proto PUBLIC grpc++)

# ---------------------------------------------------------------------------
# First-party code
# ---------------------------------------------------------------------------
option(GRPC_ASR_NATIVE_DEMUX "Use seekable in-memory native FFmpeg demux" ${APPLE})
if(GRPC_ASR_NATIVE_DEMUX)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(ASR_NATIVE_FFMPEG REQUIRED IMPORTED_TARGET
    libavformat>=59 libavcodec>=59 libavutil>=57 libswresample>=4 libswscale>=6)
  set(ASR_VIDEO_DEMUX src/media/video_demux_native.cpp)
else()
  set(ASR_VIDEO_DEMUX src/media/video_demux.cpp)
endif()
add_library(asr_core STATIC
  src/config.cpp
  src/metrics.cpp
  src/media/sniff.cpp
  src/media/audio_decoder.cpp
  src/media/audio_at_rate.cpp
  ${ASR_VIDEO_DEMUX}
  src/engine/model_pool.cpp
  src/engine/safetensors.cpp
  src/engine/torch_checkpoint.cpp
  src/engine/audio_features.cpp
  src/engine/audio_model_catalog.cpp
  src/engine/audio_event_model.cpp
  src/engine/audio_graph_runtime.cpp
  src/engine/ecapa_network.cpp
  src/engine/speaker_embedding_model.cpp
  src/engine/language_id_model.cpp
  src/engine/audio_embedding_model.cpp
  src/engine/audio_event_tagger.cpp
  src/engine/speaker_embedder.cpp
  src/engine/language_id_tagger.cpp
  src/engine/audio_embedder.cpp
  src/engine/audio_caption_model.cpp
  src/engine/audio_captioner.cpp
  src/engine/audio_models.cpp
  src/engine/openvino_devices.cpp
  src/engine/placement.cpp
  src/engine/transcriber.cpp
  src/engine/remote_options.cpp
  src/engine/remote_engine.cpp
  src/engine/docling_asr_options.cpp
  src/document/document_fold.cpp
  src/service/service_info_backend.cpp
  src/service/asr_service.cpp)
target_include_directories(asr_core PUBLIC src)
if(GRPC_ASR_NATIVE_DEMUX)
  target_link_libraries(asr_core PRIVATE PkgConfig::ASR_NATIVE_FFMPEG)
endif()
target_include_directories(asr_core SYSTEM PRIVATE third_party/miniaudio)
target_compile_definitions(asr_core PRIVATE GRPC_ASR_VERSION="${PROJECT_VERSION}")
# parakeet: src/engine/placement.cpp installs the observer of the patched
# parakeet.cpp (cmake/PatchParakeetPlacement.cmake).
target_link_libraries(asr_core
  PUBLIC asr_proto whisper parakeet Threads::Threads OpenSSL::Crypto CURL::libcurl
  PRIVATE asr_flags llama mtmd)
# llama-ext.h: llama.cpp's own account of where a model's bytes are.
target_include_directories(asr_core SYSTEM PRIVATE "${llama_SOURCE_DIR}/src")
if(GRPC_ASR_OPENVINO)
  target_compile_definitions(asr_core PRIVATE GRPC_ASR_OPENVINO_BUILD)
  target_link_libraries(asr_core PRIVATE openvino::runtime)
endif()

add_library(asr_streaming STATIC src/engine/stream_backend.cpp src/service/streaming_runtime.cpp)
target_link_libraries(asr_streaming PUBLIC asr_core media_processing PRIVATE asr_flags)
add_executable(grpc-asr-server src/main.cpp)
target_link_libraries(grpc-asr-server PRIVATE asr_streaming asr_flags grpc++_reflection)

install(TARGETS grpc-asr-server RUNTIME DESTINATION bin)

# ---------------------------------------------------------------------------
# Tests: plain int main() executables under CTest, fleet style. Tests that
# need model weights or the ffmpeg binary skip with 77 when absent so the
# suite stays green on a bare checkout and asserts for real when provisioned.
# ---------------------------------------------------------------------------
if(BUILD_TESTING)
  set(GRPC_ASR_TESTS
    sniff-test
    pcm-scrub-test
    byte-stream-test
    config-test
    remote-options-test
    remote-engine-test
    docling-asr-options-test
    audio-decoder-test
    safetensors-test
    torch-checkpoint-test
    audio-features-test
    audio-event-model-test
    audio-event-tagger-test
    speaker-embedding-model-test
    speaker-embedder-test
    language-id-model-test
    language-id-tagger-test
    audio-embedding-model-test
    audio-embedder-test
    audio-caption-model-test
    audio-captioner-test
    audio-at-rate-test
    audio-model-catalog-test
    document-fold-test
    model-discovery-test
    placement-test
    openvino-q5-0-test
    openvino-full-test
    window-cut-test
    transcriber-test
    video-demux-test
    asr-service-test)
  foreach(test_name IN LISTS GRPC_ASR_TESTS)
    string(REPLACE "-" "_" test_source "${test_name}")
    if(GRPC_ASR_NATIVE_DEMUX AND test_name STREQUAL "video-demux-test")
      set(test_source video_demux_native_test)
    endif()
    add_executable(${test_name} "tests/${test_source}.cpp")
    target_link_libraries(${test_name} PRIVATE asr_core asr_flags)
    if(GRPC_ASR_NATIVE_DEMUX AND test_name STREQUAL "video-demux-test")
      target_link_libraries(${test_name} PRIVATE PkgConfig::ASR_NATIVE_FFMPEG)
    endif()
    if(GRPC_ASR_NATIVE_DEMUX AND test_name STREQUAL "asr-service-test")
      target_compile_definitions(${test_name} PRIVATE GRPC_ASR_TEST_NATIVE_DEMUX=1)
      target_link_libraries(${test_name} PRIVATE PkgConfig::ASR_NATIVE_FFMPEG)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
  # openvino-full-test writes a q5_0 copy of the test model with whisper.cpp's
  # own quantizer, which lives in its examples and is not part of the library.
  add_library(whisper_quantize_fixture STATIC "${whisper_SOURCE_DIR}/examples/common-ggml.cpp")
  target_include_directories(whisper_quantize_fixture PUBLIC "${whisper_SOURCE_DIR}/examples")
  target_link_libraries(whisper_quantize_fixture PUBLIC ggml)
  target_link_libraries(openvino-full-test PRIVATE whisper_quantize_fixture)
  if(NOT GRPC_ASR_SYSTEM_GRPC)
    add_executable(grpc-openssl-test tests/grpc_openssl_test.cpp)
    target_include_directories(grpc-openssl-test SYSTEM PRIVATE
      $<TARGET_PROPERTY:grpc,INCLUDE_DIRECTORIES>)
    target_link_libraries(grpc-openssl-test PRIVATE grpc OpenSSL::SSL asr_flags)
    add_test(NAME grpc-openssl-test COMMAND grpc-openssl-test)
    list(APPEND GRPC_ASR_TESTS grpc-openssl-test)
  endif()
  add_custom_target(grpc-asr-tests DEPENDS ${GRPC_ASR_TESTS})
  # 300 is generous on native hardware (asr-service-test finishes in ~3s);
  # QEMU-emulated arm64 image builds override it, whisper inference there
  # runs two orders of magnitude slower.
  set(GRPC_ASR_TEST_TIMEOUT 300 CACHE STRING
    "Per-test ctest timeout in seconds for the asr suite")
  set_tests_properties(${GRPC_ASR_TESTS} PROPERTIES
    TIMEOUT ${GRPC_ASR_TEST_TIMEOUT} LABELS asr)
  set(GRPC_ASR_MODEL_TEST_ENVIRONMENT
    "GRPC_ASR_TEST_AUDIO_MODELS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/models;GRPC_ASR_TEST_MODEL=${CMAKE_CURRENT_SOURCE_DIR}/models/ggml-tiny.en.bin;GRPC_ASR_TEST_MULTILINGUAL_MODEL=${CMAKE_CURRENT_SOURCE_DIR}/models/ggml-base.bin;GRPC_ASR_TEST_SAMPLE=${whisper_SOURCE_DIR}/samples/jfk.wav;GRPC_ASR_TEST_ES_SAMPLE=${CMAKE_CURRENT_SOURCE_DIR}/streaming/tests/fixtures/minds14-es-0.wav;GRPC_ASR_SERVER_BINARY=$<TARGET_FILE:grpc-asr-server>")
  set_tests_properties(transcriber-test video-demux-test asr-service-test
    placement-test openvino-q5-0-test openvino-full-test audio-event-model-test
    torch-checkpoint-test speaker-embedding-model-test language-id-model-test
    audio-embedding-model-test audio-at-rate-test audio-caption-model-test PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "${GRPC_ASR_MODEL_TEST_ENVIRONMENT}")
  # Each audio model on the build's own device, from the same binary: its
  # output must match the reference there too, and every compute node must
  # run on that device. In an OpenVINO build the device is the one
  # GRPC_ASR_TEST_OPENVINO_DEVICE names (the OpenVINO CPU device when unset,
  # which is what an image build has; GPU on a host with the card). In a
  # CUDA build on a host with the driver it is CUDA device 0, and the test
  # fails, not skips, when that device is gone.
  foreach(model_test IN ITEMS audio-event-model speaker-embedding-model language-id-model
      audio-embedding-model audio-caption-model)
    if(GRPC_ASR_OPENVINO)
      add_test(NAME ${model_test}-openvino-test COMMAND ${model_test}-test)
      set_tests_properties(${model_test}-openvino-test PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT ${GRPC_ASR_TEST_TIMEOUT} LABELS asr
        ENVIRONMENT "${GRPC_ASR_MODEL_TEST_ENVIRONMENT};GRPC_ASR_TEST_AUDIO_DEVICE=openvino")
      list(APPEND GRPC_ASR_AUDIO_DEVICE_TESTS ${model_test}-openvino-test)
    endif()
    if(GRPC_ASR_CUDA)
      add_test(NAME ${model_test}-cuda-test COMMAND ${model_test}-test)
      set_tests_properties(${model_test}-cuda-test PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT ${GRPC_ASR_TEST_TIMEOUT} LABELS asr
        ENVIRONMENT "${GRPC_ASR_MODEL_TEST_ENVIRONMENT};GRPC_ASR_TEST_AUDIO_DEVICE=cuda")
      list(APPEND GRPC_ASR_AUDIO_DEVICE_TESTS ${model_test}-cuda-test)
    endif()
    if(GRPC_ASR_METAL)
      add_test(NAME ${model_test}-metal-test COMMAND ${model_test}-test)
      set_tests_properties(${model_test}-metal-test PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT ${GRPC_ASR_TEST_TIMEOUT} LABELS asr
        ENVIRONMENT "${GRPC_ASR_MODEL_TEST_ENVIRONMENT};GRPC_ASR_TEST_AUDIO_DEVICE=metal")
    endif()
  endforeach()
  # A Metal build runs the engine and the whole service on the Metal device
  # as well: the pool's warmup check fails either test when a Whisper node
  # leaves the device, so they go red, not skipped, if GPU use stops.
  if(GRPC_ASR_METAL)
    add_test(NAME transcriber-metal-test COMMAND transcriber-test)
    add_test(NAME asr-service-metal-test COMMAND asr-service-test)
    set_tests_properties(transcriber-metal-test asr-service-metal-test PROPERTIES
      SKIP_RETURN_CODE 77 TIMEOUT ${GRPC_ASR_TEST_TIMEOUT} LABELS asr
      ENVIRONMENT "${GRPC_ASR_MODEL_TEST_ENVIRONMENT};GRPC_ASR_TEST_BACKEND=metal")
  endif()
  # The catalogue test reads the download script to compare its pins.
  set_tests_properties(audio-model-catalog-test PROPERTIES ENVIRONMENT
    "GRPC_ASR_FETCH_AUDIO_MODELS_SCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/scripts/fetch-audio-models.sh")
  if(GRPC_ASR_NATIVE_DEMUX)
    add_test(NAME native-media-timeline-rpc-test COMMAND asr-service-test)
    set_tests_properties(native-media-timeline-rpc-test PROPERTIES
      TIMEOUT ${GRPC_ASR_TEST_TIMEOUT} LABELS asr SKIP_RETURN_CODE 77
      ENVIRONMENT "${GRPC_ASR_MODEL_TEST_ENVIRONMENT};GRPC_ASR_TEST_BACKEND=cpu;GRPC_ASR_TEST_MEDIA_TIMELINE_ONLY=1")
    if((GRPC_ASR_CUDA AND NOT GRPC_ASR_CUDA_DRIVER) OR
       (GRPC_ASR_OPENVINO AND NOT GRPC_ASR_OPENVINO_RUNTIME))
      set_tests_properties(native-media-timeline-rpc-test PROPERTIES DISABLED TRUE)
    endif()
  endif()
  # transcriber-test and asr-service-test pull in the ggml CUDA backend, so
  # they carry a load-time dependency on the driver library. video-demux-test
  # never references whisper symbols and links clean without it.
  # model-discovery-test links model_pool.o, which references the whisper and
  # ggml backend symbols, so it shares the same load-time exposure.
  # remote-engine-test links remote_engine.o, which calls whisper for
  # language ids; from CUDA 13 the ggml CUDA backend links the driver
  # library directly, so it is gated with the others.
  # placement-test, openvino-q5-0-test and openvino-full-test link the same
  # objects and are gated with them. The audio model tests
  # (GRPC_ASR_AUDIO_MODEL_TESTS) open ggml backends for a model's graph and
  # carry the same dependency; audio-model-catalog-test, safetensors-test,
  # torch-checkpoint-test and audio-features-test reference no backend and
  # always run.
  set(GRPC_ASR_AUDIO_MODEL_TESTS
    audio-event-model-test audio-event-tagger-test
    speaker-embedding-model-test speaker-embedder-test
    language-id-model-test language-id-tagger-test
    audio-embedding-model-test audio-embedder-test
    audio-caption-model-test audio-captioner-test)
  if(GRPC_ASR_CUDA AND NOT GRPC_ASR_CUDA_DRIVER)
    set_tests_properties(transcriber-test asr-service-test model-discovery-test remote-engine-test
      placement-test openvino-q5-0-test openvino-full-test
      ${GRPC_ASR_AUDIO_MODEL_TESTS} ${GRPC_ASR_AUDIO_DEVICE_TESTS}
      PROPERTIES DISABLED TRUE)
    message(STATUS "grpc-asr: CUDA driver library (libcuda.so.1) not found; "
      "disabling transcriber-test, asr-service-test, model-discovery-test, remote-engine-test, "
      "placement-test, openvino-q5-0-test, openvino-full-test and the audio model tests "
      "(${GRPC_ASR_AUDIO_MODEL_TESTS}). "
      "GPU hosts with the driver installed still run them.")
  endif()
  # Same shape for OpenVINO: the whisper-linked tests carry a load-time
  # dependency on libopenvino.so through the encoder objects. Hosts with the
  # OpenVINO runtime installed run them exactly as before.
  if(GRPC_ASR_OPENVINO AND NOT GRPC_ASR_OPENVINO_RUNTIME)
    set_tests_properties(transcriber-test asr-service-test model-discovery-test
      placement-test openvino-q5-0-test openvino-full-test
      ${GRPC_ASR_AUDIO_MODEL_TESTS} ${GRPC_ASR_AUDIO_DEVICE_TESTS}
      PROPERTIES DISABLED TRUE)
    message(STATUS "grpc-asr: OpenVINO runtime library (libopenvino.so) not found; "
      "disabling transcriber-test, asr-service-test, model-discovery-test, placement-test, "
      "openvino-q5-0-test, openvino-full-test and the audio model tests "
      "(${GRPC_ASR_AUDIO_MODEL_TESTS}). Hosts with the OpenVINO runtime installed still run "
      "them.")
  endif()
endif()

if(BUILD_TESTING)
  add_executable(stream-backend-test tests/stream_backend_test.cpp)
  target_link_libraries(stream-backend-test PRIVATE asr_streaming asr_flags)
  add_test(NAME stream-backend-test COMMAND stream-backend-test)
  set_tests_properties(stream-backend-test PROPERTIES TIMEOUT 60 SKIP_RETURN_CODE 77
    ENVIRONMENT "GRPC_ASR_TEST_MODEL=${CMAKE_CURRENT_SOURCE_DIR}/models/ggml-tiny.en.bin")
endif()

if(BUILD_TESTING)
  set(STREAM_TEST_TARGETS reconcile_tests http_tests ggml_depthwise_tests
      pipeline_policy_tests failure_report_tests windowing_tests decoder_tests media_tests
      stream-backend-test)
  add_dependencies(grpc-asr-tests ${STREAM_TEST_TARGETS} speech_tests parakeet_tests
      speech_window_probe vad_tests translation_tests pipeline_tests pipeline_cancellation_tests)
  set_tests_properties(stream-backend-test PROPERTIES LABELS "asr;streaming")
  if((GRPC_ASR_CUDA AND NOT GRPC_ASR_CUDA_DRIVER) OR
     (GRPC_ASR_OPENVINO AND NOT GRPC_ASR_OPENVINO_RUNTIME))
    set_tests_properties(stream-backend-test PROPERTIES DISABLED TRUE)
  endif()
endif()
