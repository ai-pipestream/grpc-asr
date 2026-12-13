# Two edits to the pinned llama.cpp so that it compiles with GCC 15 and with
# Apple Clang.
#
# src/models/clef.cpp calls std::find over a std::vector<bool> without
# including <algorithm>. Older libstdc++ headers pulled the overload in by
# another route; GCC 15's do not, and the build stops with "no matching
# function for call to 'find(std::vector<bool>::iterator, ...)'". The
# missing include is added here. It changes nothing for a compiler that
# built the file before.
#
# Applied in place like the other patches: idempotent, and a changed
# upstream source stops the configure instead of building unpatched.
set(llama_clef_file "${llama_SOURCE_DIR}/src/models/clef.cpp")
file(READ "${llama_clef_file}" llama_clef_text)
string(FIND "${llama_clef_text}" "#include <algorithm>" llama_clef_done)
if(llama_clef_done EQUAL -1)
  set(llama_clef_old "#include \"llama-ext.h\"\n\n#include <cmath>\n")
  string(FIND "${llama_clef_text}" "${llama_clef_old}" llama_clef_first)
  string(FIND "${llama_clef_text}" "${llama_clef_old}" llama_clef_last REVERSE)
  if(llama_clef_first EQUAL -1 OR NOT llama_clef_first EQUAL llama_clef_last)
    message(FATAL_ERROR
      "Pinned llama.cpp build patch no longer matches in ${llama_clef_file}; "
      "check whether upstream added <algorithm> itself and drop "
      "cmake/PatchLlamaBuild.cmake if so")
  endif()
  string(REPLACE "${llama_clef_old}"
    "#include \"llama-ext.h\"\n\n// grpc-asr: std::find below (cmake/PatchLlamaBuild.cmake)\n#include <algorithm>\n#include <cmath>\n"
    llama_clef_text "${llama_clef_text}")
  file(WRITE "${llama_clef_file}" "${llama_clef_text}")
endif()

# The second edit, so that it compiles with Apple Clang and libc++ as C++23.
#
# src/llama-memory-hybrid-idx.cpp defines llama_memory_hybrid_idx's
# constructor above the definition of kpool_layout, which the class holds in
# a std::unique_ptr. A constructor needs its members' destructors, and in
# C++23 libc++'s ~unique_ptr is constexpr, so Clang instantiates it at the
# constructor, where kpool_layout is still incomplete: "invalid application
# of 'sizeof' to an incomplete type 'llama_memory_hybrid_idx::kpool_layout'".
# GCC with libstdc++ instantiates it at the end of the file and builds. The
# struct's definition is moved above the constructor, its text unchanged.
# Applied on every platform, so that the Linux builds prove on each configure
# that the edit still matches the pinned source.
set(llama_idx_file "${llama_SOURCE_DIR}/src/llama-memory-hybrid-idx.cpp")
file(READ "${llama_idx_file}" llama_idx_text)
set(llama_idx_mark
  "// grpc-asr: moved above the constructor (cmake/PatchLlamaBuild.cmake)\n")
string(FIND "${llama_idx_text}" "${llama_idx_mark}" llama_idx_done)
if(llama_idx_done EQUAL -1)
  set(llama_idx_ctor
    "//\n// llama_memory_hybrid_idx\n//\n\nllama_memory_hybrid_idx::llama_memory_hybrid_idx(\n")
  set(llama_idx_begin
    "// Which cells of a sequence make up which pool, for the whole cache.\nstruct llama_memory_hybrid_idx::kpool_layout {\n")
  set(llama_idx_end
    "// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.\n")
  foreach(llama_idx_anchor ctor begin end)
    string(FIND "${llama_idx_text}" "${llama_idx_${llama_idx_anchor}}" llama_idx_${llama_idx_anchor}_at)
    string(FIND "${llama_idx_text}" "${llama_idx_${llama_idx_anchor}}" llama_idx_last REVERSE)
    if(llama_idx_${llama_idx_anchor}_at EQUAL -1 OR
       NOT llama_idx_${llama_idx_anchor}_at EQUAL llama_idx_last)
      message(FATAL_ERROR
        "Pinned llama.cpp build patch no longer matches in ${llama_idx_file} "
        "(${llama_idx_anchor}); check whether upstream defines kpool_layout "
        "above the constructor itself and drop this edit if so")
    endif()
  endforeach()
  if(NOT llama_idx_ctor_at LESS llama_idx_begin_at OR
     NOT llama_idx_begin_at LESS llama_idx_end_at)
    message(FATAL_ERROR
      "Pinned llama.cpp build patch: kpool_layout is no longer defined below "
      "the constructor in ${llama_idx_file}; drop this edit")
  endif()
  math(EXPR llama_idx_between "${llama_idx_begin_at} - ${llama_idx_ctor_at}")
  math(EXPR llama_idx_length "${llama_idx_end_at} - ${llama_idx_begin_at}")
  string(SUBSTRING "${llama_idx_text}" 0 ${llama_idx_ctor_at} llama_idx_head)
  string(SUBSTRING "${llama_idx_text}" ${llama_idx_ctor_at} ${llama_idx_between} llama_idx_middle)
  string(SUBSTRING "${llama_idx_text}" ${llama_idx_begin_at} ${llama_idx_length} llama_idx_struct)
  string(SUBSTRING "${llama_idx_text}" ${llama_idx_end_at} -1 llama_idx_tail)
  file(WRITE "${llama_idx_file}"
    "${llama_idx_head}${llama_idx_mark}${llama_idx_struct}${llama_idx_middle}${llama_idx_tail}")
endif()
