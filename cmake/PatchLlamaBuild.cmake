# One edit to the pinned llama.cpp so that it compiles with GCC 15.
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
