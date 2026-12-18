# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#

# Compile list of arguments, removing the first three
math(EXPR COUNT "${CMAKE_ARGC} - 1")
foreach(i RANGE 3 ${COUNT})
    list(APPEND ARGV "${CMAKE_ARGV${i}}")
endforeach()

# Parse command line arguments
cmake_parse_arguments(ARGS "" "OUTPUT_FILE;INPUT_LIST_FILE" "" ${ARGV})
file(STRINGS "${ARGS_INPUT_LIST_FILE}" ARGS_INPUT_FILES)

set(DECLARATIONS "")
set(ENTRIES "")
foreach(INPUT_FILE IN LISTS ARGS_INPUT_FILES)
    get_filename_component(NAME "${INPUT_FILE}" NAME_WE)
    file(SIZE "${INPUT_FILE}" SIZE)
    math(EXPR WORD_COUNT "${SIZE} / 4")
    # The linker extracts only referenced shader arrays from the static archive.
    file(SHA256 "${INPUT_FILE}" DIGEST)
    if(NOT DEFINED MODULE_${DIGEST})
        set(MODULE_${DIGEST} "${NAME}")
        string(APPEND DECLARATIONS "extern const uint32_t ${NAME}[];\n")
    endif()
    string(APPEND ENTRIES "    {\"${NAME}\", {precompiled::${MODULE_${DIGEST}}, ${WORD_COUNT}}},\n")
endforeach()

# Preserve the timestamp when the keys, referenced arrays and sizes stay the same.
file(CONFIGURE OUTPUT "${ARGS_OUTPUT_FILE}" CONTENT "#include \"precompiled_shaders.hpp\"

namespace mlsdk::el::compute {
namespace precompiled {
${DECLARATIONS}} // namespace precompiled

const std::map<std::string_view, std::tuple<const uint32_t *const, const std::size_t>> precompiledSpirvModules = {
${ENTRIES}};
} // namespace mlsdk::el::compute
" @ONLY)
