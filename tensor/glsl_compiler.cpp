/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "glsl_compiler.hpp"
#include "tensor_log.hpp"

#include <functional>
#include <stdexcept>

#include <glslang/Include/glslang_c_interface.h>
#include <glslang/Public/resource_limits_c.h>

using namespace mlsdk::el::log;

namespace mlsdk::el::utils {

std::vector<uint32_t> glslToSpirv(const std::string &glsl) {
    class Finally {
      public:
        explicit Finally(const std::function<void()> &_func) : func{_func} {}
        ~Finally() { func(); }
        Finally(const Finally &) = delete;
        Finally &operator=(const Finally &) = delete;
        Finally(Finally &&) = delete;
        Finally &operator=(Finally &&) = delete;

      private:
        std::function<void()> func;
    };

    glslang_initialize_process();
    Finally f1([]() { glslang_finalize_process(); });

    const glslang_input_t input = {
        GLSLANG_SOURCE_GLSL,        // language
        GLSLANG_STAGE_COMPUTE,      // stage
        GLSLANG_CLIENT_VULKAN,      // client
        GLSLANG_TARGET_VULKAN_1_3,  // client_version
        GLSLANG_TARGET_SPV,         // target_language
        GLSLANG_TARGET_SPV_1_6,     // target_language_version
        glsl.c_str(),               // code
        460,                        // default_version
        GLSLANG_CORE_PROFILE,       // default_profile
        true,                       // force_default_version_and_profile
        false,                      // forward_compatible
        GLSLANG_MSG_DEFAULT_BIT,    // messages
        glslang_default_resource(), // resource
        {},                         // callbacks
        {},                         // callbacks ctx
    };

    glslang_shader_t *shader = glslang_shader_create(&input);
    Finally f2([&shader]() { glslang_shader_delete(shader); });

#ifdef USE_FLOAT_AS_DOUBLE
    glslang_shader_set_preamble(shader, "#define USE_FLOAT_AS_DOUBLE\n");
#endif

    if (!glslang_shader_preprocess(shader, &input)) {
        tensorLog(Severity::Error) << StringLineNumber(glsl);
        throw std::runtime_error(std::string("Failed to preprocess shader: ") + glslang_shader_get_info_log(shader));
    }

    if (!glslang_shader_parse(shader, &input)) {
        tensorLog(Severity::Error) << StringLineNumber(glsl);
        throw std::runtime_error(std::string("Failed to parse shader: ") + glslang_shader_get_info_log(shader));
    }

    glslang_program_t *program = glslang_program_create();
    Finally f3([&program]() { glslang_program_delete(program); });

    glslang_program_add_shader(program, shader);

    if (!glslang_program_link(program, GLSLANG_MSG_SPV_RULES_BIT | GLSLANG_MSG_VULKAN_RULES_BIT)) {
        tensorLog(Severity::Error) << StringLineNumber(glsl);
        throw std::runtime_error(std::string("Failed to link program: ") + glslang_program_get_info_log(program));
    }

    glslang_program_SPIRV_generate(program, input.stage);

    if (glslang_program_SPIRV_get_messages(program)) {
        tensorLog(Severity::Error) << StringLineNumber(glsl);
        throw std::runtime_error(std::string("GLSLang returned messages: ") +
                                 glslang_program_SPIRV_get_messages(program));
    }

    std::vector<uint32_t> spirv{glslang_program_SPIRV_get_ptr(program),
                                glslang_program_SPIRV_get_ptr(program) + glslang_program_SPIRV_get_size(program)};

    return spirv;
}

} // namespace mlsdk::el::utils
