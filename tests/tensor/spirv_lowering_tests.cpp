/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "glsl_compiler.hpp"
#include "shaders/precompiled_shaders.hpp"
#include "spirv_tensor_lowering.hpp"
#include "test_utils.hpp"

#include <gtest/gtest.h>
#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <cstddef>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace mlsdk::el::tests {
namespace {

using namespace layer;

const std::string plainShader = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpName %value "SPV_ARM_tensors"
OpDecorate %value SpecId 7
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%value = OpSpecConstant %uint 19
%main = OpFunction %void None %function
%entry = OpLabel
OpNop
OpReturn
OpFunctionEnd
)";

std::vector<uint32_t> assemble(const std::string &source) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    std::vector<uint32_t> spirv;
    if (!tools.Assemble(source, &spirv) || !tools.Validate(spirv)) {
        throw std::runtime_error("Invalid lowering test fixture");
    }
    return spirv;
}

spvtools::MessageConsumer captureDiagnostic(std::string &diagnostic) {
    return [&](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
        diagnostic += std::string(message) + "\n";
    };
}

std::vector<uint32_t> tensorShader(const std::string &access = {}, uint32_t rank = 1, bool specialised = false,
                                   const std::string &decorations = {}) {
    std::string zeros;
    for (uint32_t i = 0; i < rank; ++i) {
        zeros += " %zero";
    }
    return assemble(R"(
OpCapability Shader
OpCapability TensorsARM
OpExtension "SPV_ARM_tensors"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %data
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
)" + decorations + std::string(specialised ? "OpDecorate %rank SpecId 9\n" : "") +
                    R"(
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
)" + "%rank = " + (specialised ? "OpSpecConstant" : "OpConstant") +
                    " %uint " + std::to_string(rank) + R"(
%tensor = OpTypeTensorARM %uint %rank
%pointer = OpTypePointer UniformConstant %tensor
%data = OpVariable %pointer UniformConstant
%array = OpTypeArray %uint %rank
)" + (specialised ? "%coords = OpConstantNull %array" : "%coords = OpConstantComposite %array" + zeros) +
                    R"(
%main = OpFunction %void None %function
%entry = OpLabel
%loaded = OpLoad %tensor %data
)" + access + R"(
OpReturn
OpFunctionEnd
)");
}

void expectPreserved(const std::vector<uint32_t> &input) {
    auto output = input;
    bool loweredTensorCompute = true;
    std::string diagnostic;
    EXPECT_TRUE(lowerTensorSpirv(output, loweredTensorCompute, captureDiagnostic(diagnostic)));
    EXPECT_FALSE(loweredTensorCompute);
    EXPECT_EQ(output, input);
    EXPECT_TRUE(diagnostic.empty());
    EXPECT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(output));
}

TEST(TensorSpirvLowering, PreservesNonTensorModuleExactly) {
    // Includes OpNop, names and specialization IDs/defaults.
    expectPreserved(assemble(plainShader));
}

void expectLowered(std::vector<uint32_t> &spirv) {
    bool loweredTensorCompute = false;
    std::string diagnostic;
    ASSERT_TRUE(lowerTensorSpirv(spirv, loweredTensorCompute, captureDiagnostic(diagnostic))) << diagnostic;
    EXPECT_TRUE(loweredTensorCompute);
    EXPECT_TRUE(diagnostic.empty());
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    tools.SetMessageConsumer(
        [](spv_message_level_t, const char *, const spv_position_t &position, const char *message) {
            ADD_FAILURE() << "Instruction " << position.index << ": " << message;
        });
    ASSERT_TRUE(tools.Validate(spirv));
    auto unchanged = spirv;
    ASSERT_TRUE(lowerTensorSpirv(unchanged, loweredTensorCompute, captureDiagnostic(diagnostic))) << diagnostic;
    EXPECT_FALSE(loweredTensorCompute);
    EXPECT_TRUE(diagnostic.empty());
    EXPECT_EQ(unchanged, spirv);
}

TEST(TensorSpirvLowering, MarksOnlyScalarByteStorageBufferStoresVolatile) {
    const auto input = utils::glslToSpirv(R"(
#version 460
#extension GL_ARM_tensors : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform tensorARM<int8_t, 1> data;
layout(set = 0, binding = 1, std430) buffer Results {
    int8_t signedByte;
    uint8_t unsignedByte;
    int wider;
    i8vec2 pair;
} results;
void main() {
    int8_t value;
    tensorReadARM(data, uint[](0), value);
    results.signedByte = value;
    results.unsignedByte = uint8_t(value);
    results.wider = int(value);
    results.pair = i8vec2(value);
    tensorWriteARM(data, uint[](0), value);
}
)");
    // Exercise both an absent mask and a mask with an extra alignment operand.
    for (const bool existingAccess : {false, true}) {
        SCOPED_TRACE(existingAccess);
        auto spirv = input;
        size_t originalStores = 0;
        for (size_t offset = 5; offset < spirv.size();) {
            auto wordCount = spirv[offset] >> 16;
            if ((spirv[offset] & 0xffffu) == uint32_t(spv::Op::OpStore)) {
                ++originalStores;
                ASSERT_EQ(wordCount, 3u);
                if (existingAccess) {
                    spirv.insert(
                        spirv.begin() + static_cast<std::ptrdiff_t>(offset + wordCount),
                        {uint32_t(spv::MemoryAccessAlignedMask) | uint32_t(spv::MemoryAccessNontemporalMask), 1});
                    wordCount += 2;
                    spirv[offset] = (wordCount << 16) | uint32_t(spv::Op::OpStore);
                }
            }
            offset += wordCount;
        }
        ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(spirv));
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        size_t volatileStores = 0;
        size_t preservedStores = 0;
        size_t physicalStores = 0;
        for (size_t offset = 5; offset < spirv.size(); offset += spirv[offset] >> 16) {
            if ((spirv[offset] & 0xffffu) != uint32_t(spv::Op::OpStore)) {
                continue;
            }
            const auto wordCount = spirv[offset] >> 16;
            const auto mask = wordCount > 3 ? spirv[offset + 3] : 0;
            if (mask & uint32_t(spv::MemoryAccessVolatileMask)) {
                ++volatileStores;
                EXPECT_EQ(mask, existingAccess ? 7u : 1u);
                EXPECT_EQ(wordCount, existingAccess ? 5u : 4u);
                if (existingAccess) {
                    EXPECT_EQ(spirv[offset + 4], 1u);
                }
            } else if (mask == uint32_t(spv::MemoryAccessAlignedMask)) {
                // The tensor write becomes an aligned PhysicalStorageBuffer store.
                ++physicalStores;
                EXPECT_EQ(wordCount, 5u);
                EXPECT_EQ(spirv[offset + 4], 1u);
            } else {
                // Wider, vector and Function stores retain their original access.
                ++preservedStores;
                EXPECT_EQ(mask, existingAccess ? 6u : 0u);
                EXPECT_EQ(wordCount, existingAccess ? 5u : 3u);
                if (existingAccess) {
                    EXPECT_EQ(spirv[offset + 4], 1u);
                }
            }
        }
        EXPECT_EQ(volatileStores, 2u);
        EXPECT_EQ(preservedStores, originalStores - 2);
        EXPECT_EQ(physicalStores, 1u);
    }
}

TEST(TensorSpirvLowering, PreservesNonTensorByteStoresExactly) {
    expectPreserved(utils::glslToSpirv(R"(
#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0, std430) buffer Results { int8_t value; } results;
void main() { results.value = int8_t(42); }
)"));
}

TEST(TensorSpirvLowering, LowersTensorTypeAndEachScalarAccess) {
    for (const auto &[access, name] : std::vector<std::pair<std::string, std::string>>{
             {"", "OpTypeTensorARM"},
             {"%value = OpTensorReadARM %uint %loaded %coords", "OpTensorReadARM"},
             {"OpTensorWriteARM %loaded %coords %one", "OpTensorWriteARM"},
             {"%size = OpTensorQuerySizeARM %uint %loaded %zero", "OpTensorQuerySizeARM"}}) {
        SCOPED_TRACE(name);
        auto spirv = tensorShader(access);
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    }
}

TEST(TensorSpirvLowering, DeclaresStorageExtensionsForOlderModules) {
    for (const auto &[environment, minorVersion] :
         {std::pair{SPV_ENV_UNIVERSAL_1_0, 0u}, std::pair{SPV_ENV_UNIVERSAL_1_2, 2u},
          std::pair{SPV_ENV_UNIVERSAL_1_3, 3u}, std::pair{SPV_ENV_UNIVERSAL_1_4, 4u},
          std::pair{SPV_ENV_UNIVERSAL_1_5, 5u}, std::pair{SPV_ENV_UNIVERSAL_1_6, 6u}}) {
        SCOPED_TRACE(minorVersion);
        for (const uint32_t width : {8u, 16u}) {
            SCOPED_TRACE(width);
            const std::string extension = "OpExtension \"SPV_KHR_" + std::to_string(width) + "bit_storage\"";
            for (const bool existingExtension : {false, true}) {
                SCOPED_TRACE(existingExtension);
                for (const bool read : {false, true}) {
                    SCOPED_TRACE(read);
                    // Before SPIR-V 1.4, descriptor variables are omitted from the entry-point interface.
                    const auto source = std::string("OpCapability Shader\nOpCapability TensorsARM\nOpCapability Int") +
                                        std::to_string(width) + "\nOpExtension \"SPV_ARM_tensors\"\n" +
                                        (existingExtension ? extension + "\n" : "") +
                                        "OpMemoryModel Logical GLSL450\nOpEntryPoint GLCompute %main \"main\"" +
                                        (minorVersion >= 4 ? " %data\n" : "\n") + R"(
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%rank = OpConstant %uint 1
)" + "%element = OpTypeInt " + std::to_string(width) +
                                        R"( 1
%value = OpConstant %element 1
%tensor = OpTypeTensorARM %element %rank
%pointer = OpTypePointer UniformConstant %tensor
%data = OpVariable %pointer UniformConstant
%array = OpTypeArray %uint %rank
%coords = OpConstantNull %array
%main = OpFunction %void None %function
%entry = OpLabel
%loaded = OpLoad %tensor %data
)" + (read ? "%result = OpTensorReadARM %element %loaded %coords\n" : "OpTensorWriteARM %loaded %coords %value\n") +
                                        R"(
OpReturn
OpFunctionEnd
)";
                    spvtools::SpirvTools assembler(environment);
                    std::vector<uint32_t> spirv;
                    ASSERT_TRUE(assembler.Assemble(source, &spirv));
                    ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(spirv));
                    const auto version = spirv[1];
                    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
                    EXPECT_EQ(spirv[1], version);
                    std::string text;
                    ASSERT_TRUE(assembler.Disassemble(spirv, &text));
                    const bool needsExtension = existingExtension || minorVersion < (width == 8 ? 5u : 3u);
                    const auto first = text.find(extension);
                    EXPECT_EQ(first != std::string::npos, needsExtension);
                    if (first != std::string::npos) {
                        EXPECT_EQ(text.find(extension, first + extension.size()), std::string::npos);
                    }
                }
            }
        }
    }
}

TEST(TensorSpirvLowering, RejectsUnsupportedTensorCopies) {
    for (const auto *copy : {"%copy = OpCopyObject %tensor %loaded", "%copy = OpCopyObject %pointer %data"}) {
        SCOPED_TRACE(copy);
        // The fixture is valid SPIR-V, but copying tensor values or pointers is
        // unsupported. Rejection must return a diagnostic rather than terminate.
        auto spirv = tensorShader(copy);
        bool loweredTensorCompute = true;
        std::string diagnostic;
        EXPECT_FALSE(lowerTensorSpirv(spirv, loweredTensorCompute, captureDiagnostic(diagnostic)));
        EXPECT_FALSE(loweredTensorCompute);
        EXPECT_TRUE(spirv.empty());
        EXPECT_NE(diagnostic.find("Unsupported TensorARM use: OpCopyObject"), std::string::npos) << diagnostic;
    }
}

TEST(TensorSpirvLowering, RemovesUnusedTensorDeclarations) {
    for (const std::string capability :
         {"", "OpCapability TensorsARM\n",
          "OpCapability TensorsARM\nOpCapability StorageTensorArrayDynamicIndexingARM\n",
          "OpCapability TensorsARM\nOpCapability StorageTensorArrayNonUniformIndexingARM\n"}) {
        auto shader = plainShader;
        shader.insert(shader.find("OpMemoryModel"), capability + "OpExtension \"SPV_ARM_tensors\"\n");
        auto spirv = assemble(shader);
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    }
    // An unused indexing capability must not prevent ordinary scalar accesses.
    auto scalar = tensorShader("%value = OpTensorReadARM %uint %loaded %coords");
    scalar.insert(scalar.begin() + 5, {(2u << 16) | uint32_t(spv::OpCapability),
                                       uint32_t(spv::CapabilityStorageTensorArrayNonUniformIndexingARM)});
    ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(scalar));
    ASSERT_NO_FATAL_FAILURE(expectLowered(scalar));
}

class TensorSpirvLoweringScalarAccess : public testing::TestWithParam<std::tuple<std::string, uint32_t>> {};

TEST_P(TensorSpirvLoweringScalarAccess, LowersDirectScalarTypeAndRankWithStorageBuffer) {
    const auto &[element, rank] = GetParam();
    std::string shader = R"(
#version 460
#extension GL_ARM_tensors : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
)";
    shader += "layout(set = 0, binding = 0) uniform tensorARM<" + element + ", " + std::to_string(rank) + "> data;\n";
    shader += R"(
layout(set = 0, binding = 1, std430) buffer Results { uint values[]; } results;
void main() {
)";
    shader += "uint coords[" + std::to_string(rank) + "];\n";
    for (uint32_t axis = 0; axis < rank; ++axis) {
        const auto index = std::to_string(axis);
        shader.append("results.values[").append(index).append("] = tensorSizeARM(data, ").append(index).append(");\n");
        shader.append("coords[").append(index).append("] = results.values[").append(index).append("] - 1;\n");
    }
    shader += element + " value;\ntensorReadARM(data, coords, value);\n";
    shader += "tensorWriteARM(data, coords, value);\n}\n";
    const auto input = utils::glslToSpirv(shader);
    ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(input));
    auto spirv = input;
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
}

INSTANTIATE_TEST_SUITE_P(ScalarTypesAndRanks, TensorSpirvLoweringScalarAccess,
                         testing::Combine(testing::Values("int8_t", "uint8_t", "int16_t", "uint16_t", "int", "uint",
                                                          "int64_t", "uint64_t", "float16_t", "float", "bool"),
                                          testing::Values(1u, 2u, 3u, 4u, 5u, 6u)),
                         [](const auto &info) {
                             return std::string{std::get<0>(info.param)} + "_Rank" +
                                    std::to_string(std::get<1>(info.param));
                         });

TEST(TensorSpirvLowering, KeepsTensorAccessRestrictionsOffDescriptorBuffers) {
    for (const auto &[decoration, access] : std::vector<std::pair<std::string, std::string>>{
             {"NonWritable", "%value = OpTensorReadARM %uint %loaded %coords"},
             {"NonReadable", "OpTensorWriteARM %loaded %coords %one"}}) {
        SCOPED_TRACE(decoration);
        auto spirv = tensorShader(access + "\n%size = OpTensorQuerySizeARM %uint %loaded %zero", 1, false,
                                  "OpDecorate %data " + decoration + "\n");
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        std::string text;
        ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Disassemble(spirv, &text));
        EXPECT_EQ(text.find("NonReadable"), std::string::npos);
        EXPECT_EQ(text.find("NonWritable"), std::string::npos);
        EXPECT_NE(text.find("DescriptorSet 0"), std::string::npos);
        EXPECT_NE(text.find("Binding 0"), std::string::npos);
    }
}

TEST(TensorSpirvLowering, RejectsUnsupportedTensorMemoryQualifiers) {
    for (const std::string decoration : {"Coherent", "Volatile"}) {
        SCOPED_TRACE(decoration);
        auto spirv = tensorShader("%value = OpTensorReadARM %uint %loaded %coords", 1, false,
                                  "OpDecorate %data " + decoration + "\n");
        bool loweredTensorCompute = true;
        std::string diagnostic;
        EXPECT_FALSE(lowerTensorSpirv(spirv, loweredTensorCompute, captureDiagnostic(diagnostic)));
        EXPECT_FALSE(loweredTensorCompute);
        EXPECT_TRUE(spirv.empty());
        EXPECT_NE(diagnostic.find("decoration"), std::string::npos);
    }
}

TEST(TensorSpirvLowering, LowersFixedRanksAndReusesAccessFunctions) {
    for (uint32_t rank = 1; rank <= 6; ++rank) {
        SCOPED_TRACE(rank);
        auto spirv = tensorShader(R"(
%a = OpTensorReadARM %uint %loaded %coords
%b = OpTensorReadARM %uint %loaded %coords
OpTensorWriteARM %loaded %coords %a
OpTensorWriteARM %loaded %coords %b
)",
                                  rank);
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        size_t functions = 0;
        for (size_t offset = 5; offset < spirv.size(); offset += spirv[offset] >> 16) {
            functions += (spirv[offset] & 0xffff) == static_cast<uint32_t>(spv::OpFunction);
        }
        EXPECT_EQ(functions, 3u); // Entry point, shared read helper, shared write helper.
    }
}

TEST(TensorSpirvLowering, LowersGatherAndScatterVariants) {
    size_t variants = 0;
    for (const auto &[name, module] : compute::precompiledSpirvModules) {
        if (name.rfind("gather_", 0) != 0 && name.rfind("scatter_", 0) != 0) {
            continue;
        }
        SCOPED_TRACE(name);
        const auto &[words, size] = module;
        std::vector<uint32_t> spirv{words, words + size};
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        ++variants;
    }
    EXPECT_EQ(variants, 16u);
}

std::vector<uint32_t> specializationInstructions(const std::vector<uint32_t> &spirv) {
    if (spirv.size() < 5) {
        throw std::runtime_error("Truncated SPIR-V header");
    }
    std::vector<uint32_t> result;
    for (size_t offset = 5; offset < spirv.size();) {
        const auto wordCount = spirv[offset] >> 16;
        // Check lengths before reading operands or copying instructions.
        if (wordCount == 0 || wordCount > spirv.size() - offset) {
            throw std::runtime_error("Invalid SPIR-V instruction length at word " + std::to_string(offset));
        }
        const auto opcode = static_cast<spv::Op>(spirv[offset] & 0xffff);
        if (opcode == spv::Op::OpDecorate && wordCount < 3) {
            throw std::runtime_error("Truncated OpDecorate at word " + std::to_string(offset));
        }
        if (opcode == spv::Op::OpSpecConstant || opcode == spv::Op::OpSpecConstantOp ||
            opcode == spv::Op::OpSpecConstantComposite || opcode == spv::Op::OpSpecConstantTrue ||
            opcode == spv::Op::OpSpecConstantFalse ||
            (opcode == spv::Op::OpDecorate && spirv[offset + 2] == static_cast<uint32_t>(spv::DecorationSpecId))) {
            result.insert(result.end(), spirv.data() + offset, spirv.data() + offset + wordCount);
        }
        offset += wordCount;
    }
    return result;
}

void expectSpecialized(const std::vector<uint32_t> &spirv,
                       const std::unordered_map<uint32_t, std::vector<uint32_t>> &values) {
    spvtools::Optimizer optimizer(SPV_ENV_VULKAN_1_3);
    optimizer.RegisterPass(spvtools::CreateSetSpecConstantDefaultValuePass(values));
    optimizer.RegisterPass(spvtools::CreateFreezeSpecConstantValuePass());
    optimizer.RegisterPass(spvtools::CreateFoldSpecConstantOpAndCompositePass());
    optimizer.RegisterPass(spvtools::CreateDeadBranchElimPass());
    std::vector<uint32_t> specialized;
    ASSERT_TRUE(optimizer.Run(spirv.data(), spirv.size(), &specialized));
    EXPECT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(specialized));
}

TEST(TensorSpirvLowering, PreservesSpecialisedRank) {
    const auto input = tensorShader(R"(
%value = OpTensorReadARM %uint %loaded %coords
OpTensorWriteARM %loaded %coords %value
)",
                                    1, true);
    auto spirv = input;
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
    for (uint32_t rank = 1; rank <= 6; ++rank) {
        SCOPED_TRACE(rank);
        ASSERT_NO_FATAL_FAILURE(expectSpecialized(spirv, {{9, {rank}}}));
    }
}

TEST(TensorSpirvLowering, LowersDescriptorArraysAndPreservesSpecialization) {
    for (const std::string index : {"1", "selection.index"}) {
        for (const bool specialized : {false, true}) {
            SCOPED_TRACE(index + (specialized ? " specialized length" : " literal length"));
            std::string shader = R"(
#version 460
#extension GL_ARM_tensors : require
layout(local_size_x = 1) in;
layout(push_constant) uniform Selection { uint index; } selection;
layout(set = 0, binding = 1, std430) buffer Results { uint width; } results;
)";
            shader += specialized ? "layout(constant_id = 0) const uint COUNT = 3;\n" : "const uint COUNT = 3;\n";
            shader += "layout(set = 0, binding = 0) uniform tensorARM<uint, 2> data[COUNT];\n";
            const auto selected = "data[" + index + "]";
            shader += "void main() { uint value; tensorReadARM(" + selected + ", uint[](0, 0), value);\n";
            shader += "tensorWriteARM(" + selected + ", uint[](0, 1), value);\n";
            shader += "results.width = tensorSizeARM(" + selected + ", 1); }\n";
            const auto input = utils::glslToSpirv(shader);
            ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(input));
            for (const bool inBounds : {false, true}) {
                auto module = input;
                // Both access-chain forms select descriptors without changing the indices.
                if (inBounds) {
                    for (size_t offset = 5; offset < module.size(); offset += module[offset] >> 16) {
                        if ((module[offset] & 0xffff) == static_cast<uint32_t>(spv::OpAccessChain)) {
                            module[offset] = (module[offset] & 0xffff0000) | uint32_t(spv::OpInBoundsAccessChain);
                        }
                    }
                }
                ASSERT_NO_FATAL_FAILURE(expectLowered(module));
                EXPECT_EQ(specializationInstructions(module), specializationInstructions(input));
                expectSpecialized(module, {{0, {2}}});
                expectSpecialized(module, {{0, {4}}});
                std::string disassembly;
                ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Disassemble(module, &disassembly));
                EXPECT_EQ(disassembly.find("UniformBufferArrayDynamicIndexing") != std::string::npos,
                          index == "selection.index");
            }
        }
    }
}

void expectNonUniformMetadataLoads(const std::vector<uint32_t> &spirv, size_t expectedLoads) {
    std::string disassembly;
    ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Disassemble(spirv, &disassembly));
    EXPECT_NE(disassembly.find("OpCapability UniformBufferArrayNonUniformIndexing"), std::string::npos);
    EXPECT_EQ(disassembly.find("OpCapability UniformBufferArrayDynamicIndexing"), std::string::npos);
    EXPECT_EQ(disassembly.find("StorageTensorArrayNonUniformIndexingARM"), std::string::npos);
    ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(spirv));
    std::set<uint32_t> uniformPointerTypes;
    std::set<uint32_t> uniformPointers;
    std::set<uint32_t> nonUniformIds;
    size_t loads = 0;
    for (size_t offset = 5; offset < spirv.size(); offset += spirv[offset] >> 16) {
        const auto *words = spirv.data() + offset;
        const auto opcode = static_cast<spv::Op>(words[0] & 0xffff);
        if (opcode == spv::Op::OpDecorate && words[2] == uint32_t(spv::DecorationNonUniform)) {
            nonUniformIds.insert(words[1]);
        } else if (opcode == spv::Op::OpTypePointer && words[2] == uint32_t(spv::StorageClassUniform)) {
            uniformPointerTypes.insert(words[1]);
        } else if ((opcode == spv::Op::OpAccessChain || opcode == spv::Op::OpInBoundsAccessChain) &&
                   uniformPointerTypes.count(words[1])) {
            uniformPointers.insert(words[2]);
        } else if (opcode == spv::Op::OpLoad && uniformPointers.count(words[3])) {
            ++loads;
            EXPECT_TRUE(nonUniformIds.count(words[3])) << "Metadata pointer %" << words[3];
        }
    }
    EXPECT_EQ(loads, expectedLoads);
}

TEST(TensorSpirvLowering, LowersNonUniformDescriptorIndexingAndArguments) {
    const auto input = utils::glslToSpirv(R"(
#version 460
#extension GL_ARM_tensors : require
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 2) in;
layout(constant_id = 0) const uint COUNT = 2;
layout(set = 0, binding = 0) uniform tensorARM<uint, 1> sources[COUNT];
layout(set = 0, binding = 1) uniform tensorARM<uint, 1> destinations[COUNT];
uint readLast(readonly tensorARM<uint, 1> source) {
    uint value;
    tensorReadARM(source, uint[](tensorSizeARM(source, 0) - 1), value);
    return value;
}
void copy(readonly tensorARM<uint, 1> source, writeonly tensorARM<uint, 1> destination) {
    tensorWriteARM(destination, uint[](0), readLast(source));
}
void forward(readonly tensorARM<uint, 1> source, writeonly tensorARM<uint, 1> destination) {
    copy(source, destination);
}
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint value;
    tensorReadARM(sources[nonuniformEXT(lane)], uint[](0), value);
    tensorWriteARM(destinations[nonuniformEXT(1 - lane)], uint[](0), value);
    tensorWriteARM(destinations[nonuniformEXT(lane)], uint[](0), tensorSizeARM(sources[nonuniformEXT(lane)], 0));
    forward(sources[nonuniformEXT(lane)], destinations[nonuniformEXT(1 - lane)]);
}
)");
    ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(input));
    for (const bool inBounds : {false, true}) {
        auto spirv = input;
        if (inBounds) {
            for (size_t offset = 5; offset < spirv.size(); offset += spirv[offset] >> 16) {
                if ((spirv[offset] & 0xffff) == uint32_t(spv::Op::OpAccessChain)) {
                    spirv[offset] = (spirv[offset] & 0xffff0000) | uint32_t(spv::Op::OpInBoundsAccessChain);
                }
            }
        }
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        ASSERT_NO_FATAL_FAILURE(expectNonUniformMetadataLoads(spirv, 6));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
        ASSERT_NO_FATAL_FAILURE(expectSpecialized(spirv, {{0, {4}}}));
    }
}

TEST(TensorSpirvLowering, PreservesNonUniformThroughChainedDescriptorSelections) {
    // Only the index is decorated; a pointer-preserving chain must retain non-uniformity.
    auto spirv = assemble(R"(
OpCapability Shader
OpCapability TensorsARM
OpCapability ShaderNonUniform
OpCapability StorageTensorArrayNonUniformIndexingARM
OpExtension "SPV_ARM_tensors"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %data %invocation
OpExecutionMode %main LocalSize 2 1 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
OpDecorate %invocation BuiltIn LocalInvocationIndex
OpDecorate %index NonUniform
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%tensor = OpTypeTensorARM %uint %one
%pointer = OpTypePointer UniformConstant %tensor
%array = OpTypeArray %tensor %two
%arrayPointer = OpTypePointer UniformConstant %array
%data = OpVariable %arrayPointer UniformConstant
%inputPointer = OpTypePointer Input %uint
%invocation = OpVariable %inputPointer Input
%function = OpTypeFunction %void
%main = OpFunction %void None %function
%entry = OpLabel
%index = OpLoad %uint %invocation
%element = OpAccessChain %pointer %data %index
%selected = OpInBoundsAccessChain %pointer %element
%loaded = OpLoad %tensor %selected
%size = OpTensorQuerySizeARM %uint %loaded %zero
OpReturn
OpFunctionEnd
)");
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    ASSERT_NO_FATAL_FAILURE(expectNonUniformMetadataLoads(spirv, 1));
}

class TensorSpirvLoweringNonUniform : public testing::TestWithParam<std::tuple<bool, std::string>> {};

TEST_P(TensorSpirvLoweringNonUniform, PreservesTensorValuesAndParameters) {
    // A callee's tensor load can carry NonUniform even when its caller's pointer does not.
    const auto &[pointerParameter, decorated] = GetParam();
    const std::string parameterType = pointerParameter ? "%pointer" : "%tensor";
    std::string source = R"(
OpCapability Shader
OpCapability TensorsARM
OpCapability ShaderNonUniform
OpCapability StorageTensorArrayNonUniformIndexingARM
OpExtension "SPV_ARM_tensors"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %data %invocation
OpExecutionMode %main LocalSize 2 1 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
OpDecorate %invocation BuiltIn LocalInvocationIndex
OpDecorate )";
    source += decorated;
    source += R"( NonUniform
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%tensor = OpTypeTensorARM %uint %one
%pointer = OpTypePointer UniformConstant %tensor
%array = OpTypeArray %tensor %two
%arrayPointer = OpTypePointer UniformConstant %array
%data = OpVariable %arrayPointer UniformConstant
%inputPointer = OpTypePointer Input %uint
%invocation = OpVariable %inputPointer Input
%coordinatesType = OpTypeArray %uint %one
%coordinates = OpConstantNull %coordinatesType
%mainType = OpTypeFunction %void
%helperType = OpTypeFunction %void )";
    source += parameterType;
    source += R"(
%main = OpFunction %void None %mainType
%entry = OpLabel
%index = OpLoad %uint %invocation
%selected = OpAccessChain %pointer %data %index
)";
    source += pointerParameter ? "" : "%loaded = OpLoad %tensor %selected\n";
    source += "%call = OpFunctionCall %void %forward ";
    source += pointerParameter ? "%selected" : "%loaded";
    source += R"(
OpReturn
OpFunctionEnd
%forward = OpFunction %void None %helperType
%forwarded = OpFunctionParameter )";
    source += parameterType;
    source += R"(
%forwardEntry = OpLabel
%forwardCall = OpFunctionCall %void %helper %forwarded
OpReturn
OpFunctionEnd
%helper = OpFunction %void None %helperType
%parameter = OpFunctionParameter )";
    source += parameterType;
    source += R"(
%body = OpLabel
)";
    source += pointerParameter ? "%loaded = OpLoad %tensor %parameter\n" : "";
    source += "%size = OpTensorQuerySizeARM %uint ";
    source += pointerParameter ? "%loaded" : "%parameter";
    source += R"( %zero
OpReturn
OpFunctionEnd
)";
    auto spirv = assemble(source);
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    ASSERT_NO_FATAL_FAILURE(expectNonUniformMetadataLoads(spirv, 1));
}

INSTANTIATE_TEST_SUITE_P(DecoratedIds, TensorSpirvLoweringNonUniform,
                         testing::Combine(testing::Bool(),
                                          testing::Values("%data", "%index", "%selected", "%loaded", "%parameter")),
                         [](const auto &info) {
                             return std::string(std::get<0>(info.param) ? "Pointer_" : "Value_") +
                                    std::get<1>(info.param).substr(1);
                         });

class TensorSpirvLoweringFunctionArguments : public testing::TestWithParam<std::string> {};

TEST_P(TensorSpirvLoweringFunctionArguments, PreservesRankSpecializationAndNestedCalls) {
    const auto &element = GetParam();
    const std::string shader = R"(
#version 460
#extension GL_ARM_tensors : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(constant_id = 9) const uint RANK = 2;
)" + std::string("#define ELEMENT ") +
                               element + R"(
layout(set = 0, binding = 0) uniform tensorARM<ELEMENT, RANK> sources[2];
layout(set = 0, binding = 1) uniform tensorARM<ELEMENT, RANK> destinations[2];
uint width(readonly tensorARM<ELEMENT, RANK> data) {
    return tensorSizeARM(data, 0);
}
ELEMENT readLast(readonly tensorARM<ELEMENT, RANK> data) {
    uint coords[RANK];
    for (uint i = 0; i < RANK; ++i) { coords[i] = 0; }
    coords[0] = width(data) - 1;
    ELEMENT value;
    tensorReadARM(data, coords, value);
    return value;
}
void copy(readonly tensorARM<ELEMENT, RANK> source, writeonly tensorARM<ELEMENT, RANK> destination) {
    uint coords[RANK];
    for (uint i = 0; i < RANK; ++i) { coords[i] = 0; }
    tensorWriteARM(destination, coords, readLast(source));
    ELEMENT values[3];
    tensorReadARM(source, coords, values);
    tensorWriteARM(destination, coords, values);
}
void forward(readonly tensorARM<ELEMENT, RANK> source, writeonly tensorARM<ELEMENT, RANK> destination) {
    copy(source, destination);
}
void main() {
    forward(sources[0], destinations[1]);
    forward(sources[1], destinations[0]);
}
)";
    const auto input = utils::glslToSpirv(shader);
    ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Validate(input));
    auto spirv = input;
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
    for (const uint32_t rank : {1u, 2u, 6u}) {
        ASSERT_NO_FATAL_FAILURE(expectSpecialized(spirv, {{9, {rank}}}));
    }
}

INSTANTIATE_TEST_SUITE_P(ElementTypes, TensorSpirvLoweringFunctionArguments,
                         testing::Values("uint", "int8_t", "float", "bool"),
                         [](const auto &info) { return info.param; });

TEST(TensorSpirvLowering, LowersTensorValueParametersAndMergesMatchingFunctionTypes) {
    // Direct SPIR-V can pass a loaded tensor value, whereas GLSL passes a
    // UniformConstant pointer. Both forms become the same metadata value.
    auto spirv = assemble(R"(
OpCapability Shader
OpCapability TensorsARM
OpExtension "SPV_ARM_tensors"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %first %second
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %first DescriptorSet 0
OpDecorate %first Binding 0
OpDecorate %second DescriptorSet 0
OpDecorate %second Binding 1
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%tensor1 = OpTypeTensorARM %uint %one
%tensor2 = OpTypeTensorARM %uint %two
%pointer1 = OpTypePointer UniformConstant %tensor1
%pointer2 = OpTypePointer UniformConstant %tensor2
%first = OpVariable %pointer1 UniformConstant
%second = OpVariable %pointer2 UniformConstant
%coordsType1 = OpTypeArray %uint %one
%coordsType2 = OpTypeArray %uint %two
%coords1 = OpConstantNull %coordsType1
%coords2 = OpConstantNull %coordsType2
%entryType = OpTypeFunction %void
%helperType1 = OpTypeFunction %uint %tensor1 %tensor1
%helperType2 = OpTypeFunction %uint %tensor2 %tensor2
%main = OpFunction %void None %entryType
%entry = OpLabel
%loaded1 = OpLoad %tensor1 %first
%loaded2 = OpLoad %tensor2 %second
%result1 = OpFunctionCall %uint %forward %loaded1 %loaded1
%result2 = OpFunctionCall %uint %copy2 %loaded2 %loaded2
OpReturn
OpFunctionEnd
%forward = OpFunction %uint None %helperType1
%input = OpFunctionParameter %tensor1
%output = OpFunctionParameter %tensor1
%forwardEntry = OpLabel
%forwarded = OpFunctionCall %uint %copy1 %input %output
OpReturnValue %forwarded
OpFunctionEnd
%copy1 = OpFunction %uint None %helperType1
%source1 = OpFunctionParameter %tensor1
%destination1 = OpFunctionParameter %tensor1
%body1 = OpLabel
%value1 = OpTensorReadARM %uint %source1 %coords1
OpTensorWriteARM %destination1 %coords1 %value1
%size1 = OpTensorQuerySizeARM %uint %source1 %zero
OpReturnValue %size1
OpFunctionEnd
%copy2 = OpFunction %uint None %helperType2
%source2 = OpFunctionParameter %tensor2
%destination2 = OpFunctionParameter %tensor2
%body2 = OpLabel
%value2 = OpTensorReadARM %uint %source2 %coords2
OpTensorWriteARM %destination2 %coords2 %value2
%size2 = OpTensorQuerySizeARM %uint %source2 %one
OpReturnValue %size2
OpFunctionEnd
)");
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
}

TEST(TensorSpirvLowering, PreservesDistinctAggregateIdsInFunctionSignatures) {
    // Both arrays have the same structure. Their IDs must remain distinct in
    // parameters, return types and calls when tensor parameters are replaced.
    auto spirv = assemble(R"(
OpCapability Shader
OpCapability TensorsARM
OpExtension "SPV_ARM_tensors"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %data
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%zero = OpConstant %uint 0
%tensor = OpTypeTensorARM %uint %one
%pointer = OpTypePointer UniformConstant %tensor
%data = OpVariable %pointer UniformConstant
%arrayA = OpTypeArray %uint %one
%arrayB = OpTypeArray %uint %one
%valueA = OpConstantNull %arrayA
%valueB = OpConstantNull %arrayB
%entryType = OpTypeFunction %void
%helperTypeA = OpTypeFunction %arrayA %tensor %arrayA
%helperTypeB = OpTypeFunction %arrayB %tensor %arrayB
%main = OpFunction %void None %entryType
%entry = OpLabel
%loaded = OpLoad %tensor %data
%resultA = OpFunctionCall %arrayA %helperA %loaded %valueA
%resultB = OpFunctionCall %arrayB %helperB %loaded %valueB
OpReturn
OpFunctionEnd
%helperA = OpFunction %arrayA None %helperTypeA
%tensorA = OpFunctionParameter %tensor
%argA = OpFunctionParameter %arrayA
%bodyA = OpLabel
%sizeA = OpTensorQuerySizeARM %uint %tensorA %zero
OpReturnValue %argA
OpFunctionEnd
%helperB = OpFunction %arrayB None %helperTypeB
%tensorB = OpFunctionParameter %tensor
%argB = OpFunctionParameter %arrayB
%bodyB = OpLabel
%sizeB = OpTensorQuerySizeARM %uint %tensorB %zero
OpReturnValue %argB
OpFunctionEnd
)");
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
}

TEST(TensorSpirvLowering, SharesFunctionTypesBetweenTensorParametersAndAccessHelpers) {
    // After replacing tensor parameters, these user functions have the same
    // signatures as the generated read and write helpers.
    auto spirv = assemble(R"(
OpCapability Shader
OpCapability TensorsARM
OpExtension "SPV_ARM_tensors"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %data
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%zero = OpConstant %uint 0
%tensor = OpTypeTensorARM %uint %one
%pointer = OpTypePointer UniformConstant %tensor
%data = OpVariable %pointer UniformConstant
%array = OpTypeArray %uint %one
%coords = OpConstantNull %array
%entryType = OpTypeFunction %void
%readType = OpTypeFunction %uint %tensor %array %uint
%writeType = OpTypeFunction %void %tensor %array %uint
%main = OpFunction %void None %entryType
%entry = OpLabel
%loaded = OpLoad %tensor %data
%result = OpFunctionCall %uint %read %loaded %coords %zero
%written = OpFunctionCall %void %write %loaded %coords %result
OpReturn
OpFunctionEnd
%read = OpFunction %uint None %readType
%source = OpFunctionParameter %tensor
%readCoords = OpFunctionParameter %array
%unused = OpFunctionParameter %uint
%readBody = OpLabel
%value = OpTensorReadARM %uint %source %readCoords OutOfBoundsValueARM %one
OpReturnValue %value
OpFunctionEnd
%write = OpFunction %void None %writeType
%destination = OpFunctionParameter %tensor
%writeCoords = OpFunctionParameter %array
%writeValue = OpFunctionParameter %uint
%writeBody = OpLabel
OpTensorWriteARM %destination %writeCoords %writeValue
OpReturn
OpFunctionEnd
)");
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
}

TEST(TensorSpirvLowering, LowersNumericScalarLayoutVariants) {
    std::map<std::string_view, size_t> operators{{"cast", 0},    {"clamp", 0},   {"negate", 0},
                                                 {"concat", 0},  {"slice", 0},   {"transpose", 0},
                                                 {"reshape", 0}, {"reverse", 0}, {"tile", 0}};
    for (const auto &[name, module] : compute::precompiledSpirvModules) {
        const auto it = operators.find(name.substr(0, name.find('_')));
        if (it == operators.end() || name.find("_bool") != std::string::npos ||
            name.find("_mxfp") != std::string::npos || name.rfind("transpose_conv2d_", 0) == 0) {
            continue;
        }
        SCOPED_TRACE(name);
        const auto &[words, size] = module;
        const std::vector<uint32_t> input(words, words + size);
        auto spirv = input;
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
        ++it->second;
    }
    for (const auto &[name, variants] : operators) {
        EXPECT_GT(variants, 0u) << name;
    }
}

TEST(TensorSpirvLowering, PreservesIndependentReshapeRanks) {
    const auto &[words, size] = compute::precompiledSpirvModules.at("reshape_float");
    std::vector<uint32_t> spirv{words, words + size};
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    for (uint32_t inputRank = 1; inputRank <= 6; ++inputRank) {
        for (uint32_t outputRank = 1; outputRank <= 6; ++outputRank) {
            SCOPED_TRACE(std::to_string(inputRank) + " -> " + std::to_string(outputRank));
            ASSERT_NO_FATAL_FAILURE(expectSpecialized(spirv, {{0, {inputRank}}, {1, {outputRank}}}));
        }
    }
}

TEST(TensorSpirvLowering, UsesByteStorageForBooleanAccesses) {
    for (const bool specialised : {false, true}) {
        SCOPED_TRACE(specialised);
        const auto input = assemble(R"(
OpCapability Shader
OpCapability TensorsARM
OpExtension "SPV_ARM_tensors"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %data
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
)" + std::string(specialised ? "OpDecorate %rank SpecId 9\n" : "") +
                                    R"(
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%bool = OpTypeBool
%zero = OpConstant %uint 0
)" + "%rank = " + (specialised ? "OpSpecConstant" : "OpConstant") +
                                    R"( %uint 2
%tensor = OpTypeTensorARM %bool %rank
%pointer = OpTypePointer UniformConstant %tensor
%data = OpVariable %pointer UniformConstant
%array = OpTypeArray %uint %rank
%coords = OpConstantNull %array
%main = OpFunction %void None %function
%entry = OpLabel
%loaded = OpLoad %tensor %data
%size = OpTensorQuerySizeARM %uint %loaded %zero
%value = OpTensorReadARM %bool %loaded %coords
%inverted = OpLogicalNot %bool %value
OpTensorWriteARM %loaded %coords %inverted
OpReturn
OpFunctionEnd
)");
        auto spirv = input;
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
        std::string text;
        ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Disassemble(spirv, &text));
        EXPECT_EQ(text.find("OpCapability Int8"), std::string::npos);
        EXPECT_NE(text.find("OpCapability StorageBuffer8BitAccess"), std::string::npos);
        const auto byteType = text.find(" = OpTypeInt 8 1\n");
        ASSERT_NE(byteType, std::string::npos);
        const auto byteIdStart = text.rfind('%', byteType);
        ASSERT_NE(byteIdStart, std::string::npos);
        const auto byteId = text.substr(byteIdStart, byteType - byteIdStart);
        EXPECT_NE(text.find("OpTypePointer PhysicalStorageBuffer " + byteId + "\n"), std::string::npos);
        const auto hasByteAlignedAccess = [&](const std::string &access) {
            for (auto offset = text.find(access); offset != std::string::npos;
                 offset = text.find(access, offset + access.size())) {
                // The alignment must belong to this instruction, on the same line.
                if (text.find(" Aligned 1\n", offset) < text.find('\n', offset)) {
                    return true;
                }
            }
            return false;
        };
        EXPECT_TRUE(hasByteAlignedAccess("OpLoad " + byteId + " %"));
        EXPECT_TRUE(hasByteAlignedAccess("OpStore %"));
        EXPECT_NE(text.find("OpINotEqual"), std::string::npos);
        EXPECT_EQ(text.find("OpSelect " + byteId + " "), std::string::npos);
        EXPECT_NE(text.find("OpLogicalNot"), std::string::npos);
    }
}

TEST(TensorSpirvLowering, LowersBooleanCastAndLayoutVariants) {
    std::map<std::string_view, size_t> operators{{"cast", 0},    {"concat", 0},  {"slice", 0}, {"transpose", 0},
                                                 {"reshape", 0}, {"reverse", 0}, {"tile", 0}};
    bool castsFromBool = false;
    bool castsToBool = false;
    for (const auto &[name, module] : compute::precompiledSpirvModules) {
        const auto it = operators.find(name.substr(0, name.find('_')));
        if (it == operators.end() || name.find("_bool") == std::string::npos) {
            continue;
        }
        SCOPED_TRACE(name);
        const auto &[words, size] = module;
        const std::vector<uint32_t> input(words, words + size);
        auto spirv = input;
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
        if (it->first == "cast") {
            castsFromBool |= name.rfind("cast_bool_", 0) == 0;
            castsToBool |= name.rfind("cast_bool_", 0) != 0;
        }
        ++it->second;
    }
    for (const auto &[name, variants] : operators) {
        EXPECT_GT(variants, 0u) << name;
    }
    EXPECT_TRUE(castsFromBool);
    EXPECT_TRUE(castsToBool);

    const auto &[words, size] = compute::precompiledSpirvModules.at("reshape_bool");
    std::vector<uint32_t> spirv{words, words + size};
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    for (uint32_t inputRank = 1; inputRank <= 6; ++inputRank) {
        for (uint32_t outputRank = 1; outputRank <= 6; ++outputRank) {
            SCOPED_TRACE(std::to_string(inputRank) + " -> " + std::to_string(outputRank));
            ASSERT_NO_FATAL_FAILURE(expectSpecialized(spirv, {{0, {inputRank}}, {1, {outputRank}}}));
        }
    }
}

constexpr std::string_view broadcastAndElementwiseFamilies[] = {"elementwise_unary_", "elementwise_binary_", "mul_",
                                                                "arithmetic_right_shift_", "select_"};

std::vector<std::string> broadcastAndElementwiseVariants() {
    std::vector<std::string> variants;
    for (const auto &[name, module] : compute::precompiledSpirvModules) {
        for (const auto family : broadcastAndElementwiseFamilies) {
            if (name.rfind(family, 0) == 0) {
                variants.emplace_back(name);
                break;
            }
        }
    }
    return variants;
}

TEST(TensorSpirvLowering, CoversBroadcastAndElementwiseFamilies) {
    const auto variants = broadcastAndElementwiseVariants();
    for (const auto family : broadcastAndElementwiseFamilies) {
        EXPECT_TRUE(std::any_of(variants.begin(), variants.end(), [family](const auto &name) {
            return name.rfind(family, 0) == 0;
        })) << family;
    }
}

class TensorSpirvLoweringBroadcastAndElementwise : public testing::TestWithParam<std::string> {};

TEST_P(TensorSpirvLoweringBroadcastAndElementwise, LowersVariant) {
    const auto &name = GetParam();
    const auto &[words, size] = compute::precompiledSpirvModules.at(name);
    const std::vector<uint32_t> input(words, words + size);
    auto spirv = input;
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
    for (const uint32_t rank : {1u, 3u, 6u}) {
        SCOPED_TRACE(rank);
        std::unordered_map<uint32_t, std::vector<uint32_t>> values{{0, {rank}}};
        if (name.rfind("elementwise_unary_", 0) != 0 && name.rfind("select_", 0) != 0) {
            values.emplace(1, std::vector<uint32_t>{rank});
        }
        ASSERT_NO_FATAL_FAILURE(expectSpecialized(spirv, values));
    }
}

INSTANTIATE_TEST_SUITE_P(ShaderVariants, TensorSpirvLoweringBroadcastAndElementwise,
                         testing::ValuesIn(broadcastAndElementwiseVariants()),
                         [](const auto &info) { return info.param; });

TEST(TensorSpirvLowering, LowersSideTensorAndReductionVariants) {
    std::map<std::string_view, size_t> families{{"rescale_", 0},
                                                {"pad_", 0},
                                                {"argmax_", 0},
                                                {"table_int8_t_", 0},
                                                {"reduce_REDUCE_ALL_", 0},
                                                {"reduce_REDUCE_ANY_", 0},
                                                {"reduce_REDUCE_MAX_", 0},
                                                {"reduce_REDUCE_MIN_", 0},
                                                {"reduce_REDUCE_PRODUCT_", 0},
                                                {"reduce_REDUCE_SUM_", 0}};
    for (const auto &[name, module] : compute::precompiledSpirvModules) {
        const auto family = std::find_if(families.begin(), families.end(), [shaderName = name](const auto &entry) {
            return shaderName.rfind(entry.first, 0) == 0;
        });
        if (family == families.end()) {
            continue;
        }
        SCOPED_TRACE(name);
        const auto &[words, size] = module;
        const std::vector<uint32_t> input(words, words + size);
        auto spirv = input;
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
        for (const uint32_t rank : {2u, 3u, 6u}) {
            SCOPED_TRACE(rank);
            std::unordered_map<uint32_t, std::vector<uint32_t>> values{{0, {rank}}};
            if (family->first == "argmax_") {
                values.emplace(1, std::vector<uint32_t>{rank - 1});
            } else if (family->first == "rescale_") {
                // The multiplier type selects 16-bit or 32-bit scaling. Preserve
                // per-channel indexing and the 32-bit double-rounding branch.
                const uint32_t scale32 = name.substr(name.rfind('_') + 1) == "int" ? 1u : 0u;
                values.emplace(1, std::vector<uint32_t>{scale32});
                values.emplace(2, std::vector<uint32_t>{scale32});
                values.emplace(3, std::vector<uint32_t>{1});
            }
            ASSERT_NO_FATAL_FAILURE(expectSpecialized(spirv, values));
        }
        ++family->second;
    }
    for (const auto &[name, variants] : families) {
        EXPECT_GT(variants, 0u) << name;
    }
}

TEST(TensorSpirvLowering, LowersArrayOperatorVariants) {
    std::map<std::string_view, size_t> families{
        {"fft2d", 0}, {"rfft2d", 0}, {"matmul_", 0}, {"conv2d_", 0}, {"table_int16_t_", 0}};
    for (const auto &[name, module] : compute::precompiledSpirvModules) {
        const auto family = std::find_if(families.begin(), families.end(), [shaderName = name](const auto &entry) {
            return shaderName.rfind(entry.first, 0) == 0;
        });
        if (family == families.end()) {
            continue;
        }
        SCOPED_TRACE(name);
        const auto &[words, size] = module;
        const std::vector<uint32_t> input(words, words + size);
        const auto endsWith = [shaderName = name](std::string_view suffix) {
            return shaderName.size() >= suffix.size() && shaderName.substr(shaderName.size() - suffix.size()) == suffix;
        };
        // BF16-output MXFP8 variants access all operands through backing planes.
        if (name.rfind("conv2d_mxfp_", 0) == 0 &&
            (endsWith("_bfloat16_t_float") || endsWith("_bfloat16_t_bfloat16_t"))) {
            expectPreserved(input);
            continue;
        }
        auto spirv = input;
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
        if (family->first == "table_int16_t_") {
            for (const uint32_t rank : {1u, 3u, 6u}) {
                expectSpecialized(spirv, {{0, {rank}}});
            }
        }
        ++family->second;
    }
    for (const auto &[name, variants] : families) {
        EXPECT_GT(variants, 0u) << name;
    }
}

TEST(TensorSpirvLowering, LowersConvolutionPoolingAndResizeVariants) {
    std::map<std::string_view, size_t> families{{"depthwise_conv2d_", 0}, {"conv3d_", 0},    {"transpose_conv2d_", 0},
                                                {"avgpool2d_", 0},        {"maxpool2d_", 0}, {"resize_", 0}};
    for (const auto &[name, module] : compute::precompiledSpirvModules) {
        const auto family = std::find_if(families.begin(), families.end(), [shaderName = name](const auto &entry) {
            return shaderName.rfind(entry.first, 0) == 0;
        });
        // MXFP variants access raw planes and do not use TensorCompute instructions.
        if (family == families.end() || name.find("_mxfp") != std::string::npos) {
            continue;
        }
        SCOPED_TRACE(name);
        const auto &[words, size] = module;
        const std::vector<uint32_t> input(words, words + size);
        auto spirv = input;
        // Includes validation of the nested loops and merge blocks.
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
        ++family->second;
    }
    for (const auto &[name, variants] : families) {
        EXPECT_GT(variants, 0u) << name;
    }
}

TEST(TensorSpirvLowering, LowersBlockMatchingVariants) {
    for (const auto *name : {"block_match_0", "block_match_1", "block_match_2_uint8_t", "block_match_2_uint16_t"}) {
        SCOPED_TRACE(name);
        const auto &[words, size] = compute::precompiledSpirvModules.at(name);
        const std::vector<uint32_t> input(words, words + size);
        auto spirv = input;
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));

        // Exercise raster and spiral search with non-default kernel, stride and padding values.
        for (const uint32_t pattern : {0u, 1u}) {
            SCOPED_TRACE(pattern);
            ASSERT_NO_FATAL_FAILURE(expectSpecialized(spirv, {{0, {3}},
                                                              {1, {5}},
                                                              {2, {3}},
                                                              {3, {3}},
                                                              {4, {2}},
                                                              {5, {3}},
                                                              {6, {2}},
                                                              {7, {1}},
                                                              {8, {1}},
                                                              {9, {1}},
                                                              {10, {1}},
                                                              {11, {2}},
                                                              {12, {pattern}}}));
        }
    }
}

TEST(TensorSpirvLowering, PreservesResizePreciseArithmetic) {
    const auto &[words, size] = compute::precompiledSpirvModules.at("resize_float_float");
    const std::vector<uint32_t> input(words, words + size);
    auto spirv = input;
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    std::string original;
    std::string lowered;
    // Numeric IDs make it possible to check the original arithmetic instructions
    // and their NoContraction targets without depending on generated debug names.
    ASSERT_TRUE(tools.Disassemble(input, &original, SPV_BINARY_TO_TEXT_OPTION_NO_HEADER));
    ASSERT_TRUE(tools.Disassemble(spirv, &lowered, SPV_BINARY_TO_TEXT_OPTION_NO_HEADER));
    size_t precisionCount = 0;
    size_t arithmeticCount = 0;
    for (size_t offset = 0; offset < original.size();) {
        const auto end = original.find('\n', offset);
        const auto line = original.substr(offset, end == std::string::npos ? end : end - offset);
        const bool precision =
            line.find("OpDecorate ") != std::string::npos && line.find(" NoContraction") != std::string::npos;
        const bool arithmetic =
            line.find(" = OpFAdd ") != std::string::npos || line.find(" = OpFSub ") != std::string::npos ||
            line.find(" = OpFMul ") != std::string::npos || line.find(" = OpFDiv ") != std::string::npos;
        if (precision || arithmetic) {
            EXPECT_NE(lowered.find(line + "\n"), std::string::npos) << line;
            precisionCount += precision;
            arithmeticCount += arithmetic;
        }
        if (end == std::string::npos) {
            break;
        }
        offset = end + 1;
    }
    EXPECT_GT(precisionCount, 0u);
    EXPECT_GT(arithmeticCount, 0u);
}

TEST(TensorSpirvLowering, DistinguishesScalarAndArrayHelpers) {
    for (const bool specialized : {false, true}) {
        for (const std::string elementType : {"OpTypeInt 32 1", "OpTypeFloat 32", "OpTypeBool"}) {
            SCOPED_TRACE(elementType);
            const auto input = assemble(R"(
OpCapability Shader
OpCapability TensorsARM
OpExtension "SPV_ARM_tensors"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %data
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
)" + std::string(specialized ? "OpDecorate %rank SpecId 0\n" : "") +
                                        R"(
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%four = OpConstant %uint 4
)" + "%element = " + elementType +
                                        "\n%rank = " + (specialized ? "OpSpecConstant" : "OpConstant") + R"( %uint 2
%tensor = OpTypeTensorARM %element %rank
%pointer = OpTypePointer UniformConstant %tensor
%data = OpVariable %pointer UniformConstant
%coordinates = OpTypeArray %uint %rank
%coords = OpConstantNull %coordinates
%array1 = OpTypeArray %element %one
%array2 = OpTypeArray %element %two
%array4 = OpTypeArray %element %four
%main = OpFunction %void None %function
%entry = OpLabel
%loaded = OpLoad %tensor %data
%scalar = OpTensorReadARM %element %loaded %coords
%a = OpTensorReadARM %array1 %loaded %coords
%b = OpTensorReadARM %array2 %loaded %coords
%c = OpTensorReadARM %array4 %loaded %coords
OpTensorWriteARM %loaded %coords %scalar
OpTensorWriteARM %loaded %coords %a
OpTensorWriteARM %loaded %coords %b
OpTensorWriteARM %loaded %coords %c
%d = OpTensorReadARM %array4 %loaded %coords
OpTensorWriteARM %loaded %coords %d
OpReturn
OpFunctionEnd
)");
            auto spirv = input;
            ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
            EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
            std::string text;
            ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Disassemble(spirv, &text));
            if (elementType == "OpTypeBool") {
                EXPECT_EQ(text.find("OpCapability Int8"), std::string::npos);
                EXPECT_NE(text.find("OpCapability StorageBuffer8BitAccess"), std::string::npos);
            }
            size_t functions = 0;
            for (auto offset = text.find(" = OpFunction "); offset != std::string::npos;
                 offset = text.find(" = OpFunction ", offset + 1)) {
                ++functions;
            }
            // Entry point plus scalar read/write helpers for every array lane.
            // Array accesses are deliberately scalarized at function boundaries
            // so MSL does not need to copy SPIR-V unsafe arrays.
            EXPECT_EQ(functions, 15u);
            if (specialized) {
                for (const uint32_t rank : {1u, 2u, 6u}) {
                    expectSpecialized(spirv, {{0, {rank}}});
                }
            }
        }
    }
}

TEST(TensorSpirvLowering, LowersExplicitBoundsValuesAndMemoryHints) {
    for (const bool specialized : {false, true}) {
        const auto input = tensorShader(R"(
%a = OpTensorReadARM %uint %loaded %coords
%b = OpTensorReadARM %uint %loaded %coords OutOfBoundsValueARM %one
%c = OpTensorReadARM %uint %loaded %coords OutOfBoundsValueARM %rank
%d = OpTensorReadARM %uint %loaded %coords NontemporalARM
%e = OpTensorReadARM %uint %loaded %coords NontemporalARM|OutOfBoundsValueARM %one
OpTensorWriteARM %loaded %coords %a
OpTensorWriteARM %loaded %coords %b NontemporalARM
)",
                                        2, specialized);
        auto spirv = input;
        ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        EXPECT_EQ(specializationInstructions(spirv), specializationInstructions(input));
        std::string disassembly;
        ASSERT_TRUE(spvtools::SpirvTools(SPV_ENV_VULKAN_1_3).Disassemble(spirv, &disassembly));
        size_t functions = 0;
        size_t loads = 0;
        size_t stores = 0;
        for (size_t start = 0; start < disassembly.size();) {
            const auto end = disassembly.find('\n', start);
            const auto line = disassembly.substr(start, end == std::string::npos ? end : end - start);
            functions += line.find(" = OpFunction ") != std::string::npos;
            if (line.find("Nontemporal") != std::string::npos) {
                loads += line.find("OpLoad ") != std::string::npos;
                stores += line.find("OpStore ") != std::string::npos;
            }
            if (end == std::string::npos) {
                break;
            }
            start = end + 1;
        }
        // Different bounds values share a helper; memory hints distinguish helpers.
        EXPECT_EQ(functions, 5u);
        EXPECT_EQ(loads, 1u);
        EXPECT_EQ(stores, 1u);
        if (specialized) {
            expectSpecialized(spirv, {{9, {6}}});
        }
    }
}

TEST(TensorSpirvLowering, SupportsArrayAccessLimit) {
    for (const uint32_t length : {3u, 255u, 256u}) {
        SCOPED_TRACE(length);
        const auto input = utils::glslToSpirv(R"(
#version 460
#extension GL_ARM_tensors : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform tensorARM<uint, 2> data;
)" + std::string("void main() { uint values[") +
                                              std::to_string(length) + R"(];
    tensorReadARM(data, uint[](0, 0), values,
                  gl_TensorOperandsNonTemporalARM | gl_TensorOperandsOutOfBoundsValueARM, 37u);
    tensorWriteARM(data, uint[](0, 0), values, gl_TensorOperandsNonTemporalARM);
}
)");
        auto spirv = input;
        if (length <= 255) {
            ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
        } else {
            bool loweredTensorCompute = true;
            std::string diagnostic;
            EXPECT_FALSE(lowerTensorSpirv(spirv, loweredTensorCompute, captureDiagnostic(diagnostic)));
            EXPECT_FALSE(loweredTensorCompute);
            EXPECT_TRUE(spirv.empty());
            EXPECT_NE(diagnostic.find("array length"), std::string::npos);
        }
    }
}

TEST(TensorSpirvLowering, RejectsInvalidBoundsValues) {
    const auto input = tensorShader(R"(
%runtime = OpIAdd %uint %one %one
%value = OpTensorReadARM %uint %loaded %coords OutOfBoundsValueARM %one
)");
    for (const bool wrongType : {false, true}) {
        auto module = input;
        uint32_t runtimeValue = 0;
        for (size_t offset = 5; offset < module.size();) {
            const auto count = module[offset] >> 16;
            ASSERT_GT(count, 0u);
            ASSERT_LE(count, module.size() - offset);
            const auto opcode = static_cast<spv::Op>(module[offset] & 0xffff);
            if (opcode == spv::Op::OpIAdd) {
                runtimeValue = module[offset + 2];
            } else if (opcode == spv::Op::OpTensorReadARM) {
                ASSERT_NE(runtimeValue, 0u);
                // Substitute either a coordinate array or a nonconstant scalar.
                module[offset + 6] = wrongType ? module[offset + 4] : runtimeValue;
            }
            offset += count;
        }
        bool loweredTensorCompute = true;
        std::string diagnostic;
        EXPECT_FALSE(lowerTensorSpirv(module, loweredTensorCompute, captureDiagnostic(diagnostic)));
        EXPECT_FALSE(loweredTensorCompute);
        EXPECT_TRUE(module.empty());
        // Debug validation can diagnose malformed input before the lowering's own checks.
        EXPECT_FALSE(diagnostic.empty());
    }
}

TEST(TensorSpirvLowering, RejectsMalformedRankOperands) {
    const auto valid = tensorShader();
    size_t tensorOffset = 0;
    uint32_t loadedTensor = 0;
    for (size_t offset = 5; offset < valid.size(); offset += valid[offset] >> 16) {
        const auto opcode = static_cast<spv::Op>(valid[offset] & 0xffff);
        if (opcode == spv::Op::OpTypeTensorARM) {
            tensorOffset = offset;
        } else if (opcode == spv::Op::OpLoad) {
            loadedTensor = valid[offset + 2];
        }
    }
    ASSERT_NE(tensorOffset, 0u);
    ASSERT_NE(loadedTensor, 0u);
    for (const auto &[rank, reason] : std::vector<std::pair<uint32_t, std::string>>{
             {valid[3], "Undefined TensorARM operand"}, {loadedTensor, "Expected an integer TensorARM operand"}}) {
        SCOPED_TRACE(reason);
        auto malformed = valid;
        malformed[3] = std::max(malformed[3], rank + 1);
        malformed[tensorOffset + 3] = rank;
        bool loweredTensorCompute = true;
        std::string diagnostic;
        EXPECT_FALSE(lowerTensorSpirv(malformed, loweredTensorCompute, captureDiagnostic(diagnostic)));
        EXPECT_FALSE(loweredTensorCompute);
        EXPECT_TRUE(malformed.empty());
        // Debug validation can diagnose malformed input before the lowering's own checks.
        EXPECT_FALSE(diagnostic.empty());
    }
}

TEST(TensorSpirvLowering, PreservesDescriptorLayoutAndUsesWideByteOffsets) {
    auto spirv = tensorShader(R"(
%value = OpTensorReadARM %uint %loaded %coords
OpTensorWriteARM %loaded %coords %value
)",
                              6);
    ASSERT_NO_FATAL_FAILURE(expectLowered(spirv));
    std::map<uint32_t, std::map<uint32_t, uint32_t>> memberOffsets;
    std::map<uint32_t, uint32_t> arrayStrides;
    uint32_t wideType = 0;
    uint32_t metadataArray = 0;
    size_t multiplies = 0;
    for (size_t offset = 5; offset < spirv.size(); offset += spirv[offset] >> 16) {
        const auto *words = spirv.data() + offset;
        const auto opcode = static_cast<spv::Op>(words[0] & 0xffff);
        if (opcode == spv::OpTypeInt && words[2] == 64 && words[3] == 0) {
            wideType = words[1];
        } else if (opcode == spv::OpMemberDecorate && words[3] == spv::DecorationOffset) {
            memberOffsets[words[1]][words[2]] = words[4];
        } else if (opcode == spv::OpTypeArray && words[2] == wideType) {
            metadataArray = words[1];
        } else if (opcode == spv::OpDecorate && words[2] == spv::DecorationArrayStride) {
            arrayStrides[words[1]] = words[3];
        } else if (opcode == spv::OpIMul || opcode == spv::OpIAdd) {
            EXPECT_NE(wideType, 0u);
            EXPECT_EQ(words[1], wideType);
            multiplies += opcode == spv::OpIMul;
        }
    }
    EXPECT_NE(metadataArray, 0u);
    EXPECT_EQ(arrayStrides[metadataArray], 16u);
    EXPECT_EQ(multiplies, 12u); // Six strides per access.
    const std::map<uint32_t, uint32_t> descriptorOffsets{{0, 0}, {1, 16}, {2, 112}};
    EXPECT_TRUE(std::any_of(memberOffsets.begin(), memberOffsets.end(),
                            [&](const auto &entry) { return entry.second == descriptorOffsets; }));
}

TEST(TensorSpirvLowering, RejectsMalformedBinaries) {
    const auto valid = assemble(plainShader);
    std::vector<std::vector<uint32_t>> malformed{{}, {valid.begin(), valid.begin() + 4}};
    auto wrongMagic = valid;
    wrongMagic[0] = 0;
    malformed.push_back(wrongMagic);
    auto zeroWordCount = valid;
    zeroWordCount[5] &= 0xffff;
    malformed.push_back(zeroWordCount);
    auto truncatedInstruction = valid;
    truncatedInstruction.back() = (2u << 16) | (truncatedInstruction.back() & 0xffff);
    malformed.push_back(truncatedInstruction);
    auto invalidOpcode = valid;
    invalidOpcode.back() = (1u << 16) | 0xffff;
    malformed.push_back(invalidOpcode);
    auto malformedTensor = tensorShader();
    malformedTensor.push_back(0);
    malformed.push_back(malformedTensor);
    auto missingMemoryModel = tensorShader();
    for (size_t offset = 5; offset < missingMemoryModel.size(); offset += missingMemoryModel[offset] >> 16) {
        if ((missingMemoryModel[offset] & 0xffff) == static_cast<uint32_t>(spv::OpMemoryModel)) {
            const auto instruction = missingMemoryModel.begin() + static_cast<std::ptrdiff_t>(offset);
            missingMemoryModel.erase(instruction, instruction + 3);
            break;
        }
    }
    malformed.push_back(missingMemoryModel);
    for (const auto &input : malformed) {
        auto output = input;
        bool loweredTensorCompute = true;
        std::string diagnostic;
        EXPECT_FALSE(lowerTensorSpirv(output, loweredTensorCompute, captureDiagnostic(diagnostic)));
        EXPECT_FALSE(loweredTensorCompute);
        EXPECT_TRUE(output.empty());
        EXPECT_FALSE(diagnostic.empty());
        EXPECT_EQ(diagnostic.find("Unsupported TensorARM"), std::string::npos);
    }
}

} // namespace
} // namespace mlsdk::el::tests
