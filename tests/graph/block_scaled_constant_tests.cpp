/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compute_graph_op.hpp"
#include "graph_pass_ext_inst.hpp"
#include "mlel/pipeline.hpp"
#include "mlel/utils.hpp"
#include "tensor.hpp"

#include "source/opt/build_module.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace mlsdk::el::compute {
namespace {

TEST(GraphConstants, MissingLookupDoesNotInsertAConstant) {
    utilities::GraphConstants constants;
    EXPECT_THROW(static_cast<void>(constants[1]), std::out_of_range);
    EXPECT_TRUE(constants.getGraphPipelineConstants().empty());
}

#ifdef VK_ARM_tensors2
class BlockScaledConstants : public testing::Test {
  protected:
    std::shared_ptr<vk::detail::DispatchLoaderDynamic> loader = std::make_shared<vk::detail::DispatchLoaderDynamic>();
    std::array<std::array<uint8_t, 256>, 2> memory{};
    std::array<VkDeviceMemory, 2> bindings{};
    size_t allocationCount = 0;
    testing::MockFunction<void(VkTensorARM)> createdTensor;
    testing::MockFunction<void(VkTensorARM)> destroyedTensor;
    testing::MockFunction<void(VkDeviceMemory)> freedMemory;

    static BlockScaledConstants &state(VkDevice device) { return *reinterpret_cast<BlockScaledConstants *>(device); }

    static void VKAPI_CALL properties(VkPhysicalDevice, VkPhysicalDeviceProperties *properties) { *properties = {}; }
    static void VKAPI_CALL features(VkPhysicalDevice, VkPhysicalDeviceFeatures2 *features) {
        auto *addressFeatures = static_cast<VkPhysicalDeviceBufferDeviceAddressFeatures *>(features->pNext);
        addressFeatures->bufferDeviceAddress = VK_TRUE;
    }
    static void VKAPI_CALL queues(VkPhysicalDevice, uint32_t *count, VkQueueFamilyProperties *properties) {
        if (properties) {
            properties[0] = {};
            properties[0].queueFlags = VK_QUEUE_COMPUTE_BIT;
        }
        *count = 1;
    }
    static void VKAPI_CALL memoryProperties(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *properties) {
        *properties = {};
        properties->memoryTypeCount = 1;
        properties->memoryTypes[0].propertyFlags =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        properties->memoryHeapCount = 1;
        properties->memoryHeaps[0].size = 4096;
    }
    static VkResult VKAPI_CALL createTensor(VkDevice device, const VkTensorCreateInfoARM *info,
                                            const VkAllocationCallbacks *, VkTensorARM *tensor) {
        if (info->pDescription || !info->pNext) {
            return VK_ERROR_UNKNOWN;
        }
        const auto *scaled = static_cast<const VkBlockScaledTensorDescriptionARM *>(info->pNext);
        EXPECT_EQ(scaled->sType, VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM);
        EXPECT_EQ(scaled->planeCount, 2u);
        EXPECT_EQ(scaled->pPlaneTypes[0], VK_TENSOR_PLANE_VALUES_ARM);
        EXPECT_EQ(scaled->pPlaneTypes[1], VK_TENSOR_PLANE_SCALES_ARM);
        EXPECT_EQ(scaled->pPlaneDescriptions[0].pDimensions[1], 32);
        EXPECT_EQ(scaled->pPlaneDescriptions[1].pDimensions[1], 1);
        EXPECT_EQ(scaled->pPlaneDescriptions[1].format, VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM);
        *tensor = reinterpret_cast<VkTensorARM>(device);
        state(device).createdTensor.Call(*tensor);
        return VK_SUCCESS;
    }
    static void VKAPI_CALL destroyTensor(VkDevice device, VkTensorARM tensor, const VkAllocationCallbacks *) {
        state(device).destroyedTensor.Call(tensor);
    }
    static VkResult VKAPI_CALL createView(VkDevice, const VkTensorViewCreateInfoARM *info,
                                          const VkAllocationCallbacks *, VkTensorViewARM *view) {
        *view = reinterpret_cast<VkTensorViewARM>(info->tensor);
        return VK_SUCCESS;
    }
    static void VKAPI_CALL destroyView(VkDevice, VkTensorViewARM, const VkAllocationCallbacks *) {}
    static void VKAPI_CALL memoryRequirements(VkDevice, const VkTensorMemoryRequirementsInfoARM *info,
                                              VkMemoryRequirements2 *requirements) {
        const auto *plane = static_cast<const VkTensorPlaneInfoARM *>(info->pNext);
        ASSERT_NE(plane, nullptr);
        EXPECT_EQ(plane->sType, VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM);
        EXPECT_LT(plane->planeIndex, 2u);
        // Device allocation padding must not change the source offset of the scales.
        requirements->memoryRequirements = {256, 64, 1};
    }
    static VkResult VKAPI_CALL allocate(VkDevice device, const VkMemoryAllocateInfo *info,
                                        const VkAllocationCallbacks *, VkDeviceMemory *memory) {
        auto &self = state(device);
        if (self.allocationCount == self.memory.size() || info->allocationSize > self.memory[0].size()) {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        *memory = reinterpret_cast<VkDeviceMemory>(self.memory[self.allocationCount++].data());
        return VK_SUCCESS;
    }
    static void VKAPI_CALL free(VkDevice device, VkDeviceMemory allocation, const VkAllocationCallbacks *) {
        state(device).freedMemory.Call(allocation);
    }
    static VkResult VKAPI_CALL map(VkDevice, VkDeviceMemory memory, VkDeviceSize, VkDeviceSize, VkMemoryMapFlags,
                                   void **data) {
        *data = reinterpret_cast<void *>(memory);
        return VK_SUCCESS;
    }
    static void VKAPI_CALL unmap(VkDevice, VkDeviceMemory) {}
    static VkResult VKAPI_CALL bind(VkDevice device, uint32_t count, const VkBindTensorMemoryInfoARM *infos) {
        if (count != 1) {
            return VK_ERROR_UNKNOWN;
        }
        const auto *plane = static_cast<const VkTensorPlaneInfoARM *>(infos[0].pNext);
        if (!plane || plane->planeIndex >= 2) {
            return VK_ERROR_UNKNOWN;
        }
        EXPECT_EQ(plane->sType, VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM);
        EXPECT_EQ(infos[0].memoryOffset, 0u);
        state(device).bindings[plane->planeIndex] = infos[0].memory;
        return VK_SUCCESS;
    }

    void SetUp() override {
        loader->vkGetPhysicalDeviceFeatures2 = features;
        loader->vkGetPhysicalDeviceProperties = properties;
        loader->vkGetPhysicalDeviceQueueFamilyProperties = queues;
        loader->vkGetPhysicalDeviceMemoryProperties = memoryProperties;
        loader->vkCreateTensorARM = createTensor;
        loader->vkDestroyTensorARM = destroyTensor;
        loader->vkCreateTensorViewARM = createView;
        loader->vkDestroyTensorViewARM = destroyView;
        loader->vkGetTensorMemoryRequirementsARM = memoryRequirements;
        loader->vkAllocateMemory = allocate;
        loader->vkFreeMemory = free;
        loader->vkMapMemory = map;
        loader->vkUnmapMemory = unmap;
        loader->vkBindTensorMemoryARM = bind;
    }
};

TEST_F(BlockScaledConstants, InitializesBothPlanesFromOnePayload) {
    const std::array<int64_t, 2> valueShape{2, 32};
    const std::array<int64_t, 2> scaleShape{2, 1};
    const std::array planeTypes{VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
    for (const auto &[format, valueRowStride, scaleRowStride] :
         {std::tuple{VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 0, 0},
          std::tuple{VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM, 0, 0},
          std::tuple{VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM, 0, 0},
          std::tuple{VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM, 64, 0},
          std::tuple{VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM, 0, 2},
          std::tuple{VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM, 0, 0},
          std::tuple{VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM, 48, 0},
          std::tuple{VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM, 0, 2},
          std::tuple{VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 64, 0},
          std::tuple{VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 0, 2}}) {
        SCOPED_TRACE(format);
        SCOPED_TRACE(valueRowStride);
        SCOPED_TRACE(scaleRowStride);
        for (auto &allocation : memory) {
            allocation.fill(0);
        }
        bindings.fill(VK_NULL_HANDLE);
        allocationCount = 0;

        const auto tensorHandle = reinterpret_cast<VkTensorARM>(this);
        const auto valueMemory = reinterpret_cast<VkDeviceMemory>(memory[0].data());
        const auto scaleMemory = reinterpret_cast<VkDeviceMemory>(memory[1].data());
        EXPECT_CALL(createdTensor, Call(tensorHandle)).Times(1);
        EXPECT_CALL(destroyedTensor, Call(tensorHandle)).Times(1);
        EXPECT_CALL(freedMemory, Call(valueMemory)).Times(1);
        EXPECT_CALL(freedMemory, Call(scaleMemory)).Times(1);

        const auto storage = utils::getFormatStorageBlock(format);
        const int64_t bytesPerScale = 32 / storage.elementCount * storage.byteSize;
        const std::array<int64_t, 2> valueStrides{valueRowStride, storage.byteSize};
        const std::array<int64_t, 2> scaleStrides{scaleRowStride, 1};
        const auto scaleStride = static_cast<size_t>(
            scaleRowStride ? scaleRowStride : (valueRowStride ? valueRowStride / bytesPerScale : 1));
        const auto valueSize = 2 * static_cast<size_t>(bytesPerScale) * scaleStride;
        std::vector<uint8_t> payload(valueSize + 2 * scaleStride);
        std::fill_n(payload.begin(), valueSize, 0x38);
        // Signed extrema and unit values must survive storage verbatim.
        if (format == VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM) {
            for (size_t i = 0; i < valueSize; ++i) {
                payload[i] = std::array<uint8_t, 4>{0x00, 0x40, 0x7f, 0x80}[i % 4];
            }
        }
        payload[valueSize] = 0x7f;
        payload[valueSize + scaleStride] = 0x80;
        const std::array<VkTensorDescriptionARM, 2> planes{{
            {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM, format, 2,
             valueShape.data(), valueRowStride ? valueStrides.data() : nullptr, VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM},
            {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
             VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, 2, scaleShape.data(),
             scaleRowStride ? scaleStrides.data() : nullptr, VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM},
        }};
        const VkBlockScaledTensorDescriptionARM description{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                            nullptr,
                                                            VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                            2,
                                                            planeTypes.data(),
                                                            planes.data()};
        {
            graph_op::GraphPipeline pipeline(loader, reinterpret_cast<VkPhysicalDevice>(this),
                                             reinterpret_cast<VkDevice>(this), nullptr);
            const VkDataGraphPipelineConstantARM constant{VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CONSTANT_ARM,
                                                          &description, 17, payload.data()};
            pipeline.makeConstTensor(constant);
            const auto descriptor = pipeline.getConstTensor(17);
            EXPECT_EQ(descriptor->getFormat(), format);
            EXPECT_EQ(descriptor->getDimensions(), (std::vector<int64_t>{2, 32}));
            ASSERT_TRUE(descriptor->getBlockScaling());
            EXPECT_EQ(descriptor->getBlockScaling()->blockShape, (std::vector<uint32_t>{32}));
            EXPECT_EQ(descriptor->getBlockScaling()->scaleFormat, planes[1].format);
            ASSERT_EQ(allocationCount, 2u);
            EXPECT_EQ(bindings[0], valueMemory);
            EXPECT_EQ(bindings[1], scaleMemory);
            EXPECT_TRUE(std::equal(payload.data(), payload.data() + valueSize, memory[0].begin()));
            EXPECT_EQ(memory[0][valueSize], 0);
            EXPECT_EQ(memory[1][0], payload[valueSize]);
            EXPECT_EQ(memory[1][scaleStride], payload[valueSize + scaleStride]);
            EXPECT_EQ(memory[1][2 * scaleStride], 0);
        }
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&createdTensor));
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&destroyedTensor));
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&freedMemory));
    }
}

TEST_F(BlockScaledConstants, RejectsInvalidScaledConstantMetadata) {
    EXPECT_CALL(createdTensor, Call(testing::_)).Times(0);
    EXPECT_CALL(destroyedTensor, Call(testing::_)).Times(0);
    EXPECT_CALL(freedMemory, Call(testing::_)).Times(0);

    const std::array<int64_t, 2> valueShape{2, 32};
    const std::array<int64_t, 2> scaleShape{2, 1};
    const std::array planeTypes{VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
    const std::array<VkTensorDescriptionARM, 2> planes{{
        {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
         VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 2, valueShape.data(), nullptr,
         VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM},
        {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
         VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, 2, scaleShape.data(), nullptr,
         VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM},
    }};
    const VkBlockScaledTensorDescriptionARM description{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                        nullptr,
                                                        VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                        2,
                                                        planeTypes.data(),
                                                        planes.data()};
    graph_op::GraphPipeline pipeline(loader, reinterpret_cast<VkPhysicalDevice>(this), reinterpret_cast<VkDevice>(this),
                                     nullptr);
    const uint8_t payload = 0;
    VkDataGraphPipelineConstantARM constant{VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CONSTANT_ARM, &description, 17,
                                            &payload};

    auto unsupportedDescription = description;
    unsupportedDescription.blockScalingScheme = static_cast<VkTensorBlockScalingSchemeARM>(0);
    constant.pNext = &unsupportedDescription;
    EXPECT_THROW(pipeline.makeConstTensor(constant), std::invalid_argument);

    auto unsupportedPlanes = planes;
    unsupportedDescription = description;
    unsupportedDescription.pPlaneDescriptions = unsupportedPlanes.data();
    unsupportedPlanes[1].format = VK_FORMAT_R8_UINT;
    EXPECT_THROW(pipeline.makeConstTensor(constant), std::invalid_argument);
    EXPECT_EQ(allocationCount, 0u);
}

TEST_F(BlockScaledConstants, RejectsConstantThatDisagreesWithSpirvType) {
    const std::string spirv = R"(
OpCapability Shader
OpCapability GraphARM
OpCapability TensorsARM
OpCapability TensorsBlockScaledARM
OpCapability Float8EXT
OpCapability Float8UnsignedE8M0EXT
OpExtension "SPV_ARM_graph"
OpExtension "SPV_ARM_tensors"
OpExtension "SPV_ARM_tensors_block_scaled"
OpExtension "SPV_EXT_float8"
OpExtension "SPV_EXT_ocp_microscaling_types"
OpMemoryModel Logical GLSL450
%1 = OpTypeFloat 8 Float8E5M2EXT
%2 = OpTypeFloat 8 Float8UnsignedE8M0EXT
%3 = OpTypeInt 32 0
%4 = OpConstant %3 1
%5 = OpConstant %3 32
%6 = OpTypeArray %3 %4
%7 = OpConstantComposite %6 %5
%8 = OpTypeTensorScaledBlockARM %1 %2 %7
%9 = OpConstant %3 64
%10 = OpConstantComposite %6 %9
%11 = OpTypeTensorARM %8 %4 %10
%12 = OpGraphConstantARM %11 17
%13 = OpConstant %3 0
%14 = OpTypeGraphARM 0 %11
%16 = OpTypePointer UniformConstant %11
%17 = OpVariable %16 UniformConstant
OpGraphEntryPointARM %15 "main" %17
%15 = OpGraphARM %14
OpGraphSetOutputARM %12 %13
OpGraphEndARM
)";
    auto ir = spvtools::BuildModule(
        SPV_ENV_UNIVERSAL_1_6,
        [](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
            ADD_FAILURE() << message;
        },
        spirv, SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS);
    ASSERT_NE(ir, nullptr);

    const std::array<int64_t, 2> valueShape{2, 32};
    const std::array<int64_t, 2> scaleShape{2, 1};
    const std::array planeTypes{VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
    const std::array<VkTensorDescriptionARM, 2> planes{{
        {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
         VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 2, valueShape.data(), nullptr,
         VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM},
        {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
         VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, 2, scaleShape.data(), nullptr,
         VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM},
    }};
    const VkBlockScaledTensorDescriptionARM description{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                        nullptr,
                                                        VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                        2,
                                                        planeTypes.data(),
                                                        planes.data()};
    const std::array<uint8_t, 66> payload{};
    const VkDataGraphPipelineConstantARM constant{VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CONSTANT_ARM, &description, 17,
                                                  payload.data()};
    const auto tensorHandle = reinterpret_cast<VkTensorARM>(this);
    EXPECT_CALL(createdTensor, Call(tensorHandle)).Times(1);
    EXPECT_CALL(destroyedTensor, Call(tensorHandle)).Times(1);
    EXPECT_CALL(freedMemory, Call(reinterpret_cast<VkDeviceMemory>(memory[0].data()))).Times(1);
    EXPECT_CALL(freedMemory, Call(reinterpret_cast<VkDeviceMemory>(memory[1].data()))).Times(1);

    graph_op::GraphPipeline pipeline(loader, reinterpret_cast<VkPhysicalDevice>(this), reinterpret_cast<VkDevice>(this),
                                     nullptr);
    pipeline.makeConstTensor(constant);

    VkResult failureResult = VK_SUCCESS;
    spvtools::opt::GraphPassExtInst pass(pipeline, {}, failureResult);
    EXPECT_EQ(pass.Run(ir.get()), spvtools::opt::Pass::Status::Failure);
    EXPECT_EQ(failureResult, VK_ERROR_UNKNOWN);
}
#endif

} // namespace
} // namespace mlsdk::el::compute
