/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "interval_memory_planner.hpp"
#include "memory_planner.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <limits>
#include <tuple>

#ifdef VK_ARM_tensors2
namespace mlsdk::el::compute {
namespace {
using namespace graph_op;

struct Binding {
    VkTensorARM tensor;
    uint32_t plane;
    VkDeviceMemory memory;
    VkDeviceSize offset;
};

class ScaledSessionMemory : public testing::TestWithParam<int> {
  protected:
    inline static std::vector<Binding> bindings;
    inline static uint32_t scaleMemoryTypes = 6;
    inline static VkDeviceSize valueMemorySize = 65;
    inline static VkDeviceSize scaleMemorySize = 17;
    inline static uint32_t destroyed = 0;
    inline static uint32_t memoryQueries = 0;
    inline static uintptr_t nextHandle = 1;
    std::shared_ptr<vk::detail::DispatchLoaderDynamic> loader;
    std::shared_ptr<GraphPipeline> graph;

    static void checkScaled(const VkTensorCreateInfoARM *info) {
        ASSERT_NE(info->pNext, nullptr);
        EXPECT_EQ(info->pDescription, nullptr);
        const auto *scaled = static_cast<const VkBlockScaledTensorDescriptionARM *>(info->pNext);
        ASSERT_EQ(scaled->planeCount, 2u);
        EXPECT_EQ(scaled->pPlaneTypes[0], VK_TENSOR_PLANE_VALUES_ARM);
        EXPECT_EQ(scaled->pPlaneTypes[1], VK_TENSOR_PLANE_SCALES_ARM);
        EXPECT_EQ(scaled->pPlaneDescriptions[0].pDimensions[0], 64);
        EXPECT_EQ(scaled->pPlaneDescriptions[1].pDimensions[0], 2);
        EXPECT_EQ(scaled->pPlaneDescriptions[0].pStrides[0], 1);
        ASSERT_NE(scaled->pPlaneDescriptions[1].pStrides, nullptr);
        EXPECT_EQ(scaled->pPlaneDescriptions[1].pStrides[0], 1);
        for (uint32_t i = 0; i < scaled->planeCount; ++i) {
            EXPECT_EQ(scaled->pPlaneDescriptions[i].usage,
                      VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM);
        }
    }

    void SetUp() override {
        bindings.clear();
        scaleMemoryTypes = 6;
        valueMemorySize = 65;
        scaleMemorySize = 17;
        destroyed = 0;
        memoryQueries = 0;
        loader = std::make_shared<vk::detail::DispatchLoaderDynamic>();
        loader->vkGetPhysicalDeviceFeatures2 = [](VkPhysicalDevice, VkPhysicalDeviceFeatures2 *features) {
            auto *addressFeatures = static_cast<VkPhysicalDeviceBufferDeviceAddressFeatures *>(features->pNext);
            addressFeatures->bufferDeviceAddress = VK_TRUE;
        };
        loader->vkGetPhysicalDeviceProperties = [](VkPhysicalDevice, VkPhysicalDeviceProperties *properties) {
            *properties = {};
        };
        loader->vkGetDeviceTensorMemoryRequirementsARM = [](VkDevice, const VkDeviceTensorMemoryRequirementsARM *query,
                                                            VkMemoryRequirements2 *result) {
            ++memoryQueries;
            if (!query->pCreateInfo->pNext) {
                EXPECT_EQ(query->pNext, nullptr);
                result->memoryRequirements = {64, 16, 3};
                return;
            }
            checkScaled(query->pCreateInfo);
            const auto *plane = static_cast<const VkTensorPlaneInfoARM *>(query->pNext);
            EXPECT_NE(plane, nullptr);
            result->memoryRequirements = plane && plane->planeIndex == 1
                                             ? VkMemoryRequirements{scaleMemorySize, 64, scaleMemoryTypes}
                                             : VkMemoryRequirements{valueMemorySize, 16, 3};
        };
        loader->vkBindTensorMemoryARM = [](VkDevice, uint32_t count, const VkBindTensorMemoryInfoARM *infos) {
            for (uint32_t i = 0; i < count; ++i) {
                const auto *plane = static_cast<const VkTensorPlaneInfoARM *>(infos[i].pNext);
                bindings.push_back(
                    {infos[i].tensor, plane ? plane->planeIndex : 0, infos[i].memory, infos[i].memoryOffset});
            }
            return VK_SUCCESS;
        };
        loader->vkGetPhysicalDeviceQueueFamilyProperties = [](VkPhysicalDevice, uint32_t *count,
                                                              VkQueueFamilyProperties *properties) {
            *count = 1;
            if (properties) {
                *properties = {};
                properties->queueFlags = VK_QUEUE_COMPUTE_BIT;
            }
        };
        loader->vkCreateTensorARM = [](VkDevice, const VkTensorCreateInfoARM *info, const VkAllocationCallbacks *,
                                       VkTensorARM *tensor) {
            if (info->pNext) {
                checkScaled(info);
            }
            *tensor = reinterpret_cast<VkTensorARM>(nextHandle++);
            return VK_SUCCESS;
        };
        loader->vkCreateTensorViewARM = [](VkDevice, const VkTensorViewCreateInfoARM *, const VkAllocationCallbacks *,
                                           VkTensorViewARM *view) {
            *view = VK_NULL_HANDLE;
            return VK_SUCCESS;
        };
        loader->vkDestroyTensorARM = [](VkDevice, VkTensorARM, const VkAllocationCallbacks *) { ++destroyed; };
        loader->vkFreeDescriptorSets = [](VkDevice, VkDescriptorPool, uint32_t, const VkDescriptorSet *) {
            return VK_SUCCESS;
        };
        loader->vkDestroyDescriptorPool = [](VkDevice, VkDescriptorPool, const VkAllocationCallbacks *) {};
        // Construct real graph operations and descriptor maps; Vulkan compilation is mocked.
        loader->vkCreateDescriptorSetLayout = [](VkDevice, const VkDescriptorSetLayoutCreateInfo *,
                                                 const VkAllocationCallbacks *, VkDescriptorSetLayout *layout) {
            *layout = reinterpret_cast<VkDescriptorSetLayout>(nextHandle++);
            return VK_SUCCESS;
        };
        loader->vkDestroyDescriptorSetLayout = [](VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks *) {};
        loader->vkCreatePipelineLayout = [](VkDevice, const VkPipelineLayoutCreateInfo *, const VkAllocationCallbacks *,
                                            VkPipelineLayout *layout) {
            *layout = reinterpret_cast<VkPipelineLayout>(nextHandle++);
            return VK_SUCCESS;
        };
        loader->vkDestroyPipelineLayout = [](VkDevice, VkPipelineLayout, const VkAllocationCallbacks *) {};
        loader->vkCreateShaderModule = [](VkDevice, const VkShaderModuleCreateInfo *, const VkAllocationCallbacks *,
                                          VkShaderModule *module) {
            *module = reinterpret_cast<VkShaderModule>(nextHandle++);
            return VK_SUCCESS;
        };
        loader->vkDestroyShaderModule = [](VkDevice, VkShaderModule, const VkAllocationCallbacks *) {};
        loader->vkCreateComputePipelines = [](VkDevice, VkPipelineCache, uint32_t count,
                                              const VkComputePipelineCreateInfo *, const VkAllocationCallbacks *,
                                              VkPipeline *pipelines) {
            for (uint32_t i = 0; i < count; ++i) {
                pipelines[i] = reinterpret_cast<VkPipeline>(nextHandle++);
            }
            return VK_SUCCESS;
        };
        loader->vkDestroyPipeline = [](VkDevice, VkPipeline, const VkAllocationCallbacks *) {};
        graph = std::make_shared<GraphPipeline>(loader, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                                std::make_shared<PipelineCache>(nullptr, 0, VK_NULL_HANDLE));
    }

    std::shared_ptr<TensorDescriptor> scaledTensor(VkFormat format = VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM) {
        auto tensor = graph->makeTensor(format, {64}, {1});
        tensor->setBlockScaling({VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, {32}});
        return tensor;
    }

    std::unique_ptr<MemoryPlanner> planner() {
        switch (GetParam()) {
        case 0:
            return std::make_unique<LinearMemoryPlanner>(graph);
        case 1:
            return std::make_unique<BestFitMemoryPlanner>(graph);
        default:
            return std::make_unique<IntervalMemoryPlanner>(graph);
        }
    }
};

TEST_P(ScaledSessionMemory, RejectsScaledTensorWithoutBufferDeviceAddress) {
    loader->vkGetPhysicalDeviceFeatures2 = [](VkPhysicalDevice, VkPhysicalDeviceFeatures2 *features) {
        auto *addressFeatures = static_cast<VkPhysicalDeviceBufferDeviceAddressFeatures *>(features->pNext);
        addressFeatures->bufferDeviceAddress = VK_FALSE;
    };
    auto tensor = graph->makeTensor(VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, {64}, {1});
    EXPECT_THROW(tensor->setBlockScaling({VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, {32}}),
                 std::invalid_argument);
    EXPECT_FALSE(tensor->getBlockScaling().has_value());
}

TEST_P(ScaledSessionMemory, ReservesAndBindsBothPlanesWithOwnedDescriptions) {
    auto first = scaledTensor();
    auto second = scaledTensor(VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM);
    auto ordinary = graph->makeTensor(VK_FORMAT_R8_UINT, {64});
    for (const auto &descriptor : {first, second, ordinary}) {
        graph->makeInput(descriptor);
        graph->makeOutput(descriptor);
    }
    auto allocation = planner();
    const auto requirements = allocation->getGraphPipelineSessionMemoryRequirements();
    EXPECT_EQ(requirements.alignment, 64u);
    EXPECT_EQ(requirements.memoryTypeBits, 2u);
    EXPECT_GE(requirements.size, 2u * 145u + 64u);

    auto firstTensor = TensorDescriptor::makeTensor(first);
    const auto firstHandle = firstTensor->getVkTensorARM();
    std::weak_ptr<Tensor> lifetime = firstTensor;
    ComputeDescriptorSetMap sets;
    sets[{VK_NULL_HANDLE, 0}] = std::make_shared<ComputeDescriptorSet>(
        loader, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        std::vector<DescriptorSetTensorBinding>{{0, 0, first, firstTensor},
                                                {1, 0, second, TensorDescriptor::makeTensor(second)},
                                                {2, 0, ordinary, TensorDescriptor::makeTensor(ordinary)},
                                                {3, 0, first, firstTensor}});
    firstTensor.reset();
    first.reset();
    second.reset();
    ordinary.reset();
    graph.reset();
    EXPECT_FALSE(lifetime.expired());

    const auto memory = reinterpret_cast<VkDeviceMemory>(uintptr_t{100});
    constexpr VkDeviceSize base = 256;
    allocation->bindGraphPipelineSessionMemory(memory, base, sets);
    ASSERT_EQ(bindings.size(), 5u); // A tensor referenced twice is bound only once per plane.
    std::vector<std::pair<VkDeviceSize, VkDeviceSize>> ranges;
    for (const auto &binding : bindings) {
        EXPECT_EQ(binding.memory, memory);
        EXPECT_GE(binding.offset, base);
        const bool scaled = binding.tensor == firstHandle || binding.tensor == bindings[2].tensor;
        const auto size = scaled ? (binding.plane == 0 ? 65u : 17u) : 64u;
        EXPECT_EQ(binding.offset % (binding.plane == 0 ? 16u : 64u), 0u);
        EXPECT_LE(binding.offset + size, base + requirements.size);
        ranges.emplace_back(binding.offset, binding.offset + size);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        EXPECT_LE(ranges[i - 1].second, ranges[i].first);
    }
    EXPECT_EQ(bindings[1].offset - bindings[0].offset, 128u);
    allocation.reset();
    EXPECT_FALSE(lifetime.expired());
    sets.clear();
    EXPECT_TRUE(lifetime.expired());
    EXPECT_EQ(destroyed, 3u); // Only the three session tensors were created.
}

TEST_P(ScaledSessionMemory, RejectsAllocationOverflow) {
    // Rounding the values size to the scale alignment would wrap to zero.
    valueMemorySize = std::numeric_limits<VkDeviceSize>::max() - 31;
    EXPECT_THROW(scaledTensor()->getMemoryRequirements(), std::runtime_error);

    // The aligned offset fits, but adding the scale plane does not.
    valueMemorySize = std::numeric_limits<VkDeviceSize>::max() - 63;
    scaleMemorySize = 65;
    EXPECT_THROW(scaledTensor()->getMemoryRequirements(), std::runtime_error);
}

TEST_P(ScaledSessionMemory, RejectsBindingOffsetOverflowBeforeBindingEitherPlane) {
    const auto tensor = TensorDescriptor::makeTensor(scaledTensor());
    const auto base = std::numeric_limits<VkDeviceSize>::max() - 63;
    EXPECT_THROW(tensor->bindTensorMemory(VK_NULL_HANDLE, base), std::invalid_argument);
    EXPECT_TRUE(bindings.empty());
}

TEST_P(ScaledSessionMemory, RejectsPlanesWithoutCommonMemoryType) {
    scaledTensor();
    scaleMemoryTypes = 4;
    EXPECT_THROW(planner(), std::runtime_error);
    EXPECT_EQ(destroyed, 0u); // Device queries do not create temporary tensors.
}

TEST_P(ScaledSessionMemory, OrdinaryTensorUsesOnePlaneWithoutCreatingAQueryTensor) {
    auto descriptor = graph->makeTensor(VK_FORMAT_R32_SFLOAT, {16});
    const auto requirements = descriptor->getMemoryRequirements();
    EXPECT_EQ(requirements.size, 64u);
    EXPECT_EQ(requirements.alignment, 16u);
    EXPECT_EQ(requirements.memoryTypeBits, 3u);
    EXPECT_EQ(descriptor->getPlaneMemoryOffset(0), 0u);
    EXPECT_EQ(destroyed, 0u);

    auto tensor = TensorDescriptor::makeTensor(descriptor);
    EXPECT_EQ(tensor->bindTensorMemory(VK_NULL_HANDLE, 256), requirements.size);
    ASSERT_EQ(bindings.size(), 1u);
    EXPECT_EQ(bindings[0].offset, 256u);
}

TEST_P(ScaledSessionMemory, FailedLayoutCanBeRetriedAndSuccessfulLayoutIsCached) {
    auto descriptor = scaledTensor();
    scaleMemoryTypes = 4;
    EXPECT_THROW(descriptor->getPlaneMemoryOffset(0), std::runtime_error);
    EXPECT_EQ(destroyed, 0u);

    scaleMemoryTypes = 6;
    const auto requirements = descriptor->getMemoryRequirements();
    EXPECT_EQ(requirements.size, 145u);
    EXPECT_EQ(requirements.alignment, 64u);
    EXPECT_EQ(requirements.memoryTypeBits, 2u);
    EXPECT_EQ(destroyed, 0u);

    EXPECT_EQ(descriptor->getPlaneMemoryOffset(0), 0u);
    EXPECT_EQ(descriptor->getPlaneMemoryOffset(1), 128u);
    EXPECT_EQ(memoryQueries, 4u); // Two failed plane queries, then two successful ones.
    // Neither repeated queries nor binding may rebuild an already published layout.
    scaleMemoryTypes = 4;
    EXPECT_EQ(descriptor->getMemoryRequirementsSize(), requirements.size);
    auto tensor = TensorDescriptor::makeTensor(descriptor);
    EXPECT_EQ(tensor->bindTensorMemory(VK_NULL_HANDLE, 256), requirements.size);
    EXPECT_EQ(destroyed, 0u);
    EXPECT_EQ(memoryQueries, 4u);
    ASSERT_EQ(bindings.size(), 2u);
    EXPECT_EQ(bindings[0].offset, 256u);
    EXPECT_EQ(bindings[1].offset, 384u);
}

TEST_P(ScaledSessionMemory, RejectsBlockScaledToBlockScaledCast) {
    const auto input = scaledTensor();
    graph->makeInput(input);
    for (const auto format :
         {VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM}) {
        const auto output = scaledTensor(format);
        EXPECT_THROW(graph->makeCast(input, output, "CAST"), std::invalid_argument);
    }
}

TEST_P(ScaledSessionMemory, ReusesBothPlanesOnlyAfterLastConsumer) {
    const auto external = [&] {
        auto tensor = std::make_shared<TensorDescriptor>(loader, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                                         VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM,
                                                         std::vector<int64_t>{64}, std::vector<int64_t>{1});
        tensor->setBlockScaling({VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, {32}});
        return tensor;
    };
    // A -> B -> C. A and B overlap at B's producer; A and C do not overlap.
    const auto input = external();
    const auto output = external();
    const std::vector<std::shared_ptr<TensorDescriptor>> tensors{scaledTensor(), scaledTensor(), scaledTensor()};
    graph->makeInput(input);
    graph->makeReshape(input, tensors[0], "IDENTITY");
    graph->makeReshape(tensors[0], tensors[1], "IDENTITY");
    graph->makeReshape(tensors[1], tensors[2], "IDENTITY");
    graph->makeReshape(tensors[2], output, "IDENTITY");
    graph->makeOutput(output);
    auto allocation = planner();
    std::vector<DescriptorSetTensorBinding> tensorBindings;
    for (uint32_t i = 0; i < tensors.size(); ++i) {
        tensorBindings.push_back({i, 0, tensors[i], TensorDescriptor::makeTensor(tensors[i])});
    }
    ComputeDescriptorSetMap sets;
    sets[{VK_NULL_HANDLE, 0}] =
        std::make_shared<ComputeDescriptorSet>(loader, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, tensorBindings);
    constexpr VkDeviceSize base = 256;
    allocation->bindGraphPipelineSessionMemory(reinterpret_cast<VkDeviceMemory>(uintptr_t{100}), base, sets);
    ASSERT_EQ(bindings.size(), 6u);
    EXPECT_GE(bindings[2].offset, bindings[0].offset + 145);
    if (GetParam() == 0) {
        EXPECT_GE(bindings[4].offset, bindings[2].offset + 145);
    } else {
        EXPECT_EQ(bindings[0].offset, bindings[4].offset);
        EXPECT_EQ(bindings[1].offset, bindings[5].offset);
        EXPECT_EQ(allocation->getGraphPipelineSessionMemoryRequirements().size, 384u);
    }
    for (size_t i = 0; i < bindings.size(); i += 2) {
        EXPECT_EQ(bindings[i + 1].offset - bindings[i].offset, 128u);
        EXPECT_EQ(bindings[i].offset % 64, 0u);
        EXPECT_LE(bindings[i + 1].offset + 17, base + allocation->getGraphPipelineSessionMemoryRequirements().size);
    }
}

TEST_P(ScaledSessionMemory, BranchKeepsBothPlanesAliveUntilFinalConsumer) {
    const auto external = [&] {
        auto tensor = std::make_shared<TensorDescriptor>(loader, VK_NULL_HANDLE, VK_NULL_HANDLE,
                                                         VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM,
                                                         std::vector<int64_t>{64}, std::vector<int64_t>{1});
        tensor->setBlockScaling({VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, {32}});
        return tensor;
    };
    const auto input = external();
    const auto output = external();
    const auto a = scaledTensor();
    const auto b = scaledTensor();
    const auto c = scaledTensor();
    const auto next = scaledTensor();
    const auto last = scaledTensor();
    graph->makeInput(input);
    graph->makeReshape(input, a, "IDENTITY");
    graph->makeReshape(a, b, "IDENTITY");
    graph->makeReshape(b, c, "IDENTITY");
    // A's second consumer is later than C's producer, so C cannot overwrite A.
    const auto lateOutput = external();
    graph->makeReshape(a, lateOutput, "IDENTITY");
    graph->makeOutput(lateOutput);
    graph->makeReshape(c, next, "IDENTITY");
    graph->makeReshape(next, last, "IDENTITY");
    graph->makeReshape(last, output, "IDENTITY");
    graph->makeOutput(output);
    auto allocation = planner();
    std::vector<DescriptorSetTensorBinding> tensorBindings;
    for (const auto &tensor : {a, b, c, next, last}) {
        tensorBindings.push_back(
            {static_cast<uint32_t>(tensorBindings.size()), 0, tensor, TensorDescriptor::makeTensor(tensor)});
    }
    ComputeDescriptorSetMap sets;
    sets[{VK_NULL_HANDLE, 0}] =
        std::make_shared<ComputeDescriptorSet>(loader, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, tensorBindings);
    allocation->bindGraphPipelineSessionMemory(reinterpret_cast<VkDeviceMemory>(uintptr_t{100}), 0, sets);
    ASSERT_EQ(bindings.size(), 10u);
    for (size_t i : {2u, 4u}) {
        EXPECT_TRUE(bindings[i].offset + 145 <= bindings[0].offset || bindings[0].offset + 145 <= bindings[i].offset);
    }
    if (GetParam() == 2) {
        EXPECT_EQ(bindings[0].offset, bindings[8].offset);
        EXPECT_EQ(bindings[1].offset, bindings[9].offset);
    }
}

TEST_P(ScaledSessionMemory, PreservesOrdinaryTensorReuse) {
    const auto input = graph->makeTensor(VK_FORMAT_R32_SFLOAT, {64});
    const auto a = graph->makeTensor(VK_FORMAT_R32_SFLOAT, {64});
    const auto b = graph->makeTensor(VK_FORMAT_R32_SFLOAT, {64});
    const auto c = graph->makeTensor(VK_FORMAT_R32_SFLOAT, {64});
    const auto output = graph->makeTensor(VK_FORMAT_R32_SFLOAT, {64});
    graph->makeInput(input);
    graph->makeCast(input, a, "IDENTITY");
    graph->makeCast(a, b, "IDENTITY");
    graph->makeCast(b, c, "IDENTITY");
    graph->makeCast(c, output, "IDENTITY");
    graph->makeOutput(output);
    auto allocation = planner();
    ComputeDescriptorSetMap sets;
    sets[{VK_NULL_HANDLE, 0}] = std::make_shared<ComputeDescriptorSet>(
        loader, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        std::vector<DescriptorSetTensorBinding>{{0, 0, a, TensorDescriptor::makeTensor(a)},
                                                {1, 0, b, TensorDescriptor::makeTensor(b)},
                                                {2, 0, c, TensorDescriptor::makeTensor(c)}});
    allocation->bindGraphPipelineSessionMemory(reinterpret_cast<VkDeviceMemory>(uintptr_t{100}), 0, sets);
    ASSERT_EQ(bindings.size(), 3u);
    EXPECT_NE(bindings[0].offset, bindings[1].offset);
    if (GetParam() == 0) {
        EXPECT_NE(bindings[0].offset, bindings[2].offset);
    } else {
        EXPECT_EQ(bindings[0].offset, bindings[2].offset);
    }
}

TEST_P(ScaledSessionMemory, ScalingMetadataInvalidatesOrdinaryMemoryLayout) {
    auto descriptor = graph->makeTensor(VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, {64}, {1});
    EXPECT_EQ(descriptor->getMemoryRequirementsSize(), 64u);
    EXPECT_EQ(descriptor->getPlaneMemoryOffset(0), 0u);
    descriptor->setBlockScaling({VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, {32}});
    EXPECT_EQ(descriptor->getMemoryRequirementsSize(), 145u);
    EXPECT_EQ(descriptor->getPlaneMemoryOffset(0), 0u);
    EXPECT_EQ(descriptor->getPlaneMemoryOffset(1), 128u);
}

TEST_P(ScaledSessionMemory, RejectsUnsupportedStorageWithoutRejectingMetadata) {
    auto descriptor = graph->makeTensor(VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, {64}, {1});
    EXPECT_NO_THROW(descriptor->setBlockScaling({VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, {16}}));
    EXPECT_THROW(descriptor->getMemoryRequirements(), std::invalid_argument);
    EXPECT_EQ(destroyed, 0u);
}

INSTANTIATE_TEST_SUITE_P(Planners, ScaledSessionMemory, testing::Values(0, 1, 2),
                         [](const testing::TestParamInfo<int> &info) {
                             return (std::array<const char *, 3>{"Linear", "BestFit",
                                                                 "Interval"}[static_cast<size_t>(info.param)]);
                         });
} // namespace
} // namespace mlsdk::el::compute
#endif
