/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "allocation_test_utils.hpp"
#include "memory_planner.hpp"
#include "mlel/pipeline.hpp"
#include "mlel/tensor.hpp"
#include "mlel/utils.hpp"
#include "tensor_test_utils.hpp"
#include "tensor_view.hpp"
#include "vulkan_test_utils.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

namespace mlsdk::el::tests {

using namespace utilities;

namespace {

TEST_F(MLEmulationLayerGraphForVulkan, TensorViewCreationRollsBackHostAllocationFailures) {
    const auto &vkDevice = &(*device);
    const auto *dispatch = vkDevice.getDispatcher();
    const Tensor tensor(device, Shape{vk::Format::eR32Sfloat, {1}});
    const VkTensorViewCreateInfoARM createInfo{VK_STRUCTURE_TYPE_TENSOR_VIEW_CREATE_INFO_ARM, nullptr, 0,
                                               static_cast<VkTensorARM>(&tensor), VK_FORMAT_R32_SFLOAT};

    for (const bool failFirst : {true, false}) {
        SCOPED_TRACE(failFirst ? "view wrapper allocation" : "nested descriptor allocation");
        SingleAllocation allocation;
        allocation.failFirst = failFirst;
        auto callbacks = allocation.callbacks();
        auto view = reinterpret_cast<VkTensorViewARM>(&allocation);

        EXPECT_EQ(dispatch->vkCreateTensorViewARM(*vkDevice, &createInfo, &callbacks, &view),
                  VK_ERROR_OUT_OF_HOST_MEMORY);
        EXPECT_EQ(view, VK_NULL_HANDLE);
        EXPECT_EQ(allocation.attempts, failFirst ? 1u : 2u);
        EXPECT_EQ(allocation.frees, failFirst ? 0u : 1u);
        EXPECT_EQ(allocation.unexpectedFrees, 0u);
    }
}

#ifdef VK_ARM_tensors2
vk::raii::Device createTensors2Device(const std::shared_ptr<Device> &device, bool enable8BitStorage = false) {
    const auto &physical = &(*device->getPhysicalDevice());
    const float priority = 1.0f;
    const VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,           nullptr, 0,
                                        device->getPhysicalDevice()->getComputeFamilyIndex(), 1,       &priority};
    VkPhysicalDeviceTensorFeaturesARM tensorFeatures{};
    tensorFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM;
    tensorFeatures.tensorNonPacked = VK_TRUE;
    tensorFeatures.tensors = VK_TRUE;
    VkPhysicalDeviceVulkan12Features vulkan12{};
    vulkan12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vulkan12.bufferDeviceAddress =
        physical.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan12Features>()
            .get<vk::PhysicalDeviceVulkan12Features>()
            .bufferDeviceAddress;
    tensorFeatures.pNext = &vulkan12;
    if (enable8BitStorage) {
        vulkan12.storageBuffer8BitAccess = VK_TRUE;
        vulkan12.shaderInt8 = VK_TRUE;
    }
    const VkPhysicalDeviceTensors2FeaturesARM features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSORS_2_FEATURES_ARM,
                                                       &tensorFeatures, VK_FALSE, VK_TRUE};
    VkDeviceCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    create.pNext = &features;
    VkPhysicalDeviceFeatures coreFeatures{};
    coreFeatures.robustBufferAccess = VK_TRUE;
    coreFeatures.shaderInt64 = VK_TRUE;
    create.pEnabledFeatures = &coreFeatures;
    create.queueCreateInfoCount = 1;
    create.pQueueCreateInfos = &queue;
    const char *extensions[] = {VK_ARM_TENSORS_EXTENSION_NAME, VK_ARM_TENSORS_2_EXTENSION_NAME};
    create.enabledExtensionCount = 2;
    create.ppEnabledExtensionNames = std::data(extensions);
    return {physical, vk::DeviceCreateInfo(create)};
}

void expectInvalidTensorPlaneSelectors(const vk::raii::Device &blockDevice, VkTensorARM tensor) {
    const auto *dispatch = blockDevice.getDispatcher();
    const VkTensorPlaneInfoARM invalidPlane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, 2};
    for (const void *selector : std::array<const void *, 2>{nullptr, &invalidPlane}) {
        const VkTensorMemoryRequirementsInfoARM query{VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM, selector,
                                                      tensor};
        VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {1, 1, 1}};
        dispatch->vkGetTensorMemoryRequirementsARM(*blockDevice, &query, &requirements);
        EXPECT_EQ(requirements.memoryRequirements.size, 0u);
        const VkBindTensorMemoryInfoARM bind{VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM, selector, tensor,
                                             VK_NULL_HANDLE, 0};
        EXPECT_EQ(dispatch->vkBindTensorMemoryARM(*blockDevice, 1, &bind), VK_ERROR_VALIDATION_FAILED);
    }
}

void expectTensorPlaneViewMetadata(const std::shared_ptr<Device> &device, const vk::raii::Device &blockDevice,
                                   VkTensorARM tensor, VkFormat format) {
    const auto *dispatch = blockDevice.getDispatcher();
    // Inspect the descriptor allocation to verify the metadata for both planes.
    const auto &instance = &(*device->getPhysicalDevice()->getInstance());
    const auto getInstanceProcAddr = instance.getDispatcher()->vkGetInstanceProcAddr;
    auto layerInstance = std::make_shared<layer::Instance>(*instance, getInstanceProcAddr, nullptr, nullptr, nullptr);
    auto physical = std::make_shared<layer::PhysicalDevice>(layerInstance, *(&(*device->getPhysicalDevice())));
    layer::Device hostDevice(physical, *blockDevice, getInstanceProcAddr, dispatch->vkGetDeviceProcAddr, nullptr);
    static PFN_vkAllocateMemory allocateMemory;
    static VkDeviceMemory descriptorMemory;
    static VkDeviceSize descriptorAllocationSize;
    allocateMemory = hostDevice.loader->vkAllocateMemory;
    hostDevice.loader->vkAllocateMemory = [](VkDevice dev, const VkMemoryAllocateInfo *info,
                                             const VkAllocationCallbacks *callbacks, VkDeviceMemory *memory) {
        const auto result = allocateMemory(dev, info, callbacks, memory);
        if (result == VK_SUCCESS) {
            descriptorMemory = *memory;
            descriptorAllocationSize = info->allocationSize;
        }
        return result;
    };
    layer::TensorViewARM view;
    const VkTensorViewCreateInfoARM viewInfo{VK_STRUCTURE_TYPE_TENSOR_VIEW_CREATE_INFO_ARM, nullptr, 0, tensor, format};
    // Exercise internal metadata construction ahead of shader/graph support.
    ASSERT_EQ(view.create(hostDevice, &viewInfo, nullptr), VK_SUCCESS);
    EXPECT_EQ(view.getPlanes().size(), 2u);
    EXPECT_EQ(view.findPlane(std::nullopt), nullptr);
    EXPECT_EQ(view.findPlane(0), &view.getPlanes()[0]);
    EXPECT_GE(descriptorAllocationSize, 2 * sizeof(layer::TensorDescriptorLayout));
    EXPECT_NE(view.getDescriptorBuffer(hostDevice), VK_NULL_HANDLE);
    void *mappedMetadata = nullptr;
    ASSERT_EQ(dispatch->vkMapMemory(*blockDevice, descriptorMemory, 0, VK_WHOLE_SIZE, 0, &mappedMetadata), VK_SUCCESS);
    const auto *metadata = static_cast<const layer::TensorDescriptorLayout *>(mappedMetadata);
    for (size_t i = 0; i < view.getPlanes().size(); ++i) {
        const auto &plane = view.getPlanes()[i];
        const VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, plane.buffer};
        EXPECT_EQ(metadata[i].address, dispatch->vkGetBufferDeviceAddress(*blockDevice, &address));
        for (size_t axis = 0; axis < plane.layout.dimensions.size(); ++axis) {
            EXPECT_EQ(metadata[i].dimensions[axis].v, plane.layout.dimensions[axis]);
            EXPECT_EQ(metadata[i].strides[axis].v, plane.layout.strides[axis]);
        }
    }
    dispatch->vkUnmapMemory(*blockDevice, descriptorMemory);
    view.destroy(hostDevice, nullptr);
}

TEST_F(MLEmulationLayerGraphForVulkan, GraphScaledTensorBindsBothPlanesInSessionMemory) {
    const auto blockDevice = createTensors2Device(device);
    const auto *dispatch = blockDevice.getDispatcher();
    const auto &instance = &(*device->getPhysicalDevice()->getInstance());
    const auto loader = std::make_shared<vk::detail::DispatchLoaderDynamic>(
        *instance, instance.getDispatcher()->vkGetInstanceProcAddr, *blockDevice, dispatch->vkGetDeviceProcAddr);
    const auto physical = *(&(*device->getPhysicalDevice()));
    const int64_t dimensions[] = {64, 2};
    const VkTensorPlaneARM types[] = {VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
    VkTensorDescriptionARM planes[] = {{VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
                                        VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 1, &dimensions[0], nullptr,
                                        VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM},
                                       {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
                                        VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, 1, &dimensions[1],
                                        nullptr,
                                        VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM}};
    const VkBlockScaledTensorDescriptionARM scaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                   nullptr,
                                                   VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                   2,
                                                   types,
                                                   planes};
    const auto descriptor = std::make_shared<compute::TensorDescriptor>(loader, physical, *blockDevice, planes[0]);
    descriptor->setBlockScaling({planes[1].format, {32}});
    const auto requirements = descriptor->getMemoryRequirements();
    const auto memoryTypes = device->getPhysicalDevice()->getMemoryTypeIndices(
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
        requirements.memoryTypeBits);
    ASSERT_FALSE(memoryTypes.empty());
    const auto base = requirements.alignment;
    const vk::MemoryAllocateFlagsInfo flags(vk::MemoryAllocateFlagBits::eDeviceAddress);
    const vk::raii::DeviceMemory memory(blockDevice,
                                        vk::MemoryAllocateInfo{base + requirements.size, memoryTypes.front(), &flags});
    const auto tensor = compute::TensorDescriptor::makeTensor(descriptor);
    EXPECT_EQ(tensor->bindTensorMemory(*memory, base), requirements.size);
    // Inspect the actual tensor-layer backing buffers, not a mocked binding result.
    const auto *backing = reinterpret_cast<const layer::TensorARM *>(tensor->getVkTensorARM());
    for (uint32_t i = 0; i < 2; ++i) {
        const auto &plane = backing->getPlanes().at(i);
        const VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, plane.buffer};
        EXPECT_NE(dispatch->vkGetBufferDeviceAddress(*blockDevice, &address), 0u);
    }
    // Optimal and linear tensors use the same buffer-backed storage requirements.
    // A later logical tensor may reuse both planes, retaining its own view metadata.
    planes[0].tiling = VK_TENSOR_TILING_OPTIMAL_ARM;
    planes[1].tiling = VK_TENSOR_TILING_OPTIMAL_ARM;
    const auto reusedDescriptor =
        std::make_shared<compute::TensorDescriptor>(loader, physical, *blockDevice, planes[0]);
    reusedDescriptor->setBlockScaling({planes[1].format, {32}});
    const auto reusedRequirements = reusedDescriptor->getMemoryRequirements();
    EXPECT_EQ(reusedRequirements.size, requirements.size);
    EXPECT_EQ(reusedRequirements.alignment, requirements.alignment);
    EXPECT_EQ(reusedRequirements.memoryTypeBits, requirements.memoryTypeBits);
    const auto reused = compute::TensorDescriptor::makeTensor(reusedDescriptor, scaled);
    EXPECT_EQ(reused->bindTensorMemory(*memory, base), requirements.size);
    for (uint32_t i = 0; i < 2; ++i) {
        const auto *later = reinterpret_cast<const layer::TensorARM *>(reused->getVkTensorARM());
        const VkBufferDeviceAddressInfo firstAddress{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr,
                                                     backing->getPlanes().at(i).buffer};
        const VkBufferDeviceAddressInfo laterAddress{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr,
                                                     later->getPlanes().at(i).buffer};
        EXPECT_EQ(dispatch->vkGetBufferDeviceAddress(*blockDevice, &firstAddress),
                  dispatch->vkGetBufferDeviceAddress(*blockDevice, &laterAddress));
    }
    ASSERT_NO_FATAL_FAILURE(
        expectTensorPlaneViewMetadata(device, blockDevice, reused->getVkTensorARM(), planes[0].format));
    ASSERT_NO_FATAL_FAILURE(
        expectTensorPlaneViewMetadata(device, blockDevice, tensor->getVkTensorARM(), planes[0].format));
}

TEST_F(MLEmulationLayerGraphForVulkan, Tensors2DeviceQueriesMatchCreatedPlanes) {
    const auto blockDevice = createTensors2Device(device);
    const auto *dispatch = blockDevice.getDispatcher();
    const int64_t dimensions[][2] = {{4, 64}, {4, 2}};
    const int64_t strides[][2] = {{128, 1}, {4, 1}};
    const VkTensorPlaneARM types[] = {VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
    VkTensorDescriptionARM planes[] = {{VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
                                        VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 2, dimensions[0], nullptr,
                                        VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM},
                                       {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
                                        VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, 2, dimensions[1],
                                        nullptr, VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM}};
    const VkBlockScaledTensorDescriptionARM scaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                   nullptr,
                                                   VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                   2,
                                                   types,
                                                   planes};
    const VkTensorCreateInfoARM create{
        VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM, &scaled, 0, nullptr, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    // Cover implicit strides and padding specified on either or both planes.
    for (uint32_t explicitStrides = 0; explicitStrides < 4; ++explicitStrides) {
        SCOPED_TRACE(explicitStrides);
        planes[0].pStrides = explicitStrides & 1 ? strides[0] : nullptr;
        planes[1].pStrides = explicitStrides & 2 ? strides[1] : nullptr;
        VkMemoryRequirements expected[2]{};
        for (uint32_t planeIndex = 0; planeIndex < 2; ++planeIndex) {
            const VkTensorPlaneInfoARM plane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, planeIndex};
            const VkDeviceTensorMemoryRequirementsARM query{VK_STRUCTURE_TYPE_DEVICE_TENSOR_MEMORY_REQUIREMENTS_ARM,
                                                            &plane, &create};
            VkMemoryRequirements2 result{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
            dispatch->vkGetDeviceTensorMemoryRequirementsARM(*blockDevice, &query, &result);
            expected[planeIndex] = result.memoryRequirements;
            ASSERT_GT(expected[planeIndex].size, 0u);
        }
        const vk::raii::TensorARM tensor(blockDevice, vk::TensorCreateInfoARM(create));
        for (uint32_t planeIndex = 0; planeIndex < 2; ++planeIndex) {
            const VkTensorPlaneInfoARM plane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, planeIndex};
            const VkTensorMemoryRequirementsInfoARM query{VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM, &plane,
                                                          *tensor};
            VkMemoryRequirements2 result{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
            dispatch->vkGetTensorMemoryRequirementsARM(*blockDevice, &query, &result);
            EXPECT_EQ(expected[planeIndex].size, result.memoryRequirements.size);
            EXPECT_EQ(expected[planeIndex].alignment, result.memoryRequirements.alignment);
            EXPECT_EQ(expected[planeIndex].memoryTypeBits, result.memoryRequirements.memoryTypeBits);
        }
    }
    const VkTensorPlaneInfoARM invalidPlane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, 2};
    for (const void *selector : std::array<const void *, 2>{nullptr, &invalidPlane}) {
        const VkDeviceTensorMemoryRequirementsARM query{VK_STRUCTURE_TYPE_DEVICE_TENSOR_MEMORY_REQUIREMENTS_ARM,
                                                        selector, &create};
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_TRUE,
                                                VK_TRUE};
        VkMemoryRequirements2 result{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dedicated, {1, 1, 1}};
        dispatch->vkGetDeviceTensorMemoryRequirementsARM(*blockDevice, &query, &result);
        EXPECT_EQ(result.memoryRequirements.size, 0u);
        EXPECT_EQ(result.memoryRequirements.memoryTypeBits, 0u);
        EXPECT_FALSE(dedicated.requiresDedicatedAllocation);
        EXPECT_FALSE(dedicated.prefersDedicatedAllocation);
    }
}

TEST_F(MLEmulationLayerGraphForVulkan, Tensors2PlanesHaveIndependentMemory) {
    const auto blockDevice = createTensors2Device(device);
    const auto *dispatch = blockDevice.getDispatcher();
    struct CopyCase {
        VkFormat format;
        uint32_t rank;
        size_t blockBytes;
        uint32_t copyPlane;
    };
    const CopyCase cases[] = {
        {VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 1, 32, 0},
        {VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM, 2, 32, 1},
    };
    for (const auto &test : cases) {
        SCOPED_TRACE(test.format);
        const size_t rows = test.rank == 1 ? 1 : 4;
        const int64_t dimensions[][2] = {{4, 64}, {4, 2}};
        const VkTensorPlaneARM types[] = {VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
        VkTensorDescriptionARM planes[] = {
            {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr,
             test.rank == 1 ? VK_TENSOR_TILING_OPTIMAL_ARM : VK_TENSOR_TILING_LINEAR_ARM, test.format, test.rank,
             std::data(dimensions[0]) + (2 - test.rank), nullptr,
             VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM},
            {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr,
             test.rank == 1 ? VK_TENSOR_TILING_OPTIMAL_ARM : VK_TENSOR_TILING_LINEAR_ARM,
             VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, test.rank,
             std::data(dimensions[1]) + (2 - test.rank), nullptr,
             VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM},
        };
        const VkBlockScaledTensorDescriptionARM scaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                       nullptr,
                                                       VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                       2,
                                                       std::data(types),
                                                       std::data(planes)};
        const VkTensorCreateInfoARM create{
            VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM, &scaled, 0, nullptr, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        std::vector<vk::raii::DeviceMemory> memory;
        std::vector<vk::raii::TensorARM> tensors;
        const VkTensorPlaneInfoARM selectors[] = {{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, 0},
                                                  {VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, 1}};
        const vk::MemoryAllocateFlagsInfo flags{vk::MemoryAllocateFlagBits::eDeviceAddress};
        for (uint32_t tensorIndex = 0; tensorIndex < 2; ++tensorIndex) {
            tensors.emplace_back(blockDevice, vk::TensorCreateInfoARM(create));
            expectInvalidTensorPlaneSelectors(blockDevice, *tensors.back());
            for (uint32_t plane = 0; plane < 2; ++plane) {
                VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
                const VkTensorMemoryRequirementsInfoARM query{VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM,
                                                              &selectors[plane], *tensors.back()};
                dispatch->vkGetTensorMemoryRequirementsARM(*blockDevice, &query, &requirements);
                const auto &req = requirements.memoryRequirements;
                const auto memoryTypes = device->getPhysicalDevice()->getMemoryTypeIndices(
                    vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                    req.memoryTypeBits);
                ASSERT_FALSE(memoryTypes.empty());
                memory.emplace_back(blockDevice, vk::MemoryAllocateInfo{req.size, memoryTypes.front(), &flags});
                auto *bytes = static_cast<uint8_t *>(memory.back().mapMemory(0, req.size));
                std::memset(bytes, 0, req.size);
                if (tensorIndex == 0) {
                    // Two unequal scale bytes per row make a missing or repeated scale copy visible.
                    const size_t size = rows * (plane == 0 ? 2 * test.blockBytes : 2);
                    for (size_t i = 0; i < size; ++i) {
                        bytes[i] = static_cast<uint8_t>(i + 1);
                    }
                }
                memory.back().unmapMemory();
            }
        }
        vk::raii::CommandPool pool(blockDevice,
                                   vk::CommandPoolCreateInfo{{}, device->getPhysicalDevice()->getComputeFamilyIndex()});
        vk::raii::CommandBuffers commands(blockDevice, {*pool, vk::CommandBufferLevel::ePrimary, 1});
        auto &command = commands.front();
        command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        const uint64_t extents[] = {4, test.copyPlane == 0 ? 64u : 2u};
        const VkTensorCopyARM region{VK_STRUCTURE_TYPE_TENSOR_COPY_ARM,   nullptr, test.rank, nullptr, nullptr,
                                     std::data(extents) + (2 - test.rank)};
        // Prototype convention: the copy selector applies to both tensors.
        VkCopyTensorInfoARM copy{
            VK_STRUCTURE_TYPE_COPY_TENSOR_INFO_ARM, &selectors[test.copyPlane], *tensors[0], *tensors[1], 1, &region};
        for (uint32_t i = 0; i < 2; ++i) {
            const VkBindTensorMemoryInfoARM bind{VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM,
                                                 &selectors[test.copyPlane], *tensors[i],
                                                 *memory[(2 * i) + test.copyPlane], 0};
            ASSERT_EQ(dispatch->vkBindTensorMemoryARM(*blockDevice, 1, &bind), VK_SUCCESS);
        }
        // The other plane is still unbound when the selected plane is copied.
        dispatch->vkCmdCopyTensorARM(*command, &copy);
        for (uint32_t i = 0; i < 2; ++i) {
            const auto other = 1 - test.copyPlane;
            const VkBindTensorMemoryInfoARM bind{VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM, &selectors[other],
                                                 *tensors[i], *memory[(2 * i) + other], 0};
            ASSERT_EQ(dispatch->vkBindTensorMemoryARM(*blockDevice, 1, &bind), VK_SUCCESS);
        }
        ASSERT_NO_FATAL_FAILURE(expectTensorPlaneViewMetadata(device, blockDevice, *tensors[1], test.format));
        const VkTensorPlaneInfoARM invalidPlane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, 2};
        for (const void *selector : std::array<const void *, 2>{nullptr, &invalidPlane}) {
            copy.pNext = selector;
            EXPECT_THROW(dispatch->vkCmdCopyTensorARM(*command, &copy), std::runtime_error);
        }
        copy.pNext = &selectors[test.copyPlane];
        VkTensorMemoryBarrierARM barriers[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            barriers[i] = {VK_STRUCTURE_TYPE_TENSOR_MEMORY_BARRIER_ARM,
                           nullptr,
                           VK_PIPELINE_STAGE_2_COPY_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COPY_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_QUEUE_FAMILY_IGNORED,
                           VK_QUEUE_FAMILY_IGNORED,
                           *tensors[i]};
        }
        const VkTensorDependencyInfoARM tensorDependency{VK_STRUCTURE_TYPE_TENSOR_DEPENDENCY_INFO_ARM, nullptr, 2,
                                                         std::data(barriers)};
        VkDependencyInfo dependency{};
        dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependency.pNext = &tensorDependency;
        dispatch->vkCmdPipelineBarrier2(*command, &dependency);
        std::swap(copy.srcTensor, copy.dstTensor);
        dispatch->vkCmdCopyTensorARM(*command, &copy);
        for (auto &barrier : barriers) {
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        }
        dispatch->vkCmdPipelineBarrier2(*command, &dependency);
        command.end();
        vk::raii::Queue queue(blockDevice, device->getPhysicalDevice()->getComputeFamilyIndex(), 0);
        queue.submit(vk::SubmitInfo{{}, {}, {}, 1, &(*command)});
        queue.waitIdle();
        for (size_t i = 0; i < memory.size(); ++i) {
            const auto *bytes = static_cast<const uint8_t *>(memory[i].mapMemory(0, VK_WHOLE_SIZE));
            const size_t rowBytes = i % 2 == 0 ? 2 * test.blockBytes : 2;
            for (size_t row = 0; row < rows; ++row) {
                for (size_t column = 0; column < rowBytes; ++column) {
                    const auto expected = i < 2 || i % 2 == test.copyPlane
                                              ? static_cast<uint8_t>((row * rowBytes) + column + 1)
                                              : uint8_t{0};
                    EXPECT_EQ(bytes[(row * rowBytes) + column], expected);
                }
            }
            memory[i].unmapMemory();
        }
    }
}

TEST_F(MLEmulationLayerGraphForVulkan, PackedScaledTensorCopiesBetweenDifferentStrides) {
    const auto blockDevice = createTensors2Device(device, true);
    const auto *dispatch = blockDevice.getDispatcher();
    const VkFormat formats[] = {
        VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM,
    };
    const int64_t dimensions[][2] = {{2, 64}, {2, 2}};
    const VkTensorPlaneARM planeTypes[] = {VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
    const VkTensorPlaneInfoARM valuePlane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, 0};
    const vk::MemoryAllocateFlagsInfo allocationFlags{vk::MemoryAllocateFlagBits::eDeviceAddress};
    const auto family = device->getPhysicalDevice()->getComputeFamilyIndex();

    for (const auto format : formats) {
        SCOPED_TRACE(format);
        const auto block = utils::getFormatStorageBlock(format);
        const size_t rowBytes = 64 / block.elementCount * block.byteSize;
        const int64_t valueStrides[][2] = {
            {static_cast<int64_t>(rowBytes), static_cast<int64_t>(block.byteSize)},
            {static_cast<int64_t>(2 * rowBytes), static_cast<int64_t>(block.byteSize)},
        };
        const int64_t scaleStrides[][2] = {{2, 1}, {4, 1}};
        std::vector<vk::raii::TensorARM> tensors;
        std::vector<vk::raii::DeviceMemory> memories;
        for (uint32_t tensorIndex = 0; tensorIndex < 2; ++tensorIndex) {
            const VkTensorDescriptionARM planes[] = {
                {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM, format, 2,
                 dimensions[0], valueStrides[tensorIndex],
                 VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM},
                {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
                 VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, 2, dimensions[1], scaleStrides[tensorIndex],
                 VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM},
            };
            const VkBlockScaledTensorDescriptionARM scaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                           nullptr,
                                                           VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                           2,
                                                           planeTypes,
                                                           planes};
            const VkTensorCreateInfoARM create{
                VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM, &scaled, 0, nullptr, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
            tensors.emplace_back(blockDevice, vk::TensorCreateInfoARM(create));
            const VkTensorMemoryRequirementsInfoARM query{VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM,
                                                          &valuePlane, *tensors.back()};
            VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
            dispatch->vkGetTensorMemoryRequirementsARM(*blockDevice, &query, &requirements);
            const auto &req = requirements.memoryRequirements;
            const auto memoryTypes = device->getPhysicalDevice()->getMemoryTypeIndices(
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                req.memoryTypeBits);
            ASSERT_FALSE(memoryTypes.empty());
            memories.emplace_back(blockDevice, vk::MemoryAllocateInfo{req.size, memoryTypes.front(), &allocationFlags});
            auto *bytes = static_cast<uint8_t *>(memories.back().mapMemory(0, req.size));
            std::memset(bytes, 0xa5, req.size);
            if (tensorIndex == 0) {
                for (size_t row = 0; row < 2; ++row) {
                    for (size_t byte = 0; byte < rowBytes; ++byte) {
                        bytes[row * rowBytes + byte] = static_cast<uint8_t>((row * rowBytes + byte) % 251 + 1);
                    }
                }
            }
            memories.back().unmapMemory();
            const VkBindTensorMemoryInfoARM bind{VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM, &valuePlane,
                                                 *tensors.back(), *memories.back(), 0};
            ASSERT_EQ(dispatch->vkBindTensorMemoryARM(*blockDevice, 1, &bind), VK_SUCCESS);
        }

        vk::raii::CommandPool pool(blockDevice, vk::CommandPoolCreateInfo{{}, family});
        vk::raii::CommandBuffers commands(blockDevice, {*pool, vk::CommandBufferLevel::ePrimary, 1});
        auto &command = commands.front();
        command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        const uint64_t extents[] = {2, 64};
        const VkTensorCopyARM region{VK_STRUCTURE_TYPE_TENSOR_COPY_ARM, nullptr, 2, nullptr, nullptr, extents};
        const VkCopyTensorInfoARM copy{
            VK_STRUCTURE_TYPE_COPY_TENSOR_INFO_ARM, &valuePlane, *tensors[0], *tensors[1], 1, &region};
        dispatch->vkCmdCopyTensorARM(*command, &copy);
        command.end();
        vk::raii::Queue queue(blockDevice, family, 0);
        queue.submit(vk::SubmitInfo{{}, {}, {}, 1, &(*command)});
        queue.waitIdle();

        const auto *result = static_cast<const uint8_t *>(memories[1].mapMemory(0, VK_WHOLE_SIZE));
        for (size_t row = 0; row < 2; ++row) {
            for (size_t byte = 0; byte < rowBytes; ++byte) {
                EXPECT_EQ(result[row * 2 * rowBytes + byte], static_cast<uint8_t>((row * rowBytes + byte) % 251 + 1));
                EXPECT_EQ(result[row * 2 * rowBytes + rowBytes + byte], uint8_t{0xa5});
            }
        }
        memories[1].unmapMemory();
    }
}

TEST_F(MLEmulationLayerGraphForVulkan, Tensors2InvalidPlanePairsAreRejected) {
    const auto blockDevice = createTensors2Device(device);
    const auto *dispatch = blockDevice.getDispatcher();
    int64_t dimensions[][2] = {{4, 64}, {4, 2}};
    const int64_t strides[][2] = {{128, 1}, {2, 1}};
    const VkTensorPlaneARM types[] = {VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
    VkTensorDescriptionARM planes[] = {
        {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
         VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, 2, std::data(dimensions[0]), nullptr,
         VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM},
        {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
         VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, 2, std::data(dimensions[1]), nullptr,
         VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM},
    };
    const VkBlockScaledTensorDescriptionARM scaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                   nullptr,
                                                   VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                   2,
                                                   std::data(types),
                                                   std::data(planes)};
    const VkTensorCreateInfoARM create{
        VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM, &scaled, 0, nullptr, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
    const auto reject = [&](auto &field, auto invalid, VkResult expected = VK_ERROR_VALIDATION_FAILED) {
        const auto original = std::exchange(field, invalid);
        VkTensorARM tensor = VK_NULL_HANDLE;
        EXPECT_EQ(dispatch->vkCreateTensorARM(*blockDevice, &create, nullptr, &tensor), expected);
        EXPECT_EQ(tensor, VK_NULL_HANDLE);
        dispatch->vkDestroyTensorARM(*blockDevice, tensor, nullptr);
        field = original;
    };
    reject(planes[0].format, VK_FORMAT_R32_SFLOAT);
    reject(planes[1].format, VK_FORMAT_R8_UINT);
    reject(planes[1].dimensionCount, 1u);
    reject(dimensions[0][1], int64_t{48});
    reject(dimensions[1][1], int64_t{4});
    reject(dimensions[1][0], int64_t{8});
    reject(planes[0].usage, VK_TENSOR_USAGE_IMAGE_ALIASING_BIT_ARM, VK_ERROR_UNKNOWN);
    planes[0].pStrides = std::data(strides[0]);
    reject(planes[1].pStrides, std::data(strides[1]));
}

TEST_F(MLEmulationLayerGraphForVulkan, Tensors2IncompleteCreationIsRejected) {
    const auto &vkDevice = &(*device);
    const auto *dispatch = vkDevice.getDispatcher();
    // Incomplete draft inputs are rejected before plane metadata is accessed.
    const VkBlockScaledTensorDescriptionARM scaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                   nullptr,
                                                   VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                   0,
                                                   nullptr,
                                                   nullptr};
    VkTensorCreateInfoARM create{};
    create.sType = VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM;
    const VkDeviceTensorMemoryRequirementsARM query{VK_STRUCTURE_TYPE_DEVICE_TENSOR_MEMORY_REQUIREMENTS_ARM, nullptr,
                                                    &create};
    // Reject incomplete block-scaled descriptions and missing ordinary descriptions.
    const std::array<const void *, 2> chains{&scaled, nullptr};
    for (const auto *chain : chains) {
        create.pNext = chain;
        create.pDescription = nullptr;
        VkTensorARM tensor = VK_NULL_HANDLE;
        EXPECT_EQ(dispatch->vkCreateTensorARM(*vkDevice, &create, nullptr, &tensor), VK_ERROR_VALIDATION_FAILED);
        VkMemoryDedicatedRequirements dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS, nullptr, VK_TRUE,
                                                VK_TRUE};
        VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dedicated, {1, 1, 1}};
        dispatch->vkGetDeviceTensorMemoryRequirementsARM(*vkDevice, &query, &requirements);
        EXPECT_EQ(requirements.memoryRequirements.size, 0u);
        EXPECT_FALSE(dedicated.prefersDedicatedAllocation);
        EXPECT_FALSE(dedicated.requiresDedicatedAllocation);
    }
}

TEST_F(MLEmulationLayerGraphForVulkan, Tensors2QueriesReportCapabilities) {
    const auto &physical = &(*device->getPhysicalDevice());
    const auto *dispatch = physical.getDispatcher();
    uint32_t extensionCount = 0;
    ASSERT_EQ(dispatch->vkEnumerateDeviceExtensionProperties(*physical, nullptr, &extensionCount, nullptr), VK_SUCCESS);
    std::vector<VkExtensionProperties> extensions(extensionCount);
    ASSERT_EQ(dispatch->vkEnumerateDeviceExtensionProperties(*physical, nullptr, &extensionCount, extensions.data()),
              VK_SUCCESS);
    EXPECT_TRUE(std::any_of(extensions.begin(), extensions.end(), [](const VkExtensionProperties &extension) {
        return std::strcmp(std::data(extension.extensionName), VK_ARM_TENSORS_2_EXTENSION_NAME) == 0;
    }));
    VkPhysicalDeviceVulkan12Features native{};
    native.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceTensors2FeaturesARM tensors2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSORS_2_FEATURES_ARM, &native,
                                                 VK_TRUE, VK_FALSE};
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &tensors2;
    dispatch->vkGetPhysicalDeviceFeatures2(*physical, &features);
    EXPECT_FALSE(tensors2.tensorFlexibleStrides);
    const bool supported =
        features.features.shaderInt64 && native.storageBuffer8BitAccess && native.bufferDeviceAddress;
    EXPECT_EQ(tensors2.tensorBlockScaled, supported);
    const VkFormat graphFormats[] = {
        VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM,
        VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM,
    };
    for (const auto planeFormat : graphFormats) {
        SCOPED_TRACE(planeFormat);
        VkTensorFormatPropertiesARM tensorFormat{VK_STRUCTURE_TYPE_TENSOR_FORMAT_PROPERTIES_ARM, nullptr, 1, 1};
        VkFormatProperties2 format{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &tensorFormat, {}};
        dispatch->vkGetPhysicalDeviceFormatProperties2(*physical, planeFormat, &format);
        EXPECT_EQ(tensorFormat.optimalTilingTensorFeatures, VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
                                                                VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT |
                                                                VK_FORMAT_FEATURE_2_TENSOR_DATA_GRAPH_BIT_ARM);
        EXPECT_EQ(tensorFormat.linearTilingTensorFeatures, tensorFormat.optimalTilingTensorFeatures);
    }
    const float priority = 1.0f;
    const VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,           nullptr, 0,
                                        device->getPhysicalDevice()->getComputeFamilyIndex(), 1,       &priority};
    VkDeviceCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    create.pNext = &features;
    create.queueCreateInfoCount = 1;
    create.pQueueCreateInfos = &queue;
    const char *enabledExtensions[] = {VK_ARM_TENSORS_EXTENSION_NAME, VK_ARM_TENSORS_2_EXTENSION_NAME};
    create.enabledExtensionCount = 2;
    create.ppEnabledExtensionNames = std::data(enabledExtensions);
    VkDevice createdDevice = VK_NULL_HANDLE;
    ASSERT_EQ(dispatch->vkCreateDevice(*physical, &create, nullptr, &createdDevice), VK_SUCCESS);
    const vk::raii::Device created(physical, createdDevice);
    EXPECT_EQ(create.pNext, &features);
    EXPECT_EQ(features.pNext, &tensors2);
    tensors2.tensorFlexibleStrides = VK_TRUE;
    VkDevice rejectedDevice = VK_NULL_HANDLE;
    EXPECT_EQ(dispatch->vkCreateDevice(*physical, &create, nullptr, &rejectedDevice), VK_ERROR_FEATURE_NOT_PRESENT);
}
#endif

vk::raii::ShaderModule createShaderModule(const vk::raii::Device &device, const std::vector<uint32_t> &code) {
    const vk::ShaderModuleCreateInfo info{
        {},                                                    // flags
        static_cast<uint32_t>(code.size() * sizeof(uint32_t)), // code size
        code.data()                                            // code
    };

    return {device, info};
}

TEST_F(MLEmulationLayerGraphForVulkan, CreateTensorComputeShader) {

    const auto spirvModule = compileGlsl(fileToString("tensor_all_access.comp"));
    [[maybe_unused]] const auto shaderModule = createShaderModule((&(*device)), spirvModule);
}

TEST_F(MLEmulationLayerGraphForVulkan, TensorArray) {

    const auto spirvModule = compileGlsl(fileToString("tensor_array.comp"));
    [[maybe_unused]] const auto shaderModule = createShaderModule((&(*device)), spirvModule);
    std::vector<std::shared_ptr<Tensor>> inputTensors;
    std::vector<std::shared_ptr<Tensor>> outputTensors;
    for ([[maybe_unused]] auto _ : {1, 2, 3, 4}) {
        auto inputTensor = makeShaderTensor(device, {vk::Format::eR8Sint, {4}});
        inputTensors.push_back(std::move(inputTensor));
    }
    for ([[maybe_unused]] auto _ : {1, 2, 3, 4}) {
        auto outputTensor = makeShaderTensor(device, {vk::Format::eR8Sint, {4}});
        outputTensors.push_back(std::move(outputTensor));
    }

    const TensorComputePipeline::DescriptorMap descriptorMap = {
        {
            // set 0
            {
                0,                                                                    // binding
                {inputTensors[0], inputTensors[1], inputTensors[2], inputTensors[3]}, // tensor
            },
            {
                1,                                                                        // binding
                {outputTensors[0], outputTensors[1], outputTensors[2], outputTensors[3]}, // tensor
            },
        },
    };
    auto computePipeline = std::make_shared<TensorComputePipeline>(device, descriptorMap, spirvModule);

    uint8_t start = 17;
    for (auto &inputTensor : inputTensors) {
        std::iota(inputTensor->data(), inputTensor->data() + inputTensor->size(), start);
        start += uint8_t(inputTensor->size());
    }
    for (auto &outputTensor : outputTensors) {
        std::fill(outputTensor->data(), outputTensor->data() + outputTensor->size(), 0xFF);
    }

    computePipeline->dispatchSubmit(16, 1, 1);

    for (auto &inputTensor : inputTensors) {
        std::cout << "INPUT" << std::endl;
        inputTensor->print();
    }
    for (auto &outputTensor : outputTensors) {
        std::cout << "OUTPUT" << std::endl;
        outputTensor->print();
    }

    for (auto i : {0U, 1U, 2U, 3U}) {
        ASSERT_TRUE(outputTensors[i]->compare(inputTensors[i]->data(), inputTensors[i]->size())) << "Output mismatch";
    }
}

TEST_F(MLEmulationLayerGraphForVulkan, TensorHelperPaddedBoundsAndTails) {
    const auto spirv = compileGlsl(R"(
#version 460
#extension GL_ARM_tensors : require
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform tensorARM<uint, 2> source;
layout(set = 0, binding = 1) uniform tensorARM<uint, 2> destination;
layout(set = 0, binding = 2) uniform tensorARM<uint, 1> results;
void main() {
    uint values[4];
    tensorReadARM(source, uint[](0, 1), values, gl_TensorOperandsOutOfBoundsValueARM, 99u);
    tensorWriteARM(results, uint[](0), values);
    tensorReadARM(source, uint[](2, 0), values, gl_TensorOperandsOutOfBoundsValueARM, 99u);
    tensorWriteARM(results, uint[](4), values);
    tensorReadARM(source, uint[](0xffffffffu, 0xffffffffu), values,
                  gl_TensorOperandsOutOfBoundsValueARM, 99u);
    tensorWriteARM(results, uint[](8), values);
    uint value;
    tensorReadARM(source, uint[](1, 2), value);
    tensorWriteARM(results, uint[](12), value);
    tensorReadARM(source, uint[](2, 0), value, gl_TensorOperandsOutOfBoundsValueARM, 99u);
    tensorWriteARM(results, uint[](13), value);
    tensorReadARM(source, uint[](0, 0xffffffffu), value, gl_TensorOperandsOutOfBoundsValueARM, 99u);
    tensorWriteARM(results, uint[](14), value);
    uint stores[4] = uint[](31, 32, 33, 34);
    tensorWriteARM(destination, uint[](1, 1), stores);
    tensorWriteARM(destination, uint[](0xffffffffu, 0), stores);
    tensorWriteARM(destination, uint[](0, 0), 41u);
    tensorWriteARM(destination, uint[](0, 0xffffffffu), 42u);
}
)");
    auto input = makeShaderTensor(device, {vk::Format::eR32Uint, {2, 3}, {32, 4}});
    auto output = makeShaderTensor(device, {vk::Format::eR32Uint, {2, 3}, {32, 4}});
    auto results = makeShaderTensor(device, {vk::Format::eR32Uint, {15}});
    std::vector<uint32_t> inputData(16, 0xdeadbeef);
    for (uint32_t row = 0; row < 2; ++row) {
        for (uint32_t col = 0; col < 3; ++col) {
            inputData[(row * 8) + col] = ((row + 1) * 10) + col;
        }
    }
    std::memcpy(input->data(), inputData.data(), input->size());
    std::vector<uint32_t> expectedOutput(16, 0xdeadbeef);
    std::memcpy(output->data(), expectedOutput.data(), output->size());
    std::fill(results->data(), results->data() + results->size(), 0);
    const TensorComputePipeline::DescriptorMap descriptors = {{{0, {input}}, {1, {output}}, {2, {results}}}};
    auto pipeline = std::make_shared<TensorComputePipeline>(device, descriptors, spirv);
    pipeline->dispatchSubmit(1, 1, 1);
    const std::vector<uint32_t> expectedResults{11, 12, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 22, 99, 99};
    expectedOutput[0] = 41;
    expectedOutput[9] = 31;
    expectedOutput[10] = 32;
    EXPECT_EQ(std::memcmp(results->data(), expectedResults.data(), results->size()), 0);
    EXPECT_EQ(std::memcmp(output->data(), expectedOutput.data(), output->size()), 0);
}

TEST_F(MLEmulationLayerGraphForVulkan, CreateTensorComputePipeline) {

    const auto spirv = compileGlsl(fileToString("tensor.comp"));
    auto inputTensor = makeShaderTensor(device, {vk::Format::eR8Sint, {1, 2, 2, 2}});
    auto outputTensor = makeShaderTensor(device, {vk::Format::eR8Sint, {1, 2, 2, 2}});
    const TensorComputePipeline::DescriptorMap descriptorMap = {
        {
            // set 0
            {
                0,             // binding
                {inputTensor}, // tensor
            },
            {
                1,              // binding
                {outputTensor}, // tensor
            },
        },
    };
    auto computePipeline = std::make_shared<TensorComputePipeline>(device, descriptorMap, spirv);

    std::iota(inputTensor->data(), inputTensor->data() + inputTensor->size(), uint8_t{});
    computePipeline->dispatchSubmit(16, 16, 3);

    std::cout << "INPUT" << std::endl;
    inputTensor->print();

    std::cout << "OUTPUT" << std::endl;
    outputTensor->print();

    const uint8_t ref[1][2][2][2] = {
        // batch
        {// height
         {
             // width
             {0x00, 0x01}, // channel
             {0x02, 0x03}, // channel
         },
         {
             // width
             {0x04, 0x05}, // channel
             {0x06, 0x07}, // channel
         }},
    };

    ASSERT_TRUE(outputTensor->compare(&ref[0][0][0][0], sizeof(ref))) << "Output mismatch";
}

using TensorImageAliasing = GraphTestWithParam<uint32_t>;

TEST_P(TensorImageAliasing, OptimalTensorImageAliasingUsesImageRowPitch) {
    const auto binding = GetParam();
    constexpr uint32_t width = 7;
    constexpr uint32_t height = 4;
    const std::vector<int64_t> dimensions{height, width, 1};

    vk::raii::DeviceMemory aliasedMemory{nullptr};

    const vk::TensorDescriptionARM tensorDescription{
        vk::TensorTilingARM::eOptimal,
        vk::Format::eR8Uint,
        static_cast<uint32_t>(dimensions.size()),
        dimensions.data(),
        nullptr,
        vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eImageAliasing |
            vk::TensorUsageFlagBitsARM::eTransferSrc | vk::TensorUsageFlagBitsARM::eTransferDst,
    };
    const vk::TensorCreateInfoARM tensorCreateInfo{
        {}, &tensorDescription, vk::SharingMode::eExclusive, 0, nullptr,
    };
    vk::raii::TensorARM destinationTensor{&(*device), tensorCreateInfo};

    vk::ImageCreateInfo imageCreateInfo{};
    imageCreateInfo.setImageType(vk::ImageType::e2D)
        .setFormat(vk::Format::eR8Uint)
        .setExtent(vk::Extent3D{width, height, 1})
        .setMipLevels(1)
        .setArrayLayers(1)
        .setSamples(vk::SampleCountFlagBits::e1)
        .setTiling(vk::ImageTiling::eOptimal)
        .setUsage(vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTensorAliasingARM)
        .setSharingMode(vk::SharingMode::eExclusive)
        .setInitialLayout(vk::ImageLayout::eUndefined);
    vk::raii::Image image{&(*device), imageCreateInfo};

    const vk::TensorMemoryRequirementsInfoARM tensorRequirementsInfo{*destinationTensor};
    const auto tensorRequirements = (&(*device)).getTensorMemoryRequirementsARM(tensorRequirementsInfo);
    const auto imageRequirements = image.getMemoryRequirements();
    const auto memoryTypeBits = tensorRequirements.memoryRequirements.memoryTypeBits & imageRequirements.memoryTypeBits;
    const auto memoryTypeIndices = device->getPhysicalDevice()->getMemoryTypeIndices(
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent, memoryTypeBits);
    ASSERT_FALSE(memoryTypeIndices.empty());

    const vk::MemoryAllocateFlagsInfo allocateFlags{vk::MemoryAllocateFlagBits::eDeviceAddress};
    const auto memoryOffset = std::lcm(tensorRequirements.memoryRequirements.alignment, imageRequirements.alignment);
    const vk::MemoryAllocateInfo allocateInfo{
        memoryOffset + std::max(tensorRequirements.memoryRequirements.size, imageRequirements.size),
        memoryTypeIndices.front(),
        &allocateFlags,
    };
    aliasedMemory = vk::raii::DeviceMemory{&(*device), allocateInfo};
    const auto bindImage = [&] {
        if (binding & 2) {
            (&(*device)).bindImageMemory2(vk::BindImageMemoryInfo{*image, *aliasedMemory, memoryOffset});
        } else {
            image.bindMemory(*aliasedMemory, memoryOffset);
        }
    };
    if (binding & 1) {
        bindImage();
    }
    const vk::BindTensorMemoryInfoARM bindTensorInfo{*destinationTensor, *aliasedMemory, memoryOffset};
    (&(*device)).bindTensorMemoryARM(bindTensorInfo);
    if (!(binding & 1)) {
        bindImage();
    }

    const auto afterBinding = (&(*device)).getTensorMemoryRequirementsARM(tensorRequirementsInfo);
    EXPECT_EQ(afterBinding.memoryRequirements, tensorRequirements.memoryRequirements);

    const vk::ImageSubresource subresource{vk::ImageAspectFlagBits::eColor, 0, 0};
    const auto imageLayout = image.getSubresourceLayout(subresource);
    if (imageLayout.rowPitch == width) {
        GTEST_SKIP() << "The Vulkan driver did not pad the linear image row pitch";
    }

    auto *mappedMemory = static_cast<uint8_t *>(aliasedMemory.mapMemory(0, VK_WHOLE_SIZE));
    std::fill(mappedMemory, mappedMemory + allocateInfo.allocationSize, uint8_t{0});
    aliasedMemory.unmapMemory();

    const auto queueFamily = device->getPhysicalDevice()->getComputeFamilyIndex();
    vk::raii::CommandPool pool{&(*device), {vk::CommandPoolCreateFlagBits::eResetCommandBuffer, queueFamily}};
    auto command =
        std::move(vk::raii::CommandBuffers{&(*device), {*pool, vk::CommandBufferLevel::ePrimary, 1}}.front());
    vk::raii::Queue queue{&(*device), queueFamily, 0};
    const auto submit = [&] {
        command.end();
        queue.submit(vk::SubmitInfo{0, nullptr, nullptr, 1, &(*command)});
        queue.waitIdle();
    };
    command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    const vk::ImageMemoryBarrier imageBarrier{{},
                                              vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
                                              vk::ImageLayout::eUndefined,
                                              vk::ImageLayout::eTensorAliasingARM,
                                              VK_QUEUE_FAMILY_IGNORED,
                                              VK_QUEUE_FAMILY_IGNORED,
                                              *image,
                                              {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}};
    command.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eComputeShader, {}, {},
                            {}, imageBarrier);
    submit();

    const vk::TensorViewCreateInfoARM tensorViewCreateInfo{
        {},
        *destinationTensor,
        vk::Format::eR8Uint,
    };
    vk::raii::TensorViewARM tensorView{&(*device), tensorViewCreateInfo};

    auto placeholderTensor = makeShaderTensor(device, {vk::Format::eR8Uint, dimensions});
    const TensorComputePipeline::DescriptorMap descriptorMap = {{{0, {placeholderTensor}}}};
    const auto spirv = compileGlsl(fileToString("tensor_image_alias.comp"));
    TensorComputePipeline computePipeline{device, descriptorMap, spirv};
    auto [descriptorPool, descriptorSets] = computePipeline.createDescriptorSets(descriptorMap);

    const vk::WriteDescriptorSetTensorARM tensorWriteInfo{
        1,
        &(*tensorView),
    };
    const vk::WriteDescriptorSet descriptorWrite{
        *descriptorSets.front(), 0, 0, 1, vk::DescriptorType::eTensorARM, nullptr, nullptr, nullptr, &tensorWriteInfo,
    };
    (&(*device)).updateDescriptorSets({descriptorWrite}, {});
    computePipeline.dispatchSubmit(descriptorSets, width, height, 1);

    command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    const vk::MemoryBarrier hostBarrier{vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead};
    command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {},
                            hostBarrier, {}, {});
    submit();

    mappedMemory = static_cast<uint8_t *>(aliasedMemory.mapMemory(0, VK_WHOLE_SIZE));
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const auto expected = static_cast<uint8_t>(((y + 1) * 16) + x);
            EXPECT_EQ(mappedMemory[memoryOffset + imageLayout.offset + (y * imageLayout.rowPitch) + x], expected)
                << "Mismatch at image coordinate (" << x << ", " << y << ")";
        }
    }
    aliasedMemory.unmapMemory();

    // Exercise the copy descriptors that previously covered only the original packed buffer.
    vk::raii::DeviceMemory packedMemory{nullptr};
    auto packedDescription = tensorDescription;
    packedDescription.setTiling(vk::TensorTilingARM::eLinear)
        .setUsage(vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eTransferSrc |
                  vk::TensorUsageFlagBitsARM::eTransferDst);
    const vk::TensorCreateInfoARM packedInfo{{}, &packedDescription, vk::SharingMode::eExclusive};
    vk::raii::TensorARM packed{&(*device), packedInfo};
    const auto packedRequirements = (&(*device)).getTensorMemoryRequirementsARM({*packed}).memoryRequirements;
    const auto packedTypes = device->getPhysicalDevice()->getMemoryTypeIndices(
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
        packedRequirements.memoryTypeBits);
    ASSERT_FALSE(packedTypes.empty());
    packedMemory = vk::raii::DeviceMemory{&(*device), {packedRequirements.size, packedTypes.front(), &allocateFlags}};
    (&(*device)).bindTensorMemoryARM(vk::BindTensorMemoryInfoARM{*packed, *packedMemory, 0});
    const vk::TensorCopyARM region{static_cast<uint32_t>(dimensions.size())};
    const auto copy = [&](vk::TensorARM src, vk::TensorARM dst) {
        command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        const vk::MemoryBarrier before{vk::AccessFlagBits::eMemoryWrite,
                                       vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
                                vk::PipelineStageFlagBits::eAllCommands, {}, before, {}, {});
        command.copyTensorARM(vk::CopyTensorInfoARM{src, dst, 1, &region});
        const vk::MemoryBarrier after{vk::AccessFlagBits::eMemoryWrite, vk::AccessFlagBits::eHostRead};
        command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eHost, {}, after,
                                {}, {});
        submit();
    };
    copy(*destinationTensor, *packed);
    auto *packedBytes = static_cast<uint8_t *>(packedMemory.mapMemory(0, VK_WHOLE_SIZE));
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            EXPECT_EQ(packedBytes[y * width + x], static_cast<uint8_t>(((y + 1) * 16) + x));
            packedBytes[y * width + x] = static_cast<uint8_t>(200 - (y * width + x));
        }
    }
    packedMemory.unmapMemory();
    copy(*packed, *destinationTensor);
    mappedMemory = static_cast<uint8_t *>(aliasedMemory.mapMemory(0, VK_WHOLE_SIZE));
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            EXPECT_EQ(mappedMemory[memoryOffset + imageLayout.offset + y * imageLayout.rowPitch + x],
                      static_cast<uint8_t>(200 - (y * width + x)));
        }
    }
    EXPECT_TRUE(std::all_of(mappedMemory, mappedMemory + memoryOffset, [](uint8_t byte) { return byte == 0; }));
    aliasedMemory.unmapMemory();
}

INSTANTIATE_TEST_SUITE_P(BindingOrders, TensorImageAliasing, testing::Values(0u, 1u, 2u, 3u));

TEST_F(MLEmulationLayerGraphForVulkan, CopyNonPackedTensorTwice) {
    const std::vector<int64_t> dimensions{2, 4};
    auto source = makeShaderTensor(device, {vk::Format::eR8Sint, dimensions}, vk::TensorUsageFlagBitsARM::eTransferSrc);
    auto first =
        makeShaderTensor(device, {vk::Format::eR8Sint, dimensions, {8, 1}}, vk::TensorUsageFlagBitsARM::eTransferDst);
    auto second =
        makeShaderTensor(device, {vk::Format::eR8Sint, dimensions, {8, 1}}, vk::TensorUsageFlagBitsARM::eTransferDst);
    const vk::CommandPoolCreateInfo poolInfo{vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                             device->getPhysicalDevice()->getComputeFamilyIndex()};
    vk::raii::CommandPool pool(&(*device), poolInfo);
    const vk::CommandBufferAllocateInfo allocation{*pool, vk::CommandBufferLevel::ePrimary, 1};
    vk::raii::CommandBuffers commands(&(*device), allocation);
    auto &command = commands.front();
    const vk::TensorCopyARM region{static_cast<uint32_t>(dimensions.size())};
    vk::raii::Queue queue(&(*device), device->getPhysicalDevice()->getComputeFamilyIndex(), 0);
    const vk::SubmitInfo submit{0, nullptr, nullptr, 1, &(*command), 0, nullptr};
    for (uint8_t recording = 0; recording < 4; ++recording) {
        if (recording == 2) {
            command.reset();
        } else if (recording == 3) {
            pool.reset();
        }
        std::iota(source->data(), source->data() + source->size(), static_cast<uint8_t>(1 + (recording * 8)));
        std::fill(first->data(), first->data() + first->size(), 0);
        std::fill(second->data(), second->data() + second->size(), 0);
        command.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        for (const auto &destination : {first, second}) {
            const vk::CopyTensorInfoARM copy{&(*source), &(*destination), 1, &region};
            command.copyTensorARM(copy);
        }
        command.end();
        queue.submit({submit});
        queue.waitIdle();
        for (const auto &destination : {first, second}) {
            for (size_t i = 0; i < source->size(); ++i) {
                EXPECT_EQ(destination->data()[((i / 4) * 8) + (i % 4)], source->data()[i]);
            }
        }
    }
}

TEST_F(MLEmulationLayerGraphForVulkan, CopyLargeNonPackedTensor) {
    const std::vector<int64_t> dimensions{1, 1920, 1080, 3};
    const std::vector<int64_t> strides = {12441600, 6480, 6, 2};

    auto inputTensor =
        makeShaderTensor(device, {vk::Format::eR8Sint, dimensions}, vk::TensorUsageFlagBitsARM::eTransferSrc);
    auto outputTensor =
        makeShaderTensor(device, {vk::Format::eR8Sint, dimensions, strides}, vk::TensorUsageFlagBitsARM::eTransferDst);
    const auto elementCount = inputTensor->size();
    std::vector<uint8_t> expected(elementCount);
    for (size_t i = 0; i < elementCount; ++i) {
        expected[i] = -128 + static_cast<int>(i % 256);
    }
    std::memcpy(inputTensor->data(), expected.data(), expected.size());
    // command pool
    const vk::CommandPoolCreateInfo commandPoolCreateInfo{
        {},                                                  // flags
        device->getPhysicalDevice()->getComputeFamilyIndex() // queue family index
    };
    auto commandPool = vk::raii::CommandPool(&(*device), commandPoolCreateInfo);

    // command buffer
    const vk::CommandBufferAllocateInfo commandBufferAllocInfo{
        *commandPool,                     // command pool
        vk::CommandBufferLevel::ePrimary, // command buffer level
        1                                 // command buffer count
    };
    vk::raii::CommandBuffers commandBuffers(&(*device), commandBufferAllocInfo);
    auto commandBuffer = std::move(commandBuffers.front());

    // command copy tensor
    const vk::CommandBufferBeginInfo commandBufferBeginInfo{
        vk::CommandBufferUsageFlagBits::eOneTimeSubmit, // flags
    };
    commandBuffer.begin(commandBufferBeginInfo);
    const vk::TensorCopyARM region{static_cast<uint32_t>(dimensions.size())};
    const vk::CopyTensorInfoARM copyInfo{
        &(*inputTensor),  // srcTensor
        &(*outputTensor), // dstTensor
        1,                // regionCount
        &region           // pRegions
    };
    commandBuffer.copyTensorARM(copyInfo);
    commandBuffer.end();

    // submit
    vk::raii::Queue queue(&(*device), device->getPhysicalDevice()->getComputeFamilyIndex(), 0);
    vk::raii::Fence fence(&(*device), vk::FenceCreateInfo());
    const vk::SubmitInfo submitInfo{
        0,                 // wait semaphore count
        nullptr,           // wait semaphore
        nullptr,           // pipeline stage flags
        1,                 // command buffer count
        &(*commandBuffer), // command buffers
        0,                 // signal semaphore count
    };
    auto begin = std::chrono::steady_clock::now();

    queue.submit({1, &submitInfo}, *fence);
    while (vk::Result::eTimeout == (&(*device)).waitForFences({*fence}, vk::True, uint64_t(-1))) {
        // Wait again
    }

    auto end = std::chrono::steady_clock::now();

    std::cout << "Runtime " << std::dec << std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count()
              << " ms" << std::endl;

    // Mapped device memory can be uncached on the CPU. Read it in bulk before
    // checking every logical element against the original host-side input.
    std::vector<uint8_t> actual(outputTensor->size());
    std::memcpy(actual.data(), outputTensor->data(), actual.size());
    // This layout stores each byte at twice its packed offset.
    for (size_t i = 0; i < elementCount; ++i) {
        ASSERT_EQ(actual[2 * i], expected[i]) << "element " << i;
    }
}

} // namespace
} // namespace mlsdk::el::tests
