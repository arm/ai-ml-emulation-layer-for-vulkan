/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

#include "mlel/vulkan_layer.hpp"
#include "tensor_descriptor_layout.hpp"
#include <vulkan/vulkan.hpp>

#include <optional>

namespace mlsdk::el::layer {

class TensorDescriptor {
  public:
    using DescriptorBuffer = TensorDescriptorLayout;

    TensorDescriptor() = default;
    virtual ~TensorDescriptor() = default;
    TensorDescriptor(const TensorDescriptor &) = delete;
    TensorDescriptor &operator=(const TensorDescriptor &) = delete;

    // Call destroy() even if create() fails. It releases any resources
    // that create() acquired before the failure.
    VkResult create(const Device &dev, const VkTensorViewCreateInfoARM *createInfo,
                    const VkAllocationCallbacks *allocator);
    void destroy(const Device &dev, const VkAllocationCallbacks *pAllocator);
    VkBuffer getTensorDescriptorBuffer(const Device &dev, VkTensorARM tensorHandle);
    static std::optional<uint32_t> findMemoryType(const VkPhysicalDeviceMemoryProperties &memoryProperties,
                                                  uint32_t typeFilter);

  private:
    VkDeviceMemory m_memory = VK_NULL_HANDLE;
    VkBuffer m_buffer = VK_NULL_HANDLE;
};
} // namespace mlsdk::el::layer
