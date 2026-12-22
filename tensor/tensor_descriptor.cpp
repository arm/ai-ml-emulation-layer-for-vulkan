/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "tensor_descriptor.hpp"
#include "tensor_arm.hpp"

namespace mlsdk::el::layer {

VkResult TensorDescriptor::create(const Device &dev, const VkTensorViewCreateInfoARM *createInfo,
                                  const VkAllocationCallbacks *allocator) {
    VkResult result;
    const auto &planes = reinterpret_cast<const TensorARM *>(createInfo->tensor)->getPlanes();
    // create buffer
    const auto *pCaptureDescriptorInfo = findType<VkOpaqueCaptureDescriptorDataCreateInfoEXT>(
        createInfo->pNext, VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT);
    VkBufferCreateFlags flags = (createInfo->flags & VK_TENSOR_VIEW_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_ARM)
                                    ? VK_BUFFER_CREATE_DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT
                                    : 0;
    const VkBufferCreateInfo bufferCreateInfo = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pCaptureDescriptorInfo,
        flags,
        sizeof(DescriptorBuffer) * planes.size(),
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_SHARING_MODE_EXCLUSIVE,
        0,
        nullptr,
    };
    VkBuffer buffer;
    result = dev.loader->vkCreateBuffer(dev.device, &bufferCreateInfo, allocator, &buffer);
    if (result != VK_SUCCESS) {
        return result;
    }
    m_buffer = buffer;
    // allocate memory
    VkMemoryRequirements memoryRequirements;
    dev.loader->vkGetBufferMemoryRequirements(dev.device, m_buffer, &memoryRequirements);
    VkPhysicalDeviceMemoryProperties memoryProperties;
    dev.loader->vkGetPhysicalDeviceMemoryProperties(dev.physicalDevice->physicalDevice, &memoryProperties);
    const auto memoryTypeIndex = findMemoryType(memoryProperties, memoryRequirements.memoryTypeBits);
    if (!memoryTypeIndex) {
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }

    const VkMemoryAllocateInfo allocInfo = {
        VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        nullptr,
        memoryRequirements.size,
        *memoryTypeIndex,
    };
    VkDeviceMemory memory;
    result = dev.loader->vkAllocateMemory(dev.device, &allocInfo, allocator, &memory);
    if (result != VK_SUCCESS) {
        return result;
    }
    m_memory = memory;
    result = dev.loader->vkBindBufferMemory(dev.device, m_buffer, m_memory, 0);
    return result;
}

VkBuffer TensorDescriptor::getTensorDescriptorBuffer(const Device &dev, VkTensorARM tensorHandle) {
    const auto &planes = reinterpret_cast<const TensorARM *>(tensorHandle)->getPlanes();

    DescriptorBuffer *descriptor;
    VkResult result =
        dev.loader->vkMapMemory(dev.device, m_memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void **>(&descriptor));
    if (result != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }

    VkBufferDeviceAddressInfo addressInfo = {
        VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        nullptr,
        VK_NULL_HANDLE,
    };
    for (size_t i = 0; i < planes.size(); ++i) {
        const auto &plane = planes[i];
        auto &record = descriptor[i];

        addressInfo.buffer = plane.buffer;
        record = {};
        record.address = dev.loader->vkGetBufferDeviceAddress(dev.device, &addressInfo);
        std::copy(plane.layout.dimensions.begin(), plane.layout.dimensions.end(), std::begin(record.dimensions));
        std::copy(plane.layout.strides.begin(), plane.layout.strides.end(), std::begin(record.strides));
    }

    dev.loader->vkUnmapMemory(dev.device, m_memory);

    return m_buffer;
}

std::optional<uint32_t> TensorDescriptor::findMemoryType(const VkPhysicalDeviceMemoryProperties &memoryProperties,
                                                         uint32_t typeFilter) {
    constexpr VkMemoryPropertyFlags required =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
        const auto propertyFlags = memoryProperties.memoryTypes[i].propertyFlags;
        if ((typeFilter & (1U << i)) && (propertyFlags & required) == required) {
            return i;
        }
    }
    return std::nullopt;
}

void TensorDescriptor::destroy(const Device &dev, const VkAllocationCallbacks *pAllocator) {
    if (m_buffer != VK_NULL_HANDLE) {
        dev.loader->vkDestroyBuffer(dev.device, m_buffer, pAllocator);
        m_buffer = VK_NULL_HANDLE;
    }
    if (m_memory != VK_NULL_HANDLE) {
        dev.loader->vkFreeMemory(dev.device, m_memory, pAllocator);
        m_memory = VK_NULL_HANDLE;
    }
}

} // namespace mlsdk::el::layer
