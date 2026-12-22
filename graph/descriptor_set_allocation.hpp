/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

#include <algorithm>
#include <mutex>
#include <new>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

namespace mlsdk::el::layer {

template <typename DescriptorSetMap, typename CreateMetadata, typename AllocateDownstream>
VkResult allocateGraphDescriptorSets(DescriptorSetMap &descriptorSetMap, std::recursive_mutex &mutex,
                                     const VkDescriptorSetAllocateInfo *allocateInfo, VkDescriptorSet *descriptorSets,
                                     const CreateMetadata &createMetadata,
                                     const AllocateDownstream &allocateDownstream) {
    std::vector<typename DescriptorSetMap::node_type> entries;
    try {
        // Prepare tracking before allocating sets from pools that may prohibit individual frees.
        entries.reserve(allocateInfo->descriptorSetCount);
        const auto allocator = [&] {
            const std::lock_guard<std::recursive_mutex> lock(mutex);
            return descriptorSetMap.get_allocator();
        }();
        DescriptorSetMap pending(allocator);
        for (uint32_t i = 0; i < allocateInfo->descriptorSetCount; ++i) {
            const auto entry = pending.emplace(VK_NULL_HANDLE, createMetadata(allocateInfo->pSetLayouts[i]));
            entries.push_back(pending.extract(entry.first));
        }
    } catch (const std::bad_alloc &) {
        std::fill_n(descriptorSets, allocateInfo->descriptorSetCount, VK_NULL_HANDLE);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }

    const auto result = allocateDownstream(allocateInfo, descriptorSets);
    if (result == VK_SUCCESS) {
        const std::lock_guard<std::recursive_mutex> lock(mutex);
        for (uint32_t i = 0; i < allocateInfo->descriptorSetCount; ++i) {
            auto &entry = entries[i];
            entry.key() = descriptorSets[i];
            auto inserted = descriptorSetMap.insert(std::move(entry));
            if (!inserted.inserted) {
                inserted.position->second.swap(inserted.node.mapped());
                // Release the replaced metadata outside the state lock.
                entry = std::move(inserted.node);
            }
        }
    }

    return result;
}

} // namespace mlsdk::el::layer
