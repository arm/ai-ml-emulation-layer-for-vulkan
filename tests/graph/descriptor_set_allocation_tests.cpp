/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include <gtest/gtest.h>

#include "descriptor_set_allocation.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <type_traits>

namespace {

template <typename Handle> Handle fakeHandle(uintptr_t value) {
    if constexpr (std::is_pointer_v<Handle>) {
        return reinterpret_cast<Handle>(value);
    } else {
        return static_cast<Handle>(value);
    }
}

TEST(GraphDescriptorSetAllocation, TrackingFailureSkipsNonFreeablePoolAllocation) {
    using mlsdk::el::layer::allocateGraphDescriptorSets;
    std::map<VkDescriptorSet, std::shared_ptr<int>> tracking;
    std::recursive_mutex mutex;
    // Represent a pool created without VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT.
    const auto pool = fakeHandle<VkDescriptorPool>(1);
    const std::array layouts{fakeHandle<VkDescriptorSetLayout>(2), fakeHandle<VkDescriptorSetLayout>(3)};
    const VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool,
                                           static_cast<uint32_t>(layouts.size()), layouts.data()};
    std::array outputs{fakeHandle<VkDescriptorSet>(4), fakeHandle<VkDescriptorSet>(5)};
    unsigned metadataAttempts = 0;
    unsigned downstreamCalls = 0;
    std::weak_ptr<int> firstMetadata;

    const auto createMetadata = [&](VkDescriptorSetLayout layout) -> std::shared_ptr<int> {
        if (++metadataAttempts == 2) {
            EXPECT_EQ(layout, layouts[1]);
            EXPECT_FALSE(firstMetadata.expired());
            EXPECT_TRUE(tracking.empty());
            throw std::bad_alloc{};
        }
        EXPECT_EQ(layout, layouts[0]);
        auto metadata = std::make_shared<int>(0);
        firstMetadata = metadata;
        return metadata;
    };
    const auto allocateDownstream = [&](const VkDescriptorSetAllocateInfo *, VkDescriptorSet *) {
        ++downstreamCalls;
        return VK_ERROR_OUT_OF_POOL_MEMORY;
    };

    EXPECT_EQ(allocateGraphDescriptorSets(tracking, mutex, &info, outputs.data(), createMetadata, allocateDownstream),
              VK_ERROR_OUT_OF_HOST_MEMORY);
    EXPECT_EQ(metadataAttempts, 2u);
    EXPECT_EQ(downstreamCalls, 0u);
    EXPECT_EQ(outputs[0], VK_NULL_HANDLE);
    EXPECT_EQ(outputs[1], VK_NULL_HANDLE);
    EXPECT_TRUE(tracking.empty());
    EXPECT_TRUE(firstMetadata.expired());
}

} // namespace
