/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vulkan/vulkan.h>

namespace mlsdk::el::tests {

struct SingleAllocation {
    bool failFirst = false;
    unsigned attempts = 0;
    unsigned frees = 0;
    unsigned unexpectedFrees = 0;

    VkAllocationCallbacks callbacks() { return {this, allocate, reallocate, free, nullptr, nullptr}; }

  private:
    static VKAPI_ATTR void *VKAPI_CALL allocate(void *userData, size_t size, size_t alignment,
                                                VkSystemAllocationScope) {
        auto &allocation = *static_cast<SingleAllocation *>(userData);
        if (++allocation.attempts != 1 || allocation.failFirst) {
            return nullptr;
        }

        auto space = allocation.storage.size();
        void *memory = allocation.storage.data();
        allocation.pointer = std::align(alignment, size, memory, space);
        return allocation.pointer;
    }

    static VKAPI_ATTR void *VKAPI_CALL reallocate(void *, void *, size_t, size_t, VkSystemAllocationScope) {
        return nullptr;
    }

    static VKAPI_ATTR void VKAPI_CALL free(void *userData, void *pointer) {
        if (pointer) {
            auto &allocation = *static_cast<SingleAllocation *>(userData);
            if (pointer == allocation.pointer) {
                ++allocation.frees;
            } else {
                ++allocation.unexpectedFrees;
            }
        }
    }

    alignas(std::max_align_t) std::array<std::byte, 256> storage;
    void *pointer = nullptr;
};

} // namespace mlsdk::el::tests
