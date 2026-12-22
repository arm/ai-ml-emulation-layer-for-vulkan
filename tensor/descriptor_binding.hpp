/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

#include "mlel/utils.hpp"
#include "tensor_view.hpp"

#include <algorithm>
#include <list>
#include <set>
#include <vector>
#include <vulkan/vulkan.hpp>

namespace mlsdk::el::layer::descriptor_binding {

template <typename T> inline bool hasTensor(const T &obj) {
    return obj.descriptorType == VK_DESCRIPTOR_TYPE_TENSOR_ARM;
}

inline bool hasTensor(const VkDescriptorPoolSize &obj) { return obj.type == VK_DESCRIPTOR_TYPE_TENSOR_ARM; }

inline std::vector<VkDescriptorSetLayoutBinding>
substituteTensorBinding(uint32_t bindingCount, const VkDescriptorSetLayoutBinding *pBindings) {
    std::vector<VkDescriptorSetLayoutBinding> descriptorSetLayoutBindings{pBindings, pBindings + bindingCount};

    // Replace tensor bindings with uniform buffers containing tensor metadata.
    for (uint32_t i = 0; i < bindingCount; i++) {
        if (hasTensor(pBindings[i])) {
            // Change binding to uniform buffer
            descriptorSetLayoutBindings[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        }
    }

    return descriptorSetLayoutBindings;
}

inline std::vector<VkDescriptorBindingFlags>
substituteTensorBindingFlags(uint32_t bindingCount, const VkDescriptorSetLayoutBinding *pBindings,
                             const VkDescriptorSetLayoutBindingFlagsCreateInfo &bindingInfo,
                             const bool supportsBufferUpdateAfterBind) {
    std::vector<VkDescriptorBindingFlags> bindingFlags(bindingCount, 0);
    if (bindingInfo.pBindingFlags) {
        const auto flagCount = std::min(bindingCount, bindingInfo.bindingCount);
        std::copy_n(bindingInfo.pBindingFlags, flagCount, bindingFlags.begin());
    }
    if (!supportsBufferUpdateAfterBind) {
        for (uint32_t i = 0; i < bindingCount; ++i) {
            if (hasTensor(pBindings[i])) {
                bindingFlags[i] &= static_cast<VkDescriptorBindingFlags>(~VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
            }
        }
    }

    return bindingFlags;
}

inline bool usesImageLayout(VkDescriptorType type) {
    switch (type) {
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
    case VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM:
    case VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM:
        return true;
    default:
        return false;
    }
}

inline std::tuple<std::vector<VkWriteDescriptorSet>, std::list<VkDescriptorBufferInfo>,
                  std::vector<std::vector<VkDescriptorImageInfo>>>
substituteTensorWriteDescriptorSet(const Device &dev, uint32_t descriptorWriteCount,
                                   const VkWriteDescriptorSet *pDescriptorWrites) {
    std::vector<VkWriteDescriptorSet> writes;
    std::list<VkDescriptorBufferInfo> bufferInfos;
    std::vector<std::vector<VkDescriptorImageInfo>> imageInfos;

    // Loop over write descriptors and replace tensor bindings with uniform buffer for tensor description
    for (uint32_t i = 0; i < descriptorWriteCount; i++) {
        const auto &write = pDescriptorWrites[i];
        if (!hasTensor(write)) {
            auto &writeCopy = writes.emplace_back(write);
            if (!usesImageLayout(write.descriptorType) || !write.pImageInfo) {
                continue;
            }
            const auto *end = write.pImageInfo + write.descriptorCount;
            const auto aliasesTensor = [](const VkDescriptorImageInfo &info) {
                return info.imageLayout == VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM;
            };
            if (std::any_of(write.pImageInfo, end, aliasesTensor)) {
                auto &images = imageInfos.emplace_back(write.pImageInfo, end);
                for (auto &image : images) {
                    if (aliasesTensor(image)) {
                        image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    }
                }
                writeCopy.pImageInfo = images.data();
            }
            continue;
        }

        const auto *const tensorInfo =
            findType<VkWriteDescriptorSetTensorARM>(write.pNext, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM);
        if (tensorInfo == nullptr) {
            throw std::runtime_error("Write descriptor is missing tensor descriptor tensor info");
        }

        for (uint32_t j = 0; j < tensorInfo->tensorViewCount; j++) {
            auto *const tensorViewARM = reinterpret_cast<TensorViewARM *>(tensorInfo->pTensorViews[j]);

            bufferInfos.emplace_back(VkDescriptorBufferInfo{
                tensorViewARM ? tensorViewARM->getDescriptorBuffer(dev) : VK_NULL_HANDLE, // buffer
                0,                                                                        // offset,
                VK_WHOLE_SIZE,                                                            // range
            });

            writes.emplace_back(VkWriteDescriptorSet{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, // sType
                nullptr,                                // pNext
                write.dstSet,                           // dstSet
                write.dstBinding,                       // dstBinding
                write.dstArrayElement + j,              // dstArrayElement
                1,                                      // descriptorCount
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,      // descriptorType
                nullptr,                                // pImageInfo
                &bufferInfos.back(),                    // pBufferInfo
                nullptr                                 // pTexelBufferView
            });
        }
    }

    return {std::move(writes), std::move(bufferInfos), std::move(imageInfos)};
}

inline std::vector<VkDescriptorPoolSize>
substituteTensorDescriptorPoolSizes(const std::vector<VkDescriptorPoolSize> &poolSizes) {
    std::vector<VkDescriptorPoolSize> descriptorPoolSizes;
    uint32_t tensorCount = 0;

    // Loop over the descriptor sizes and remove tensor descriptors
    for (const auto &poolSize : poolSizes) {
        if (hasTensor(poolSize)) {
            tensorCount += poolSize.descriptorCount;
            continue;
        }

        descriptorPoolSizes.emplace_back(poolSize);
    }

    // For each tensor descriptor increase the number of uniform descriptors
    if (tensorCount > 0) {
        auto desc = std::find_if(descriptorPoolSizes.begin(), descriptorPoolSizes.end(), [](const auto &poolSize) {
            return poolSize.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        });

        if (desc == descriptorPoolSizes.end()) {
            descriptorPoolSizes.emplace_back(VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, tensorCount});
        } else {
            desc->descriptorCount += tensorCount;
        }
    }

    return descriptorPoolSizes;
}

} // namespace mlsdk::el::layer::descriptor_binding
