/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include <gtest/gtest.h>

#include "descriptor_binding.hpp"
#include "tensor_descriptor.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>
#include <vector>

namespace {

TEST(TensorDescriptors, RequiresAllowedHostVisibleAndCoherentMemory) {
    using mlsdk::el::layer::TensorDescriptor;
    VkPhysicalDeviceMemoryProperties properties{};
    properties.memoryTypeCount = 3;
    properties.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    properties.memoryTypes[1].propertyFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    properties.memoryTypes[2].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    EXPECT_EQ(TensorDescriptor::findMemoryType(properties, 0b111u), std::optional<uint32_t>{2u});
    EXPECT_EQ(TensorDescriptor::findMemoryType(properties, 0b011u), std::nullopt);

    properties.memoryTypes[0].propertyFlags |= VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    EXPECT_EQ(TensorDescriptor::findMemoryType(properties, 0b001u), std::optional<uint32_t>{0u});
}

TEST(TensorDescriptors, NonTensorBindingFlagsAreNotDuplicated) {
    const std::vector<VkDescriptorSetLayoutBinding> bindings{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    const std::vector<VkDescriptorBindingFlags> flags{
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
        0,
    };
    const VkDescriptorSetLayoutBindingFlagsCreateInfo bindingInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        nullptr,
        static_cast<uint32_t>(flags.size()),
        flags.data(),
    };

    const auto substitutedBindings = mlsdk::el::layer::descriptor_binding::substituteTensorBinding(
        static_cast<uint32_t>(bindings.size()), bindings.data());
    const auto substitutedFlags = mlsdk::el::layer::descriptor_binding::substituteTensorBindingFlags(
        static_cast<uint32_t>(bindings.size()), bindings.data(), bindingInfo, true);

    EXPECT_EQ(substitutedBindings.size(), bindings.size());
    EXPECT_EQ(substitutedFlags, flags);
}

TEST(TensorDescriptors, TensorBindingFlagsMatchUniformBufferSupport) { // cppcheck-suppress syntaxError
    const std::vector<VkDescriptorSetLayoutBinding> bindings{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_TENSOR_ARM, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    const std::vector<VkDescriptorBindingFlags> flags{
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
    };
    const VkDescriptorSetLayoutBindingFlagsCreateInfo bindingInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        nullptr,
        static_cast<uint32_t>(flags.size()),
        flags.data(),
    };

    const auto substitutedBindings = mlsdk::el::layer::descriptor_binding::substituteTensorBinding(
        static_cast<uint32_t>(bindings.size()), bindings.data());
    const auto substitutedFlags = mlsdk::el::layer::descriptor_binding::substituteTensorBindingFlags(
        static_cast<uint32_t>(bindings.size()), bindings.data(), bindingInfo, false);
    const auto expectedTensorFlags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;

    ASSERT_EQ(substitutedBindings.size(), 2u);
    ASSERT_EQ(substitutedFlags.size(), 2u);
    EXPECT_EQ(substitutedFlags[0], flags[0]);
    EXPECT_EQ(substitutedFlags[1], expectedTensorFlags);
    EXPECT_EQ(flags[1], VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
}

template <typename Handle> Handle fakeHandle(uintptr_t value) {
    if constexpr (std::is_pointer_v<Handle>) {
        return reinterpret_cast<Handle>(value);
    } else {
        return static_cast<Handle>(value);
    }
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL instanceProc(VkInstance, const char *) { return nullptr; }
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL deviceProc(VkDevice, const char *) { return nullptr; }

TEST(TensorDescriptors, TranslatesNullTensorDescriptorArray) {
    using namespace mlsdk::el::layer;
    const auto instance = std::make_shared<Instance>(VK_NULL_HANDLE, instanceProc, nullptr, nullptr, nullptr);
    const auto physical = std::make_shared<PhysicalDevice>(instance, VK_NULL_HANDLE);
    const Device device(physical, VK_NULL_HANDLE, instanceProc, deviceProc, nullptr);
    const std::array<VkTensorViewARM, 2> views{VK_NULL_HANDLE, VK_NULL_HANDLE};
    const VkWriteDescriptorSetTensorARM tensors{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM, nullptr,
                                                static_cast<uint32_t>(views.size()), views.data()};
    const auto set = fakeHandle<VkDescriptorSet>(7);
    const VkWriteDescriptorSet input{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &tensors, set,     3,      4, 2,
                                     VK_DESCRIPTOR_TYPE_TENSOR_ARM,          nullptr,  nullptr, nullptr};

    const auto [writes, bufferInfos, imageInfos] =
        descriptor_binding::substituteTensorWriteDescriptorSet(device, 1, &input);
    ASSERT_EQ(writes.size(), views.size());
    for (size_t i = 0; i < writes.size(); ++i) {
        SCOPED_TRACE(i);
        const auto &write = writes[i];
        EXPECT_EQ(write.dstSet, set);
        EXPECT_EQ(write.dstBinding, input.dstBinding);
        EXPECT_EQ(write.dstArrayElement, input.dstArrayElement + i);
        EXPECT_EQ(write.descriptorCount, 1u);
        EXPECT_EQ(write.descriptorType, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        EXPECT_EQ(write.pNext, nullptr);
        ASSERT_NE(write.pBufferInfo, nullptr);
        EXPECT_EQ(write.pBufferInfo->buffer, VK_NULL_HANDLE);
        EXPECT_EQ(write.pBufferInfo->offset, 0u);
        EXPECT_EQ(write.pBufferInfo->range, VK_WHOLE_SIZE);
    }
}

TEST(TensorDescriptors, TranslatesAliasedImageArraysInOneBatch) {
    using namespace mlsdk::el::layer;
    const auto instance = std::make_shared<Instance>(VK_NULL_HANDLE, instanceProc, nullptr, nullptr, nullptr);
    const auto physical = std::make_shared<PhysicalDevice>(instance, VK_NULL_HANDLE);
    const Device device(physical, VK_NULL_HANDLE, instanceProc, deviceProc, nullptr);

    const auto alias = VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM;
    const auto readOnly = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    const std::array<VkDescriptorImageInfo, 3> images{{
        {fakeHandle<VkSampler>(1), fakeHandle<VkImageView>(4), alias},
        {fakeHandle<VkSampler>(2), fakeHandle<VkImageView>(5), readOnly},
        {fakeHandle<VkSampler>(3), fakeHandle<VkImageView>(6), alias},
    }};
    const auto set = fakeHandle<VkDescriptorSet>(7);
    const uint32_t data = 0;
    const VkWriteDescriptorSetInlineUniformBlock extension{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
                                                           nullptr, sizeof(data), &data};
    const std::array<VkWriteDescriptorSet, 4> inputs{{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &extension, set, 2, 1, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images[1],
         nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 3, 4, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         images.data(), nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 4, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images[1],
         nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 5, 0, 3, VK_DESCRIPTOR_TYPE_SAMPLER, images.data(),
         nullptr, nullptr},
    }};

    const auto [writes, bufferInfos, imageInfos] = descriptor_binding::substituteTensorWriteDescriptorSet(
        device, static_cast<uint32_t>(inputs.size()), inputs.data());
    ASSERT_EQ(writes.size(), inputs.size());
    ASSERT_NE(writes[0].pImageInfo, inputs[0].pImageInfo);
    ASSERT_NE(writes[1].pImageInfo, inputs[1].pImageInfo);
    EXPECT_EQ(writes[2].pImageInfo, inputs[2].pImageInfo);
    EXPECT_EQ(writes[3].pImageInfo, inputs[3].pImageInfo);
    for (size_t i = 0; i < 2; ++i) {
        SCOPED_TRACE(i);
        const auto &write = writes[i];
        const auto &input = inputs[i];
        EXPECT_EQ(write.pNext, input.pNext);
        EXPECT_EQ(write.dstSet, input.dstSet);
        EXPECT_EQ(write.dstBinding, input.dstBinding);
        EXPECT_EQ(write.dstArrayElement, input.dstArrayElement);
        EXPECT_EQ(write.descriptorType, input.descriptorType);
        ASSERT_EQ(write.descriptorCount, input.descriptorCount);
        ASSERT_NE(write.pImageInfo, nullptr);
        for (uint32_t j = 0; j < write.descriptorCount; ++j) {
            const auto &original = input.pImageInfo[j];
            const auto &translated = write.pImageInfo[j];
            EXPECT_EQ(translated.imageLayout,
                      original.imageLayout == alias ? VK_IMAGE_LAYOUT_GENERAL : original.imageLayout);
            EXPECT_EQ(translated.sampler, original.sampler);
            EXPECT_EQ(translated.imageView, original.imageView);
        }
    }
    EXPECT_EQ(images[0].imageLayout, alias);
    EXPECT_EQ(images[1].imageLayout, readOnly);
    EXPECT_EQ(images[2].imageLayout, alias);
}

} // namespace
