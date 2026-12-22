/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

/*******************************************************************************
 * Includes
 *******************************************************************************/

#include <vulkan/vulkan.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace mlsdk::el::log {
class Log;
}

namespace mlsdk::el::compute {

/*******************************************************************************
 * Tensor
 *******************************************************************************/

class TensorDescriptor;

class Tensor {
  public:
    Tensor(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
           std::shared_ptr<TensorDescriptor> _tensorDescriptor, VkTensorARM _tensorARM, VkTensorViewARM _tensorViewARM);

    Tensor(const Tensor &) = delete;
    Tensor &operator=(const Tensor &) = delete;
    ~Tensor();

    const std::shared_ptr<TensorDescriptor> &getTensorDescriptor() const;
    VkTensorARM getVkTensorARM() const;
    VkTensorViewARM getVkTensorViewARM() const;

    VkDeviceSize bindTensorMemory(VkDeviceMemory deviceMemory, VkDeviceSize offset) const;

  private:
    std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> loader;
    VkDevice device;
    std::shared_ptr<TensorDescriptor> tensorDescriptor;
    VkTensorARM tensorARM;
    VkTensorViewARM tensorViewARM;
};

/*******************************************************************************
 * TensorDescriptor
 *******************************************************************************/

namespace graph_op {
class ComputePipelineBase;
}
using ComputePipelineBase = graph_op::ComputePipelineBase;

class TensorDescriptor {
  public:
    struct BlockScaling {
        VkFormat scaleFormat = VK_FORMAT_UNDEFINED;
        std::vector<uint32_t> blockShape;
    };

    TensorDescriptor(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                     VkPhysicalDevice _physicalDevice, VkDevice _device, VkFormat _format,
                     std::vector<int64_t> _dimensions = {}, std::vector<int64_t> _strides = {});

    TensorDescriptor(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                     VkPhysicalDevice _physicalDevice, VkDevice _device,
                     const VkTensorDescriptionARM &_tensorDescription);
    static std::shared_ptr<Tensor> makeTensor(const std::shared_ptr<TensorDescriptor> &_this);
#ifdef VK_ARM_tensors2
    static std::shared_ptr<Tensor> makeTensor(const std::shared_ptr<TensorDescriptor> &_this,
                                              const VkBlockScaledTensorDescriptionARM &description);
#endif
    VkFormat getFormat() const;
    const std::optional<BlockScaling> &getBlockScaling() const;
#ifdef VK_ARM_tensors2
    void setBlockScaling(BlockScaling scaling, const VkTensorDescriptionARM *scalePlane = nullptr);
#endif
    const std::vector<int64_t> &getDimensions() const;
    uint32_t getRank() const;
    size_t getShapeSize() const;
    size_t getSize() const;

    uint64_t getReferenceCounter() const;
    void incrementReferenceCounter();
    ComputePipelineBase *getPipeline() const;
    void setPipeline(ComputePipelineBase *pipeline);

    // Requirements for one allocation covering the whole tensor: one plane for ordinary tensors,
    // or both values and scales for block-scaled tensors. Includes padding between planes,
    // the maximum plane alignment, and the intersection of supported memory types.
    VkMemoryRequirements getMemoryRequirements();
    // Planned offset for an individual plane within the allocation.
    VkDeviceSize getPlaneMemoryOffset(uint32_t planeIndex);
    VkDeviceSize getMemoryRequirementsSize();
    VkTensorDescriptionARM getTensorDescription() const;

  private:
    // Cache aggregate requirements and plane offsets so binding uses the layout calculated during planning.
    struct MemoryLayout {
        VkMemoryRequirements requirements{0, 1, ~uint32_t{0}};
        std::vector<VkDeviceSize> planeOffsets;
    };

    static std::shared_ptr<Tensor> makeTensorWithView(const std::shared_ptr<TensorDescriptor> &_this,
                                                      VkTensorARM tensorARM);
    std::vector<VkMemoryRequirements> queryPlaneMemoryRequirements() const;
    VkTensorARM createTensorARM() const;
    std::vector<int64_t> createStrides(const VkTensorDescriptionARM &tensorDescription) const;
    VkTensorARM createTensorARM(const VkTensorDescriptionARM &tensorDescription) const;
#ifdef VK_ARM_tensors2
    VkTensorDescriptionARM getScaleTensorDescription() const;
    VkTensorARM createTensorARM(const VkBlockScaledTensorDescriptionARM &description) const;
#endif
    VkTensorViewARM createTensorViewARM(VkTensorARM tensor, VkFormat _format) const;
    std::vector<VkQueueFamilyProperties> enumerateQueueFamilyProperties() const;
    uint32_t getComputeFamilyIndex() const;

    std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> loader;
    VkPhysicalDevice physicalDevice;
    VkDevice device;

    VkFormat format;
    std::optional<BlockScaling> blockScaling;
    std::vector<int64_t> dimensions;
    std::vector<int64_t> strides;

#ifdef VK_ARM_tensors2
    std::vector<int64_t> scaleDimensions;
    std::vector<int64_t> scaleStrides;
#endif
    std::optional<MemoryLayout> memoryLayout;

    uint64_t referenceCounter{};
    ComputePipelineBase *pipeline{nullptr};
};

// Return whether the tensor uses E8M0/[32] block scaling; reject unsupported layouts.
bool isBlockScaled(const TensorDescriptor &tensor);

mlsdk::el::log::Log &operator<<(mlsdk::el::log::Log &os, const Tensor &tensor);
mlsdk::el::log::Log &operator<<(mlsdk::el::log::Log &os, const TensorDescriptor &tensor);

/*******************************************************************************
 * VirtualTensor
 *******************************************************************************/

class VirtualTensor {
  public:
    VirtualTensor(const std::shared_ptr<TensorDescriptor> &_tensor, ComputePipelineBase *_descendant);

    const std::shared_ptr<TensorDescriptor> &getTensor() const;
    ComputePipelineBase *getDescendantPipeline() const;

  private:
    std::shared_ptr<TensorDescriptor> tensor;
    ComputePipelineBase *descendant;
};

} // namespace mlsdk::el::compute
