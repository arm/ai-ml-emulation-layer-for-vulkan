/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

/*******************************************************************************
 * Includes
 *******************************************************************************/

#include "tensor.hpp"

#include "graph_log.hpp"
#include "mlel/utils.hpp"

#include <algorithm>
#include <exception>
#include <numeric>
#include <stdexcept>
using namespace mlsdk::el::log;

namespace mlsdk::el::compute {

/*******************************************************************************
 * Tensor
 *******************************************************************************/

Tensor::Tensor(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               std::shared_ptr<TensorDescriptor> _tensorDescriptor, VkTensorARM _tensorARM,
               VkTensorViewARM _tensorViewARM)
    : loader{_loader}, device{_device}, tensorDescriptor{std::move(_tensorDescriptor)}, tensorARM{_tensorARM},
      tensorViewARM{_tensorViewARM} {}

Tensor::~Tensor() {
    if (tensorViewARM != nullptr) {
        loader->vkDestroyTensorViewARM(device, tensorViewARM, nullptr);
    }

    if (tensorARM != nullptr) {
        loader->vkDestroyTensorARM(device, tensorARM, nullptr);
    }
}

const std::shared_ptr<TensorDescriptor> &Tensor::getTensorDescriptor() const { return tensorDescriptor; }

VkTensorARM Tensor::getVkTensorARM() const { return tensorARM; }

VkTensorViewARM Tensor::getVkTensorViewARM() const { return tensorViewARM; }

VkDeviceSize Tensor::bindTensorMemory(VkDeviceMemory deviceMemory, VkDeviceSize offset) const {
    const VkBindTensorMemoryInfoARM bindInfo = {
        VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM, // type
        nullptr,                                       // next
        tensorARM,                                     // tensor
        deviceMemory,                                  // device memory
        offset,                                        // memory offset
    };

    if (loader->vkBindTensorMemoryARM(device, 1, &bindInfo) != VK_SUCCESS) {
        throw std::runtime_error("Failed to bind tensor to memory");
    }

    return tensorDescriptor->getMemoryRequirementsSize();
}

/*******************************************************************************
 * TensorDescriptor
 *******************************************************************************/

TensorDescriptor::TensorDescriptor(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                                   VkPhysicalDevice _physicalDevice, VkDevice _device, const VkFormat _format,
                                   std::vector<int64_t> _dimensions, std::vector<int64_t> _strides)
    : loader{_loader}, physicalDevice{_physicalDevice}, device{_device}, format{_format},
      dimensions{std::move(_dimensions)}, strides{std::move(_strides)} {}

TensorDescriptor::TensorDescriptor(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                                   VkPhysicalDevice _physicalDevice, VkDevice _device,
                                   const VkTensorDescriptionARM &_tensorDescription)
    : loader{_loader}, physicalDevice{_physicalDevice}, device{_device}, format{_tensorDescription.format},
      dimensions{_tensorDescription.pDimensions, _tensorDescription.pDimensions + _tensorDescription.dimensionCount},
      strides{createStrides(_tensorDescription)} {}

std::shared_ptr<Tensor> TensorDescriptor::makeTensor(const std::shared_ptr<TensorDescriptor> &_this) {
    const auto description = _this->getTensorDescription();
    auto *tensorARM = _this->createTensorARM(description);
    auto *tensorViewARM = _this->createTensorViewARM(tensorARM, _this->format);
    auto tensor = std::make_shared<Tensor>(_this->loader, _this->device, _this, tensorARM, tensorViewARM);

    graphLog(Severity::Debug) << "Create tensor. tensor=" << tensor << ' ' << *tensor << std::endl;

    return tensor;
}

#ifdef VK_ARM_tensors2
std::shared_ptr<Tensor> TensorDescriptor::makeTensor(const std::shared_ptr<TensorDescriptor> &_this,
                                                     const VkBlockScaledTensorDescriptionARM &description) {
    auto *tensorARM = _this->createTensorARM(description);
    auto *tensorViewARM = _this->createTensorViewARM(tensorARM, _this->format);
    auto tensor = std::make_shared<Tensor>(_this->loader, _this->device, _this, tensorARM, tensorViewARM);

    graphLog(Severity::Debug) << "Create tensor. tensor=" << tensor << ' ' << *tensor << std::endl;

    return tensor;
}
#endif

VkFormat TensorDescriptor::getFormat() const { return format; }

const std::optional<TensorDescriptor::BlockScaling> &TensorDescriptor::getBlockScaling() const { return blockScaling; }

void TensorDescriptor::setBlockScaling(TensorDescriptor::BlockScaling scaling) {
    if (scaling.scaleFormat == VK_FORMAT_UNDEFINED || scaling.blockShape.empty() ||
        std::any_of(scaling.blockShape.begin(), scaling.blockShape.end(), [](uint32_t size) { return size == 0; })) {
        throw std::invalid_argument("Invalid graph tensor block scaling metadata");
    }
    blockScaling = std::move(scaling);
}

const std::vector<int64_t> &TensorDescriptor::getDimensions() const { return dimensions; }

uint32_t TensorDescriptor::getRank() const { return static_cast<uint32_t>(dimensions.size()); }

size_t TensorDescriptor::getShapeSize() const { return utils::getElementCount(dimensions); }

size_t TensorDescriptor::getSize() const { return utils::getTensorSize(getTensorDescription()); }

uint64_t TensorDescriptor::getReferenceCounter() const { return referenceCounter; }

void TensorDescriptor::incrementReferenceCounter() { referenceCounter++; }

ComputePipelineBase *TensorDescriptor::getPipeline() const { return pipeline; }

void TensorDescriptor::setPipeline(ComputePipelineBase *_pipeline) { pipeline = _pipeline; }

VkMemoryRequirements TensorDescriptor::getMemoryRequirements() {
    if (vkMemoryRequirements) {
        return vkMemoryRequirements.value();
    }

    const auto tensorDescription = getTensorDescription();

    const VkTensorCreateInfoARM tensorCreateInfo = {
        VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM, // type
        nullptr,                                  // next
        0,                                        // flags
        &tensorDescription,                       // tensor description
        VK_SHARING_MODE_EXCLUSIVE,                // sharing mode
        0,                                        // queue family index count
        nullptr,                                  // queue family indices
    };

    const VkDeviceTensorMemoryRequirementsARM requirementsInfo = {
        VK_STRUCTURE_TYPE_DEVICE_TENSOR_MEMORY_REQUIREMENTS_ARM, // type
        nullptr,                                                 // next
        &tensorCreateInfo,                                       // tensor create info
    };

    VkMemoryRequirements2 memoryRequirements = {};
    memoryRequirements.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    loader->vkGetDeviceTensorMemoryRequirementsARM(device, &requirementsInfo, &memoryRequirements);

    // Cache result
    vkMemoryRequirements = memoryRequirements.memoryRequirements;

    return memoryRequirements.memoryRequirements;
}

VkDeviceSize TensorDescriptor::getMemoryRequirementsSize() { return getMemoryRequirements().size; }

VkTensorDescriptionARM TensorDescriptor::getTensorDescription() const {
    return VkTensorDescriptionARM{
        VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, // type
        nullptr,                                  // next
        VK_TENSOR_TILING_LINEAR_ARM,              // tiling
        format,                                   // format
        static_cast<uint32_t>(dimensions.size()), // dimensions count
        dimensions.data(),                        // dimensions
        strides.data(),                           // strides
        VK_TENSOR_USAGE_SHADER_BIT_ARM,           // usage flags
    };
}

std::vector<int64_t> TensorDescriptor::createStrides(const VkTensorDescriptionARM &tensorDescription) const {
    if (tensorDescription.pStrides != nullptr) {
        return std::vector<int64_t>{tensorDescription.pStrides,
                                    tensorDescription.pStrides + tensorDescription.dimensionCount};
    }

    return {};
}

std::vector<VkQueueFamilyProperties> TensorDescriptor::enumerateQueueFamilyProperties() const {
    uint32_t queueFamilyPropertiesCount;
    loader->vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyPropertiesCount, nullptr);

    std::vector<VkQueueFamilyProperties> queueFamilyProperties(queueFamilyPropertiesCount);
    loader->vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyPropertiesCount,
                                                     queueFamilyProperties.data());

    return queueFamilyProperties;
}

uint32_t TensorDescriptor::getComputeFamilyIndex() const {
    auto queueFamilyProperties = enumerateQueueFamilyProperties();

    for (uint32_t i = 0; i < queueFamilyProperties.size(); i++) {
        auto &property = queueFamilyProperties[i];

        if (property.queueFlags & VK_QUEUE_COMPUTE_BIT) {
            return i;
        }
    }

    throw std::runtime_error("Failed to find queue family index");
}

VkTensorARM TensorDescriptor::createTensorARM(const VkTensorDescriptionARM &description) const {
    auto queueFamilyIndex = getComputeFamilyIndex();
    const VkTensorCreateInfoARM createInfo = {
        VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM, // type
        nullptr,                                  // next
        0,                                        // flags
        &description,                             // tensor description
        VK_SHARING_MODE_EXCLUSIVE,                // sharing mode
        1,                                        // queue family index count
        &queueFamilyIndex,                        // queue family indices
    };
    VkTensorARM tensor;
    if (loader->vkCreateTensorARM(device, &createInfo, nullptr, &tensor) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create tensor.");
    }
    return tensor;
}

#ifdef VK_ARM_tensors2
VkTensorARM TensorDescriptor::createTensorARM(const VkBlockScaledTensorDescriptionARM &description) const {
    auto queueFamilyIndex = getComputeFamilyIndex();
    const VkTensorCreateInfoARM createInfo = {
        VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM, // type
        &description,                             // next
        0,                                        // flags
        nullptr,                                  // tensor description
        VK_SHARING_MODE_EXCLUSIVE,                // sharing mode
        1,                                        // queue family index count
        &queueFamilyIndex,                        // queue family indices
    };
    VkTensorARM tensor;
    if (loader->vkCreateTensorARM(device, &createInfo, nullptr, &tensor) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create tensor.");
    }
    return tensor;
}
#endif

VkTensorViewARM TensorDescriptor::createTensorViewARM(const VkTensorARM tensor, const VkFormat _format) const {
    const VkTensorViewCreateInfoARM tensorViewCreateInfo = {
        VK_STRUCTURE_TYPE_TENSOR_VIEW_CREATE_INFO_ARM, // type
        nullptr,                                       // next
        0,                                             // flags
        tensor,                                        // tensor
        _format,                                       // format
    };

    VkTensorViewARM tensorView;
    if (loader->vkCreateTensorViewARM(device, &tensorViewCreateInfo, nullptr, &tensorView) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create tensor view.");
    }

    return tensorView;
}

bool isBlockScaled(const TensorDescriptor &tensor) {
    const auto &scaling = tensor.getBlockScaling();
    if (!scaling) {
        return false;
    }
#ifdef VK_ARM_tensors2
    if (scaling->scaleFormat != VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM ||
        scaling->blockShape != std::vector<uint32_t>{32}) {
        throw std::invalid_argument("Block scaling requires E8M0 scales and [32] blocks");
    }
    return true;
#else
    throw std::invalid_argument("Block scaling requires VK_ARM_tensors2 headers");
#endif
}

Log &operator<<(Log &os, const Tensor &tensor) {
    return os << "tensorARM=" << tensor.getVkTensorARM() << ' ' << *tensor.getTensorDescriptor();
}

Log &operator<<(Log &os, const TensorDescriptor &tensor) {
    return os << "format=" << vk::to_string(vk::Format(tensor.getFormat())) << ", shape=" << tensor.getDimensions();
}

/*******************************************************************************
 * VirtualTensor
 *******************************************************************************/

VirtualTensor::VirtualTensor(const std::shared_ptr<TensorDescriptor> &_tensor, ComputePipelineBase *_descendant)
    : tensor{_tensor}, descendant{_descendant} {
    tensor->incrementReferenceCounter();
}

const std::shared_ptr<TensorDescriptor> &VirtualTensor::getTensor() const { return tensor; }

ComputePipelineBase *VirtualTensor::getDescendantPipeline() const { return descendant; }

} // namespace mlsdk::el::compute
