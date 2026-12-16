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
#include <array>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
using namespace mlsdk::el::log;

namespace mlsdk::el::compute {

#ifdef VK_ARM_tensors2
namespace {

constexpr uint32_t ocpMicroscalingBlockSize = 32;

bool isSupportedBlockScaling(const TensorDescriptor::BlockScaling &scaling) {
    return scaling.scaleFormat == VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM &&
           scaling.blockShape.size() == 1 && scaling.blockShape.front() == ocpMicroscalingBlockSize;
}

} // namespace
#endif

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
    const auto requirements = tensorDescriptor->getMemoryRequirements();
    std::array<VkBindTensorMemoryInfoARM, 2> bindings{};
    bindings[0] = {VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM, nullptr, tensorARM, deviceMemory, offset};
    uint32_t bindingCount = 1;

#ifdef VK_ARM_tensors2
    const VkTensorPlaneInfoARM valuesPlane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, 0};
    const VkTensorPlaneInfoARM scalesPlane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, 1};
    if (tensorDescriptor->getBlockScaling()) {
        const auto valueOffset = tensorDescriptor->getPlaneMemoryOffset(0);
        const auto scaleOffset = tensorDescriptor->getPlaneMemoryOffset(1);
        if (offset > std::numeric_limits<VkDeviceSize>::max() - scaleOffset) {
            throw std::invalid_argument("Block-scaled tensor memory offset overflows");
        }
        bindings[0].pNext = &valuesPlane;
        bindings[0].memoryOffset = offset + valueOffset;
        bindings[1] = {VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM, &scalesPlane, tensorARM, deviceMemory,
                       offset + scaleOffset};
        bindingCount = 2;
    }
#endif

    if (loader->vkBindTensorMemoryARM(device, bindingCount, bindings.data()) != VK_SUCCESS) {
        throw std::runtime_error("Failed to bind tensor to memory");
    }
    return requirements.size;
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
    return makeTensorWithView(_this, _this->createTensorARM());
}

#ifdef VK_ARM_tensors2
std::shared_ptr<Tensor> TensorDescriptor::makeTensor(const std::shared_ptr<TensorDescriptor> &_this,
                                                     const VkBlockScaledTensorDescriptionARM &description) {
    return makeTensorWithView(_this, _this->createTensorARM(description));
}
#endif

std::shared_ptr<Tensor> TensorDescriptor::makeTensorWithView(const std::shared_ptr<TensorDescriptor> &_this,
                                                             VkTensorARM tensorARM) {
    VkTensorViewARM tensorViewARM = VK_NULL_HANDLE;
    std::shared_ptr<Tensor> tensor;
    try {
        tensorViewARM = _this->createTensorViewARM(tensorARM, _this->format);
        tensor = std::make_shared<Tensor>(_this->loader, _this->device, _this, tensorARM, tensorViewARM);
    } catch (...) {
        if (tensorViewARM != VK_NULL_HANDLE) {
            _this->loader->vkDestroyTensorViewARM(_this->device, tensorViewARM, nullptr);
        }
        _this->loader->vkDestroyTensorARM(_this->device, tensorARM, nullptr);
        throw;
    }

    graphLog(Severity::Debug) << "Create tensor. tensor=" << tensor << ' ' << *tensor << std::endl;

    return tensor;
}

VkFormat TensorDescriptor::getFormat() const { return format; }

const std::optional<TensorDescriptor::BlockScaling> &TensorDescriptor::getBlockScaling() const { return blockScaling; }

#ifdef VK_ARM_tensors2
void TensorDescriptor::setBlockScaling(TensorDescriptor::BlockScaling scaling,
                                       const VkTensorDescriptionARM *scalePlane) {
    if (scaling.scaleFormat == VK_FORMAT_UNDEFINED || scaling.blockShape.empty() ||
        std::any_of(scaling.blockShape.begin(), scaling.blockShape.end(), [](uint32_t size) { return size == 0; })) {
        throw std::invalid_argument("Invalid graph tensor block scaling metadata");
    }
    VkPhysicalDeviceBufferDeviceAddressFeatures addressFeatures{};
    addressFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &addressFeatures;
    loader->vkGetPhysicalDeviceFeatures2(physicalDevice, &features);
    if (!addressFeatures.bufferDeviceAddress) {
        throw std::invalid_argument("Block-scaled graph operations require bufferDeviceAddress support");
    }
    const bool supportedScaling = isSupportedBlockScaling(scaling);
    if (scalePlane || (supportedScaling && utils::isMxValueFormat(format))) {
        if (!supportedScaling || dimensions.empty()) {
            throw std::invalid_argument("Block-scaled graph tensors require [32] blocks and rank 1 to 6");
        }
        auto newScaleDimensions = dimensions;
        newScaleDimensions.back() /= ocpMicroscalingBlockSize;
        const auto values = getTensorDescription();
        auto inferredScales = values;
        inferredScales.format = scaling.scaleFormat;
        inferredScales.pDimensions = newScaleDimensions.data();
        inferredScales.pStrides = nullptr;
        std::vector<int64_t> valueStrides;
        std::vector<int64_t> resolvedScaleStrides;
        utils::deriveBlockScaledStrides(values, scalePlane ? *scalePlane : inferredScales, valueStrides,
                                        resolvedScaleStrides);

        scaleDimensions = std::move(newScaleDimensions);
        scaleStrides = std::move(resolvedScaleStrides);
        strides = std::move(valueStrides);
    } else {
        scaleDimensions.clear();
        scaleStrides.clear();
    }
    blockScaling = std::move(scaling);
    memoryLayout.reset();
}
#endif

const std::vector<int64_t> &TensorDescriptor::getDimensions() const { return dimensions; }

uint32_t TensorDescriptor::getRank() const { return static_cast<uint32_t>(dimensions.size()); }

size_t TensorDescriptor::getShapeSize() const { return utils::getElementCount(dimensions); }

size_t TensorDescriptor::getSize() const { return utils::getTensorSize(getTensorDescription()); }

uint64_t TensorDescriptor::getReferenceCounter() const { return referenceCounter; }

void TensorDescriptor::incrementReferenceCounter() { referenceCounter++; }

ComputePipelineBase *TensorDescriptor::getPipeline() const { return pipeline; }

void TensorDescriptor::setPipeline(ComputePipelineBase *_pipeline) { pipeline = _pipeline; }

VkMemoryRequirements TensorDescriptor::getMemoryRequirements() {
    if (!memoryLayout) {
        MemoryLayout layout;
        for (const auto &requirements : queryPlaneMemoryRequirements()) {
            if (!requirements.size || !requirements.alignment || !requirements.memoryTypeBits) {
                throw std::runtime_error("Invalid tensor plane memory requirements");
            }
            const auto remainder = layout.requirements.size % requirements.alignment;
            const auto padding = remainder == 0 ? 0 : requirements.alignment - remainder;
            const auto available = std::numeric_limits<VkDeviceSize>::max() - layout.requirements.size;
            if (padding > available || requirements.size > available - padding) {
                throw std::runtime_error("Tensor plane memory size overflows");
            }
            layout.planeOffsets.push_back(layout.requirements.size + padding);
            layout.requirements.size += padding + requirements.size;
            layout.requirements.alignment = std::max(layout.requirements.alignment, requirements.alignment);
            layout.requirements.memoryTypeBits &= requirements.memoryTypeBits;
        }
        if (!layout.requirements.memoryTypeBits) {
            throw std::runtime_error("Tensor planes have no common session memory type");
        }
        // Cache the layout only after every plane succeeds.
        memoryLayout = std::move(layout);
    }
    return memoryLayout->requirements;
}

std::vector<VkMemoryRequirements> TensorDescriptor::queryPlaneMemoryRequirements() const {
    const auto tensorDescription = getTensorDescription();
#ifdef VK_ARM_tensors2
    if (blockScaling.has_value()) {
        const std::array descriptions{tensorDescription, getScaleTensorDescription()};
        const std::array types{VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
        const VkBlockScaledTensorDescriptionARM scaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                       nullptr,
                                                       VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                       2,
                                                       types.data(),
                                                       descriptions.data()};
        const VkTensorCreateInfoARM createInfo{
            VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM, &scaled, 0, nullptr, VK_SHARING_MODE_EXCLUSIVE, 0, nullptr};
        std::vector<VkMemoryRequirements> requirements;
        for (uint32_t i = 0; i < 2; ++i) {
            // Approved draft assumption: device queries accept the same plane selector as tensor queries.
            const VkTensorPlaneInfoARM plane{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, i};
            const VkDeviceTensorMemoryRequirementsARM query{VK_STRUCTURE_TYPE_DEVICE_TENSOR_MEMORY_REQUIREMENTS_ARM,
                                                            &plane, &createInfo};
            VkMemoryRequirements2 result{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
            loader->vkGetDeviceTensorMemoryRequirementsARM(device, &query, &result);
            requirements.push_back(result.memoryRequirements);
        }
        return requirements;
    }
#endif
    // Ordinary tensors retain the device query without creating a temporary tensor.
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

    return {memoryRequirements.memoryRequirements};
}

VkDeviceSize TensorDescriptor::getMemoryRequirementsSize() { return getMemoryRequirements().size; }

VkDeviceSize TensorDescriptor::getPlaneMemoryOffset(uint32_t planeIndex) {
    getMemoryRequirements();
    return memoryLayout->planeOffsets.at(planeIndex);
}

VkTensorDescriptionARM TensorDescriptor::getTensorDescription() const {
    const VkTensorUsageFlagsARM usage =
        blockScaling ? VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM
                     : VK_TENSOR_USAGE_SHADER_BIT_ARM;
    return VkTensorDescriptionARM{
        VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,   // type
        nullptr,                                    // next
        VK_TENSOR_TILING_LINEAR_ARM,                // tiling
        format,                                     // format
        static_cast<uint32_t>(dimensions.size()),   // dimensions count
        dimensions.data(),                          // dimensions
        strides.empty() ? nullptr : strides.data(), // strides
        usage,                                      // usage flags
    };
}

#ifdef VK_ARM_tensors2
VkTensorDescriptionARM TensorDescriptor::getScaleTensorDescription() const {
    // Metadata can represent other block shapes; session storage currently supports OCP blocks of 32.
    if (!isBlockScaled(*this) || !utils::isMxValueFormat(format)) {
        throw std::invalid_argument("Unsupported block-scaled session tensor layout");
    }
    return VkTensorDescriptionARM{
        VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,                                    // type
        nullptr,                                                                     // next
        VK_TENSOR_TILING_LINEAR_ARM,                                                 // tiling
        blockScaling->scaleFormat,                                                   // format
        static_cast<uint32_t>(scaleDimensions.size()),                               // dimensions count
        scaleDimensions.data(),                                                      // dimensions
        scaleStrides.data(),                                                         // strides
        VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM | VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM, // usage flags
    };
}
#endif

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

VkTensorARM TensorDescriptor::createTensorARM() const {
    const auto values = getTensorDescription();
    if (!blockScaling) {
        return createTensorARM(values);
    }
#ifdef VK_ARM_tensors2
    const auto scales = getScaleTensorDescription();
    const std::array types{VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
    const std::array descriptions{values, scales};
    const VkBlockScaledTensorDescriptionARM description{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                        nullptr,
                                                        VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                        2,
                                                        types.data(),
                                                        descriptions.data()};
    return createTensorARM(description);
#else
    throw std::runtime_error("Block-scaled session storage requires tensors2 headers");
#endif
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
    const auto result = loader->vkCreateTensorARM(device, &createInfo, nullptr, &tensor);
    if (result == VK_ERROR_OUT_OF_HOST_MEMORY) {
        throw std::bad_alloc();
    }
    if (result != VK_SUCCESS) {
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
    const auto result = loader->vkCreateTensorARM(device, &createInfo, nullptr, &tensor);
    if (result == VK_ERROR_OUT_OF_HOST_MEMORY) {
        throw std::bad_alloc();
    }
    if (result != VK_SUCCESS) {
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
    const auto result = loader->vkCreateTensorViewARM(device, &tensorViewCreateInfo, nullptr, &tensorView);
    if (result == VK_ERROR_OUT_OF_HOST_MEMORY) {
        throw std::bad_alloc();
    }
    if (result != VK_SUCCESS) {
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
    if (!isSupportedBlockScaling(*scaling)) {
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
