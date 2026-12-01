/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */
#include "tensor_arm.hpp"

#include "mlel/utils.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>

using namespace mlsdk::el::utils;

namespace mlsdk::el::layer {

namespace {
#ifdef VK_ARM_tensors2
void validateBlockScaledDescription(const VkTensorDescriptionARM &values, const VkTensorDescriptionARM &scales) {
    switch (values.format) {
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM:
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM:
    case VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM:
    case VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM:
    case VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM:
    case VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM:
        break;
    default:
        throw std::invalid_argument("Unsupported block-scaled value format.");
    }
    if (scales.format != VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM ||
        values.dimensionCount != scales.dimensionCount || !values.pDimensions || !scales.pDimensions) {
        throw std::invalid_argument("Incompatible block-scaled tensor planes.");
    }
    if ((values.usage | scales.usage) & VK_TENSOR_USAGE_IMAGE_ALIASING_BIT_ARM) {
        throw std::runtime_error("Block-scaled tensor image aliasing is not supported.");
    }
    for (uint32_t i = 0; i < values.dimensionCount; ++i) {
        const int64_t blockExtent = i + 1 == values.dimensionCount ? 32 : 1;
        if (values.pDimensions[i] <= 0 || values.pDimensions[i] % blockExtent != 0 ||
            values.pDimensions[i] / blockExtent != scales.pDimensions[i]) {
            throw std::invalid_argument("Incompatible block-scaled tensor plane dimensions.");
        }
    }
}

void validateBlockScaledStrides(const TensorLayout &valueLayout, const TensorLayout &scaleLayout, int64_t strideRatio) {
    const auto last = valueLayout.dimensions.size() - 1;
    const auto valueBlockExtent = getFormatStorageBlock(valueLayout.format).elementCount;
    for (size_t i = 0; i < last; ++i) {
        if (valueLayout.strides[i] % strideRatio != 0 ||
            valueLayout.strides[i] / strideRatio != scaleLayout.strides[i]) {
            throw std::invalid_argument("Incompatible block-scaled tensor plane strides.");
        }
    }
    for (const auto *layout : {&valueLayout, &scaleLayout}) {
        const auto elementSize = static_cast<int64_t>(layout->elementSize);
        if (layout->strides.back() != elementSize ||
            std::any_of(layout->strides.begin(), layout->strides.end(),
                        [elementSize](int64_t stride) { return stride <= 0 || stride % elementSize != 0; })) {
            throw std::invalid_argument("Unsupported block-scaled tensor strides.");
        }
        for (size_t i = 1; i <= last; ++i) {
            const auto dimension = layout->dimensions[i] / (layout == &valueLayout && i == last ? valueBlockExtent : 1);
            if (layout->strides[i - 1] / dimension < layout->strides[i]) {
                throw std::invalid_argument("Overlapping block-scaled tensor strides are not supported.");
            }
        }
    }
}
void updateBlockScaledLayouts(const VkTensorDescriptionARM &values, const VkTensorDescriptionARM &scales,
                              VkTensorCreateFlagsARM flags, std::vector<TensorPlane> &planes) {
    auto &valueLayout = planes[0].layout;
    auto &scaleLayout = planes[1].layout;
    // OCP microscaling couples each outer value stride to the scale stride by the bytes in 32 values.
    const auto strideRatio =
        static_cast<int64_t>(32 * valueLayout.elementSize / getFormatStorageBlock(values.format).elementCount);
    deriveBlockScaledStrides(values, scales, valueLayout.strides, scaleLayout.strides);
    validateBlockScaledStrides(valueLayout, scaleLayout, strideRatio);
    for (auto &plane : planes) {
        auto derived = plane.planeIndex == 0 ? values : scales;
        derived.pStrides = plane.layout.strides.data();
        plane.layout = TensorLayout(derived, flags);
    }
}

#endif

} // namespace

TensorStorage::TensorStorage(const VkTensorCreateInfoARM &createInfo) {
#ifdef VK_ARM_tensors2
    if (const auto *description = findType<VkBlockScaledTensorDescriptionARM>(
            createInfo.pNext, VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM)) {
        const auto &values = description->pPlaneDescriptions[0];
        const auto &scales = description->pPlaneDescriptions[1];
        validateBlockScaledDescription(values, scales);
        planes.reserve(description->planeCount);
        for (uint32_t i = 0; i < description->planeCount; ++i) {
            const auto &plane = description->pPlaneDescriptions[i];
            planes.push_back({TensorLayout(plane, createInfo.flags), VK_NULL_HANDLE, i});
        }
        updateBlockScaledLayouts(values, scales, createInfo.flags, planes);
        return;
    }
#endif
    planes.push_back({TensorLayout(*createInfo.pDescription, createInfo.flags)});
}

const TensorPlane *TensorStorage::findPlane(std::optional<uint32_t> planeIndex) const {
    for (const auto &plane : planes) {
        if (plane.planeIndex == planeIndex) {
            return &plane;
        }
    }
    return nullptr;
}

void TensorStorage::destroy(const Device &dev, const VkAllocationCallbacks *pAllocator) {
    for (const auto &plane : planes) {
        dev.loader->vkDestroyBuffer(dev.device, plane.buffer, pAllocator);
    }
}

VkResult TensorARM::create(const Device &dev, const VkTensorCreateInfoARM &createInfo,
                           const VkAllocationCallbacks *allocator) {
    m_storage = TensorStorage(createInfo);
    const auto *pCaptureDescriptorInfo = findType<VkOpaqueCaptureDescriptorDataCreateInfoEXT>(
        createInfo.pNext, VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT);
    if (!findPlane(std::nullopt) && pCaptureDescriptorInfo) {
        // Implementation limit: block-scaled descriptor capture is unsupported.
        // The draft does not specify how it applies to individual planes.
        return VK_ERROR_UNKNOWN;
    }
    for (auto &plane : m_storage.planes) {
        if (plane.layout.usesImageAliasing) {
            m_imageAliasing.emplace(ImageAliasing{});
            auto &alias = *m_imageAliasing;
            alias.sharingMode = createInfo.sharingMode;
            if (createInfo.sharingMode == VK_SHARING_MODE_CONCURRENT && createInfo.queueFamilyIndexCount) {
                alias.queueFamilyIndices.assign(createInfo.pQueueFamilyIndices,
                                                createInfo.pQueueFamilyIndices + createInfo.queueFamilyIndexCount);
            }
            if (allocator) {
                alias.allocator = *allocator;
            }
        }
        const VkBufferCreateInfo bufferInfo = {
            VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pCaptureDescriptorInfo,
            plane.layout.flags,
            plane.layout.size,
            plane.layout.usage,
            createInfo.sharingMode,
            createInfo.queueFamilyIndexCount,
            createInfo.pQueueFamilyIndices,
        };
        const VkResult result = dev.loader->vkCreateBuffer(dev.device, &bufferInfo, allocator, &plane.buffer);
        if (result != VK_SUCCESS) {
            plane.buffer = VK_NULL_HANDLE;
            destroy(dev, allocator);
            return result;
        }
        if (plane.layout.usesImageAliasing) {
            dev.loader->vkGetBufferMemoryRequirements(dev.device, plane.buffer, &m_imageAliasing->packedRequirements);
        }
    }
    return VK_SUCCESS;
}

void TensorARM::destroy(const Device &dev, const VkAllocationCallbacks *pAllocator) {
    m_storage.destroy(dev, pAllocator);
}

const TensorPlane *TensorARM::findPlane(std::optional<uint32_t> planeIndex) const {
    return m_storage.findPlane(planeIndex);
}

TensorPlane *TensorARM::findPlane(std::optional<uint32_t> planeIndex) {
    return const_cast<TensorPlane *>(std::as_const(*this).findPlane(planeIndex));
}

bool TensorARM::getMemoryRequirements(const Device &dev, VkMemoryRequirements *requirements,
                                      std::optional<uint32_t> planeIndex) const {
    const auto *plane = findPlane(planeIndex);
    if (!plane) {
        return false;
    }
    if (m_imageAliasing) {
        // Keep the original packed-buffer requirements even if an image alias resized the private buffer.
        *requirements = m_imageAliasing->packedRequirements;
    } else {
        dev.loader->vkGetBufferMemoryRequirements(dev.device, plane->buffer, requirements);
    }
    return true;
}

void TensorARM::getDeviceTensorMemoryRequirements(const Device &dev, const VkTensorCreateInfoARM &createInfo,
                                                  VkMemoryRequirements2 *requirements,
                                                  std::optional<uint32_t> planeIndex) {
    const TensorStorage storage(createInfo);
    const auto *plane = storage.findPlane(planeIndex);
    if (!plane) {
        throw std::invalid_argument("Invalid device tensor memory query plane selector");
    }
    const auto &info = plane->layout;
    const VkBufferCreateInfo bufferInfo = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        nullptr,
        info.flags,
        info.size,
        info.usage,
        createInfo.sharingMode,
        createInfo.queueFamilyIndexCount,
        createInfo.pQueueFamilyIndices,
    };
    if (dev.loader->vkGetDeviceBufferMemoryRequirements) {
        VkDeviceBufferMemoryRequirements req = {};
        req.sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS;
        req.pCreateInfo = &bufferInfo;
        dev.loader->vkGetDeviceBufferMemoryRequirements(dev.device, &req, requirements);
    } else {
        VkBuffer buffer;
        VkResult result = dev.loader->vkCreateBuffer(dev.device, &bufferInfo, nullptr, &buffer);
        if (result == VK_SUCCESS) {
            VkMemoryRequirements req;
            dev.loader->vkGetBufferMemoryRequirements(dev.device, buffer, &req);
            requirements->memoryRequirements = req;
            dev.loader->vkDestroyBuffer(dev.device, buffer, nullptr);
        } else {
            throw std::runtime_error("Fail to get device tensor memory requirements.");
        }
    }
}

VkResult TensorARM::bindTensorMemory(const Device &dev, VkDeviceMemory memory, VkDeviceSize offset,
                                     std::optional<uint32_t> planeIndex) const {
    const auto *plane = findPlane(planeIndex);
    if (!plane) {
        return VK_ERROR_VALIDATION_FAILED;
    }
    return dev.loader->vkBindBufferMemory(dev.device, plane->buffer, memory, offset);
}

VkResult TensorARM::updateAliasedTensorInfo(const Device &dev, VkImage image, VkDeviceMemory memory,
                                            VkDeviceSize memoryOffset, VkDeviceSize availableSize) {
    if (!m_imageAliasing) {
        return VK_SUCCESS;
    }
    auto &plane = *findPlane(std::nullopt);
    auto layout = plane.layout;
    const VkImageSubresource subresource{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
    VkSubresourceLayout imageLayout{};
    dev.loader->vkGetImageSubresourceLayout(dev.device, image, &subresource, &imageLayout);
    layout.updateAliasedImageLayout(imageLayout);

    // Never shrink an existing buffer when another image alias is discovered.
    layout.size = std::max(layout.size, plane.layout.size);
    if (layout.size > plane.layout.size) {
        const auto &alias = *m_imageAliasing;
        const auto *allocator = alias.allocator ? &*alias.allocator : nullptr;
        const VkBufferCreateInfo createInfo{
            VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            nullptr,
            layout.flags,
            layout.size,
            layout.usage,
            alias.sharingMode,
            static_cast<uint32_t>(alias.queueFamilyIndices.size()),
            alias.queueFamilyIndices.data(),
        };
        VkBuffer buffer = VK_NULL_HANDLE;
        auto result = dev.loader->vkCreateBuffer(dev.device, &createInfo, allocator, &buffer);
        if (result != VK_SUCCESS) {
            return result;
        }
        vk::UniqueHandle<vk::Buffer, vk::detail::DispatchLoaderDynamic> replacement(
            buffer,
            {vk::Device(dev.device), reinterpret_cast<const vk::AllocationCallbacks *>(allocator), *dev.loader});
        // With unchanged flags, usage and external handle types, Vulkan guarantees the
        // same alignment and memoryTypeBits; only the size requirement needs rechecking.
        VkMemoryRequirements requirements{};
        dev.loader->vkGetBufferMemoryRequirements(dev.device, buffer, &requirements);
        if (requirements.size > availableSize) {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        result = dev.loader->vkBindBufferMemory(dev.device, buffer, memory, memoryOffset);
        if (result != VK_SUCCESS) {
            return result;
        }
        // All aliases must be bound before descriptors or recorded commands reference the tensor.
        dev.loader->vkDestroyBuffer(dev.device, plane.buffer, allocator);
        plane.buffer = static_cast<VkBuffer>(replacement.release());
    }
    plane.layout = std::move(layout);
    return VK_SUCCESS;
}

void TensorARM::copyToTensor(TensorCommandBuffer &cmd, const TensorARM &dstTensor, std::optional<uint32_t> planeIndex) {
    const auto *srcPlane = findPlane(planeIndex);
    const auto *dstPlane = dstTensor.findPlane(planeIndex);
    if (!srcPlane || !dstPlane) {
        throw std::runtime_error("Tensor copy requires a valid plane selector.");
    }
    const auto srcBlock = getFormatStorageBlock(srcPlane->layout.format);
    const auto dstBlock = getFormatStorageBlock(dstPlane->layout.format);
    if (srcPlane->layout.dimensions != dstPlane->layout.dimensions ||
        srcPlane->layout.elementSize != dstPlane->layout.elementSize ||
        srcBlock.elementCount != dstBlock.elementCount) {
        throw std::runtime_error("Src tensor and dst tensor should have same dimensions and storage block size.");
    }
    if (srcPlane->layout.strides == dstPlane->layout.strides) {
        const VkBufferCopy copyInfo{0, 0, std::min(srcPlane->layout.size, dstPlane->layout.size)};
        cmd.loader->vkCmdCopyBuffer(cmd.commandBuffer, srcPlane->buffer, dstPlane->buffer, 1, &copyInfo);
    } else {
        // A packed storage block is copied by one shader invocation.
        auto regionCount = utils::getElementCount(srcPlane->layout.dimensions) / srcBlock.elementCount;
        assert(regionCount < std::numeric_limits<uint32_t>::max());
        auto pipeline = std::make_unique<TensorCopyPipeline>(cmd.loader, cmd.device->device, *srcPlane, *dstPlane);
        cmd.recordSecondaryCommandBuffer([&](VkCommandBuffer secondary) {
            pipeline->cmdBindAndDispatchCopy(secondary, static_cast<uint32_t>(regionCount));
        });
        cmd.retainCopyPipeline(std::move(pipeline));
    }
}

VkResult TensorARM::getOpaqueCaptureDescriptorDataEXT(const Device &dev, void *pData) const {
    const auto *plane = findPlane(std::nullopt);
    if (!plane) {
        // Implementation limit: block-scaled descriptor capture is not supported.
        return VK_ERROR_UNKNOWN;
    }
    const VkBufferCaptureDescriptorDataInfoEXT info = {
        VK_STRUCTURE_TYPE_BUFFER_CAPTURE_DESCRIPTOR_DATA_INFO_EXT,
        nullptr,
        plane->buffer,
    };
    return dev.loader->vkGetBufferOpaqueCaptureDescriptorDataEXT(dev.device, &info, pData);
}

TensorCopyPipeline::TensorCopyPipeline(
    const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
    const TensorPlane &srcPlane, const TensorPlane &dstPlane)
    : loader{_loader}, device{_device}, pushConstant{createPushConstant(srcPlane, dstPlane)},
      shaderModule{createShaderModule(srcPlane)}, descriptorPool{createDescriptorPool()},
      descriptorSetLayout{createDescriptorSetLayout()}, pipelineLayout{createPipelineLayout()},
      pipeline{createPipeline(srcPlane)}, descriptorSet{createDescriptorSet(srcPlane, dstPlane)} {}

TensorCopyPipeline::~TensorCopyPipeline() {
    loader->vkFreeDescriptorSets(device, descriptorPool, 1, &descriptorSet);
    loader->vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    loader->vkDestroyPipeline(device, pipeline, nullptr);
    loader->vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    loader->vkDestroyShaderModule(device, shaderModule, nullptr);
    loader->vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
}

TensorCopyPipeline::PushConstant TensorCopyPipeline::createPushConstant(const TensorPlane &srcPlane,
                                                                        const TensorPlane &dstPlane) const {
    PushConstant constant;
    const auto &dimensions = srcPlane.layout.dimensions;
    const auto &srcStrides = srcPlane.layout.strides;
    const auto &dstStrides = dstPlane.layout.strides;
    std::copy(dimensions.begin(), dimensions.end(), &constant.dimensions[0]);
    constant.dimensions[dimensions.size() - 1] /= getFormatStorageBlock(srcPlane.layout.format).elementCount;
    std::copy(srcStrides.begin(), srcStrides.end(), &constant.srcStrides[0]);
    std::copy(dstStrides.begin(), dstStrides.end(), &constant.dstStrides[0]);
    return constant;
}

VkShaderModule TensorCopyPipeline::createShaderModule(const TensorPlane &srcPlane) const {
    const auto block = getFormatStorageBlock(srcPlane.layout.format);
    std::string srcType;
    if (block.elementCount > 1) {
        srcType = "uint8_t";
    } else {
        switch (srcPlane.layout.format) {
        case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM:
        case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM:
#ifdef VK_ARM_tensors2
        case VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM:
        case VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM:
#endif
            // Copy encoded values and scales as raw bytes without decoding.
            srcType = "uint8_t";
            break;
        default:
            srcType = getFormatInfo(srcPlane.layout.format)->glslType;
            break;
        }
    }
    const auto typeSize = block.elementCount > 1 ? 1 : block.byteSize;
    const auto copyItems = block.elementCount > 1 ? block.byteSize : 1;
    const std::lock_guard lock(cacheMutex);
    auto &spirv = spirvCache[srcType + ":" + std::to_string(typeSize) + ":" + std::to_string(copyItems)];
    if (spirv.empty()) {
        std::string tmp = glsl;
        replaceAll(tmp, "%warpX%", std::to_string(warp1D));
        replaceAll(tmp, "%type%", srcType);
        replaceAll(tmp, "%type_size%", std::to_string(typeSize));
        replaceAll(tmp, "%copy_items%", std::to_string(copyItems));
        spirv = glslToSpirv(tmp);
    }

    const VkShaderModuleCreateInfo shaderModuleCreateInfo = {
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,            // type
        nullptr,                                                // next
        0,                                                      // flags
        static_cast<uint32_t>(spirv.size() * sizeof(uint32_t)), // code size
        spirv.data(),                                           // code
    };

    VkShaderModule vkShaderModule;
    if (loader->vkCreateShaderModule(device, &shaderModuleCreateInfo, nullptr, &vkShaderModule) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create shader module");
    }

    return vkShaderModule;
}

VkDescriptorPool TensorCopyPipeline::createDescriptorPool() const {
    const VkDescriptorPoolSize poolSize = {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // type
        2,                                 // descriptor count
    };

    const VkDescriptorPoolCreateInfo createInfo = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,     // type
        nullptr,                                           // next
        VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT, // flags
        1,                                                 // max sets
        1,                                                 // pool size count
        &poolSize,                                         // pool size
    };

    VkDescriptorPool pool;
    if (loader->vkCreateDescriptorPool(device, &createInfo, nullptr, &pool) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate descriptor pool");
    }

    return pool;
}

VkDescriptorSetLayout TensorCopyPipeline::createDescriptorSetLayout() const {
    const std::vector<VkDescriptorSetLayoutBinding> bindings = {
        {
            0,                                 // binding
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // type
            1,                                 // descriptor count
            VK_SHADER_STAGE_COMPUTE_BIT,       // stage flags
            nullptr,                           // VkSampler
        },
        {
            1,                                 // binding
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // type
            1,                                 // descriptor count
            VK_SHADER_STAGE_COMPUTE_BIT,       // stage flags
            nullptr,                           // VkSampler
        },
    };

    const VkDescriptorSetLayoutCreateInfo createInfo = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, // type
        nullptr,                                             // next
        0,                                                   // flags
        uint32_t(bindings.size()),                           // binding count
        bindings.data(),                                     // bindings
    };

    VkDescriptorSetLayout layout;
    if (loader->vkCreateDescriptorSetLayout(device, &createInfo, nullptr, &layout) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create descriptor set layout");
    }

    return layout;
}

VkPipelineLayout TensorCopyPipeline::createPipelineLayout() const {
    const VkPushConstantRange pushConstantRange = {
        VK_SHADER_STAGE_COMPUTE_BIT, // flags
        0,                           // offset
        sizeof(pushConstant)         // size
    };

    const VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, // type
        nullptr,                                       // next
        0,                                             // flags
        1,                                             // layout count
        &descriptorSetLayout,                          // layout
        1,                                             // push constant count
        &pushConstantRange,                            // push constants
    };

    VkPipelineLayout layout;
    if (loader->vkCreatePipelineLayout(device, &pipelineLayoutCreateInfo, nullptr, &layout) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create pipeline layout");
    }

    return layout;
}

VkPipeline TensorCopyPipeline::createPipeline(const TensorPlane &srcPlane) const {
    const auto rank = static_cast<uint32_t>(srcPlane.layout.dimensions.size());
    const VkSpecializationMapEntry entry = {
        0,               // constantID
        0,               // offset
        sizeof(uint32_t) // size
    };

    const VkSpecializationInfo specInfo = {
        1,                // mapEntryCount
        &entry,           // pMapEntries
        sizeof(uint32_t), // dataSize
        &rank             // pData
    };

    const VkPipelineShaderStageCreateInfo pipelineShaderCreateInfo = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, // type
        nullptr,                                             // next
        0,                                                   // flags
        VK_SHADER_STAGE_COMPUTE_BIT,                         // stage flag bits
        shaderModule,                                        // shader module
        "main",                                              // name
        &specInfo                                            // specialization info
    };

    const VkComputePipelineCreateInfo computePipelineCreateInfo = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, // type
        nullptr,                                        // next
        0,                                              // flags
        pipelineShaderCreateInfo,                       // create info
        pipelineLayout,                                 // pipeline layout
        nullptr,                                        // base pipeline handle
        0,                                              // base pipeline index
    };

    VkPipeline vkPipeline;
    if (loader->vkCreateComputePipelines(device, nullptr, 1, &computePipelineCreateInfo, nullptr, &vkPipeline) !=
        VK_SUCCESS) {
        throw std::runtime_error("Failed to create compute pipelines");
    }

    return vkPipeline;
}

VkDescriptorSet TensorCopyPipeline::createDescriptorSet(const TensorPlane &srcPlane,
                                                        const TensorPlane &dstPlane) const {
    const VkDescriptorSetAllocateInfo allocateInfo = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, // type
        nullptr,                                        // next
        descriptorPool,                                 // descriptor pool
        1,                                              // descriptor set layout count
        &descriptorSetLayout,                           // descriptor set layouts
    };

    VkDescriptorSet vkDescriptorSet;
    if (loader->vkAllocateDescriptorSets(device, &allocateInfo, &vkDescriptorSet) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate descriptor set");
    }

    struct VkDescriptorBufferInfo srcBufferInfo = {
        srcPlane.buffer, // buffer
        0,               // offset
        VK_WHOLE_SIZE,   // range
    };

    struct VkDescriptorBufferInfo dstBufferInfo = {
        dstPlane.buffer, // buffer
        0,               // offset
        VK_WHOLE_SIZE,   // range
    };

    const std::vector<VkWriteDescriptorSet> write = {
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, // type
            nullptr,                                // next
            vkDescriptorSet,                        // set
            0,                                      // binding
            0,                                      // array index
            1,                                      // descriptor count
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      // descriptor type
            nullptr,                                // image info
            &srcBufferInfo,                         // buffer info
            nullptr,                                // texel buffer views
        },
        {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, // type
            nullptr,                                // next
            vkDescriptorSet,                        // set
            1,                                      // binding
            0,                                      // array index
            1,                                      // descriptor count
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      // descriptor type
            nullptr,                                // image info
            &dstBufferInfo,                         // buffer info
            nullptr,                                // texel buffer views
        },
    };

    loader->vkUpdateDescriptorSets(device, uint32_t(write.size()), write.data(), 0, nullptr);

    return vkDescriptorSet;
}

void TensorCopyPipeline::cmdBindAndDispatchCopy(VkCommandBuffer cmd, uint32_t regionCount) {
    loader->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    loader->vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(PushConstant),
                               &pushConstant);
    loader->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0,
                                    nullptr);
    loader->vkCmdDispatch(cmd, divideRoundUp(regionCount, warp1D), 1, 1);
}

void TensorCommandBuffer::resetRecording() {
    CommandBuffer::resetRecording();
    m_copyPipelines.clear();
}

void TensorCommandBuffer::retainCopyPipeline(std::unique_ptr<TensorCopyPipeline> pipeline) {
    m_copyPipelines.push_back(std::move(pipeline));
}

const std::string TensorCopyPipeline::glsl =
#include "shaders/copy.comp"
    ;

} // namespace mlsdk::el::layer
