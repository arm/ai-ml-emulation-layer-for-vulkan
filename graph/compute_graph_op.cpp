/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

/*******************************************************************************
 * Includes
 *******************************************************************************/

#include "compute_graph_op.hpp"
#include "graph_log.hpp"
#include "mlel/vulkan_layer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string_view>

using namespace mlsdk::el::log;
using namespace mlsdk::el::utils;

namespace mlsdk::el::compute {

namespace {
void makeAndConnectVirtualTensor(const std::shared_ptr<TensorDescriptor> &tensor,
                                 graph_op::ComputePipelineBase *descendant) {
    auto *parent = tensor->getPipeline();
    auto virtualTensor = std::make_shared<VirtualTensor>(tensor, descendant);

    if (parent != nullptr) {
        parent->pushDescendant(virtualTensor);
    }

    if (descendant != nullptr) {
        descendant->pushParent(virtualTensor);
    }
}

const ArithmeticTypeInfo *getTosaArithmeticTypeInfo(VkFormat format, IntegerInterpretation interpretation) {
    const auto *storage = getFormatInfo(format);
    const auto type = storage->isInteger && storage->encoding != ScalarType::Bool
                          ? getIntegerArithmeticType(storage->bitWidth, interpretation)
                          : storage->encoding;
    return getArithmeticTypeInfo(type);
}

std::string getMxOperandShaderType(VkFormat format, bool scaled) {
    const auto *storage = getFormatInfo(format);
    const auto encoding = storage->encoding;
    const bool fp8 = encoding == ScalarType::Float8E4M3 || encoding == ScalarType::Float8E5M2;
    const bool scaledOnly = encoding == ScalarType::Float4E2M1 || encoding == ScalarType::Float6E2M3 ||
                            encoding == ScalarType::Float6E3M2 || encoding == ScalarType::MxInt8;
    const bool unscaledFloat =
        encoding == ScalarType::Float16 || encoding == ScalarType::BFloat16 || encoding == ScalarType::Float32;
    const bool supported = fp8 || (scaled ? scaledOnly : unscaledFloat);
    if (!supported) {
        throw std::invalid_argument("Unsupported operand format for block-scaled graph operation");
    }
    return (scaled ? "mx32_e8m0_" : "") + std::string(storage->glslType);
}

ScalarType accScalarType(uint32_t accType) {
    switch (accType) {
    case 1:
        return ScalarType::Int32;
    case 2:
        return ScalarType::Float16;
    case 3:
        return ScalarType::Float32;
    case 4:
        return ScalarType::Int64;
    case 5:
        return ScalarType::BFloat16;
    default:
        throw std::runtime_error("Unsupported acc type " + std::to_string(accType));
    }
}

// Planar OCP microscaling assigns one scale to every 32 values.
constexpr uint32_t ocpMicroscalingBlockSize = 32;

#ifdef VK_ARM_tensors2
void checkBlockScaledPlaneDescriptions(const VkBlockScaledTensorDescriptionARM &description) {
    if (description.blockScalingScheme != VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM ||
        description.planeCount != 2 || description.pPlaneTypes == nullptr ||
        description.pPlaneDescriptions == nullptr || description.pPlaneTypes[0] != VK_TENSOR_PLANE_VALUES_ARM ||
        description.pPlaneTypes[1] != VK_TENSOR_PLANE_SCALES_ARM) {
        throw std::invalid_argument("Block-scaled graph tensor requires OCP value and scale planes");
    }
    for (uint32_t i = 0; i < description.planeCount; ++i) {
        const auto &plane = description.pPlaneDescriptions[i];
        if (plane.dimensionCount == 0 || plane.pDimensions == nullptr) {
            throw std::invalid_argument("Block-scaled graph tensor requires two plane descriptions with dimensions");
        }
    }
}
#endif

void validateMxLayoutPair(const TensorDescriptor &input, const TensorDescriptor &output) {
    const bool inputScaled = isBlockScaled(input);
    const bool outputScaled = isBlockScaled(output);
    if (!inputScaled && !outputScaled) {
        return;
    }
    if (!inputScaled || !outputScaled || input.getFormat() != output.getFormat()) {
        throw std::invalid_argument("MX layout operations require matching scaled input and output formats");
    }
    if (!isMxValueFormat(input.getFormat())) {
        throw std::invalid_argument("Block-scaled layout operations require FP4, FP6, FP8 or MXINT8 values");
    }
}

void validateConcatSlice(const TensorDescriptor &input, const TensorDescriptor &output, uint32_t axis,
                         uint32_t offset) {
    const auto &inputShape = input.getDimensions();
    const auto &outputShape = output.getDimensions();
    if (inputShape.size() != outputShape.size() || axis >= outputShape.size()) {
        throw std::invalid_argument("CONCAT requires matching input/output ranks and a valid axis");
    }
    for (size_t dimension = 0; dimension < outputShape.size(); ++dimension) {
        if (inputShape[dimension] <= 0 || outputShape[dimension] <= 0 ||
            (dimension != axis && inputShape[dimension] != outputShape[dimension])) {
            throw std::invalid_argument("CONCAT input and output dimensions do not match");
        }
    }
    if (uint64_t(offset) + uint64_t(inputShape[axis]) > uint64_t(outputShape[axis]) ||
        (output.getBlockScaling() && axis + 1 == outputShape.size() && offset % ocpMicroscalingBlockSize != 0)) {
        throw std::invalid_argument("CONCAT input slice exceeds the output or splits an MX block");
    }
}

void validateResize(const TensorDescriptor &input, const TensorDescriptor &output, const std::vector<int32_t> &scale,
                    const std::vector<int32_t> &offset, const std::vector<int32_t> &border, uint32_t mode) {
    if (scale.size() != 4 || offset.size() != 2 || border.size() != 2) {
        throw std::invalid_argument("RESIZE requires scale[4], offset[2] and border[2]");
    }
    validateMxLayoutPair(input, output);
    if (!input.getBlockScaling()) {
        return;
    }
    const auto &inputShape = input.getDimensions();
    const auto &outputShape = output.getDimensions();
    if (mode != 1 || inputShape.size() != 4 || outputShape.size() != 4 || inputShape[0] != outputShape[0] ||
        inputShape[3] != outputShape[3]) {
        throw std::invalid_argument("MX RESIZE requires nearest mode and matching NHWC batch/channel dimensions");
    }
    if (inputShape.back() % ocpMicroscalingBlockSize != 0) {
        throw std::invalid_argument("MX RESIZE requires channel dimensions to be multiples of 32");
    }
    for (size_t axis = 0; axis < 2; ++axis) {
        const int64_t numerator = scale[2 * axis];
        const int64_t denominator = scale[(2 * axis) + 1];
        const int64_t start = offset[axis];
        const int64_t end = border[axis];
        if (numerator <= 0 || numerator > 2048 || denominator <= 0 || denominator >= 16 * numerator ||
            start < -numerator || start >= 16 * numerator || end < -16 * numerator || end >= numerator ||
            inputShape[axis + 1] >= 16384 || outputShape[axis + 1] >= 16384) {
            throw std::invalid_argument("Invalid MX RESIZE scale, offset, border or spatial dimensions");
        }
        const int64_t scaledSize = ((inputShape[axis + 1] - 1) * numerator) - start + end;
        if (scaledSize % denominator != 0 || outputShape[axis + 1] != scaledSize / denominator + 1) {
            throw std::invalid_argument("MX RESIZE output shape does not match scale, offset and border");
        }
    }
}

} // namespace

namespace graph_op {

/*******************************************************************************
 * ComputeDescriptorSet
 *******************************************************************************/

ComputeDescriptorSet::ComputeDescriptorSet(
    const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, const VkDevice _device,
    VkDescriptorPool _descriptorPool, VkDescriptorSet _descriptorSet,
    const std::vector<DescriptorSetTensorBinding> &_tensorBindings)
    : loader{_loader}, device{_device}, descriptorPool{_descriptorPool}, descriptorSet{_descriptorSet} {
    for (const auto &descriptorBinding : _tensorBindings) {
        const auto key = std::make_tuple(descriptorBinding.binding, descriptorBinding.arrayIndex);
        tensorMap[key] = descriptorBinding.tensor;
        tensorHandleMap[key] = descriptorBinding.tensor->getVkTensorARM();
        tensorViewMap[key] = descriptorBinding.tensor->getVkTensorViewARM();
        tensorDescriptorMap[descriptorBinding.tensorDescriptor].push_back(key);
    }
}

ComputeDescriptorSet::~ComputeDescriptorSet() {
    loader->vkFreeDescriptorSets(device, descriptorPool, 1, &descriptorSet);
    loader->vkDestroyDescriptorPool(device, descriptorPool, nullptr);
}

VkDescriptorSet ComputeDescriptorSet::getVkDescriptorSet() const { return descriptorSet; }

bool ComputeDescriptorSet::KeyCompare::operator()(const TensorBindingKey &a, const TensorBindingKey &b) const {
    return a < b;
}

std::vector<std::shared_ptr<Tensor>> ComputeDescriptorSet::getTensors() const {
    std::vector<std::shared_ptr<Tensor>> tensors;
    tensors.reserve(tensorMap.size());
    for (const auto &entry : tensorMap) {
        tensors.push_back(entry.second);
    }
    return tensors;
}

VkTensorARM ComputeDescriptorSet::getVkTensorARM(const uint32_t binding, const uint32_t arrayIndex) const {
    return tensorHandleMap.at(std::make_tuple(binding, arrayIndex));
}

bool ComputeDescriptorSet::updateDescriptorSet(const std::shared_ptr<TensorDescriptor> &tensorDescriptor,
                                               const VkTensorARM tensor, const VkTensorViewARM tensorView) {
    if (const auto tensorDescriptorIt = tensorDescriptorMap.find(tensorDescriptor);
        tensorDescriptorIt != tensorDescriptorMap.end()) {
        for (const auto &[binding, arrayIndex] : tensorDescriptorIt->second) {
            tensorHandleMap[{binding, arrayIndex}] = tensor;
            tensorViewMap[{binding, arrayIndex}] = tensorView;
            updateDescriptorSet(binding, arrayIndex);
        }
        return true;
    }

    return false;
}

void ComputeDescriptorSet::updateDescriptorSet() {
    for (const auto &[key, _] : tensorMap) {
        updateDescriptorSet(std::get<0>(key), std::get<1>(key));
    }
}

void ComputeDescriptorSet::updateDescriptorSet(const uint32_t binding, const uint32_t arrayIndex) {
    const auto key = std::make_tuple(binding, arrayIndex);
    auto *const tensorView = tensorViewMap.at(key);

    const VkWriteDescriptorSetTensorARM descriptorInfo = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM, // type
        nullptr,                                           // next
        1,                                                 // tensor view count
        &tensorView,                                       // tensor views
    };

    const VkWriteDescriptorSet writeDescriptorSet = {
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, // type
        &descriptorInfo,                        // next
        descriptorSet,                          // descriptor set
        binding,                                // binding
        arrayIndex,                             // dst array element
        1,                                      // descriptor count
        VK_DESCRIPTOR_TYPE_TENSOR_ARM,          // descriptor type
        nullptr,                                // image info
        nullptr,                                // buffer info
        nullptr,                                // texel buffer view
    };

    loader->vkUpdateDescriptorSets(device, 1, &writeDescriptorSet, 0, nullptr);
}

/*******************************************************************************
 * ComputePipelineLayout
 *******************************************************************************/

ComputePipelineLayout::ComputePipelineLayout(
    const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
    DescriptorMap _descriptorMap, const PushConstant &_pushConstant)
    : loader{_loader}, device{_device}, descriptorMap{std::move(_descriptorMap)}, pushConstant{_pushConstant} {
    std::set<uint32_t> usedSets;
    for (auto &descriptor : descriptorMap) {
        if (descriptor.id.set != UINT32_MAX) {
            usedSets.insert(descriptor.id.set);
        }
    }

    uint32_t nextSet = 0;
    for (auto &descriptor : descriptorMap) {
        if (descriptor.id.set == UINT32_MAX) {
            while (usedSets.count(nextSet) > 0) {
                nextSet++;
            }
            descriptor.id.set = nextSet;
            usedSets.insert(nextSet);
        }
    }

    descriptorSetLayouts = createDescriptorSetLayouts();
    pipelineLayout = createPipelineLayout();
}

ComputePipelineLayout::~ComputePipelineLayout() {
    for (auto *descriptorSetLayout : descriptorSetLayouts) {
        loader->vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
    }

    loader->vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
}

VkPipelineLayout ComputePipelineLayout::getVkPipelineLayout() const { return pipelineLayout; }

const DescriptorMap &ComputePipelineLayout::getDescriptorMap() const { return descriptorMap; }

const std::shared_ptr<TensorDescriptor> &ComputePipelineLayout::getTensorForSet(const uint32_t set) const {
    for (const auto &descriptor : descriptorMap) {
        if (descriptor.id.set == set && descriptor.direction == Output) {
            return descriptor.tensor;
        }
    }

    for (const auto &descriptor : descriptorMap) {
        if (descriptor.id.set == set) {
            return descriptor.tensor;
        }
    }

    throw std::runtime_error("Tensor descriptor not found for set " + std::to_string(set));
}

void ComputePipelineLayout::cmdBindAndDispatch(VkCommandBuffer commandBuffer,
                                               const ComputeDescriptorSetMap &descriptorSetMap) {
    cmdBindDescriptorSets(commandBuffer, descriptorSetMap);
    cmdPushConstants(commandBuffer);
    cmdPipelineBarrier(commandBuffer, descriptorSetMap);
}

void ComputePipelineLayout::cmdBindDescriptorSets(VkCommandBuffer commandBuffer,
                                                  const ComputeDescriptorSetMap &descriptorSetMap) {
    std::set<uint32_t> boundSets;
    for (const auto &descriptor : descriptorMap) {
        boundSets.insert(descriptor.id.set);
    }

    for (const auto set : boundSets) {
        const auto &descriptorSet = descriptorSetMap.at({pipelineLayout, set});

        auto *const vkDescriptorSet = descriptorSet->getVkDescriptorSet();
        loader->vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, set, 1,
                                        &vkDescriptorSet, 0, nullptr);
    }
}

void ComputePipelineLayout::cmdPushConstants(VkCommandBuffer commandBuffer) {
    if (pushConstant.pointer != nullptr) {
        loader->vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pushConstant.size,
                                   pushConstant.pointer);
    }
}

void ComputePipelineLayout::cmdPipelineBarrier(VkCommandBuffer commandBuffer,
                                               const ComputeDescriptorSetMap &descriptorSetMap) const {
    std::vector<VkTensorMemoryBarrierARM> tensorMemoryBarriers;

    for (const auto &descriptor : descriptorMap) {
        // Only add barriers for input tensors
        if (descriptor.direction != Input) {
            continue;
        }

        const auto set = descriptor.id.set;
        const auto binding = descriptor.id.binding;
        const auto arrayIndex = descriptor.id.arrayIndex;
        const auto &descriptorSet = descriptorSetMap.at({pipelineLayout, set});

        tensorMemoryBarriers.push_back({
            VK_STRUCTURE_TYPE_TENSOR_MEMORY_BARRIER_ARM,        // type
            nullptr,                                            // next
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,             // src stage mask
            VK_ACCESS_2_SHADER_WRITE_BIT,                       // src access mask
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,             // dst stage mask
            VK_ACCESS_2_SHADER_READ_BIT,                        // dst access mask
            VK_QUEUE_FAMILY_IGNORED,                            // src queue family index
            VK_QUEUE_FAMILY_IGNORED,                            // dst queue family index
            descriptorSet->getVkTensorARM(binding, arrayIndex), // tensor
        });
    }

    const VkTensorDependencyInfoARM tensorDependencyInfo = {
        VK_STRUCTURE_TYPE_TENSOR_DEPENDENCY_INFO_ARM,       // type
        nullptr,                                            // next
        static_cast<uint32_t>(tensorMemoryBarriers.size()), // tensorMemoryBarrierCount
        tensorMemoryBarriers.data()                         // pTensorMemoryBarriers
    };

    const VkDependencyInfo dependencyInfo = {
        VK_STRUCTURE_TYPE_DEPENDENCY_INFO, // type
        &tensorDependencyInfo,             // next
        0,                                 // dependencyFlags
        0,                                 // memoryBarrierCount
        nullptr,                           // pMemoryBarriers
        0,                                 // bufferMemoryBarrierCount
        nullptr,                           // pBufferMemoryBarriers
        0,                                 // imageMemoryBarrierCount
        nullptr                            // pImageMemoryBarriers
    };

    loader->vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
}

std::vector<VkDescriptorSetLayoutBinding>
ComputePipelineLayout::getDescriptorSetLayoutBinding(const uint32_t set) const {
    std::vector<VkDescriptorSetLayoutBinding> descriptorSetLayoutBindings;

    std::map<uint32_t, uint32_t> bindingCountMap;
    for (const auto &descriptor : descriptorMap) {
        if (descriptor.id.set != set) {
            continue;
        }

        auto &count = bindingCountMap[descriptor.id.binding];
        count = std::max(count, descriptor.id.arrayIndex + 1);
    }

    for (const auto &[binding, descriptorCount] : bindingCountMap) {
        const VkDescriptorSetLayoutBinding descriptorSetLayoutBinding = {
            binding,                       // binding
            VK_DESCRIPTOR_TYPE_TENSOR_ARM, // descriptor type
            descriptorCount,               // descriptor count
            VK_SHADER_STAGE_COMPUTE_BIT,   // type
            nullptr,                       // sampler
        };
        descriptorSetLayoutBindings.emplace_back(descriptorSetLayoutBinding);
    }

    return descriptorSetLayoutBindings;
}

std::vector<VkDescriptorSetLayout> ComputePipelineLayout::createDescriptorSetLayouts() const {
    if (descriptorMap.empty()) {
        return {};
    }

    uint32_t maxSet = 0;
    for (const auto &descriptor : descriptorMap) {
        maxSet = std::max(maxSet, descriptor.id.set);
    }

    std::vector<VkDescriptorSetLayout> layouts(maxSet + 1, nullptr);
    for (uint32_t set = 0; set <= maxSet; set++) {
        const auto &descriptorSetLayoutBindings = getDescriptorSetLayoutBinding(set);

        std::vector<VkDescriptorSetLayoutCreateFlags> bindingFlags(descriptorSetLayoutBindings.size(),
                                                                   VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);

        const VkDescriptorSetLayoutBindingFlagsCreateInfo descriptorSetBindingFlagsCreateInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,   // type
            nullptr,                                                             // next
            static_cast<uint32_t>(descriptorSetLayoutBindings.size()),           // binding count
            descriptorSetLayoutBindings.empty() ? nullptr : bindingFlags.data(), // binding flags
        };

        const VkDescriptorSetLayoutCreateInfo descriptorSetCreateInfo = {
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,                                  // type
            descriptorSetLayoutBindings.empty() ? nullptr : &descriptorSetBindingFlagsCreateInfo, // next
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,                           // flags
            static_cast<uint32_t>(descriptorSetLayoutBindings.size()),                            // binding count
            descriptorSetLayoutBindings.empty() ? nullptr : descriptorSetLayoutBindings.data(),   // bindings
        };

        if (loader->vkCreateDescriptorSetLayout(device, &descriptorSetCreateInfo, nullptr, &layouts[set]) !=
            VK_SUCCESS) {
            throw std::runtime_error("Failed to create descriptor set layout");
        }
    }

    return layouts;
}

VkDescriptorPool ComputePipelineLayout::createDescriptorPool(const uint32_t set) const {
    uint32_t descriptorCount = 0;
    for (const auto &binding : getDescriptorSetLayoutBinding(set)) {
        descriptorCount += binding.descriptorCount;
    }

    const VkDescriptorPoolSize descriptorPoolSize = {
        VK_DESCRIPTOR_TYPE_TENSOR_ARM, // type
        descriptorCount,               // descriptor count
    };

    const VkDescriptorPoolCreateFlags descriptorPoolCreateFlags =
        VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT | VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;

    const VkDescriptorPoolCreateInfo descriptorPoolCreateInfo = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, // type
        nullptr,                                       // next
        descriptorPoolCreateFlags,                     // flags,
        1,                                             // max sets
        1,                                             // pool size count
        &descriptorPoolSize,                           // descriptor pool size
    };

    VkDescriptorPool pool;
    const auto result = loader->vkCreateDescriptorPool(device, &descriptorPoolCreateInfo, nullptr, &pool);
    if (result == VK_ERROR_OUT_OF_HOST_MEMORY) {
        throw std::bad_alloc();
    }
    if (result != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate descriptor pool");
    }

    return pool;
}

void ComputePipelineLayout::makeDescriptorSets(ComputeDescriptorSetMap &mapping,
                                               const TensorDescriptorMap &filter) const {
    std::map<uint32_t, std::vector<DescriptorSetTensorBinding>> bindingsPerSet;
    std::set<uint32_t> allSets;

    for (const auto &descriptor : descriptorMap) {
        allSets.insert(descriptor.id.set);

        if (const auto filterIt = filter.find(descriptor.tensor); filterIt != filter.end()) {
            bindingsPerSet[descriptor.id.set].push_back({
                descriptor.id.binding,
                descriptor.id.arrayIndex,
                descriptor.tensor,
                filterIt->second,
            });
        }
    }

    for (const auto set : allSets) {
        const auto bindingIt = bindingsPerSet.find(set);
        if (bindingIt == bindingsPerSet.end()) {
            continue;
        }

        const auto expectedBindings =
            static_cast<size_t>(std::count_if(descriptorMap.begin(), descriptorMap.end(),
                                              [set](const auto &descriptor) { return descriptor.id.set == set; }));
        if (bindingIt->second.size() != expectedBindings) {
            throw std::runtime_error("Descriptor set " + std::to_string(set) +
                                     " has split ownership across descriptor sources");
        }

        auto *vkDescriptorPool = createDescriptorPool(set);
        std::shared_ptr<ComputeDescriptorSet> descriptorSet;
        try {
            descriptorSet = std::make_shared<ComputeDescriptorSet>(
                loader, device, vkDescriptorPool, createDescriptorSet(vkDescriptorPool, set), bindingIt->second);
        } catch (...) {
            loader->vkDestroyDescriptorPool(device, vkDescriptorPool, nullptr);
            throw;
        }
        mapping[{pipelineLayout, set}] = std::move(descriptorSet);
    }
}

VkDescriptorSet ComputePipelineLayout::createDescriptorSet(const VkDescriptorPool vkDescriptorPool,
                                                           const uint32_t set) const {
    // Allocate descriptor set
    const VkDescriptorSetAllocateInfo descriptorSetAllocInfo = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, // type
        nullptr,                                        // next
        vkDescriptorPool,                               // descriptor pool
        1,                                              // descriptor set count
        &descriptorSetLayouts.at(set),                  // descriptor layout set
    };

    VkDescriptorSet descriptorSet;
    const auto result = loader->vkAllocateDescriptorSets(device, &descriptorSetAllocInfo, &descriptorSet);
    if (result == VK_ERROR_OUT_OF_HOST_MEMORY) {
        throw std::bad_alloc();
    }
    if (result != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate descriptor set");
    }

    return descriptorSet;
}

VkPipelineLayout ComputePipelineLayout::createPipelineLayout() const {
    const VkPushConstantRange pushConstantRange = {
        VK_SHADER_STAGE_COMPUTE_BIT, // flags
        0,                           // offset
        pushConstant.size,           // size
    };

    const VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = {
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,      // type
        nullptr,                                            // next
        0,                                                  // flags
        static_cast<uint32_t>(descriptorSetLayouts.size()), // layout count
        descriptorSetLayouts.data(),                        // layout
        pushConstant.pointer != nullptr ? 1u : 0u,          // push constant count
        &pushConstantRange,                                 // push constants
    };

    VkPipelineLayout layout;
    if (loader->vkCreatePipelineLayout(device, &pipelineLayoutCreateInfo, nullptr, &layout) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create pipeline layout");
    }

    return layout;
}

/*******************************************************************************
 * ComputePipelineBase
 *******************************************************************************/

ComputePipelineBase::ComputePipelineBase(const std::shared_ptr<ComputePipelineLayout> &_pipelineLayout,
                                         std::string _debugName)
    : pipelineLayout{_pipelineLayout}, debugName{std::move(_debugName)} {}

ComputePipelineBase::~ComputePipelineBase() = default;

void ComputePipelineBase::cmdBindAndDispatch(VkCommandBuffer, const ComputeDescriptorSetMap &) {}

const std::shared_ptr<ComputePipelineLayout> &ComputePipelineBase::getComputePipelineLayout() const {
    return pipelineLayout;
}

const std::vector<std::shared_ptr<VirtualTensor>> &ComputePipelineBase::getParents() const { return parents; }

void ComputePipelineBase::pushParent(const std::shared_ptr<VirtualTensor> &tensor) { parents.emplace_back(tensor); }

const std::vector<std::shared_ptr<VirtualTensor>> &ComputePipelineBase::getDescendants() const { return descendants; }

void ComputePipelineBase::pushDescendant(const std::shared_ptr<VirtualTensor> &tensor) {
    descendants.push_back(tensor);
}

const std::string &ComputePipelineBase::getDebugName() const { return debugName; }

/*******************************************************************************
 * ComputePipeline
 *******************************************************************************/

namespace {
std::shared_ptr<ComputePipelineLayout>
createPipelineLayout(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &loader,
                     VkDevice device, DescriptorMap descriptorMap, const PushConstant &pushConstant) {
    auto pipelineLayout =
        std::make_shared<ComputePipelineLayout>(loader, device, std::move(descriptorMap), pushConstant);

    return pipelineLayout;
}
} // namespace

ComputePipeline::ComputePipeline(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                                 VkDevice _device, DescriptorMap descriptorMap, const PushConstant &pushConstant,
                                 const std::shared_ptr<PipelineCache> &_pipelineCache, const SpirvBinary &_spirv,
                                 const std::string &debugName, const SpecConstants &_constants)
    : ComputePipelineBase(createPipelineLayout(_loader, _device, std::move(descriptorMap), pushConstant), debugName),
      loader{_loader}, device{_device}, pipelineCache{_pipelineCache},
      // Vulkan objects created from the provided SPIR-V.
      shaderModule{createShaderModule(_spirv)}, pipeline{createComputePipeline(_constants)} {
    connectPipelines();
    setDebugUtilsObjectName(loader, device, VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<uint64_t>(pipeline), debugName);
}

ComputePipeline::~ComputePipeline() {
    loader->vkDestroyPipeline(device, pipeline, nullptr);
    loader->vkDestroyShaderModule(device, shaderModule, nullptr);
}

void ComputePipeline::cmdBindAndDispatch(VkCommandBuffer commandBuffer,
                                         const ComputeDescriptorSetMap &descriptorSetMap) {
    loader->vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    pipelineLayout->cmdBindAndDispatch(commandBuffer, descriptorSetMap);
    cmdDispatch(commandBuffer);
}

void ComputePipeline::cmdDispatch(VkCommandBuffer commandBuffer) {
    // Get first output tensor
    const auto &tensor = pipelineLayout->getTensorForSet(0);
    const auto &size = uint32_t(tensor->getShapeSize());

    const auto groupCountX = static_cast<uint32_t>(std::ceil(std::sqrt(double(divideRoundUp(size, warp1D)))));
    const auto groupCountY = groupCountX;

    loader->vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);
}

VkPipeline ComputePipeline::createComputePipeline(const SpecConstants &_constants) const {
    const auto specializationConstants = common::makeSpecializationConstantsView(_constants);
    const auto *specialization = _constants.empty() ? nullptr : &specializationConstants;

    return common::createComputePipeline(loader, device, pipelineCache->getPipelineCache(), shaderModule,
                                         pipelineLayout->getVkPipelineLayout(), specialization);
}

VkShaderModule ComputePipeline::createShaderModule(const SpirvBinary &code) const {
    return common::createShaderModule(loader, device, code);
}

void ComputePipeline::connectPipelines() {
    const auto &descriptorMap = pipelineLayout->getDescriptorMap();

    // Set current pipeline as producer for output tensors
    for (const auto &descriptor : descriptorMap) {
        if (descriptor.direction == Output) {
            descriptor.tensor->setPipeline(this);
        }
    }

    // Create connections to parent pipelines
    for (const auto &descriptor : descriptorMap) {
        if (descriptor.direction == Input) {
            makeAndConnectVirtualTensor(descriptor.tensor, this);
        }
    }
}

/*******************************************************************************
 * Argmax
 *******************************************************************************/

Argmax::Argmax(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
               const std::shared_ptr<TensorDescriptor> &_output, const uint32_t _axis, const uint32_t _nanMode,
               const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, createSpirv(_pipelineCache, _input->getFormat()), debugName,
                      {_input->getRank(), _output->getRank()}),
      pushConstant{createPushConstant(_axis, _nanMode)} {}

Argmax::PushConstant Argmax::createPushConstant(const uint32_t axis, const uint32_t nanMode) const {
    PushConstant constant = {
        axis,
        nanMode,
    };

    return constant;
}

DescriptorMap Argmax::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                          const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Argmax::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inType->glslType});
}

/*******************************************************************************
 * ArithmeticRightShift
 *******************************************************************************/

ArithmeticRightShift::ArithmeticRightShift(
    const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
    const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input1,
    const std::shared_ptr<TensorDescriptor> &_input2, const std::shared_ptr<TensorDescriptor> &_output,
    const bool _round, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input1, _input2, _output),
                      {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
                      createSpirv(_pipelineCache, _output->getFormat()), debugName,
                      {_input1->getRank(), _output->getRank()}),
      pushConstant{createPushConstant(_round)} {}

ArithmeticRightShift::PushConstant ArithmeticRightShift::createPushConstant(const bool round) const {
    PushConstant constant = {
        round,
    };
    return constant;
}

DescriptorMap ArithmeticRightShift::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input1,
                                                        const std::shared_ptr<TensorDescriptor> &input2,
                                                        const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input1},  // set 1
        {Input, input2},  // set 2
    };

    return descriptorMap;
}

SpirvBinary ArithmeticRightShift::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache,
                                              VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * AvgPool2D
 *******************************************************************************/

AvgPool2D::AvgPool2D(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                     VkDevice _device, const std::shared_ptr<PipelineCache> &_pipelineCache,
                     const std::shared_ptr<TensorDescriptor> &_input, const std::shared_ptr<TensorDescriptor> &_output,
                     const std::vector<int32_t> &_kernel, const std::vector<int32_t> &_stride,
                     const std::vector<int32_t> &_pad, const uint32_t _accType, const int8_t _inputZeroPoint,
                     const int8_t _outputZeroPoint, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, createSpirv(_pipelineCache, _output->getFormat(), _accType), debugName),
      pushConstant{createPushConstant(_kernel, _stride, _pad, _inputZeroPoint, _outputZeroPoint)} {}

AvgPool2D::PushConstant AvgPool2D::createPushConstant(const std::vector<int32_t> &kernel,
                                                      const std::vector<int32_t> &stride,
                                                      const std::vector<int32_t> &pad, const int8_t inputZeroPoint,
                                                      const int8_t outputZeroPoint) const {
    PushConstant constant = {
        {
            kernel[0],
            kernel[1],
        },
        {
            stride[0],
            stride[1],
        },
        {
            pad[0],
            pad[1],
            pad[2],
            pad[3],
        },
        inputZeroPoint,
        outputZeroPoint,
    };

    return constant;
}

DescriptorMap AvgPool2D::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                             const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary AvgPool2D::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat,
                                   const uint32_t accType) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    const auto accTypeStr = getArithmeticTypeInfo(accScalarType(accType))->glslType;
    return _pipelineCache->lookup(shaderName, {inOutType->glslType, accTypeStr});
}

/*******************************************************************************
 * Cast
 *******************************************************************************/

Cast::Cast(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
           const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
           const std::shared_ptr<TensorDescriptor> &_output, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {}, _pipelineCache,
                      selectSpirv(_pipelineCache, *_input, *_output), debugName, {_input->getRank()}) {}

SpirvBinary Cast::selectSpirv(const std::shared_ptr<PipelineCache> &cache, const TensorDescriptor &input,
                              const TensorDescriptor &output) {
    const bool inputScaled = isBlockScaled(input);
    const bool outputScaled = isBlockScaled(output);
    if (!inputScaled && !outputScaled) {
        return createSpirv(cache, input.getFormat(), output.getFormat());
    }
    if (inputScaled == outputScaled || input.getDimensions() != output.getDimensions()) {
        throw std::invalid_argument("Block-scaled CAST requires one scaled operand and matching shapes");
    }
    return cache->lookup("cast_mxfp", {getMxOperandShaderType(input.getFormat(), inputScaled),
                                       getMxOperandShaderType(output.getFormat(), outputScaled)});
}

void Cast::cmdDispatch(VkCommandBuffer commandBuffer) {
    const auto &output = pipelineLayout->getTensorForSet(0);
    const auto &input = pipelineLayout->getTensorForSet(1);
    if (!isBlockScaled(*input) && !isBlockScaled(*output)) {
        ComputePipeline::cmdDispatch(commandBuffer);
        return;
    }
    const auto blocks = static_cast<uint32_t>(output->getShapeSize() / ocpMicroscalingBlockSize);
    const auto groups = static_cast<uint32_t>(std::ceil(std::sqrt(double(divideRoundUp(blocks, warp1D)))));
    loader->vkCmdDispatch(commandBuffer, groups, groups, 1);
}

DescriptorMap Cast::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                        const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Cast::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                              VkFormat outputFormat) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inType->glslType, outType->glslType});
}

/*******************************************************************************
 * Clamp
 *******************************************************************************/

Clamp::Clamp(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
             const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
             const std::shared_ptr<TensorDescriptor> &_output, const real_t _min, const real_t _max,
             const uint32_t _nanMode, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, createSpirv(_pipelineCache, _output->getFormat()), debugName,
                      {_input->getRank()}),
      pushConstant{createPushConstant(_min, _max, _nanMode)} {}

Clamp::PushConstant Clamp::createPushConstant(const real_t min, const real_t max, const uint32_t nanMode) const {
    PushConstant constant = {
        min,
        max,
        nanMode,
    };

    return constant;
}

DescriptorMap Clamp::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                         const std::shared_ptr<TensorDescriptor> &output) const {
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Clamp::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * Concat
 *******************************************************************************/

Concat::Concat(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
               const std::shared_ptr<TensorDescriptor> &_output, const uint32_t _axis, const uint32_t _offset,
               const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, selectSpirv(_pipelineCache, *_input, *_output), debugName, {_input->getRank()}),
      pushConstant{createPushConstant(_axis, _offset)} {}

Concat::PushConstant Concat::createPushConstant(const uint32_t axis, const uint32_t offset) const {
    PushConstant constant = {
        axis,
        offset,
    };

    return constant;
}

DescriptorMap Concat::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                          const std::shared_ptr<TensorDescriptor> &output) const {
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

void Concat::cmdDispatch(VkCommandBuffer commandBuffer) {
    const auto &tensor = pipelineLayout->getTensorForSet(1);
    const auto &size = uint32_t(tensor->getShapeSize());

    const auto groupCountX = static_cast<uint32_t>(std::ceil(std::sqrt(double(divideRoundUp(size, warp1D)))));
    const auto groupCountY = groupCountX;

    loader->vkCmdDispatch(commandBuffer, groupCountX, groupCountY, 1);
}

SpirvBinary Concat::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

SpirvBinary Concat::selectSpirv(const std::shared_ptr<PipelineCache> &pipelineCache, const TensorDescriptor &input,
                                const TensorDescriptor &output) {
    if (!input.getBlockScaling() && !output.getBlockScaling()) {
        return createSpirv(pipelineCache, output.getFormat());
    }
    validateMxLayoutPair(input, output);
    return pipelineCache->lookup("concat_mxfp", {});
}

/*******************************************************************************
 * Conv2D
 *******************************************************************************/

Conv2D::Conv2D(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
               const std::shared_ptr<TensorDescriptor> &_output, const std::shared_ptr<TensorDescriptor> &_weights,
               const std::shared_ptr<TensorDescriptor> &_biases, const std::vector<int32_t> &_pad,
               const std::vector<int32_t> &_stride, const std::vector<int32_t> &_dilation, const int8_t _inputZeroPoint,
               const int8_t _weightZeroPoint, const uint32_t _accType, const std::array<uint32_t, 3> &_maxGroupCount,
               const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output, _weights, _biases),
                      {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
                      selectSpirv(_pipelineCache, *_input, *_output, *_weights, *_biases, _inputZeroPoint,
                                  _weightZeroPoint, _accType),
                      debugName),
      pushConstant{createPushConstant(_pad, _stride, _dilation, _inputZeroPoint, _weightZeroPoint)},
      maxGroupCount{_maxGroupCount} {}

Conv2D::PushConstant Conv2D::createPushConstant(const std::vector<int32_t> &pad, const std::vector<int32_t> &stride,
                                                const std::vector<int32_t> &dilation, const int8_t inputZeroPoint,
                                                const int8_t weightZeroPoint) const {
    PushConstant constant = {
        inputZeroPoint,
        weightZeroPoint,
        {
            pad[0],
            pad[1],
            pad[2],
            pad[3],
        },
        {
            stride[0],
            stride[1],
        },
        {
            dilation[0],
            dilation[1],
        },
        {0, 0, 0},
    };

    return constant;
}

DescriptorMap Conv2D::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                          const std::shared_ptr<TensorDescriptor> &output,
                                          const std::shared_ptr<TensorDescriptor> &weights,
                                          const std::shared_ptr<TensorDescriptor> &biases) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
        {Input, weights}, // set 2
        {Input, biases},  // set 3
    };

    return descriptorMap;
}

SpirvBinary Conv2D::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                                VkFormat outputFormat, VkFormat weightsFormat, const uint32_t accType) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);
    const auto *weightType = getTosaArithmeticTypeInfo(weightsFormat, IntegerInterpretation::Signed);
    const auto *accTypeType = getArithmeticTypeInfo(accScalarType(accType));

    return _pipelineCache->lookup(shaderName,
                                  {inType->glslType, weightType->glslType, outType->glslType, accTypeType->glslType});
}

SpirvBinary Conv2D::selectSpirv(const std::shared_ptr<PipelineCache> &pipelineCache, const TensorDescriptor &input,
                                const TensorDescriptor &output, const TensorDescriptor &weights,
                                const TensorDescriptor &biases, int8_t inputZeroPoint, int8_t weightZeroPoint,
                                uint32_t accType) {
    const bool inputScaled = isBlockScaled(input);
    const bool weightsScaled = isBlockScaled(weights);
    const auto outputFormat = output.getFormat();
    if (!inputScaled && !weightsScaled) {
        return createSpirv(pipelineCache, input.getFormat(), outputFormat, weights.getFormat(), accType);
    }
    if (biases.getFormat() != outputFormat || inputZeroPoint != 0 || weightZeroPoint != 0) {
        throw std::invalid_argument("Block-scaled CONV2D requires matching bias/output formats and zero zero-points");
    }
    const auto &inputShape = input.getDimensions();
    const auto &weightShape = weights.getDimensions();
    if (inputShape.size() != 4 || weightShape.size() != 4 || inputShape.back() % 32 != 0 ||
        inputShape.back() != weightShape.back()) {
        throw std::invalid_argument("Block-scaled CONV2D requires matching input channel counts divisible by 32");
    }
    const auto *outType = getFormatInfo(outputFormat);
    const auto accumulator = accScalarType(accType);
    const bool supportedOutput = outType->encoding == ScalarType::Float16 ||
                                 outType->encoding == ScalarType::BFloat16 || outType->encoding == ScalarType::Float32;
    if (!supportedOutput || (accumulator != ScalarType::Float32 && accumulator != outType->encoding)) {
        throw std::invalid_argument("Unsupported output/accumulator combination for block-scaled CONV2D");
    }
    return pipelineCache->lookup("conv2d_mxfp", {getMxOperandShaderType(input.getFormat(), inputScaled),
                                                 getMxOperandShaderType(weights.getFormat(), weightsScaled),
                                                 outType->glslType, getArithmeticTypeInfo(accumulator)->glslType});
}

void Conv2D::cmdDispatch(VkCommandBuffer commandBuffer) {
    // Get first output tensor
    const auto &tensor = pipelineLayout->getTensorForSet(0);
    const auto &dimensions = tensor->getDimensions();
    const auto totalGroupCountX = divideRoundUp(static_cast<uint32_t>(dimensions[0] * dimensions[2]), warpX);
    const auto totalGroupCountY = divideRoundUp(static_cast<uint32_t>(dimensions[1]), warpY);
    const auto totalGroupCountZ = divideRoundUp(static_cast<uint32_t>(dimensions[3]), warpZ * 4);

    for (uint32_t groupOffsetX = 0; groupOffsetX < totalGroupCountX; groupOffsetX += maxGroupCount[0]) {
        const auto groupCountX = std::min(maxGroupCount[0], totalGroupCountX - groupOffsetX);
        for (uint32_t groupOffsetY = 0; groupOffsetY < totalGroupCountY; groupOffsetY += maxGroupCount[1]) {
            const auto groupCountY = std::min(maxGroupCount[1], totalGroupCountY - groupOffsetY);
            for (uint32_t groupOffsetZ = 0; groupOffsetZ < totalGroupCountZ; groupOffsetZ += maxGroupCount[2]) {
                const auto groupCountZ = std::min(maxGroupCount[2], totalGroupCountZ - groupOffsetZ);
                auto dispatchPushConstant = pushConstant;
                dispatchPushConstant.outputPositionOffset[0] = groupOffsetX * warpX;
                dispatchPushConstant.outputPositionOffset[1] = groupOffsetY * warpY;
                dispatchPushConstant.outputPositionOffset[2] = groupOffsetZ * warpZ * 4;
                loader->vkCmdPushConstants(commandBuffer, pipelineLayout->getVkPipelineLayout(),
                                           VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(dispatchPushConstant),
                                           &dispatchPushConstant);
                loader->vkCmdDispatch(commandBuffer, groupCountX, groupCountY, groupCountZ);
            }
        }
    }
}

/*******************************************************************************
 * Conv3D
 *******************************************************************************/

Conv3D::Conv3D(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
               const std::shared_ptr<TensorDescriptor> &_output, const std::shared_ptr<TensorDescriptor> &_weights,
               const std::shared_ptr<TensorDescriptor> &_biases, const std::vector<int32_t> &_pad,
               const std::vector<int32_t> &_stride, const std::vector<int32_t> &_dilation, const int8_t _inputZeroPoint,
               const int8_t _weightZeroPoint, const uint32_t _accType, const std::string &debugName)
    : ComputePipeline(
          _loader, _device, createDescriptorMap(_input, _output, _weights, _biases),
          {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
          createSpirv(_pipelineCache, _input->getFormat(), _output->getFormat(), _weights->getFormat(), _accType),
          debugName),
      pushConstant{createPushConstant(_pad, _stride, _dilation, _inputZeroPoint, _weightZeroPoint)} {}

Conv3D::PushConstant Conv3D::createPushConstant(const std::vector<int32_t> &pad, const std::vector<int32_t> &stride,
                                                const std::vector<int32_t> &dilation, const int8_t inputZeroPoint,
                                                const int8_t weightZeroPoint) const {
    PushConstant constant = {
        inputZeroPoint,
        weightZeroPoint,
        {
            pad[0],
            pad[1],
            pad[2],
            pad[3],
            pad[4],
            pad[5],
        },
        {
            stride[0],
            stride[1],
            stride[2],
        },
        {
            dilation[0],
            dilation[1],
            dilation[2],
        },
    };

    return constant;
}

DescriptorMap Conv3D::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                          const std::shared_ptr<TensorDescriptor> &output,
                                          const std::shared_ptr<TensorDescriptor> &weights,
                                          const std::shared_ptr<TensorDescriptor> &biases) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
        {Input, weights}, // set 2
        {Input, biases},  // set 3
    };

    return descriptorMap;
}

SpirvBinary Conv3D::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                                VkFormat outputFormat, VkFormat weightsFormat, const uint32_t accType) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);
    const auto *weightType = getTosaArithmeticTypeInfo(weightsFormat, IntegerInterpretation::Signed);
    const auto *accTypeType = getArithmeticTypeInfo(accScalarType(accType));

    return _pipelineCache->lookup(shaderName,
                                  {inType->glslType, weightType->glslType, outType->glslType, accTypeType->glslType});
}

/*******************************************************************************
 * DepthwiseConv2D
 *******************************************************************************/

DepthwiseConv2D::DepthwiseConv2D(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                                 VkDevice _device, const std::shared_ptr<PipelineCache> &_pipelineCache,
                                 const std::shared_ptr<TensorDescriptor> &_input,
                                 const std::shared_ptr<TensorDescriptor> &_output,
                                 const std::shared_ptr<TensorDescriptor> &_weights,
                                 const std::shared_ptr<TensorDescriptor> &_biases, const std::vector<int32_t> &_pad,
                                 const std::vector<int32_t> &_stride, const std::vector<int32_t> &_dilation,
                                 const int8_t _inputZeroPoint, const int8_t _weightZeroPoint, const uint32_t _accType,
                                 const std::string &debugName)
    : ComputePipeline(
          _loader, _device, createDescriptorMap(_input, _output, _weights, _biases),
          {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
          createSpirv(_pipelineCache, _input->getFormat(), _output->getFormat(), _weights->getFormat(), _accType),
          debugName),
      pushConstant{createPushConstant(_pad, _stride, _dilation, _inputZeroPoint, _weightZeroPoint)} {}

DepthwiseConv2D::PushConstant DepthwiseConv2D::createPushConstant(const std::vector<int32_t> &pad,
                                                                  const std::vector<int32_t> &stride,
                                                                  const std::vector<int32_t> &dilation,
                                                                  const int8_t inputZeroPoint,
                                                                  const int8_t weightZeroPoint) const {
    PushConstant constant = {
        inputZeroPoint,
        weightZeroPoint,
        {
            pad[0],
            pad[1],
            pad[2],
            pad[3],
        },
        {
            stride[0],
            stride[1],
        },
        {
            dilation[0],
            dilation[1],
        },
    };

    return constant;
}

DescriptorMap DepthwiseConv2D::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                                   const std::shared_ptr<TensorDescriptor> &output,
                                                   const std::shared_ptr<TensorDescriptor> &weights,
                                                   const std::shared_ptr<TensorDescriptor> &biases) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
        {Input, weights}, // set 2
        {Input, biases},  // set 3
    };

    return descriptorMap;
}

SpirvBinary DepthwiseConv2D::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                                         VkFormat outputFormat, VkFormat weightsFormat, const uint32_t accType) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);
    const auto *weightType = getTosaArithmeticTypeInfo(weightsFormat, IntegerInterpretation::Signed);
    const auto *accTypeType = getArithmeticTypeInfo(accScalarType(accType));

    return _pipelineCache->lookup(shaderName,
                                  {inType->glslType, weightType->glslType, outType->glslType, accTypeType->glslType});
}

/*******************************************************************************
 * ElementwiseBinary
 *******************************************************************************/

ElementwiseBinary::ElementwiseBinary(
    const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
    const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input1,
    const std::shared_ptr<TensorDescriptor> &_input2, const std::shared_ptr<TensorDescriptor> &_output,
    const uint32_t _nanMode, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input1, _input2, _output),
                      {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
                      createSpirv(_pipelineCache, _input1->getFormat(), _output->getFormat(), debugName), debugName,
                      {_input1->getRank(), _output->getRank()}),
      pushConstant{createPushConstant(_nanMode)} {}

ElementwiseBinary::PushConstant ElementwiseBinary::createPushConstant(const uint32_t nanMode) const {
    return PushConstant{nanMode};
}

DescriptorMap ElementwiseBinary::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input1,
                                                     const std::shared_ptr<TensorDescriptor> &input2,
                                                     const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input1},  // set 1
        {Input, input2},  // set 2
    };

    return descriptorMap;
}

SpirvBinary ElementwiseBinary::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                                           VkFormat outputFormat, const std::string &name) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {name, inType->glslType, outType->glslType});
}

/*******************************************************************************
 * ElementwiseUnary
 *******************************************************************************/

ElementwiseUnary::ElementwiseUnary(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                                   VkDevice _device, const std::shared_ptr<PipelineCache> &_pipelineCache,
                                   const std::shared_ptr<TensorDescriptor> &_input1,
                                   const std::shared_ptr<TensorDescriptor> &_output, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input1, _output), {}, _pipelineCache,
                      createSpirv(_pipelineCache, _output->getFormat(), debugName), debugName, {_output->getRank()}) {}

DescriptorMap ElementwiseUnary::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input1,
                                                    const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input1},  // set 1
    };

    return descriptorMap;
}

SpirvBinary ElementwiseUnary::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat,
                                          const std::string &name) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {name, inOutType->glslType});
}

/*******************************************************************************
 * Fft2D
 *******************************************************************************/

Fft2D::Fft2D(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
             const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_inputReal,
             const std::shared_ptr<TensorDescriptor> &_inputImag, const std::shared_ptr<TensorDescriptor> &_outputReal,
             const std::shared_ptr<TensorDescriptor> &_outputImag, const bool _inverse, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_inputReal, _inputImag, _outputReal, _outputImag),
                      {&pushConstant, sizeof(pushConstant)}, _pipelineCache, createSpirv(_pipelineCache), debugName),
      pushConstant{createPushConstant(_inverse)} {}

Fft2D::PushConstant Fft2D::createPushConstant(const bool inverse) const {
    float signValue = inverse ? -1.0f : 1.0f;
    PushConstant constant = {
        signValue,
    };
    return constant;
}

DescriptorMap Fft2D::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &inputReal,
                                         const std::shared_ptr<TensorDescriptor> &inputImag,
                                         const std::shared_ptr<TensorDescriptor> &outputReal,
                                         const std::shared_ptr<TensorDescriptor> &outputImag) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, outputReal}, // set 0
        {Output, outputImag}, // set 1
        {Input, inputReal},   // set 2
        {Input, inputImag},   // set 3
    };

    return descriptorMap;
}

SpirvBinary Fft2D::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache) {
    return _pipelineCache->lookup(shaderName, {});
}

/*******************************************************************************
 * Gather
 *******************************************************************************/

Gather::Gather(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_values,
               const std::shared_ptr<TensorDescriptor> &_indices, const std::shared_ptr<TensorDescriptor> &_output,
               const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_values, _indices, _output), {}, _pipelineCache,
                      createSpirv(_pipelineCache, _indices->getFormat(), _output->getFormat()), debugName, {}) {}

DescriptorMap Gather::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &values,
                                          const std::shared_ptr<TensorDescriptor> &indices,
                                          const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, values},  // set 1
        {Input, indices}, // set 2
    };

    return descriptorMap;
}

SpirvBinary Gather::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat indicesFormat,
                                VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);
    const auto *indicesType = getTosaArithmeticTypeInfo(indicesFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType, indicesType->glslType});
}

/*******************************************************************************
 * Matmul
 *******************************************************************************/

Matmul::Matmul(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input1,
               const std::shared_ptr<TensorDescriptor> &_input2, const std::shared_ptr<TensorDescriptor> &_output,
               const int32_t _inputZeroPoint1, const int32_t _inputZeroPoint2, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input1, _input2, _output),
                      {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
                      createSpirv(_pipelineCache, _input1->getFormat(), _output->getFormat()), debugName),
      pushConstant{createPushConstant(_inputZeroPoint1, _inputZeroPoint2)} {}

Matmul::PushConstant Matmul::createPushConstant(const int32_t inputZeroPoint1, const int32_t inputZeroPoint2) const {
    PushConstant constant = {
        inputZeroPoint1,
        inputZeroPoint2,
    };

    return constant;
}

DescriptorMap Matmul::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input1,
                                          const std::shared_ptr<TensorDescriptor> &input2,
                                          const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input1},  // set 1
        {Input, input2},  // set 2
    };

    return descriptorMap;
}

SpirvBinary Matmul::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat input1Format,
                                VkFormat outputFormat) {
    const auto *inType = getTosaArithmeticTypeInfo(input1Format, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inType->glslType, outType->glslType});
}

/*******************************************************************************
 * MaxPool2D
 *******************************************************************************/

MaxPool2D::MaxPool2D(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                     VkDevice _device, const std::shared_ptr<PipelineCache> &_pipelineCache,
                     const std::shared_ptr<TensorDescriptor> &_input, const std::shared_ptr<TensorDescriptor> &_output,
                     const std::vector<int32_t> &_kernel, const std::vector<int32_t> &_stride,
                     const std::vector<int32_t> &_pad, const uint32_t _nanMode, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, createSpirv(_pipelineCache, _output->getFormat()), debugName),
      pushConstant{createPushConstant(_kernel, _stride, _pad, _nanMode)} {}

MaxPool2D::PushConstant MaxPool2D::createPushConstant(const std::vector<int32_t> &kernel,
                                                      const std::vector<int32_t> &stride,
                                                      const std::vector<int32_t> &pad, const uint32_t nanMode) const {
    PushConstant constant = {
        {
            kernel[0],
            kernel[1],
        },
        {
            stride[0],
            stride[1],
        },
        {
            pad[0],
            pad[1],
            pad[2],
            pad[3],
        },
        nanMode,
    };

    return constant;
}

DescriptorMap MaxPool2D::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                             const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary MaxPool2D::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * Mul
 *******************************************************************************/

Mul::Mul(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
         const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input1,
         const std::shared_ptr<TensorDescriptor> &_input2, const std::shared_ptr<TensorDescriptor> &_output,
         const uint32_t _shift, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input1, _input2, _output),
                      {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
                      createSpirv(_pipelineCache, _input1->getFormat(), _output->getFormat()), debugName,
                      {_input1->getRank(), _output->getRank()}),
      pushConstant{createPushConstant(_shift)} {}

Mul::PushConstant Mul::createPushConstant(const uint32_t shift) const {
    PushConstant constant = {
        shift,
    };

    return constant;
}

DescriptorMap Mul::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input1,
                                       const std::shared_ptr<TensorDescriptor> &input2,
                                       const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input1},  // set 1
        {Input, input2},  // set 2
    };

    return descriptorMap;
}

SpirvBinary Mul::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat input1Format,
                             VkFormat outputFormat) {
    const auto *inType = getTosaArithmeticTypeInfo(input1Format, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inType->glslType, outType->glslType});
}

/*******************************************************************************
 * Negate
 *******************************************************************************/

Negate::Negate(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
               const std::shared_ptr<TensorDescriptor> &_output, const int32_t _inputZeroPoint,
               const int32_t _outputZeroPoint, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, createSpirv(_pipelineCache, _output->getFormat()), debugName,
                      {_output->getRank()}),
      pushConstant{createPushConstant(_inputZeroPoint, _outputZeroPoint)} {}

Negate::PushConstant Negate::createPushConstant(const int32_t inputZeroPoint, const int32_t outputZeroPoint) const {
    PushConstant constant = {
        inputZeroPoint,
        outputZeroPoint,
    };

    return constant;
}

DescriptorMap Negate::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                          const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Negate::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    const std::string_view accType = inOutType->isInteger ? "int" : "float";

    return _pipelineCache->lookup(shaderName, {inOutType->glslType, accType});
}

/*******************************************************************************
 * Pad
 *******************************************************************************/

Pad::Pad(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
         const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
         const std::shared_ptr<TensorDescriptor> &_output, const std::shared_ptr<TensorDescriptor> &_padding,
         const real_t _padConst, const int32_t _padConstInt, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output, _padding),
                      {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
                      createSpirv(_pipelineCache, _output->getFormat()), debugName, {_input->getRank()}),
      pushConstant{createPushConstant(_padConst, _padConstInt)} {}

Pad::PushConstant Pad::createPushConstant(const real_t padConst, const int32_t padConstInt) const {
    PushConstant constant = {
        padConst,
        padConstInt,
    };

    return constant;
}

DescriptorMap Pad::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                       const std::shared_ptr<TensorDescriptor> &output,
                                       const std::shared_ptr<TensorDescriptor> &padding) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
        {Input, padding}, // set 2
    };

    return descriptorMap;
}

SpirvBinary Pad::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * Reduce
 *******************************************************************************/

Reduce::Reduce(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
               const std::shared_ptr<TensorDescriptor> &_output, const uint32_t _axis, const uint32_t _nanMode,
               const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, createSpirv(_pipelineCache, _input->getFormat(), debugName), debugName,
                      {_output->getRank()}),
      pushConstant{createPushConstant(
          _axis, _nanMode, getTosaArithmeticTypeInfo(_input->getFormat(), IntegerInterpretation::Signed)->isInteger)} {}

Reduce::PushConstant Reduce::createPushConstant(const uint32_t axis, const uint32_t nanMode,
                                                const bool isInteger) const {
    PushConstant constant = {
        axis,
        isInteger ? static_cast<uint32_t>(NanPropagationMode::Propagate) : nanMode, // Enforce propagate for integers
    };

    return constant;
}

DescriptorMap Reduce::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                          const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Reduce::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat,
                                const std::string &name) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {name, inOutType->glslType});
}

/*******************************************************************************
 * Rescale
 *******************************************************************************/

Rescale::Rescale(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
                 const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
                 const std::shared_ptr<TensorDescriptor> &_output, const int32_t _inputZeroPoint,
                 const int32_t _outputZeroPoint, const std::shared_ptr<TensorDescriptor> &_multiplier,
                 const std::shared_ptr<TensorDescriptor> &_shift, const bool _scale32, const bool _doubleRound,
                 const bool _perChannel, const bool _inputUnsigned, const bool _outputUnsigned,
                 const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output, _multiplier, _shift),
                      {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
                      createSpirv(_pipelineCache, _input->getFormat(), _output->getFormat(), _multiplier->getFormat(),
                                  _inputUnsigned, _outputUnsigned),
                      debugName, {_output->getRank(), _scale32, _doubleRound, _perChannel}),
      pushConstant{createPushConstant(_inputZeroPoint, _outputZeroPoint)} {}

Rescale::PushConstant Rescale::createPushConstant(const int32_t inputZeroPoint, const int32_t outputZeroPoint) const {
    PushConstant constant = {
        inputZeroPoint,
        outputZeroPoint,
    };

    return constant;
}

DescriptorMap Rescale::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                           const std::shared_ptr<TensorDescriptor> &output,
                                           const std::shared_ptr<TensorDescriptor> &multiplier,
                                           const std::shared_ptr<TensorDescriptor> &shift) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output},    // set 0
        {Input, input},      // set 1
        {Input, multiplier}, // set 2
        {Input, shift},      // set 3
    };

    return descriptorMap;
}

SpirvBinary Rescale::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                                 VkFormat outputFormat, VkFormat multiplierFormat, const bool inputUnsigned,
                                 const bool outputUnsigned) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, inputUnsigned ? IntegerInterpretation::Unsigned
                                                                              : IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, outputUnsigned ? IntegerInterpretation::Unsigned
                                                                                 : IntegerInterpretation::Signed);
    const auto *mulType = getTosaArithmeticTypeInfo(multiplierFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inType->glslType, outType->glslType, mulType->glslType});
}

/*******************************************************************************
 * Reshape
 *******************************************************************************/

Reshape::Reshape(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
                 const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
                 const std::shared_ptr<TensorDescriptor> &_output, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {}, _pipelineCache,
                      selectSpirv(_pipelineCache, *_input, *_output), debugName,
                      {_input->getRank(), _output->getRank()}) {}

DescriptorMap Reshape::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                           const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Reshape::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

SpirvBinary Reshape::selectSpirv(const std::shared_ptr<PipelineCache> &pipelineCache, const TensorDescriptor &input,
                                 const TensorDescriptor &output) {
    if (!input.getBlockScaling() && !output.getBlockScaling()) {
        return createSpirv(pipelineCache, output.getFormat());
    }
    validateMxLayoutPair(input, output);
    return pipelineCache->lookup("reshape_mxfp", {});
}

/*******************************************************************************
 * Resize
 *******************************************************************************/

Resize::Resize(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
               const std::shared_ptr<TensorDescriptor> &_output, const std::vector<int32_t> &_scale,
               const std::vector<int32_t> &_offset, const std::vector<int32_t> &_border, const uint32_t _mode,
               const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, selectSpirv(_pipelineCache, *_input, *_output), debugName),
      pushConstant{createPushConstant(_scale, _offset, _border, _mode)} {}

Resize::PushConstant Resize::createPushConstant(const std::vector<int32_t> &scale, const std::vector<int32_t> &offset,
                                                const std::vector<int32_t> &border, const uint32_t mode) const {
    PushConstant constant = {
        {
            scale[0],
            scale[1],
            scale[2],
            scale[3],
        },
        {
            offset[0],
            offset[1],
        },
        {
            border[0],
            border[1],
        },
        mode,
    };

    return constant;
}

DescriptorMap Resize::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                          const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Resize::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                                VkFormat outputFormat) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inType->glslType, outType->glslType});
}

SpirvBinary Resize::selectSpirv(const std::shared_ptr<PipelineCache> &pipelineCache, const TensorDescriptor &input,
                                const TensorDescriptor &output) {
    if (isBlockScaled(input) || isBlockScaled(output)) {
        return pipelineCache->lookup("resize_mxfp", {});
    }
    return createSpirv(pipelineCache, input.getFormat(), output.getFormat());
}

/*******************************************************************************
 * Reverse
 *******************************************************************************/

Reverse::Reverse(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
                 const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
                 const std::shared_ptr<TensorDescriptor> &_output, const uint32_t _axis, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {&pushConstant, sizeof(pushConstant)},
                      _pipelineCache, createSpirv(_pipelineCache, _output->getFormat()), debugName,
                      {_output->getRank()}),
      pushConstant{createPushConstant(_axis)} {}

Reverse::PushConstant Reverse::createPushConstant(const uint32_t axis) const {
    PushConstant constant = {
        axis,
    };

    return constant;
}

DescriptorMap Reverse::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                           const std::shared_ptr<TensorDescriptor> &output) const {
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Reverse::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * Rfft2D
 *******************************************************************************/

Rfft2D::Rfft2D(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
               const std::shared_ptr<TensorDescriptor> &_outputReal,
               const std::shared_ptr<TensorDescriptor> &_outputImag, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _outputReal, _outputImag), {}, _pipelineCache,
                      createSpirv(_pipelineCache), debugName) {}

DescriptorMap Rfft2D::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                          const std::shared_ptr<TensorDescriptor> &outputReal,
                                          const std::shared_ptr<TensorDescriptor> &outputImag) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, outputReal}, // set 0
        {Output, outputImag}, // set 1
        {Input, input},       // set 2
    };

    return descriptorMap;
}

SpirvBinary Rfft2D::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache) {
    return _pipelineCache->lookup(shaderName, {});
}

/*******************************************************************************
 * Scatter
 *******************************************************************************/

Scatter::Scatter(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
                 const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
                 const std::shared_ptr<TensorDescriptor> &_values, const std::shared_ptr<TensorDescriptor> &_indices,
                 const std::shared_ptr<TensorDescriptor> &_output, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _values, _indices, _output), {}, _pipelineCache,
                      createSpirv(_pipelineCache, _indices->getFormat(), _output->getFormat()), debugName, {}) {}

DescriptorMap Scatter::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                           const std::shared_ptr<TensorDescriptor> &values,
                                           const std::shared_ptr<TensorDescriptor> &indices,
                                           const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
        {Input, values},  // set 2
        {Input, indices}, // set 3
    };

    return descriptorMap;
}

SpirvBinary Scatter::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat indicesFormat,
                                 VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);
    const auto *indicesType = getTosaArithmeticTypeInfo(indicesFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType, indicesType->glslType});
}

/*******************************************************************************
 * Select
 *******************************************************************************/

Select::Select(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
               const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input1,
               const std::shared_ptr<TensorDescriptor> &_input2, const std::shared_ptr<TensorDescriptor> &_input3,
               const std::shared_ptr<TensorDescriptor> &_output, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input1, _input2, _input3, _output), {}, _pipelineCache,
                      createSpirv(_pipelineCache, _output->getFormat()), debugName, {_output->getRank()}) {}

DescriptorMap Select::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input1,
                                          const std::shared_ptr<TensorDescriptor> &input2,
                                          const std::shared_ptr<TensorDescriptor> &input3,
                                          const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input1},  // set 1
        {Input, input2},  // set 2
        {Input, input3},  // set 3
    };

    return descriptorMap;
}

SpirvBinary Select::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * Slice
 *******************************************************************************/

Slice::Slice(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
             const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
             const std::shared_ptr<TensorDescriptor> &_output, const std::vector<uint32_t> &_start,
             const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output),
                      {&pushConstant, static_cast<uint32_t>(_input->getRank() * sizeof(uint32_t))}, _pipelineCache,
                      createSpirv(_pipelineCache, _input->getFormat()), debugName, {_input->getRank()}),
      pushConstant{createPushConstant(_start)} {}

Slice::PushConstant Slice::createPushConstant(const std::vector<uint32_t> &start) const {
    PushConstant constant{};
    std::copy(start.begin(), start.end(), &constant.start[0]);
    return constant;
}

DescriptorMap Slice::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                         const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Slice::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * Table
 *******************************************************************************/

Table::Table(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
             const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
             const std::shared_ptr<TensorDescriptor> &_output, const std::shared_ptr<TensorDescriptor> &_table,
             const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output, _table), {}, _pipelineCache,
                      createSpirv(_pipelineCache, _input->getFormat(), _output->getFormat()), debugName,
                      {_output->getRank()}) {}

DescriptorMap Table::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                         const std::shared_ptr<TensorDescriptor> &output,
                                         const std::shared_ptr<TensorDescriptor> &table) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
        {Input, table},   // set 2
    };

    return descriptorMap;
}

SpirvBinary Table::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                               VkFormat outputFormat) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inType->glslType, outType->glslType});
}

/*******************************************************************************
 * Tile
 *******************************************************************************/

Tile::Tile(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader, VkDevice _device,
           const std::shared_ptr<PipelineCache> &_pipelineCache, const std::shared_ptr<TensorDescriptor> &_input,
           const std::shared_ptr<TensorDescriptor> &_output, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output), {}, _pipelineCache,
                      createSpirv(_pipelineCache, _output->getFormat()), debugName, {_input->getRank()}) {}

DescriptorMap Tile::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                        const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Tile::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * Transpose
 *******************************************************************************/

Transpose::Transpose(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                     VkDevice _device, const std::shared_ptr<PipelineCache> &_pipelineCache,
                     const std::shared_ptr<TensorDescriptor> &_input, const std::shared_ptr<TensorDescriptor> &_output,
                     const std::vector<uint32_t> &_perms, const std::string &debugName)
    : ComputePipeline(_loader, _device, createDescriptorMap(_input, _output),
                      {&pushConstant, static_cast<uint32_t>(_input->getRank() * sizeof(uint32_t))}, _pipelineCache,
                      createSpirv(_pipelineCache, _output->getFormat()), debugName, {_output->getRank()}),
      pushConstant{createPushConstant(_perms)} {}

Transpose::PushConstant Transpose::createPushConstant(const std::vector<uint32_t> &perms) const {
    PushConstant constant{};
    std::copy(perms.begin(), perms.end(), &constant.perms[0]);
    return constant;
}

DescriptorMap Transpose::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                             const std::shared_ptr<TensorDescriptor> &output) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
    };

    return descriptorMap;
}

SpirvBinary Transpose::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat outputFormat) {
    const auto *inOutType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);

    return _pipelineCache->lookup(shaderName, {inOutType->glslType});
}

/*******************************************************************************
 * TransposeConv2D
 *******************************************************************************/

TransposeConv2D::TransposeConv2D(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                                 VkDevice _device, const std::shared_ptr<PipelineCache> &_pipelineCache,
                                 const std::shared_ptr<TensorDescriptor> &_input,
                                 const std::shared_ptr<TensorDescriptor> &_output,
                                 const std::shared_ptr<TensorDescriptor> &_weights,
                                 const std::shared_ptr<TensorDescriptor> &_biases, const std::vector<int32_t> &_outPad,
                                 const std::vector<int32_t> &_stride, const int8_t _inputZeroPoint,
                                 const int8_t _weightZeroPoint, const uint32_t _accType, const std::string &debugName)
    : ComputePipeline(
          _loader, _device, createDescriptorMap(_input, _output, _weights, _biases),
          {&pushConstant, sizeof(pushConstant)}, _pipelineCache,
          createSpirv(_pipelineCache, _input->getFormat(), _output->getFormat(), _weights->getFormat(), _accType),
          debugName),
      pushConstant{createPushConstant(_outPad, _stride, _inputZeroPoint, _weightZeroPoint)} {}

TransposeConv2D::PushConstant TransposeConv2D::createPushConstant(const std::vector<int32_t> &outPad,
                                                                  const std::vector<int32_t> &stride,
                                                                  const int8_t inputZeroPoint,
                                                                  const int8_t weightZeroPoint) const {
    PushConstant constant = {
        inputZeroPoint,
        weightZeroPoint,
        {
            outPad[0],
            outPad[1],
            outPad[2],
            outPad[3],
        },
        {
            stride[0],
            stride[1],
        },
    };

    return constant;
}

DescriptorMap TransposeConv2D::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &input,
                                                   const std::shared_ptr<TensorDescriptor> &output,
                                                   const std::shared_ptr<TensorDescriptor> &weights,
                                                   const std::shared_ptr<TensorDescriptor> &biases) const {
    // Configure descriptor map
    DescriptorMap descriptorMap = {
        {Output, output}, // set 0
        {Input, input},   // set 1
        {Input, weights}, // set 2
        {Input, biases},  // set 3
    };

    return descriptorMap;
}

SpirvBinary TransposeConv2D::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, VkFormat inputFormat,
                                         VkFormat outputFormat, VkFormat weightsFormat, const uint32_t accType) {
    const auto *inType = getTosaArithmeticTypeInfo(inputFormat, IntegerInterpretation::Signed);
    const auto *outType = getTosaArithmeticTypeInfo(outputFormat, IntegerInterpretation::Signed);
    const auto *weightType = getTosaArithmeticTypeInfo(weightsFormat, IntegerInterpretation::Signed);
    const auto *accTypeType = getArithmeticTypeInfo(accScalarType(accType));

    return _pipelineCache->lookup(shaderName,
                                  {inType->glslType, weightType->glslType, outType->glslType, accTypeType->glslType});
}

/*******************************************************************************
 * BlockMatch
 *******************************************************************************/

BlockMatch::BlockMatch(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                       VkDevice _device, const std::shared_ptr<PipelineCache> &_pipelineCache,
                       const std::shared_ptr<TensorDescriptor> &inTemplate,
                       const std::shared_ptr<TensorDescriptor> &inSearch,
                       const std::optional<std::shared_ptr<TensorDescriptor>> &outVectors,
                       const std::optional<std::shared_ptr<TensorDescriptor>> &outCosts,
                       const std::vector<uint32_t> &kernelSizes, const std::vector<uint32_t> &searchWindowSizes,
                       const std::vector<uint32_t> &inputStrides, const std::vector<uint32_t> &windowStrides,
                       const std::vector<uint32_t> &windowOffsets, const std::vector<uint32_t> &padding,
                       const uint32_t searchPattern, const SearchType searchType, const std::string &debugName)
    : ComputePipeline(
          _loader, _device, createDescriptorMap(inTemplate, inSearch, outVectors, outCosts, searchType), {},
          _pipelineCache,
          createSpirv(_pipelineCache, searchType, outCosts ? outCosts.value()->getFormat() : VK_FORMAT_UNDEFINED),
          debugName,
          createSpecConstants(kernelSizes, searchWindowSizes, inputStrides, windowStrides, windowOffsets, padding,
                              searchPattern)) {}

DescriptorMap BlockMatch::createDescriptorMap(const std::shared_ptr<TensorDescriptor> &inTemplate,
                                              const std::shared_ptr<TensorDescriptor> &inSearch,
                                              const std::optional<std::shared_ptr<TensorDescriptor>> &outVectors,
                                              const std::optional<std::shared_ptr<TensorDescriptor>> &outCosts,
                                              const SearchType searchType) const {

    DescriptorMap descriptorMap = {
        {Input, inTemplate}, // set 0
        {Input, inSearch},   // set 1
    };

    switch (searchType) {
    case SearchType::MIN_SAD: {
        assert(outVectors);
        descriptorMap.emplace_back(Output, outVectors.value()); // set 2
        break;
    }
    case SearchType::RAW_SAD: {
        assert(outCosts);
        descriptorMap.emplace_back(Output, outCosts.value()); // set 2
        break;
    }
    case SearchType::MIN_SAD_COST: {
        assert(outVectors && outCosts);
        descriptorMap.emplace_back(Output, outVectors.value()); // set 2
        descriptorMap.emplace_back(Output, outCosts.value());   // set 3
        break;
    }
    }

    return descriptorMap;
}

SpirvBinary BlockMatch::createSpirv(const std::shared_ptr<PipelineCache> &_pipelineCache, const SearchType searchType,
                                    VkFormat costFormat) {
    const auto searchTypeStr = std::to_string(static_cast<uint32_t>(searchType));
    if (searchType == SearchType::RAW_SAD) {
        if (costFormat != VK_FORMAT_R8_UINT && costFormat != VK_FORMAT_R8_SINT && costFormat != VK_FORMAT_R16_UINT &&
            costFormat != VK_FORMAT_R16_SINT) {
            throw std::runtime_error("RAW_SAD requires an 8-bit or 16-bit integer output");
        }
        return _pipelineCache->lookup(shaderName, {searchTypeStr, getTensorInterfaceGlslType(costFormat)});
    }
    return _pipelineCache->lookup(shaderName, {searchTypeStr});
}

SpecConstants BlockMatch::createSpecConstants(const std::vector<uint32_t> &kernelSizes,
                                              const std::vector<uint32_t> &searchWindowSizes,
                                              const std::vector<uint32_t> &inputStrides,
                                              const std::vector<uint32_t> &windowStrides,
                                              const std::vector<uint32_t> &windowOffsets,
                                              const std::vector<uint32_t> &padding,
                                              const uint32_t searchPattern) const {
    SpecConstants specConstants = {
        kernelSizes[0],  kernelSizes[1],   searchWindowSizes[0], searchWindowSizes[1], inputStrides[0],
        inputStrides[1], windowStrides[0], windowStrides[1],     windowOffsets[0],     windowOffsets[1],
        padding[0],      padding[1],       searchPattern,
    };

    return specConstants;
}

void BlockMatch::cmdDispatch(VkCommandBuffer commandBuffer) {
    const auto &tensor = pipelineLayout->getTensorForSet(0);
    const auto &dimensions = tensor->getDimensions();
    loader->vkCmdDispatch(commandBuffer, divideRoundUp(static_cast<uint32_t>(dimensions[3]), warpX),
                          divideRoundUp(static_cast<uint32_t>(dimensions[2]), warpY), 1);
}

/*******************************************************************************
 * GraphPipeline
 *******************************************************************************/

GraphPipeline::GraphPipeline(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader,
                             VkPhysicalDevice _physicalDevice, VkDevice _device,
                             const std::shared_ptr<PipelineCache> &_pipelineCache)
    : loader{_loader}, physicalDevice{_physicalDevice}, device{_device}, pipelineCache{_pipelineCache} {
    VkPhysicalDeviceProperties properties{};
    loader->vkGetPhysicalDeviceProperties(physicalDevice, &properties);
    maxComputeWorkGroupCount = {
        properties.limits.maxComputeWorkGroupCount[0],
        properties.limits.maxComputeWorkGroupCount[1],
        properties.limits.maxComputeWorkGroupCount[2],
    };
}

GraphPipeline::~GraphPipeline() {
    for (auto &deviceMemory : constantsDeviceMemory) {
        loader->vkFreeMemory(device, deviceMemory, nullptr);
    }
}

void GraphPipeline::makeConstTensor(const VkDataGraphPipelineConstantARM &constant) {
    if (constant.pConstantData == nullptr) {
        throw std::runtime_error("Graph constant data is null");
    }

#ifdef VK_ARM_tensors2
    if (const auto *scaled = layer::findType<VkBlockScaledTensorDescriptionARM>(
            constant.pNext, VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM)) {
        makeBlockScaledConstTensor(constant, *scaled);
        return;
    }
#endif

    const auto *description =
        layer::findType<VkTensorDescriptionARM>(constant.pNext, VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM);
    if (!description) {
        throw std::runtime_error("Missing const tensor description");
    }
    const auto tensorDescriptor = std::make_shared<TensorDescriptor>(loader, physicalDevice, device, *description);
    auto tensor = TensorDescriptor::makeTensor(tensorDescriptor);
    auto *const deviceMemory = uploadConstantData(constant.pConstantData, tensorDescriptor->getSize(),
                                                  tensorDescriptor->getMemoryRequirements());

    constantsDeviceMemory.push_back(deviceMemory);
    (void)tensor->bindTensorMemory(deviceMemory, 0);
    constTensorMap[constant.id] = std::move(tensor);
}

#ifdef VK_ARM_tensors2
void GraphPipeline::makeBlockScaledConstTensor(const VkDataGraphPipelineConstantARM &constant,
                                               const VkBlockScaledTensorDescriptionARM &description) {
    checkBlockScaledPlaneDescriptions(description);
    if (description.pPlaneDescriptions[1].format != VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM) {
        throw std::invalid_argument("Unsupported block-scaled graph constant scale format");
    }
    for (uint32_t i = 0; i < description.planeCount; ++i) {
        const auto &plane = description.pPlaneDescriptions[i];
        if (plane.tiling != VK_TENSOR_TILING_LINEAR_ARM || !(plane.usage & VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM)) {
            throw std::runtime_error("Block-scaled constant planes require a linear data graph tensor description");
        }
    }
    const auto tensorDescriptor =
        std::make_shared<TensorDescriptor>(loader, physicalDevice, device, description.pPlaneDescriptions[0]);
    tensorDescriptor->setBlockScaling({description.pPlaneDescriptions[1].format, {ocpMicroscalingBlockSize}},
                                      &description.pPlaneDescriptions[1]);
    auto tensor = TensorDescriptor::makeTensor(tensorDescriptor, description);
    constantsDeviceMemory.reserve(constantsDeviceMemory.size() + description.planeCount);
    const auto *data = static_cast<const uint8_t *>(constant.pConstantData);
    std::array<std::vector<int64_t>, 2> strides;
    // Resolve omitted strides only to locate the planes in the host payload.
    utils::deriveBlockScaledStrides(description.pPlaneDescriptions[0], description.pPlaneDescriptions[1], strides[0],
                                    strides[1]);
    for (uint32_t i = 0; i < description.planeCount; ++i) {
        auto planeDescription = description.pPlaneDescriptions[i];
        planeDescription.pStrides = strides[i].empty() ? planeDescription.pStrides : strides[i].data();
        const auto dataSize = utils::getTensorSize(planeDescription);
        const VkTensorPlaneInfoARM planeInfo{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, i};
        const VkTensorMemoryRequirementsInfoARM info{VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM, &planeInfo,
                                                     tensor->getVkTensorARM()};
        VkMemoryRequirements2 requirements{};
        requirements.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        loader->vkGetTensorMemoryRequirementsARM(device, &info, &requirements);
        auto *const memory = uploadConstantData(data, dataSize, requirements.memoryRequirements);
        constantsDeviceMemory.push_back(memory);

        const VkBindTensorMemoryInfoARM bindInfo{VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM, &planeInfo,
                                                 tensor->getVkTensorARM(), memory, 0};
        if (loader->vkBindTensorMemoryARM(device, 1, &bindInfo) != VK_SUCCESS) {
            throw std::runtime_error("Failed to bind constant tensor to memory");
        }
        // Advance by payload size, excluding device allocation padding.
        data += dataSize;
    }
    constTensorMap[constant.id] = std::move(tensor);
}
#endif

VkDeviceMemory GraphPipeline::uploadConstantData(const void *data, const size_t dataSize,
                                                 const VkMemoryRequirements &requirements) const {
    if (data == nullptr) {
        return VK_NULL_HANDLE;
    }

    auto *deviceMemory = allocateDeviceMemory(requirements.size, requirements.memoryTypeBits);

    void *dst;
    auto ret = loader->vkMapMemory(device, deviceMemory, 0, VK_WHOLE_SIZE, {}, &dst);
    if (ret != VK_SUCCESS) {
        loader->vkFreeMemory(device, deviceMemory, nullptr);
        if (ret == VK_ERROR_OUT_OF_HOST_MEMORY) {
            throw std::bad_alloc();
        }
        throw std::runtime_error("Failed to memory map memory for constant tensor");
    }

    std::copy(static_cast<const char *>(data), static_cast<const char *>(data) + dataSize, static_cast<char *>(dst));

    loader->vkUnmapMemory(device, deviceMemory);

    return deviceMemory;
}

VkDeviceMemory GraphPipeline::allocateDeviceMemory(const size_t size, const uint32_t memoryTypeBits) const {
    const auto memoryTypeIndices = getMemoryTypeIndices(
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, memoryTypeBits);
    for (const auto memoryTypeIndex : memoryTypeIndices) {
        const VkMemoryAllocateInfo memoryAllocateInfo{
            VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, // type
            nullptr,                                // next
            size,                                   // size
            memoryTypeIndex,                        // memory type index
        };

        VkDeviceMemory deviceMemory;
        auto ret = loader->vkAllocateMemory(device, &memoryAllocateInfo, nullptr, &deviceMemory);
        if (ret == VK_SUCCESS) {
            return deviceMemory;
        }
    }

    throw std::runtime_error("Failed to allocate memory for constant tensor");
}

std::vector<uint32_t> GraphPipeline::getMemoryTypeIndices(const VkMemoryPropertyFlags memoryPropertyFlags,
                                                          const uint32_t memoryTypeBits) const {
    VkPhysicalDeviceMemoryProperties memoryProperties;
    loader->vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);

    std::vector<uint32_t> memoryTypeIndices;

    // Compile a list of memory allocation infos
    for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; i++) {
        // Exclude memory types that are not part of mask
        if (((memoryTypeBits >> i) & 1) == 0) {
            continue;
        }

        const auto &memoryType = memoryProperties.memoryTypes[i];

        // Check that all required memory properties are supported
        if ((memoryType.propertyFlags & memoryPropertyFlags) != memoryPropertyFlags) {
            continue;
        }

        // Add memory type
        memoryTypeIndices.emplace_back(i);
    }

    // Sort infos in priority order
    std::sort(memoryTypeIndices.begin(), memoryTypeIndices.end(),
              [&memoryProperties](const auto &leftIndex, const auto &rightIndex) {
                  const auto &leftMemoryType = memoryProperties.memoryTypes[leftIndex];
                  const auto &rightMemoryType = memoryProperties.memoryTypes[rightIndex];

                  const auto &leftHeap = memoryProperties.memoryHeaps[leftMemoryType.heapIndex];
                  const auto &rightHeap = memoryProperties.memoryHeaps[rightMemoryType.heapIndex];

                  // Prioritize device local memory, it is likely faster
                  const auto leftDeviceLocal = leftMemoryType.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                  const auto rightDeviceLocal = rightMemoryType.propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                  if (leftDeviceLocal != rightDeviceLocal) {
                      return leftDeviceLocal > rightDeviceLocal;
                  }

                  // Select the larger heap
                  return leftHeap.size > rightHeap.size;
              });

    return memoryTypeIndices;
}

std::shared_ptr<TensorDescriptor> GraphPipeline::getConstTensor(const uint32_t id) const {
    return constTensorMap.at(id)->getTensorDescriptor();
}

std::shared_ptr<TensorDescriptor>
GraphPipeline::makeConstCompositeTensor(const VkFormat format, std::vector<int64_t> dimensions, const void *data) {
    auto tensorDescriptor =
        std::make_shared<TensorDescriptor>(loader, physicalDevice, device, format, std::move(dimensions));
    auto tensor = TensorDescriptor::makeTensor(tensorDescriptor);
    auto *const deviceMemory =
        uploadConstantData(data, tensorDescriptor->getSize(), tensorDescriptor->getMemoryRequirements());

    constantsDeviceMemory.push_back(deviceMemory);
    (void)tensor->bindTensorMemory(deviceMemory, 0);
    compositeTensors.emplace_back(std::move(tensor));

    return tensorDescriptor;
}

ComputeDescriptorSetMap GraphPipeline::makeConstantsDescriptorSets() const {
    TensorDescriptorMap filter;

    for ([[maybe_unused]] const auto &[_, tensor] : constTensorMap) {
        filter[tensor->getTensorDescriptor()] = tensor;
    }

    for (const auto &tensor : compositeTensors) {
        filter[tensor->getTensorDescriptor()] = tensor;
    }

    return getComputeDescriptorSetMap(filter);
}

void GraphPipeline::makeDescriptorSetBinding(const VkDataGraphPipelineResourceInfoARM &resourceInfo) {
    std::shared_ptr<TensorDescriptor> tensorDescriptor;
    std::shared_ptr<Tensor> tensor;
#ifdef VK_ARM_tensors2
    if (const auto *scaled = layer::findType<VkBlockScaledTensorDescriptionARM>(
            resourceInfo.pNext, VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM)) {
        checkBlockScaledPlaneDescriptions(*scaled);
        tensorDescriptor =
            std::make_shared<TensorDescriptor>(loader, physicalDevice, device, scaled->pPlaneDescriptions[0]);
        tensorDescriptor->setBlockScaling({scaled->pPlaneDescriptions[1].format, {ocpMicroscalingBlockSize}},
                                          &scaled->pPlaneDescriptions[1]);
        tensor = TensorDescriptor::makeTensor(tensorDescriptor, *scaled);
    } else
#endif
    {
        const auto *description =
            layer::findType<VkTensorDescriptionARM>(resourceInfo.pNext, VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM);
        if (description == nullptr) {
            throw std::invalid_argument("Missing graph resource tensor description");
        }
        tensorDescriptor = std::make_shared<TensorDescriptor>(loader, physicalDevice, device, *description);
        tensor = TensorDescriptor::makeTensor(tensorDescriptor);
    }

    auto &vec = tensorMap[resourceInfo.descriptorSet][resourceInfo.binding];
    vec.resize(std::max(vec.size(), size_t(resourceInfo.arrayElement + 1)));
    vec[resourceInfo.arrayElement] = tensorDescriptor;

    tensorDescriptorMap[resourceInfo.descriptorSet][tensorDescriptor] = std::move(tensor);
}

std::shared_ptr<TensorDescriptor> GraphPipeline::getTensor(const uint32_t set, const uint32_t binding,
                                                           const uint32_t arrayIndex) const {
    return tensorMap.at(set).at(binding).at(arrayIndex);
}

std::shared_ptr<TensorDescriptor> GraphPipeline::makeTensor(const VkFormat format, std::vector<int64_t> dimensions,
                                                            std::vector<int64_t> strides) {
    auto tensor = std::make_shared<TensorDescriptor>(loader, physicalDevice, device, format, std::move(dimensions),
                                                     std::move(strides));

    auto [iterator, inserted] = tensorSet.insert(tensor);

    if (inserted) {
        tensors.push_back(tensor);
    }

    return tensor;
}

const std::vector<std::shared_ptr<TensorDescriptor>> &GraphPipeline::getTensors() const { return tensors; }

ComputeDescriptorSetMap GraphPipeline::makeSessionRamDescriptorSets() const {
    TensorDescriptorMap filter;
    for (const auto &tensorDescriptor : tensorSet) {
        filter[tensorDescriptor] = TensorDescriptor::makeTensor(tensorDescriptor);
    }

    return getComputeDescriptorSetMap(filter);
}

ComputeDescriptorSetMap GraphPipeline::makeExternalDescriptorSets(const uint32_t set) const {
    const auto filterIt = tensorDescriptorMap.find(set);
    if (filterIt == tensorDescriptorMap.end()) {
        return {};
    }

    return getComputeDescriptorSetMap(filterIt->second);
}

ComputeDescriptorSetMap GraphPipeline::getComputeDescriptorSetMap(const TensorDescriptorMap &filter) const {
    ComputeDescriptorSetMap mapping;
    for (const auto &pipeline : pipelines) {
        const auto &pipelineLayout = pipeline->getComputePipelineLayout();
        pipelineLayout->makeDescriptorSets(mapping, filter);
    }
    return mapping;
}

void GraphPipeline::cmdBindAndDispatch(VkCommandBuffer commandBuffer, const ComputeDescriptorSetMap &descriptorSetMap,
                                       const ComputePipelineDispatchDecorator &dispatchDecorator) {
    for (uint32_t i = 0; i < pipelines.size(); ++i) {
        if (dispatchDecorator) {
            dispatchDecorator(commandBuffer, *pipelines[i], descriptorSetMap, i);
        } else {
            pipelines[i]->cmdBindAndDispatch(commandBuffer, descriptorSetMap);
        }
    }
}

const std::vector<std::shared_ptr<ComputePipelineBase>> &GraphPipeline::getPipelines() const { return pipelines; }

void GraphPipeline::makeInput(const std::shared_ptr<TensorDescriptor> &tensor) {
    // Register inputs pipeline as producer of tensors
    tensor->setPipeline(&inputs);
}

void GraphPipeline::makeOutput(const std::shared_ptr<TensorDescriptor> &tensor) {
    // Connect outputs pipeline with parent pipelines
    makeAndConnectVirtualTensor(tensor, &outputs);
}

/*******************************************************************************
 * Tosa Ops
 *******************************************************************************/

void GraphPipeline::makeAbs(const std::shared_ptr<TensorDescriptor> &input,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input, output, debugName);
}

void GraphPipeline::makeAdd(const std::shared_ptr<TensorDescriptor> &input1,
                            const std::shared_ptr<TensorDescriptor> &input2,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeArgmax(const std::shared_ptr<TensorDescriptor> &input,
                               const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                               const uint32_t nanMode, const std::string &debugName) {
    makePipeline<Argmax>(input, output, axis, nanMode, debugName);
}

void GraphPipeline::makeArithmeticRightShift(const std::shared_ptr<TensorDescriptor> &input1,
                                             const std::shared_ptr<TensorDescriptor> &input2,
                                             const std::shared_ptr<TensorDescriptor> &output, const bool round,
                                             const std::string &debugName) {
    makePipeline<ArithmeticRightShift>(input1, input2, output, round, debugName);
}

void GraphPipeline::makeAvgPool2D(const std::shared_ptr<TensorDescriptor> &input,
                                  const std::shared_ptr<TensorDescriptor> &output, const std::vector<int32_t> &kernel,
                                  const std::vector<int32_t> &stride, const std::vector<int32_t> &pad,
                                  const uint32_t accType, const int8_t inputZeroPoint, const int8_t outputZeroPoint,
                                  const std::string &debugName) {
    makePipeline<AvgPool2D>(input, output, kernel, stride, pad, accType, inputZeroPoint, outputZeroPoint, debugName);
}

void GraphPipeline::makeBitwiseAnd(const std::shared_ptr<TensorDescriptor> &input1,
                                   const std::shared_ptr<TensorDescriptor> &input2,
                                   const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeBitwiseNot(const std::shared_ptr<TensorDescriptor> &input,
                                   const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input, output, debugName);
}

void GraphPipeline::makeBitwiseOr(const std::shared_ptr<TensorDescriptor> &input1,
                                  const std::shared_ptr<TensorDescriptor> &input2,
                                  const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeBitwiseXor(const std::shared_ptr<TensorDescriptor> &input1,
                                   const std::shared_ptr<TensorDescriptor> &input2,
                                   const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeCast(const std::shared_ptr<TensorDescriptor> &input,
                             const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<Cast>(input, output, debugName);
}

void GraphPipeline::makeCeil(const std::shared_ptr<TensorDescriptor> &input1,
                             const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input1, output, debugName);
}

void GraphPipeline::makeClamp(const std::shared_ptr<TensorDescriptor> &input,
                              const std::shared_ptr<TensorDescriptor> &output, const real_t min, const real_t max,
                              const uint32_t nanMode, const std::string &debugName) {
    makePipeline<Clamp>(input, output, min, max, nanMode, debugName);
}

void GraphPipeline::makeClz(const std::shared_ptr<TensorDescriptor> &input1,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input1, output, debugName);
}

void GraphPipeline::makeConcat(const std::vector<std::shared_ptr<TensorDescriptor>> &_inputs,
                               const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                               const std::string &debugName) {
    if (_inputs.empty() || axis >= output->getRank()) {
        throw std::invalid_argument("CONCAT requires at least one input and a valid axis");
    }
    std::vector<uint32_t> offsets;
    offsets.reserve(_inputs.size());
    uint64_t total = 0;
    for (const auto &input : _inputs) {
        if (total > std::numeric_limits<uint32_t>::max()) {
            throw std::invalid_argument("CONCAT axis offset exceeds the supported range");
        }
        const auto offset = static_cast<uint32_t>(total);
        validateConcatSlice(*input, *output, axis, offset);
        offsets.push_back(offset);
        total += static_cast<uint64_t>(input->getDimensions()[axis]);
    }
    if (total != static_cast<uint64_t>(output->getDimensions()[axis])) {
        throw std::invalid_argument("CONCAT output axis must equal the sum of input axes");
    }

    for (size_t i = 0; i < _inputs.size(); ++i) {
        makePipeline<Concat>(_inputs[i], output, axis, offsets[i], debugName);
    }
}

void GraphPipeline::makeConv2D(const std::shared_ptr<TensorDescriptor> &input,
                               const std::shared_ptr<TensorDescriptor> &output,
                               const std::shared_ptr<TensorDescriptor> &weights,
                               const std::shared_ptr<TensorDescriptor> &biases, const std::vector<int32_t> &pad,
                               const std::vector<int32_t> &stride, const std::vector<int32_t> &dilation,
                               const int8_t inputZeroPoint, const int8_t weightZeroPoint, const uint32_t accType,
                               const std::string &debugName) {
    makePipeline<Conv2D>(input, output, weights, biases, pad, stride, dilation, inputZeroPoint, weightZeroPoint,
                         accType, maxComputeWorkGroupCount, debugName);
}

void GraphPipeline::makeConv3D(const std::shared_ptr<TensorDescriptor> &input,
                               const std::shared_ptr<TensorDescriptor> &output,
                               const std::shared_ptr<TensorDescriptor> &weights,
                               const std::shared_ptr<TensorDescriptor> &biases, const std::vector<int32_t> &pad,
                               const std::vector<int32_t> &stride, const std::vector<int32_t> &dilation,
                               const int8_t inputZeroPoint, const int8_t weightZeroPoint, const uint32_t accType,
                               const std::string &debugName) {
    makePipeline<Conv3D>(input, output, weights, biases, pad, stride, dilation, inputZeroPoint, weightZeroPoint,
                         accType, debugName);
}

void GraphPipeline::makeCos(const std::shared_ptr<TensorDescriptor> &input1,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input1, output, debugName);
}

void GraphPipeline::makeDepthwiseConv2D(
    const std::shared_ptr<TensorDescriptor> &input, const std::shared_ptr<TensorDescriptor> &output,
    const std::shared_ptr<TensorDescriptor> &weights, const std::shared_ptr<TensorDescriptor> &biases,
    const std::vector<int32_t> &pad, const std::vector<int32_t> &stride, const std::vector<int32_t> &dilation,
    const int8_t inputZeroPoint, const int8_t weightZeroPoint, const uint32_t accType, const std::string &debugName) {
    makePipeline<DepthwiseConv2D>(input, output, weights, biases, pad, stride, dilation, inputZeroPoint,
                                  weightZeroPoint, accType, debugName);
}

void GraphPipeline::makeEqual(const std::shared_ptr<TensorDescriptor> &input1,
                              const std::shared_ptr<TensorDescriptor> &input2,
                              const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeErf(const std::shared_ptr<TensorDescriptor> &input,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input, output, debugName);
}

void GraphPipeline::makeExp(const std::shared_ptr<TensorDescriptor> &input,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input, output, debugName);
}

void GraphPipeline::makeFft2D(const std::shared_ptr<TensorDescriptor> &inputReal,
                              const std::shared_ptr<TensorDescriptor> &inputImag,
                              const std::shared_ptr<TensorDescriptor> &outputReal,
                              const std::shared_ptr<TensorDescriptor> &outputImag, const bool inverse,
                              const std::string &debugName) {
    makePipeline<Fft2D>(inputReal, inputImag, outputReal, outputImag, inverse, debugName);
}

void GraphPipeline::makeFloor(const std::shared_ptr<TensorDescriptor> &input1,
                              const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input1, output, debugName);
}

void GraphPipeline::makeGather(const std::shared_ptr<TensorDescriptor> &values,
                               const std::shared_ptr<TensorDescriptor> &indices,
                               const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<Gather>(values, indices, output, debugName);
}

void GraphPipeline::makeGreater(const std::shared_ptr<TensorDescriptor> &input1,
                                const std::shared_ptr<TensorDescriptor> &input2,
                                const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeGreaterEqual(const std::shared_ptr<TensorDescriptor> &input1,
                                     const std::shared_ptr<TensorDescriptor> &input2,
                                     const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeIntdiv(const std::shared_ptr<TensorDescriptor> &input1,
                               const std::shared_ptr<TensorDescriptor> &input2,
                               const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeLog(const std::shared_ptr<TensorDescriptor> &input1,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input1, output, debugName);
}

void GraphPipeline::makeLogicalAnd(const std::shared_ptr<TensorDescriptor> &input1,
                                   const std::shared_ptr<TensorDescriptor> &input2,
                                   const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeLogicalLeftShift(const std::shared_ptr<TensorDescriptor> &input1,
                                         const std::shared_ptr<TensorDescriptor> &input2,
                                         const std::shared_ptr<TensorDescriptor> &output,
                                         const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeLogicalNot(const std::shared_ptr<TensorDescriptor> &input,
                                   const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input, output, debugName);
}

void GraphPipeline::makeLogicalRightShift(const std::shared_ptr<TensorDescriptor> &input1,
                                          const std::shared_ptr<TensorDescriptor> &input2,
                                          const std::shared_ptr<TensorDescriptor> &output,
                                          const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeLogicalOr(const std::shared_ptr<TensorDescriptor> &input1,
                                  const std::shared_ptr<TensorDescriptor> &input2,
                                  const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeLogicalXor(const std::shared_ptr<TensorDescriptor> &input1,
                                   const std::shared_ptr<TensorDescriptor> &input2,
                                   const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeMatmul(const std::shared_ptr<TensorDescriptor> &input1,
                               const std::shared_ptr<TensorDescriptor> &input2,
                               const std::shared_ptr<TensorDescriptor> &output, const int32_t inputZeroPoint1,
                               const int32_t inputZeroPoint2, const std::string &debugName) {
    makePipeline<Matmul>(input1, input2, output, inputZeroPoint1, inputZeroPoint2, debugName);
}

void GraphPipeline::makeMaxPool2D(const std::shared_ptr<TensorDescriptor> &input,
                                  const std::shared_ptr<TensorDescriptor> &output, const std::vector<int32_t> &kernel,
                                  const std::vector<int32_t> &stride, const std::vector<int32_t> &pad,
                                  const uint32_t nanMode, const std::string &debugName) {
    makePipeline<MaxPool2D>(input, output, kernel, stride, pad, nanMode, debugName);
}

void GraphPipeline::makeMaximum(const std::shared_ptr<TensorDescriptor> &input1,
                                const std::shared_ptr<TensorDescriptor> &input2,
                                const std::shared_ptr<TensorDescriptor> &output, const uint32_t nanMode,
                                const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, nanMode, debugName);
}

void GraphPipeline::makeMinimum(const std::shared_ptr<TensorDescriptor> &input1,
                                const std::shared_ptr<TensorDescriptor> &input2,
                                const std::shared_ptr<TensorDescriptor> &output, const uint32_t nanMode,
                                const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, nanMode, debugName);
}

void GraphPipeline::makeMul(const std::shared_ptr<TensorDescriptor> &input1,
                            const std::shared_ptr<TensorDescriptor> &input2,
                            const std::shared_ptr<TensorDescriptor> &output, const uint32_t shift,
                            const std::string &debugName) {
    makePipeline<Mul>(input1, input2, output, shift, debugName);
}

void GraphPipeline::makeNegate(const std::shared_ptr<TensorDescriptor> &input,
                               const std::shared_ptr<TensorDescriptor> &output, const int32_t inputZeroPoint,
                               const int32_t outputZeroPoint, const std::string &debugName) {
    makePipeline<Negate>(input, output, inputZeroPoint, outputZeroPoint, debugName);
}

void GraphPipeline::makePad(const std::shared_ptr<TensorDescriptor> &input,
                            const std::shared_ptr<TensorDescriptor> &output,
                            const std::shared_ptr<TensorDescriptor> &padding, const real_t padConst,
                            const int32_t padConstInt, const std::string &debugName) {
    makePipeline<Pad>(input, output, padding, padConst, padConstInt, debugName);
}

void GraphPipeline::makePow(const std::shared_ptr<TensorDescriptor> &input1,
                            const std::shared_ptr<TensorDescriptor> &input2,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeReciprocal(const std::shared_ptr<TensorDescriptor> &input,
                                   const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input, output, debugName);
}

void GraphPipeline::makeReduceAll(const std::shared_ptr<TensorDescriptor> &input,
                                  const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                                  const std::string &debugName) {
    makePipeline<Reduce>(input, output, axis, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeReduceAny(const std::shared_ptr<TensorDescriptor> &input,
                                  const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                                  const std::string &debugName) {
    makePipeline<Reduce>(input, output, axis, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeReduceMax(const std::shared_ptr<TensorDescriptor> &input,
                                  const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                                  const uint32_t nanMode, const std::string &debugName) {
    makePipeline<Reduce>(input, output, axis, nanMode, debugName);
}

void GraphPipeline::makeReduceMin(const std::shared_ptr<TensorDescriptor> &input,
                                  const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                                  const uint32_t nanMode, const std::string &debugName) {
    makePipeline<Reduce>(input, output, axis, nanMode, debugName);
}

void GraphPipeline::makeReduceProduct(const std::shared_ptr<TensorDescriptor> &input,
                                      const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                                      const std::string &debugName) {
    makePipeline<Reduce>(input, output, axis, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeReduceSum(const std::shared_ptr<TensorDescriptor> &input,
                                  const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                                  const std::string &debugName) {
    makePipeline<Reduce>(input, output, axis, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeRescale(const std::shared_ptr<TensorDescriptor> &input,
                                const std::shared_ptr<TensorDescriptor> &output, const int32_t inputZeroPoint,
                                const int32_t outputZeroPoint, const std::shared_ptr<TensorDescriptor> &multiplier,
                                const std::shared_ptr<TensorDescriptor> &shift, const bool scale32,
                                const bool doubleRound, const bool perChannel, const bool inputUnsigned,
                                const bool outputUnsigned, const std::string &debugName) {
    makePipeline<Rescale>(input, output, inputZeroPoint, outputZeroPoint, multiplier, shift, scale32, doubleRound,
                          perChannel, inputUnsigned, outputUnsigned, debugName);
}

void GraphPipeline::makeReshape(const std::shared_ptr<TensorDescriptor> &input,
                                const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    if (input->getBlockScaling() && input->getShapeSize() != output->getShapeSize()) {
        throw std::invalid_argument("MX RESHAPE must preserve the number of values and scales");
    }
    makePipeline<Reshape>(input, output, debugName);
}

void GraphPipeline::makeResize(const std::shared_ptr<TensorDescriptor> &input,
                               const std::shared_ptr<TensorDescriptor> &output, const std::vector<int32_t> &scale,
                               const std::vector<int32_t> &offset, const std::vector<int32_t> &border,
                               const uint32_t mode, const std::string &debugName) {
    validateResize(*input, *output, scale, offset, border, mode);
    makePipeline<Resize>(input, output, scale, offset, border, mode, debugName);
}

void GraphPipeline::makeReverse(const std::shared_ptr<TensorDescriptor> &input,
                                const std::shared_ptr<TensorDescriptor> &output, const uint32_t axis,
                                const std::string &debugName) {
    makePipeline<Reverse>(input, output, axis, debugName);
}

void GraphPipeline::makeRfft2D(const std::shared_ptr<TensorDescriptor> &input,
                               const std::shared_ptr<TensorDescriptor> &outputReal,
                               const std::shared_ptr<TensorDescriptor> &outputImag, const std::string &debugName) {
    makePipeline<Rfft2D>(input, outputReal, outputImag, debugName);
}

void GraphPipeline::makeRsqrt(const std::shared_ptr<TensorDescriptor> &input1,
                              const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input1, output, debugName);
}

void GraphPipeline::makeScatter(const std::shared_ptr<TensorDescriptor> &input,
                                const std::shared_ptr<TensorDescriptor> &values,
                                const std::shared_ptr<TensorDescriptor> &indices,
                                const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<Scatter>(input, values, indices, output, debugName);
}

void GraphPipeline::makeSelect(const std::shared_ptr<TensorDescriptor> &input1,
                               const std::shared_ptr<TensorDescriptor> &input2,
                               const std::shared_ptr<TensorDescriptor> &input3,
                               const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<Select>(input1, input2, input3, output, debugName);
}

void GraphPipeline::makeSigmoid(const std::shared_ptr<TensorDescriptor> &input,
                                const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input, output, debugName);
}

void GraphPipeline::makeSin(const std::shared_ptr<TensorDescriptor> &input1,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input1, output, debugName);
}

void GraphPipeline::makeSlice(const std::shared_ptr<TensorDescriptor> &input,
                              const std::shared_ptr<TensorDescriptor> &output, const std::vector<uint32_t> &start,
                              const std::string &debugName) {
    makePipeline<Slice>(input, output, start, debugName);
}

void GraphPipeline::makeSub(const std::shared_ptr<TensorDescriptor> &input1,
                            const std::shared_ptr<TensorDescriptor> &input2,
                            const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseBinary>(input1, input2, output, NanPropagationMode::Propagate, debugName);
}

void GraphPipeline::makeTable(const std::shared_ptr<TensorDescriptor> &input,
                              const std::shared_ptr<TensorDescriptor> &output,
                              const std::shared_ptr<TensorDescriptor> &table, const std::string &debugName) {
    makePipeline<Table>(input, output, table, debugName);
}

void GraphPipeline::makeTanh(const std::shared_ptr<TensorDescriptor> &input1,
                             const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<ElementwiseUnary>(input1, output, debugName);
}

void GraphPipeline::makeTile(const std::shared_ptr<TensorDescriptor> &input,
                             const std::shared_ptr<TensorDescriptor> &output, const std::string &debugName) {
    makePipeline<Tile>(input, output, debugName);
}

void GraphPipeline::makeTranspose(const std::shared_ptr<TensorDescriptor> &input,
                                  const std::shared_ptr<TensorDescriptor> &output, const std::vector<uint32_t> &perms,
                                  const std::string &debugName) {
    makePipeline<Transpose>(input, output, perms, debugName);
}

void GraphPipeline::makeTransposeConv2D(const std::shared_ptr<TensorDescriptor> &input,
                                        const std::shared_ptr<TensorDescriptor> &output,
                                        const std::shared_ptr<TensorDescriptor> &weights,
                                        const std::shared_ptr<TensorDescriptor> &biases,
                                        const std::vector<int32_t> &pad, const std::vector<int32_t> &stride,
                                        const int8_t inputZeroPoint, const int8_t weightZeroPoint,
                                        const uint32_t accType, const std::string &debugName) {
    makePipeline<TransposeConv2D>(input, output, weights, biases, pad, stride, inputZeroPoint, weightZeroPoint, accType,
                                  debugName);
}

/*******************************************************************************
 * Motion Engine Ops
 *******************************************************************************/

void GraphPipeline::makeMinSadCost(
    const std::shared_ptr<TensorDescriptor> &inTemplate, const std::shared_ptr<TensorDescriptor> &inSearch,
    const std::shared_ptr<TensorDescriptor> &outVectors, const std::shared_ptr<TensorDescriptor> &outCosts,
    const std::vector<uint32_t> &kernelSizes, const std::vector<uint32_t> &searchWindowSizes,
    const std::vector<uint32_t> &inputStrides, const std::vector<uint32_t> &windowStrides,
    const std::vector<uint32_t> &windowOffsets, const std::vector<uint32_t> &padding, const uint32_t searchPattern,
    const std::string &debugName) {
    makePipeline<BlockMatch>(inTemplate, inSearch, outVectors, outCosts, kernelSizes, searchWindowSizes, inputStrides,
                             windowStrides, windowOffsets, padding, searchPattern, BlockMatch::SearchType::MIN_SAD_COST,
                             debugName);
}

void GraphPipeline::makeMinSad(const std::shared_ptr<TensorDescriptor> &inTemplate,
                               const std::shared_ptr<TensorDescriptor> &inSearch,
                               const std::shared_ptr<TensorDescriptor> &outVectors,
                               const std::vector<uint32_t> &kernelSizes, const std::vector<uint32_t> &searchWindowSizes,
                               const std::vector<uint32_t> &inputStrides, const std::vector<uint32_t> &windowStrides,
                               const std::vector<uint32_t> &windowOffsets, const std::vector<uint32_t> &padding,
                               const uint32_t searchPattern, const std::string &debugName) {
    makePipeline<BlockMatch>(inTemplate, inSearch, outVectors, std::nullopt, kernelSizes, searchWindowSizes,
                             inputStrides, windowStrides, windowOffsets, padding, searchPattern,
                             BlockMatch::SearchType::MIN_SAD, debugName);
}

void GraphPipeline::makeRawSad(const std::shared_ptr<TensorDescriptor> &inTemplate,
                               const std::shared_ptr<TensorDescriptor> &inSearch,
                               const std::shared_ptr<TensorDescriptor> &outCosts,
                               const std::vector<uint32_t> &kernelSizes, const std::vector<uint32_t> &searchWindowSizes,
                               const std::vector<uint32_t> &inputStrides, const std::vector<uint32_t> &windowStrides,
                               const std::vector<uint32_t> &windowOffsets, const std::vector<uint32_t> &padding,
                               const std::string &debugName) {
    makePipeline<BlockMatch>(inTemplate, inSearch, std::nullopt, outCosts, kernelSizes, searchWindowSizes, inputStrides,
                             windowStrides, windowOffsets, padding, 0, BlockMatch::SearchType::RAW_SAD, debugName);
}

} // namespace graph_op
} // namespace mlsdk::el::compute
