/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

/*****************************************************************************
 * Includes
 *****************************************************************************/

#include "mlel/vulkan_layer.hpp"

#include "compute_graph_op.hpp"
#include "descriptor_set_allocation.hpp"
#include "graph_ext_inst_registry.hpp"
#include "graph_log.hpp"
#include "graph_pass_ext_inst.hpp"
#include "graph_profiler.hpp"
#include "interval_memory_planner.hpp"
#include "memory_planner.hpp"
#include "optical_flow.hpp"
#include "pipeline_cache.hpp"
#include "version.hpp"

#include "source/opt/build_module.h"
#include "source/opt/ir_context.h"
#include "source/opt/module.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace mlsdk::el::compute;
using namespace mlsdk::el::compute::graph_op;
using namespace mlsdk::el::compute::optical_flow;
using namespace mlsdk::el::log;

/*****************************************************************************
 * Graph layer
 *****************************************************************************/

namespace mlsdk::el::layer {
namespace {
constexpr std::string_view graphPipelineCreatedLog = "Graph pipeline created";

VkPipelineStageFlags2 replaceGraphStage(VkPipelineStageFlags2 flags) {
    if (flags & VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM) {
        flags = (flags & ~VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM) | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    }
    return flags;
}

std::unordered_map<uint32_t, std::vector<uint32_t>>
makeSpecConstantDefaultValues(const VkSpecializationInfo &specializationInfo) {
    std::unordered_map<uint32_t, std::vector<uint32_t>> values;
    values.reserve(specializationInfo.mapEntryCount);

    for (uint32_t i = 0; i < specializationInfo.mapEntryCount; i++) {
        const auto &entry = specializationInfo.pMapEntries[i];

        if (entry.size == 0) {
            values.emplace(entry.constantID, std::vector<uint32_t>{});
            continue;
        }

        const auto wordCount = static_cast<size_t>((entry.size + sizeof(uint32_t) - 1) / sizeof(uint32_t));
        std::vector<uint32_t> words(wordCount, 0u);
        std::memcpy(words.data(), static_cast<const char *>(specializationInfo.pData) + entry.offset, entry.size);

        values.emplace(entry.constantID, std::move(words));
    }

    return values;
}

void registerSpecConstantDefaultPasses(spvtools::Optimizer &optimizer, const VkSpecializationInfo *specializationInfo) {
    if (specializationInfo == nullptr) {
        return;
    }

    const auto specConstantDefaultValues = makeSpecConstantDefaultValues(*specializationInfo);
    if (specConstantDefaultValues.empty()) {
        return;
    }

    optimizer.RegisterPass(spvtools::CreateSetSpecConstantDefaultValuePass(specConstantDefaultValues));
    optimizer.RegisterPass(spvtools::CreateFreezeSpecConstantValuePass());
    optimizer.RegisterPass(spvtools::CreateFoldSpecConstantOpAndCompositePass());
}

// Layer-private property used for graph profiling JSON results.
constexpr VkDataGraphPipelinePropertyARM graphProfilingProperty =
    static_cast<VkDataGraphPipelinePropertyARM>(0x7ffffffe);
constexpr std::array<VkDataGraphPipelinePropertyARM, 2> dataGraphPipelineProperties{
    VK_DATA_GRAPH_PIPELINE_PROPERTY_CREATION_LOG_ARM,
    graphProfilingProperty,
};

/**************************************************************************
 * DataGraphDescriptorSet
 **************************************************************************/

class DataGraphDescriptorSet : public DescriptorSet {
  public:
    explicit DataGraphDescriptorSet(const std::shared_ptr<DescriptorSetLayout> &_descriptorSetLayout)
        : DescriptorSet(_descriptorSetLayout) {
        for (const auto &[binding, descriptorSetLayoutBinding] : descriptorSetLayout->bindings) {
            tensorViews[binding].resize(descriptorSetLayoutBinding.descriptorCount);
            imageViews[binding].resize(descriptorSetLayoutBinding.descriptorCount);
        }
    }

    void update(const VkWriteDescriptorSet &set) {
        [[maybe_unused]] const auto &bindingInfo = descriptorSetLayout->bindings.at(set.dstBinding);

        assert(bindingInfo.descriptorType == set.descriptorType);
        assert(bindingInfo.descriptorCount >= set.dstArrayElement + set.descriptorCount);

        switch (set.descriptorType) {
        case VK_DESCRIPTOR_TYPE_TENSOR_ARM: {
            const auto *tensorInfo =
                findType<VkWriteDescriptorSetTensorARM>(set.pNext, VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM);
            assert(tensorInfo);
            assert(tensorInfo->tensorViewCount == set.descriptorCount);

            for (uint32_t i = 0; i < set.descriptorCount; i++) {
                tensorViews[set.dstBinding][set.dstArrayElement + i] = tensorInfo->pTensorViews[i];
            }
            break;
        }
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: {
            for (uint32_t i = 0; i < set.descriptorCount; i++) {
                // Only grab image view since we get image layout from connectivity map and we don't care about the
                // sampler
                imageViews[set.dstBinding][set.dstArrayElement + i] = set.pImageInfo[i].imageView;
            }
            break;
        }
        default:
            break;
        }
    }

    // Mapping from [binding, arrayIndex] to tensor/image view
    std::map<uint32_t, std::vector<VkTensorViewARM>> tensorViews;
    std::map<uint32_t, std::vector<VkImageView>> imageViews;

    // Mapping from [pipeline, set] to external descriptor sets bound by the application
    std::map<std::tuple<VkPipeline, uint32_t>, ComputeDescriptorSetMap> externalDescriptorSets;
};

/*****************************************************************************
 * DataGraphPipelineARM
 *****************************************************************************/

class DataGraphPipelineARM : public Loader {
  public:
    enum class Type {
        GRAPH,
        OPTICAL_FLOW,
    };

    explicit DataGraphPipelineARM(const std::shared_ptr<Device> &device,
                                  const std::shared_ptr<PipelineCache> &_pipelineCache, Type pipelineType)
        : Loader(*device) {
        if (pipelineType == Type::GRAPH) {
            graphPipeline = std::make_shared<GraphPipeline>(device->loader, device->physicalDevice->physicalDevice,
                                                            device->device, _pipelineCache);
        } else {
            opticalFlowPipeline = std::make_shared<OpticalFlowPipeline>(
                device->loader, device->physicalDevice->physicalDevice, device->device, _pipelineCache);
        }
    }

    std::shared_ptr<GraphPipeline> graphPipeline;
    std::shared_ptr<OpticalFlowPipeline> opticalFlowPipeline;
    ComputeDescriptorSetMap constantsDescriptorSets;
    bool isTosaGraph = false;
    ProfilingPipelineKind profilingPipelineKind = ProfilingPipelineKind::GRAPH_OP;

    void makeConstantsDescriptorSets() {
        constantsDescriptorSets = graphPipeline->makeConstantsDescriptorSets();
        for ([[maybe_unused]] const auto &[_, descriptorSet] : constantsDescriptorSets) {
            descriptorSet->updateDescriptorSet();
        }
    }

    bool isGraph() const { return graphPipeline != nullptr; }
    bool isOpticalFlow() const { return opticalFlowPipeline != nullptr; }
};

/*****************************************************************************
 * DataGraphPipelineSessionARM
 *****************************************************************************/

class DataGraphPipelineSessionARM : public Loader {
  public:
    explicit DataGraphPipelineSessionARM(const std::shared_ptr<Device> &device,
                                         const std::shared_ptr<DataGraphPipelineARM> &_pipeline,
                                         VkDataGraphPipelineSessionCreateFlagsARM _createFlags)
        : Loader(*device), pipeline{_pipeline}, createFlags{_createFlags} {
        if (pipeline->isGraph()) {
            sessionRamDescriptorSets = pipeline->graphPipeline->makeSessionRamDescriptorSets();
            memoryPlanner = createMemoryPlanner();
        } else {
            opticalFlowSession = pipeline->opticalFlowPipeline->createSession(hasOpticalFlowCache());
        }
    }

    std::shared_ptr<DataGraphPipelineARM> pipeline;
    std::shared_ptr<OpticalFlow> opticalFlowSession;

    // Session RAM descriptor sets
    ComputeDescriptorSetMap sessionRamDescriptorSets;

    bool transientMemoryBound = false;
    bool opticalFlowCacheMemoryBound = false;

    bool hasOpticalFlowCache() const {
        return (createFlags & VK_DATA_GRAPH_PIPELINE_SESSION_CREATE_OPTICAL_FLOW_CACHE_BIT_ARM) != 0;
    }

    bool needsTransientRequirements() const {
        return pipeline->isOpticalFlow() || memoryPlanner->getGraphPipelineSessionMemoryRequirements().size > 0;
    }
    bool needsOpticalFlowCacheRequirements() const { return pipeline->isOpticalFlow() && hasOpticalFlowCache(); }

    VkMemoryRequirements getGraphPipelineMemoryRequirements(VkDataGraphPipelineSessionBindPointARM bindPoint) const {
        if (pipeline->isGraph()) {
            return memoryPlanner->getGraphPipelineSessionMemoryRequirements();
        }
        if (pipeline->isOpticalFlow()) {
            if (bindPoint == VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TRANSIENT_ARM) {
                return opticalFlowSession->getTransientMemoryRequirements();
            }
            if (bindPoint == VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_OPTICAL_FLOW_CACHE_ARM &&
                hasOpticalFlowCache()) {
                return opticalFlowSession->getCacheMemoryRequirements();
            }
        }
        return {0, 1, 0};
    }

    void bindTransientMemory(VkDeviceMemory memory, VkDeviceSize offset) {
        if (pipeline->isGraph()) {
            memoryPlanner->bindGraphPipelineSessionMemory(memory, offset, sessionRamDescriptorSets);

            for ([[maybe_unused]] const auto &[_, descriptorSet] : sessionRamDescriptorSets) {
                descriptorSet->updateDescriptorSet();
            }
        } else if (pipeline->isOpticalFlow()) {
            opticalFlowSession->bindSessionTransientMemory(memory, offset);
        }
        transientMemoryBound = true;
    }

    void bindOpticalFlowCacheMemory(VkDeviceMemory memory, VkDeviceSize offset) {
        opticalFlowSession->bindSessionCacheMemory(memory, offset);
        opticalFlowCacheMemoryBound = true;
    }

  private:
    std::shared_ptr<MemoryPlanner> memoryPlanner;
    VkDataGraphPipelineSessionCreateFlagsARM createFlags;

    std::shared_ptr<MemoryPlanner> createMemoryPlanner() const {
        auto *const envMemoryPlanner = std::getenv("VMEL_MEMORY_PLANNER");

        if (envMemoryPlanner && std::string(envMemoryPlanner) == "Linear") {
            graphLog(Severity::Info) << "Using linear memory planner" << std::endl;
            return std::make_shared<LinearMemoryPlanner>(pipeline->graphPipeline);
        }

        if (envMemoryPlanner && std::string(envMemoryPlanner) == "BestFit") {
            graphLog(Severity::Info) << "Using best-fit memory planner" << std::endl;
            return std::make_shared<BestFitMemoryPlanner>(pipeline->graphPipeline);
        }

        graphLog(Severity::Info) << "Using interval memory planner" << std::endl;
        return std::make_shared<IntervalMemoryPlanner>(pipeline->graphPipeline);
    }
};

/**************************************************************************
 * Tensor
 **************************************************************************/
class TensorView {
  public:
    explicit TensorView(const VkTensorViewCreateInfoARM *_info) : info{*_info} {}

    const VkTensorViewCreateInfoARM info;
};

/*****************************************************************************
 * Device
 *****************************************************************************/

class GraphDevice : public Device {
  public:
    explicit GraphDevice(const std::shared_ptr<PhysicalDevice> &_physicalDevice, VkDevice _device,
                         PFN_vkGetInstanceProcAddr _gipr, PFN_vkGetDeviceProcAddr _gdpr,
                         const VkAllocationCallbacks *_callbacks)
        : Device(_physicalDevice, _device, _gipr, _gdpr, _callbacks) {
        if (GraphProfiler::isEnabled()) {
            profiler = std::make_unique<GraphProfiler>(loader, physicalDevice->physicalDevice, device);
        }
    }

    std::map<VkDescriptorSet, std::shared_ptr<DataGraphDescriptorSet>> descriptorSetMap;
    std::map<VkPipeline, std::shared_ptr<DataGraphPipelineARM>> dataGraphPipelineMap;
    std::map<VkTensorViewARM, std::shared_ptr<TensorView>> tensorViewMap;
    std::map<VkShaderModule, std::shared_ptr<ShaderModule>> shaderModuleMap;
    std::unique_ptr<GraphProfiler> profiler;
};

/*****************************************************************************
 * Layer
 *****************************************************************************/

void spirvMessageConsumer(spv_message_level_t level, const char *, const spv_position_t &position,
                          const char *message) {
    Severity severity = Severity::Info;
    switch (level) {
    case SPV_MSG_FATAL:
    case SPV_MSG_INTERNAL_ERROR:
    case SPV_MSG_ERROR:
        severity = Severity::Error;
        break;
    case SPV_MSG_WARNING:
        severity = Severity::Warning;
        break;
    case SPV_MSG_INFO:
        severity = Severity::Info;
        break;
    case SPV_MSG_DEBUG:
        severity = Severity::Debug;
        break;
    }

    graphLog(severity) << "SPIRV-Tools message: " << message << " at position " << position.index << std::endl;
}

std::optional<bool> isGraphSpirv(const uint32_t *spirvCode, const size_t spirvSize) {
    auto ir = spvtools::BuildModule(SPV_ENV_UNIVERSAL_1_6, spirvMessageConsumer, spirvCode, spirvSize);
    if (ir == nullptr || ir->module() == nullptr) {
        graphLog(Severity::Error) << "Failed to compile spirv code." << std::endl;
        return std::nullopt;
    }
    return !ir->module()->graphs().empty();
}

constexpr std::array<const VkExtensionProperties, 3> extensions{
    VkExtensionProperties{VK_ARM_DATA_GRAPH_EXTENSION_NAME, VK_ARM_DATA_GRAPH_SPEC_VERSION},
    VkExtensionProperties{VK_ARM_DATA_GRAPH_INSTRUCTION_SET_TOSA_EXTENSION_NAME,
                          VK_ARM_DATA_GRAPH_INSTRUCTION_SET_TOSA_SPEC_VERSION},
    VkExtensionProperties{VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME, VK_ARM_DATA_GRAPH_OPTICAL_FLOW_SPEC_VERSION},
};

constexpr std::array<const VkExtensionProperties, 1> requiredExtensions = {
    VkExtensionProperties{VK_ARM_TENSORS_EXTENSION_NAME, VK_ARM_TENSORS_SPEC_VERSION},
};

constexpr VkLayerProperties layerProperties = {
    "VK_LAYER_ML_Graph_Emulation",
    VK_MAKE_VERSION(1, 3, 0),
    VK_ARM_DATA_GRAPH_SPEC_VERSION,
    "ML Graph Emulation Layer",
};

using VulkanLayerImpl = VulkanLayer<layerProperties, extensions, requiredExtensions, GraphDevice>;

class GraphLayer : public VulkanLayerImpl {
  public:
    static PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *name) {
        static const vTable vtable = {
            // Instance functions
            {"vkGetInstanceProcAddr", PFN_vkVoidFunction(vkGetInstanceProcAddr)},
            {"vk_layerGetPhysicalDeviceProcAddr", PFN_vkVoidFunction(vk_layerGetPhysicalDeviceProcAddr)},

            // PhysicalDevice functions
            {"vkGetPhysicalDeviceQueueFamilyDataGraphEngineOperationPropertiesARM",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyDataGraphEngineOperationPropertiesARM)},
            {"vkGetPhysicalDeviceQueueFamilyDataGraphOpticalFlowImageFormatsARM",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyDataGraphOpticalFlowImageFormatsARM)},
            {"vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM)},
            {"vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM)},
            {"vkGetPhysicalDeviceQueueFamilyProperties", PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyProperties)},
            {"vkGetPhysicalDeviceQueueFamilyProperties2",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyProperties2)},
            {"vkGetPhysicalDeviceQueueFamilyProperties2KHR",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyProperties2KHR)},
            {"vkGetPhysicalDeviceFeatures2", PFN_vkVoidFunction(vkGetPhysicalDeviceFeatures2)},
            {"vkGetPhysicalDeviceFeatures2KHR", PFN_vkVoidFunction(vkGetPhysicalDeviceFeatures2KHR)},
            {"vkGetPhysicalDeviceToolPropertiesEXT", PFN_vkVoidFunction(vkGetPhysicalDeviceToolPropertiesEXT)},
            {"vkCreateDevice", PFN_vkVoidFunction(vkCreateDevice)},

            // Device functions
            {"vkSetDebugUtilsObjectNameEXT", PFN_vkVoidFunction(vkSetDebugUtilsObjectNameEXT)}};

        if (auto it = vtable.find(name); it != vtable.end()) {
            return it->second;
        }

        return VulkanLayerImpl::vkGetInstanceProcAddr(instance, name);
    }

    static PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char *name) {
        static const vTable vtable = {
            // Device functions
            {"vkGetDeviceProcAddr", PFN_vkVoidFunction(vkGetDeviceProcAddr)},
            {"vkSetDebugUtilsObjectNameEXT", PFN_vkVoidFunction(vkSetDebugUtilsObjectNameEXT)},
            {"vkDeviceWaitIdle", PFN_vkVoidFunction(vkDeviceWaitIdle)},
            {"vkWaitForFences", PFN_vkVoidFunction(vkWaitForFences)},
            {"vkGetFenceStatus", PFN_vkVoidFunction(vkGetFenceStatus)},
            {"vkResetFences", PFN_vkVoidFunction(vkResetFences)},
            {"vkDestroyFence", PFN_vkVoidFunction(vkDestroyFence)},

            // Queue
            {"vkQueueSubmit", PFN_vkVoidFunction(vkQueueSubmit)},
            {"vkQueueSubmit2", PFN_vkVoidFunction(vkQueueSubmit2)},
            {"vkQueueSubmit2KHR", PFN_vkVoidFunction(vkQueueSubmit2KHR)},
            {"vkQueueWaitIdle", PFN_vkVoidFunction(vkQueueWaitIdle)},

            // Graph extension
            {"vkBindDataGraphPipelineSessionMemoryARM", PFN_vkVoidFunction(vkBindDataGraphPipelineSessionMemoryARM)},
            {"vkCreateDataGraphPipelinesARM", PFN_vkVoidFunction(vkCreateDataGraphPipelinesARM)},
            {"vkCreateDataGraphPipelineSessionARM", PFN_vkVoidFunction(vkCreateDataGraphPipelineSessionARM)},
            {"vkDestroyDataGraphPipelineSessionARM", PFN_vkVoidFunction(vkDestroyDataGraphPipelineSessionARM)},
            {"vkGetDataGraphPipelineAvailablePropertiesARM",
             PFN_vkVoidFunction(vkGetDataGraphPipelineAvailablePropertiesARM)},
            {"vkGetDataGraphPipelinePropertiesARM", PFN_vkVoidFunction(vkGetDataGraphPipelinePropertiesARM)},
            {"vkGetDataGraphPipelineSessionBindPointRequirementsARM",
             PFN_vkVoidFunction(vkGetDataGraphPipelineSessionBindPointRequirementsARM)},
            {"vkGetDataGraphPipelineSessionMemoryRequirementsARM",
             PFN_vkVoidFunction(vkGetDataGraphPipelineSessionMemoryRequirementsARM)},

            // Pipeline
            {"vkDestroyPipeline", PFN_vkVoidFunction(vkDestroyPipeline)},

            // DescriptorSet
            {"vkAllocateDescriptorSets", PFN_vkVoidFunction(vkAllocateDescriptorSets)},
            {"vkFreeDescriptorSets", PFN_vkVoidFunction(vkFreeDescriptorSets)},
            {"vkUpdateDescriptorSets", PFN_vkVoidFunction(vkUpdateDescriptorSets)},

            // Command buffer
            {"vkCmdBindPipeline", PFN_vkVoidFunction(vkCmdBindPipeline)},
            {"vkCmdBindDescriptorSets", PFN_vkVoidFunction(vkCmdBindDescriptorSets)},
            {"vkCmdDispatchDataGraphARM", PFN_vkVoidFunction(vkCmdDispatchDataGraphARM)},
            {"vkCmdExecuteCommands", PFN_vkVoidFunction(vkCmdExecuteCommands)},
            {"vkBeginCommandBuffer", PFN_vkVoidFunction(vkBeginCommandBuffer)},
            {"vkResetCommandBuffer", PFN_vkVoidFunction(vkResetCommandBuffer)},
            {"vkFreeCommandBuffers", PFN_vkVoidFunction(vkFreeCommandBuffers)},
            {"vkDestroyCommandPool", PFN_vkVoidFunction(vkDestroyCommandPool)},

            // Tensor extension
            {"vkCreateTensorViewARM", PFN_vkVoidFunction(vkCreateTensorViewARM)},
            {"vkDestroyTensorViewARM", PFN_vkVoidFunction(vkDestroyTensorViewARM)},

            // ShaderModule
            {"vkCreateShaderModule", PFN_vkVoidFunction(vkCreateShaderModule)},
            {"vkDestroyShaderModule", PFN_vkVoidFunction(vkDestroyShaderModule)},

            // Timestamps
            {"vkCmdWriteTimestamp2", PFN_vkVoidFunction(vkCmdWriteTimestamp2)},
            {"vkCmdWriteTimestamp2KHR", PFN_vkVoidFunction(vkCmdWriteTimestamp2KHR)},

            // Barrier
            {"vkCmdPipelineBarrier2", PFN_vkVoidFunction(vkCmdPipelineBarrier2)}};

        if (auto it = vtable.find(name); it != vtable.end()) {
            if (it->first == "vkSetDebugUtilsObjectNameEXT") {
                // Preserve downstream availability of this optional command.
                return VulkanLayerImpl::vkGetDeviceProcAddr(device, name) ? it->second : nullptr;
            }
            return it->second;
        }

        return VulkanLayerImpl::vkGetDeviceProcAddr(device, name);
    }

    static PFN_vkVoidFunction VKAPI_CALL vk_layerGetPhysicalDeviceProcAddr(VkInstance instance, const char *name) {
        static const vTable vtable = {
            {"vk_layerGetPhysicalDeviceProcAddr", PFN_vkVoidFunction(vk_layerGetPhysicalDeviceProcAddr)},
            // PhysicalDevice functions
            {"vkGetPhysicalDeviceQueueFamilyDataGraphEngineOperationPropertiesARM",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyDataGraphEngineOperationPropertiesARM)},
            {"vkGetPhysicalDeviceQueueFamilyDataGraphOpticalFlowImageFormatsARM",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyDataGraphOpticalFlowImageFormatsARM)},
            {"vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM)},
            {"vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM)},
            {"vkGetPhysicalDeviceQueueFamilyProperties", PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyProperties)},
            {"vkGetPhysicalDeviceQueueFamilyProperties2",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyProperties2)},
            {"vkGetPhysicalDeviceQueueFamilyProperties2KHR",
             PFN_vkVoidFunction(vkGetPhysicalDeviceQueueFamilyProperties2KHR)},
            {"vkGetPhysicalDeviceFeatures2", PFN_vkVoidFunction(vkGetPhysicalDeviceFeatures2)},
            {"vkGetPhysicalDeviceFeatures2KHR", PFN_vkVoidFunction(vkGetPhysicalDeviceFeatures2KHR)},
            {"vkGetPhysicalDeviceToolPropertiesEXT", PFN_vkVoidFunction(vkGetPhysicalDeviceToolPropertiesEXT)},
            {"vkCreateDevice", PFN_vkVoidFunction(vkCreateDevice)}};

        if (auto it = vtable.find(name); it != vtable.end()) {
            return it->second;
        }

        if (instance == VK_NULL_HANDLE) {
            return nullptr;
        }

        return VulkanLayerImpl::vk_layerGetPhysicalDeviceProcAddr(instance, name);
    }

    /*******************************************************************************
     * Device
     *******************************************************************************/

    static void collectSignaledFences(const std::shared_ptr<GraphDevice> &handle, uint32_t fenceCount,
                                      const VkFence *fences) {
        if (!handle->profiler || fences == nullptr) {
            return;
        }

        for (uint32_t i = 0; i < fenceCount; ++i) {
            if (fences[i] == VK_NULL_HANDLE) {
                continue;
            }

            if (handle->loader->vkGetFenceStatus(handle->device, fences[i]) == VK_SUCCESS) {
                handle->profiler->collectFence(fences[i]);
            }
        }
    }

    static VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice device) {
        auto handle = VulkanLayerImpl::getHandle(device);
        const auto result = handle->loader->vkDeviceWaitIdle(device);
        if (result == VK_SUCCESS && handle->profiler) {
            handle->profiler->collectDevice();
        }
        return result;
    }

    static VkResult VKAPI_CALL vkWaitForFences(VkDevice device, uint32_t fenceCount, const VkFence *pFences,
                                               VkBool32 waitAll, uint64_t timeout) {
        auto handle = VulkanLayerImpl::getHandle(device);
        const auto result = handle->loader->vkWaitForFences(device, fenceCount, pFences, waitAll, timeout);
        if (result == VK_SUCCESS && handle->profiler && pFences != nullptr) {
            if (waitAll) {
                for (uint32_t i = 0; i < fenceCount; ++i) {
                    handle->profiler->collectFence(pFences[i]);
                }
            } else {
                collectSignaledFences(handle, fenceCount, pFences);
            }
        }
        return result;
    }

    static VkResult VKAPI_CALL vkGetFenceStatus(VkDevice device, VkFence fence) {
        auto handle = VulkanLayerImpl::getHandle(device);
        const auto result = handle->loader->vkGetFenceStatus(device, fence);
        if (result == VK_SUCCESS && handle->profiler) {
            handle->profiler->collectFence(fence);
        }
        return result;
    }

    static VkResult VKAPI_CALL vkResetFences(VkDevice device, uint32_t fenceCount, const VkFence *pFences) {
        auto handle = VulkanLayerImpl::getHandle(device);
        collectSignaledFences(handle, fenceCount, pFences);
        return handle->loader->vkResetFences(device, fenceCount, pFences);
    }

    static void VKAPI_CALL vkDestroyFence(VkDevice device, VkFence fence, const VkAllocationCallbacks *allocator) {
        auto handle = VulkanLayerImpl::getHandle(device);
        collectSignaledFences(handle, 1, &fence);
        handle->loader->vkDestroyFence(device, fence, allocator);
    }

    /*******************************************************************************
     * Queue
     *******************************************************************************/

    static std::vector<VkCommandBuffer> getCommandBuffers(uint32_t submitCount, const VkSubmitInfo *pSubmits) {
        std::vector<VkCommandBuffer> commandBuffers;
        if (pSubmits == nullptr) {
            return commandBuffers;
        }

        for (uint32_t i = 0; i < submitCount; ++i) {
            for (uint32_t j = 0; j < pSubmits[i].commandBufferCount; ++j) {
                commandBuffers.push_back(pSubmits[i].pCommandBuffers[j]);
            }
        }
        return commandBuffers;
    }

    static std::vector<VkCommandBuffer> getCommandBuffers(uint32_t submitCount, const VkSubmitInfo2 *pSubmits) {
        std::vector<VkCommandBuffer> commandBuffers;
        if (pSubmits == nullptr) {
            return commandBuffers;
        }

        for (uint32_t i = 0; i < submitCount; ++i) {
            for (uint32_t j = 0; j < pSubmits[i].commandBufferInfoCount; ++j) {
                commandBuffers.push_back(pSubmits[i].pCommandBufferInfos[j].commandBuffer);
            }
        }
        return commandBuffers;
    }

    static VkResult VKAPI_CALL vkQueueSubmit(VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits,
                                             VkFence fence) {
        auto handle = VulkanLayerImpl::getHandle(queue);
        const auto commandBuffers = getCommandBuffers(submitCount, pSubmits);
        const bool shouldProfile = handle->profiler && handle->profiler->hasProfiledCommandBuffers(commandBuffers);
        if (shouldProfile) {
            handle->profiler->prepareCommandBuffersForSubmit(commandBuffers);
        }

        const auto result = handle->loader->vkQueueSubmit(queue, submitCount, pSubmits, fence);
        if (result == VK_SUCCESS && shouldProfile) {
            handle->profiler->registerSubmit(queue, commandBuffers, fence);
        }

        return result;
    }

    static VkResult VKAPI_CALL vkQueueSubmit2(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits,
                                              VkFence fence) {
        auto handle = VulkanLayerImpl::getHandle(queue);
        const auto commandBuffers = getCommandBuffers(submitCount, pSubmits);
        const bool shouldProfile = handle->profiler && handle->profiler->hasProfiledCommandBuffers(commandBuffers);
        if (shouldProfile) {
            handle->profiler->prepareCommandBuffersForSubmit(commandBuffers);
        }

        const auto result = handle->loader->vkQueueSubmit2(queue, submitCount, pSubmits, fence);
        if (result == VK_SUCCESS && shouldProfile) {
            handle->profiler->registerSubmit(queue, commandBuffers, fence);
        }

        return result;
    }

    static VkResult VKAPI_CALL vkQueueSubmit2KHR(VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits,
                                                 VkFence fence) {
        auto handle = VulkanLayerImpl::getHandle(queue);
        const auto commandBuffers = getCommandBuffers(submitCount, pSubmits);
        const bool shouldProfile = handle->profiler && handle->profiler->hasProfiledCommandBuffers(commandBuffers);
        if (shouldProfile) {
            handle->profiler->prepareCommandBuffersForSubmit(commandBuffers);
        }

        const auto submit =
            handle->loader->vkQueueSubmit2KHR ? handle->loader->vkQueueSubmit2KHR : handle->loader->vkQueueSubmit2;
        const auto result = submit(queue, submitCount, pSubmits, fence);
        if (result == VK_SUCCESS && shouldProfile) {
            handle->profiler->registerSubmit(queue, commandBuffers, fence);
        }

        return result;
    }

    static VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue queue) {
        auto handle = VulkanLayerImpl::getHandle(queue);
        const auto result = handle->loader->vkQueueWaitIdle(queue);
        if (result == VK_SUCCESS && handle->profiler) {
            handle->profiler->collectQueue(queue);
        }
        return result;
    }

    /*******************************************************************************
     * PhysicalDevice
     *******************************************************************************/

    static void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice physicalDevice,
                                                                    uint32_t *pQueueFamilyPropertyCount,
                                                                    VkQueueFamilyProperties *pQueueFamilyProperties) {
        auto handle = VulkanLayerImpl::getHandle(physicalDevice);
        handle->loader->vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, pQueueFamilyPropertyCount,
                                                                 pQueueFamilyProperties);

        if (pQueueFamilyProperties) {
            for (uint32_t i = 0; i < *pQueueFamilyPropertyCount; i++) {
                auto &property = pQueueFamilyProperties;
                if (property->queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    property->queueFlags |= VK_QUEUE_DATA_GRAPH_BIT_ARM;
                }
                pQueueFamilyProperties++;
            }
        }
    }

    static void VKAPI_CALL
    vkGetPhysicalDeviceQueueFamilyProperties2KHR(VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
                                                 VkQueueFamilyProperties2 *pQueueFamilyProperties) {
        vkGetPhysicalDeviceQueueFamilyProperties2(physicalDevice, pQueueFamilyPropertyCount, pQueueFamilyProperties);
    }

    static void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physicalDevice,
                                                                     uint32_t *pQueueFamilyPropertyCount,
                                                                     VkQueueFamilyProperties2 *pQueueFamilyProperties) {
        auto handle = VulkanLayerImpl::getHandle(physicalDevice);
        handle->loader->vkGetPhysicalDeviceQueueFamilyProperties2(physicalDevice, pQueueFamilyPropertyCount,
                                                                  pQueueFamilyProperties);

        if (pQueueFamilyProperties) {
            for (uint32_t i = 0; i < *pQueueFamilyPropertyCount; i++) {
                auto &property = pQueueFamilyProperties->queueFamilyProperties;
                if (property.queueFlags & VK_QUEUE_COMPUTE_BIT) {
                    property.queueFlags |= VK_QUEUE_DATA_GRAPH_BIT_ARM;
                }
                pQueueFamilyProperties++;
            }
        }
    }

    static VkResult VKAPI_CALL vkGetPhysicalDeviceQueueFamilyDataGraphOpticalFlowImageFormatsARM(
        VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex,
        const VkQueueFamilyDataGraphPropertiesARM *pQueueFamilyDataGraphProperties,
        const VkDataGraphOpticalFlowImageFormatInfoARM *pOpticalFlowImageFormatInfo, uint32_t *pFormatCount,
        VkDataGraphOpticalFlowImageFormatPropertiesARM *pImageFormatProperties) {
        if (!pFormatCount || !pQueueFamilyDataGraphProperties || !pOpticalFlowImageFormatInfo) {
            return VK_ERROR_UNKNOWN;
        }

        auto handle = VulkanLayerImpl::getHandle(physicalDevice);
        uint32_t familyCount = 0;
        handle->loader->vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, nullptr);
        if (queueFamilyIndex >= familyCount) {
            return VK_ERROR_UNKNOWN;
        }
        if (pQueueFamilyDataGraphProperties->operation.operationType !=
            VK_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_TYPE_OPTICAL_FLOW_ARM) {
            *pFormatCount = 0;
            return VK_ERROR_UNKNOWN;
        }
        const std::set<VkFormat> *pSupportedFormats = nullptr;

        switch (pOpticalFlowImageFormatInfo->usage) {
        case VK_DATA_GRAPH_OPTICAL_FLOW_IMAGE_USAGE_INPUT_BIT_ARM:
            pSupportedFormats = &OpticalFlow::Spec::supportedImageFormats;
            break;
        case VK_DATA_GRAPH_OPTICAL_FLOW_IMAGE_USAGE_OUTPUT_BIT_ARM:
        case VK_DATA_GRAPH_OPTICAL_FLOW_IMAGE_USAGE_HINT_BIT_ARM:
            pSupportedFormats = &OpticalFlow::Spec::supportedFlowFormats;
            break;
        case VK_DATA_GRAPH_OPTICAL_FLOW_IMAGE_USAGE_COST_BIT_ARM:
            pSupportedFormats = &OpticalFlow::Spec::supportedCostFormats;
            break;
        default:
            *pFormatCount = 0;
            return VK_SUCCESS;
        }

        const auto availableFormatCount = static_cast<uint32_t>(pSupportedFormats->size());

        // First call: return count
        if (pImageFormatProperties == nullptr) {
            *pFormatCount = availableFormatCount;
            return VK_SUCCESS;
        }

        // Second call: return formats
        const uint32_t capacity = *pFormatCount;
        const uint32_t numToWrite = std::min(capacity, availableFormatCount);

        auto it = pSupportedFormats->cbegin();
        for (uint32_t i = 0; i < numToWrite; ++i, ++it) {
            pImageFormatProperties[i].sType = VK_STRUCTURE_TYPE_DATA_GRAPH_OPTICAL_FLOW_IMAGE_FORMAT_PROPERTIES_ARM;
            pImageFormatProperties[i].pNext = nullptr;
            pImageFormatProperties[i].format = *it;
        }

        *pFormatCount = numToWrite;
        return (numToWrite < availableFormatCount) ? VK_INCOMPLETE : VK_SUCCESS;
    }

    /**************************************************************************
     * Graph layer
     **************************************************************************/

    static VkResult VKAPI_CALL vkCreateDataGraphPipelinesARM(VkDevice device, VkDeferredOperationKHR,
                                                             VkPipelineCache pipelineCache, uint32_t createInfoCount,
                                                             const VkDataGraphPipelineCreateInfoARM *createInfos,
                                                             const VkAllocationCallbacks *callbacks,
                                                             VkPipeline *pipelines) {
        std::fill_n(pipelines, createInfoCount, VK_NULL_HANDLE);
        try {
            return createDataGraphPipelines(device, pipelineCache, createInfoCount, createInfos, callbacks, pipelines);
        } catch (const std::bad_alloc &) {
            graphLog(Severity::Error) << "Graph pipeline creation ran out of host memory" << std::endl;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        } catch (const std::exception &error) {
            graphLog(Severity::Error) << "Graph pipeline creation failed: " << error.what() << std::endl;
            return VK_ERROR_UNKNOWN;
        } catch (...) {
            graphLog(Severity::Error) << "Graph pipeline creation failed with an unknown exception" << std::endl;
            return VK_ERROR_UNKNOWN;
        }
    }

    static VkResult createDataGraphPipelines(VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
                                             const VkDataGraphPipelineCreateInfoARM *createInfos,
                                             const VkAllocationCallbacks *callbacks, VkPipeline *pipelines) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        auto pipelineCacheHandle = getHandle(pipelineCache);

        for (uint32_t i = 0; i < createInfoCount; i++) {
            const auto &createInfo = createInfos[i];

            const auto *creationFeedbackInfo = findType<VkPipelineCreationFeedbackCreateInfo>(
                createInfo.pNext, VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
            std::chrono::time_point<std::chrono::high_resolution_clock> startTime;
            if (creationFeedbackInfo != nullptr) {
                startTime = std::chrono::high_resolution_clock::now();
            }

            const auto *dataGraphPipelineShaderModuleCreateInfo =
                findType<VkDataGraphPipelineShaderModuleCreateInfoARM>(
                    createInfo.pNext, VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SHADER_MODULE_CREATE_INFO_ARM);

            const auto *singleNodeCreateInfo = findType<VkDataGraphPipelineSingleNodeCreateInfoARM>(
                createInfo.pNext, VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SINGLE_NODE_CREATE_INFO_ARM);

            const VkDataGraphPipelineOpticalFlowCreateInfoARM *opticalFlowCreateInfo = nullptr;
            if (singleNodeCreateInfo != nullptr &&
                singleNodeCreateInfo->nodeType == VK_DATA_GRAPH_PIPELINE_NODE_TYPE_OPTICAL_FLOW_ARM) {
                opticalFlowCreateInfo = findType<VkDataGraphPipelineOpticalFlowCreateInfoARM>(
                    createInfo.pNext, VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_OPTICAL_FLOW_CREATE_INFO_ARM);
                if (opticalFlowCreateInfo == nullptr) {
                    graphLog(Severity::Error) << "Missing OF create info in single node create info" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
            }

            if (!dataGraphPipelineShaderModuleCreateInfo && !opticalFlowCreateInfo) {
                graphLog(Severity::Error) << "DataGraphPipelineCreateInfo Missing pNext struct" << std::endl;
                return VK_ERROR_UNKNOWN;
            }
            if (dataGraphPipelineShaderModuleCreateInfo && opticalFlowCreateInfo) {
                graphLog(Severity::Error) << "Multiple DataGraphPipelineCreateInfo pNext structs" << std::endl;
                return VK_ERROR_UNKNOWN;
            }

            const auto type = dataGraphPipelineShaderModuleCreateInfo != nullptr
                                  ? DataGraphPipelineARM::Type::GRAPH
                                  : DataGraphPipelineARM::Type::OPTICAL_FLOW;
            // Create pipeline handle
            auto pipeline = std::allocate_shared<DataGraphPipelineARM>(Allocator<GraphPipeline>{callbacks},
                                                                       deviceHandle, pipelineCacheHandle, type);
            auto *const pipelineHandle = reinterpret_cast<VkPipeline>(pipeline.get());
            graphLog(Severity::Info) << graphPipelineCreatedLog << std::endl;

            if (pipeline->isGraph()) {
                // Given by type check above, this should never be nullptr
                assert(dataGraphPipelineShaderModuleCreateInfo);
                auto &graphPipeline = pipeline->graphPipeline;
                // Copy tensor resources to pipeline
                for (uint32_t j = 0; j < createInfo.resourceInfoCount; j++) {
                    graphPipeline->makeDescriptorSetBinding(createInfo.pResourceInfos[j]);
                }

                // Constants
                for (uint32_t j = 0; j < dataGraphPipelineShaderModuleCreateInfo->constantCount; j++) {
                    const auto &constant = dataGraphPipelineShaderModuleCreateInfo->pConstants[j];
                    graphPipeline->makeConstTensor(constant);
                }
                const uint32_t *spirvCode = nullptr;
                size_t spirvSize = 0;
                if (dataGraphPipelineShaderModuleCreateInfo->module == VK_NULL_HANDLE) {
                    const auto *shaderModuleCreateInfo = findType<VkShaderModuleCreateInfo>(
                        createInfo.pNext, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
                    if (shaderModuleCreateInfo == nullptr) {
                        graphLog(Severity::Error) << "Missing both shader handle and shader create info" << std::endl;
                        return VK_ERROR_UNKNOWN;
                    }

                    spirvCode = shaderModuleCreateInfo->pCode;
                    spirvSize = shaderModuleCreateInfo->codeSize / sizeof(uint32_t);
                } else {
                    auto shaderModule = getHandle(deviceHandle, dataGraphPipelineShaderModuleCreateInfo->module);
                    if (!shaderModule) {
                        graphLog(Severity::Error) << "Shader module not recognized by Graph layer" << std::endl;
                        return VK_ERROR_FEATURE_NOT_PRESENT;
                    }
                    spirvCode = shaderModule->code.data();
                    spirvSize = shaderModule->code.size();
                }

                const auto instructionSetImports = spvtools::opt::analyzeGraphModule(spirvCode, spirvSize);

                // Create optimizer
                VkResult loweringFailure = VK_ERROR_UNKNOWN;
                spvtools::Optimizer optimizer{SPV_ENV_UNIVERSAL_1_6};
                optimizer.SetMessageConsumer(spirvMessageConsumer);

                // Register passes
                registerSpecConstantDefaultPasses(optimizer,
                                                  dataGraphPipelineShaderModuleCreateInfo->pSpecializationInfo);
                pipeline->isTosaGraph = instructionSetImports.tosa;
                if (instructionSetImports.tosa) {
                    pipeline->profilingPipelineKind = ProfilingPipelineKind::TOSA;
                } else if (instructionSetImports.motionEngine) {
                    pipeline->profilingPipelineKind = ProfilingPipelineKind::MOTION_ENGINE;
                } else {
                    pipeline->profilingPipelineKind = ProfilingPipelineKind::GRAPH_OP;
                }

                optimizer.RegisterPass(
                    spvtools::createGraphPass(*graphPipeline, instructionSetImports.extInstImports, loweringFailure));

                // Run passes
                spvtools::OptimizerOptions options;
                options.set_run_validator(false);
                std::vector<uint32_t> optimizedModule;
                if (!optimizer.Run(spirvCode, spirvSize, &optimizedModule, options)) {
                    graphLog(Severity::Error) << "Failed to run optimizer passes" << std::endl;
                    return loweringFailure;
                }

                // Create constants descriptor sets
                pipeline->makeConstantsDescriptorSets();
            } else if (pipeline->isOpticalFlow()) {
                assert(opticalFlowCreateInfo);
                graphLog(Severity::Debug) << "Creating Optical Flow pipeline" << std::endl;
                // Initialise OpticalFlow
                const auto &opticalFlowPipeline = pipeline->opticalFlowPipeline;
                OpticalFlow::Config config;
                config.useMvInput =
                    (opticalFlowCreateInfo->flags & VK_DATA_GRAPH_OPTICAL_FLOW_CREATE_ENABLE_HINT_BIT_ARM) != 0;
                config.outputCost =
                    (opticalFlowCreateInfo->flags & VK_DATA_GRAPH_OPTICAL_FLOW_CREATE_ENABLE_COST_BIT_ARM) != 0;
                config.maxSearchRange = 3;

                constexpr uint32_t supportedFlags = VK_DATA_GRAPH_OPTICAL_FLOW_CREATE_ENABLE_HINT_BIT_ARM |
                                                    VK_DATA_GRAPH_OPTICAL_FLOW_CREATE_ENABLE_COST_BIT_ARM;
                if (opticalFlowCreateInfo->flags & ~supportedFlags) {
                    graphLog(Severity::Error) << "Invalid OF flags" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }

                if (config.useMvInput && !OpticalFlow::Spec::hintSupported) {
                    graphLog(Severity::Error) << "OF hint is not supported by this implementation" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (config.outputCost && !OpticalFlow::Spec::costSupported) {
                    graphLog(Severity::Error) << "OF cost output is not supported by this implementation" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }

                switch (opticalFlowCreateInfo->outputGridSize) {
                case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_ARM:
                    config.levelOfLastEstimation = 0;
                    break;
                case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_2X2_BIT_ARM:
                    config.levelOfLastEstimation = 1;
                    break;
                case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_ARM:
                    config.levelOfLastEstimation = 2;
                    break;
                case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_8X8_BIT_ARM:
                    config.levelOfLastEstimation = 3;
                    break;
                default:
                    graphLog(Severity::Error) << "Invalid OF output grid size" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }

                if (config.useMvInput && opticalFlowCreateInfo->hintGridSize == 0) {
                    graphLog(Severity::Error) << "OF hint grid size cannot be zero when hint is enabled" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (opticalFlowCreateInfo->hintGridSize != 0 &&
                    opticalFlowCreateInfo->hintGridSize != opticalFlowCreateInfo->outputGridSize) {
                    graphLog(Severity::Error)
                        << "Output and hint grid sizes must match when hint grid size is set" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (opticalFlowCreateInfo->hintGridSize != 0) {
                    switch (opticalFlowCreateInfo->hintGridSize) {
                    case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_ARM:
                    case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_2X2_BIT_ARM:
                    case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_ARM:
                    case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_8X8_BIT_ARM:
                        break;
                    default:
                        graphLog(Severity::Error) << "Invalid OF hint grid size" << std::endl;
                        return VK_ERROR_UNKNOWN;
                    }
                }

                switch (opticalFlowCreateInfo->performanceLevel) {
                case VK_DATA_GRAPH_OPTICAL_FLOW_PERFORMANCE_LEVEL_SLOW_ARM:
                    config.performanceLevel = OpticalFlow::PerformanceLevel::SLOW;
                    break;
                case VK_DATA_GRAPH_OPTICAL_FLOW_PERFORMANCE_LEVEL_MEDIUM_ARM:
                    config.performanceLevel = OpticalFlow::PerformanceLevel::MEDIUM;
                    break;
                case VK_DATA_GRAPH_OPTICAL_FLOW_PERFORMANCE_LEVEL_FAST_ARM:
                    config.performanceLevel = OpticalFlow::PerformanceLevel::FAST;
                    break;
                case VK_DATA_GRAPH_OPTICAL_FLOW_PERFORMANCE_LEVEL_UNKNOWN_ARM:
                    config.performanceLevel = OpticalFlow::PerformanceLevel::UNKNOWN;
                    break;
                default:
                    graphLog(Severity::Error) << "Invalid OF performance level" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }

                config.imageFormat = opticalFlowCreateInfo->imageFormat;
                config.flowFormat = opticalFlowCreateInfo->flowVectorFormat;
                config.costFormat = opticalFlowCreateInfo->costFormat;

                config.width = opticalFlowCreateInfo->width;
                config.height = opticalFlowCreateInfo->height;

                const auto *opticalFlowNodeCreateInfo = singleNodeCreateInfo;
                if (opticalFlowNodeCreateInfo == nullptr ||
                    opticalFlowNodeCreateInfo->nodeType != VK_DATA_GRAPH_PIPELINE_NODE_TYPE_OPTICAL_FLOW_ARM) {
                    graphLog(Severity::Error) << "Missing OF single node create info" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (opticalFlowNodeCreateInfo->connectionCount == 0 ||
                    opticalFlowNodeCreateInfo->pConnections == nullptr) {
                    graphLog(Severity::Error) << "Missing OF connectivity map" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }

                const auto isFormatSupported = [](VkFormat format, const auto &supported) {
                    return supported.find(format) != supported.end();
                };
                if (!isFormatSupported(config.imageFormat, OpticalFlow::Spec::supportedImageFormats)) {
                    graphLog(Severity::Error) << "Invalid OF input/reference image format" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (!isFormatSupported(config.flowFormat, OpticalFlow::Spec::supportedFlowFormats)) {
                    graphLog(Severity::Error) << "Invalid OF flow vector format" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (config.outputCost &&
                    !isFormatSupported(config.costFormat, OpticalFlow::Spec::supportedCostFormats)) {
                    graphLog(Severity::Error) << "Invalid OF cost format" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (config.width < OpticalFlow::Spec::minWidth || config.width > OpticalFlow::Spec::maxWidth) {
                    graphLog(Severity::Error) << "Invalid OF width" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (config.height < OpticalFlow::Spec::minHeight || config.height > OpticalFlow::Spec::maxHeight) {
                    graphLog(Severity::Error) << "Invalid OF height" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }

                auto getLayout = [&createInfo](uint32_t binding, uint32_t set) -> std::optional<VkImageLayout> {
                    for (uint32_t i = 0; i < createInfo.resourceInfoCount; ++i) {
                        if (createInfo.pResourceInfos[i].descriptorSet == set &&
                            createInfo.pResourceInfos[i].binding == binding) {
                            const auto *const resourceInfoImageLayout =
                                findType<VkDataGraphPipelineResourceInfoImageLayoutARM>(
                                    createInfo.pResourceInfos[i].pNext,
                                    VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_IMAGE_LAYOUT_ARM);
                            if (resourceInfoImageLayout == nullptr) {
                                graphLog(Severity::Error)
                                    << "Missing pipeline resource image info layout struct" << std::endl;
                                return std::nullopt;
                            }
                            return resourceInfoImageLayout->layout;
                        }
                    }
                    graphLog(Severity::Error) << "Missing OF resource info for connection set/binding" << std::endl;
                    return std::nullopt;
                };

                bool hasInput = false;
                bool hasReference = false;
                bool hasHint = false;
                bool hasFlowVector = false;
                bool hasCost = false;
                std::set<VkDataGraphPipelineNodeConnectionTypeARM> seenConnectionTypes;
                std::set<std::pair<uint32_t, uint32_t>> seenSetBindingPairs;

                for (uint32_t connection = 0; connection < opticalFlowNodeCreateInfo->connectionCount; connection++) {
                    if (opticalFlowNodeCreateInfo->pConnections[connection].pNext != nullptr) {
                        graphLog(Severity::Error) << "OF connection pNext must be null" << std::endl;
                        return VK_ERROR_UNKNOWN;
                    }

                    const uint32_t set = opticalFlowNodeCreateInfo->pConnections[connection].set;
                    const uint32_t binding = opticalFlowNodeCreateInfo->pConnections[connection].binding;
                    const auto connectionType = opticalFlowNodeCreateInfo->pConnections[connection].connection;

                    if (!seenSetBindingPairs.insert({set, binding}).second) {
                        graphLog(Severity::Error) << "Duplicate OF set/binding in connectivity map" << std::endl;
                        return VK_ERROR_UNKNOWN;
                    }
                    if (!seenConnectionTypes.insert(connectionType).second) {
                        graphLog(Severity::Error) << "Duplicate OF connection type in connectivity map" << std::endl;
                        return VK_ERROR_UNKNOWN;
                    }

                    const auto layout = getLayout(binding, set);
                    if (!layout.has_value()) {
                        return VK_ERROR_UNKNOWN;
                    }

                    /* Create configuration */
                    OpticalFlow::Config::InputImage inputImage;
                    inputImage.binding = binding;
                    inputImage.set = set;
                    inputImage.layout = *layout;
                    switch (connectionType) {
                    case VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_REFERENCE_ARM:
                        /* Input Image storage */
                        hasReference = true;
                        config.srcSearch = inputImage;
                        break;
                    case VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_INPUT_ARM:
                        /* Input Template Image storage */
                        hasInput = true;
                        config.srcTemplate = inputImage;
                        break;
                    case VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_HINT_ARM:
                        /* Input Flow Input hint storage */
                        hasHint = true;
                        config.srcFlow = inputImage;
                        break;
                    case VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_FLOW_VECTOR_ARM:
                        /* Output Flow Image storage */
                        hasFlowVector = true;
                        config.dstFlow = inputImage;
                        break;
                    case VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_COST_ARM:
                        /* Output Cost Image storage */
                        hasCost = true;
                        config.dstCost = inputImage;
                        break;
                    default:
                        graphLog(Severity::Error) << "Invalid OF connection" << std::endl;
                        return VK_ERROR_UNKNOWN;
                    }
                }

                if (!hasInput || !hasReference || !hasFlowVector) {
                    graphLog(Severity::Error)
                        << "Missing required OF connections (input/reference/flow output)" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (config.useMvInput != hasHint) {
                    graphLog(Severity::Error) << "OF hint connection does not match hint create flag" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (config.outputCost != hasCost) {
                    graphLog(Severity::Error) << "OF cost connection does not match cost create flag" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }

                opticalFlowPipeline->init(config);
            }

            {
                scopedMutex l(globalMutex);
                deviceHandle->dataGraphPipelineMap[pipelineHandle] = pipeline;
                pipelines[i] = pipelineHandle;
            }

            if (creationFeedbackInfo != nullptr) {
                auto endTime = std::chrono::high_resolution_clock::now();
                creationFeedbackInfo->pPipelineCreationFeedback->flags |= VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
                creationFeedbackInfo->pPipelineCreationFeedback->duration = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(endTime - startTime).count());
            }
        }

        return VK_SUCCESS;
    }

    static void VKAPI_CALL vkGetPhysicalDeviceFeatures2KHR(VkPhysicalDevice physicalDevice,
                                                           VkPhysicalDeviceFeatures2 *pFeatures) {
        vkGetPhysicalDeviceFeatures2(physicalDevice, pFeatures);
    }

    static void VKAPI_CALL vkGetPhysicalDeviceFeatures2(VkPhysicalDevice physicalDevice,
                                                        VkPhysicalDeviceFeatures2 *pFeatures) {
        auto handle = VulkanLayerImpl::getHandle(physicalDevice);
        handle->loader->vkGetPhysicalDeviceFeatures2(physicalDevice, pFeatures);

        auto *pDataGraphFeatures = findTypeMutable<VkPhysicalDeviceDataGraphFeaturesARM>(
            pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM);
        if (pDataGraphFeatures) {
            VkPhysicalDeviceVulkan12Features native12{};
            native12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            VkPhysicalDeviceFeatures2 nativeFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &native12, {}};
            handle->loader->vkGetPhysicalDeviceFeatures2(physicalDevice, &nativeFeatures);
            pDataGraphFeatures->dataGraph = VK_TRUE;
            pDataGraphFeatures->dataGraphUpdateAfterBind = native12.descriptorBindingUniformBufferUpdateAfterBind;
            // The advertised graph operations include 8-bit arithmetic and storage.
            pDataGraphFeatures->dataGraphShaderModule = nativeFeatures.features.shaderInt64 &&
                                                        native12.bufferDeviceAddress && native12.shaderInt8 &&
                                                        native12.storageBuffer8BitAccess;
        }
        auto *pPipelineCreationCacheControlFeatures =
            findTypeMutable<VkPhysicalDevicePipelineCreationCacheControlFeatures>(
                pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES);
        // Pipeline caching is currently not supported
        if (pPipelineCreationCacheControlFeatures) {
            pPipelineCreationCacheControlFeatures->pipelineCreationCacheControl = VK_FALSE;
        }

        auto *pDataGraphOpticalFlowFeatures = findTypeMutable<VkPhysicalDeviceDataGraphOpticalFlowFeaturesARM>(
            pFeatures->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_OPTICAL_FLOW_FEATURES_ARM);
        if (pDataGraphOpticalFlowFeatures) {
            pDataGraphOpticalFlowFeatures->dataGraphOpticalFlow = VK_TRUE;
        }
    }

    static VkResult VKAPI_CALL vkCreateDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *createInfo,
                                              const VkAllocationCallbacks *allocator, VkDevice *device) {
        std::vector<const char *> deviceExtensions{createInfo->ppEnabledExtensionNames,
                                                   createInfo->ppEnabledExtensionNames +
                                                       createInfo->enabledExtensionCount};
        const auto hasExtension = [&](const char *name) {
            return std::any_of(deviceExtensions.begin(), deviceExtensions.end(),
                               [name](const char *extension) { return std::strcmp(extension, name) == 0; });
        };
        // Push descriptors are an implementation dependency of optical flow only.
        if (hasExtension(VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME) &&
            !hasExtension(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME)) {
            deviceExtensions.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
        }

        auto originCreateInfoChain = dumpVkStructureList(createInfo);

        VkDeviceCreateInfo newCreateInfo{*createInfo};
        newCreateInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
        newCreateInfo.ppEnabledExtensionNames = deviceExtensions.data();
        findAndRemoveType<VkPhysicalDeviceDataGraphFeaturesARM>(
            &newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM);
        findAndRemoveType<VkPhysicalDeviceDataGraphOpticalFlowFeaturesARM>(
            &newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_OPTICAL_FLOW_FEATURES_ARM);

        auto result = VulkanLayerImpl::vkCreateDevice(physicalDevice, &newCreateInfo, allocator, device);

        loadVkStructureList(const_cast<VkDeviceCreateInfo *>(createInfo), originCreateInfoChain);
        return result;
    }

    static void VKAPI_CALL vkDestroyPipeline(VkDevice device, VkPipeline pipeline,
                                             const VkAllocationCallbacks *allocator) {
        auto handle = VulkanLayerImpl::getHandle(device);
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        auto pipelineImpl = getHandle(deviceHandle, pipeline);

        if (!pipelineImpl) {
            handle->loader->vkDestroyPipeline(device, pipeline, allocator);
            return;
        }

        {
            scopedMutex l(globalMutex);
            deviceHandle->dataGraphPipelineMap.erase(pipeline);
        }
    }

    static VkResult VKAPI_CALL vkCreateDataGraphPipelineSessionARM(
        VkDevice device, const VkDataGraphPipelineSessionCreateInfoARM *createInfo,
        const VkAllocationCallbacks *callbacks, VkDataGraphPipelineSessionARM *session) {
        if (!createInfo || !session) {
            return VK_ERROR_UNKNOWN;
        }
        *session = VK_NULL_HANDLE;

        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        auto pipelineImpl = getHandle(deviceHandle, createInfo->dataGraphPipeline);
        if (!pipelineImpl) {
            return VK_ERROR_UNKNOWN;
        }

        constexpr VkDataGraphPipelineSessionCreateFlagsARM supportedSessionCreateFlags =
            VK_DATA_GRAPH_PIPELINE_SESSION_CREATE_OPTICAL_FLOW_CACHE_BIT_ARM;
        if ((createInfo->flags & ~supportedSessionCreateFlags) != 0) {
            graphLog(Severity::Error) << "Unsupported data graph session create flags" << std::endl;
            return VK_ERROR_UNKNOWN;
        }
        if (pipelineImpl->isGraph() &&
            (createInfo->flags & VK_DATA_GRAPH_PIPELINE_SESSION_CREATE_OPTICAL_FLOW_CACHE_BIT_ARM) != 0) {
            graphLog(Severity::Error) << "OF cache create flag is invalid for non-OF pipelines" << std::endl;
            return VK_ERROR_UNKNOWN;
        }
        try {
            *session = reinterpret_cast<VkDataGraphPipelineSessionARM>(
                allocateObject<DataGraphPipelineSessionARM>(callbacks, deviceHandle, pipelineImpl, createInfo->flags));
        } catch (const std::bad_alloc &) {
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        } catch (const std::exception &error) {
            graphLog(Severity::Error) << "Graph pipeline session creation failed: " << error.what() << std::endl;
            return VK_ERROR_UNKNOWN;
        } catch (...) {
            graphLog(Severity::Error) << "Graph pipeline session creation failed with an unknown exception"
                                      << std::endl;
            return VK_ERROR_UNKNOWN;
        }

        return VK_SUCCESS;
    }

    static VkResult VKAPI_CALL vkGetDataGraphPipelineSessionBindPointRequirementsARM(
        VkDevice, const VkDataGraphPipelineSessionBindPointRequirementsInfoARM *info,
        uint32_t *bindPointRequirementCount, VkDataGraphPipelineSessionBindPointRequirementARM *bindPointRequirements) {
        const auto *const session = reinterpret_cast<DataGraphPipelineSessionARM *>(info->session);

        const auto needsTransient = session->needsTransientRequirements();
        const auto needsOpticalFlowCache = session->needsOpticalFlowCacheRequirements();

        uint32_t requiredCount = 0;
        if (needsTransient) {
            ++requiredCount;
        }
        if (needsOpticalFlowCache) {
            ++requiredCount;
        }

        if (bindPointRequirements == nullptr) {
            *bindPointRequirementCount = requiredCount;
            return VK_SUCCESS;
        }

        const auto capacity = *bindPointRequirementCount;
        uint32_t written = 0;

        auto writeRequirement = [&](VkDataGraphPipelineSessionBindPointARM bindPoint) {
            if (written < capacity) {
                bindPointRequirements[written] = VkDataGraphPipelineSessionBindPointRequirementARM{
                    VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENT_ARM,
                    nullptr,
                    bindPoint,
                    VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TYPE_MEMORY_ARM,
                    1,
                };
            }
            ++written;
        };

        if (needsTransient) {
            writeRequirement(VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TRANSIENT_ARM);
        }

        if (needsOpticalFlowCache) {
            writeRequirement(VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_OPTICAL_FLOW_CACHE_ARM);
        }

        *bindPointRequirementCount = written;

        return (capacity < requiredCount) ? VK_INCOMPLETE : VK_SUCCESS;
    }

    static void VKAPI_CALL vkGetDataGraphPipelineSessionMemoryRequirementsARM(
        VkDevice, const VkDataGraphPipelineSessionMemoryRequirementsInfoARM *info,
        VkMemoryRequirements2 *requirements) {
        const auto *const session = reinterpret_cast<DataGraphPipelineSessionARM *>(info->session);

        // Calculate how much memory pipelines hidden layers require
        requirements->memoryRequirements = session->getGraphPipelineMemoryRequirements(info->bindPoint);
    }

    static VkResult VKAPI_CALL vkBindDataGraphPipelineSessionMemoryARM(
        VkDevice, uint32_t bindInfoCount, const VkBindDataGraphPipelineSessionMemoryInfoARM *bindInfos) {
        // Bind session memory to hidden layers
        for (uint32_t i = 0; i < bindInfoCount; i++) {
            auto *const session = reinterpret_cast<DataGraphPipelineSessionARM *>(bindInfos[i].session);
            switch (bindInfos[i].bindPoint) {
            case VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TRANSIENT_ARM: {
                session->bindTransientMemory(bindInfos[i].memory, bindInfos[i].memoryOffset);
                break;
            }
            case VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_OPTICAL_FLOW_CACHE_ARM: {
                if (!session->pipeline->isOpticalFlow()) {
                    graphLog(Severity::Error) << "Invalid bind point for pipeline type" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                if (!session->hasOpticalFlowCache()) {
                    graphLog(Severity::Error) << "OF cache bind point requires session create cache flag" << std::endl;
                    return VK_ERROR_UNKNOWN;
                }
                session->bindOpticalFlowCacheMemory(bindInfos[i].memory, bindInfos[i].memoryOffset);
                break;
            }
            default:
                return VK_ERROR_UNKNOWN;
            }
        }

        return VK_SUCCESS;
    }

    static void VKAPI_CALL vkDestroyDataGraphPipelineSessionARM(VkDevice, VkDataGraphPipelineSessionARM session,
                                                                const VkAllocationCallbacks *callbacks) {
        destroyObject(callbacks, reinterpret_cast<DataGraphPipelineSessionARM *>(session));
    }

    static VkResult writeTextProperty(VkDataGraphPipelinePropertyQueryResultARM &property, std::string_view data) {
        property.isText = VK_TRUE;
        const auto requiredSize = data.size() + 1;
        if (property.pData == nullptr) {
            property.dataSize = requiredSize;
            return VK_SUCCESS;
        }

        const auto bytesToWrite = std::min(property.dataSize, requiredSize);
        auto *output = static_cast<char *>(property.pData);
        if (bytesToWrite == requiredSize) { // property.dataSize >= data.size() + 1
            if (!data.empty()) {
                std::memcpy(output, data.data(), data.size());
            }
            output[data.size()] = '\0';
        } else if (bytesToWrite > 0) { // property.dataSize < data.size() + 1
            std::memcpy(output, data.data(), bytesToWrite);
        }

        property.dataSize = bytesToWrite;
        return (bytesToWrite < requiredSize) ? VK_INCOMPLETE : VK_SUCCESS;
    }

    static VkResult VKAPI_CALL vkGetDataGraphPipelineAvailablePropertiesARM(
        VkDevice device, const VkDataGraphPipelineInfoARM *pPipelineInfo, uint32_t *pPropertiesCount,
        VkDataGraphPipelinePropertyARM *pProperties) {
        if (pPropertiesCount == nullptr) {
            return VK_ERROR_UNKNOWN;
        }

        const auto deviceHandle = VulkanLayerImpl::getHandle(device);
        if (pPipelineInfo != nullptr && pPipelineInfo->dataGraphPipeline != VK_NULL_HANDLE) {
            if (!getHandle(deviceHandle, pPipelineInfo->dataGraphPipeline)) {
                return VK_ERROR_UNKNOWN;
            }
        }
        const auto dataGraphPipelinePropertiesSize = deviceHandle->profiler != nullptr
                                                         ? dataGraphPipelineProperties.size()
                                                         : dataGraphPipelineProperties.size() - 1;
        if (!pProperties) {
            *pPropertiesCount = static_cast<uint32_t>(dataGraphPipelinePropertiesSize);
            return VK_SUCCESS;
        }

        const auto capacity = *pPropertiesCount;
        const auto writeCount = std::min<size_t>(capacity, dataGraphPipelinePropertiesSize);
        for (size_t i = 0; i < writeCount; ++i) {
            pProperties[i] = dataGraphPipelineProperties[i];
        }

        *pPropertiesCount = static_cast<uint32_t>(writeCount);
        return (capacity < dataGraphPipelinePropertiesSize) ? VK_INCOMPLETE : VK_SUCCESS;
    }

    static VkResult VKAPI_CALL vkGetDataGraphPipelinePropertiesARM(
        VkDevice device, const VkDataGraphPipelineInfoARM *pPipelineInfo, uint32_t propertiesCount,
        VkDataGraphPipelinePropertyQueryResultARM *pProperties) {
        if (propertiesCount == 0) {
            return VK_SUCCESS;
        }
        if (pProperties == nullptr) {
            return VK_ERROR_UNKNOWN;
        }

        const auto deviceHandle = VulkanLayerImpl::getHandle(device);
        std::shared_ptr<DataGraphPipelineARM> pipeline;
        if (pPipelineInfo != nullptr && pPipelineInfo->dataGraphPipeline != VK_NULL_HANDLE) {
            pipeline = getHandle(deviceHandle, pPipelineInfo->dataGraphPipeline);
            if (!pipeline) {
                return VK_ERROR_UNKNOWN;
            }
        }
        VkResult result = VK_SUCCESS;
        for (uint32_t i = 0; i < propertiesCount; ++i) {
            VkResult propertyResult = VK_SUCCESS;

            if (pProperties[i].property == graphProfilingProperty) {
                if (!pipeline || !deviceHandle->profiler) {
                    return VK_ERROR_UNKNOWN;
                }
                propertyResult = writeTextProperty(
                    pProperties[i], deviceHandle->profiler->getPipelineJson(pPipelineInfo->dataGraphPipeline));
            } else {
                switch (pProperties[i].property) {
                case VK_DATA_GRAPH_PIPELINE_PROPERTY_CREATION_LOG_ARM:
                    propertyResult = writeTextProperty(pProperties[i], graphPipelineCreatedLog);
                    break;
                default:
                    return VK_ERROR_UNKNOWN;
                }
            }

            if (propertyResult != VK_SUCCESS) {
                result = propertyResult;
            }
        }
        return result;
    }

    static void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyDataGraphProcessingEnginePropertiesARM(
        VkPhysicalDevice /*physicalDevice*/,
        const VkPhysicalDeviceQueueFamilyDataGraphProcessingEngineInfoARM
            * /*pQueueFamilyDataGraphProcessingEngineInfo*/,
        VkQueueFamilyDataGraphProcessingEnginePropertiesARM * /*pQueueFamilyDataGraphProcessingEngineProperties*/) {
        // No properties available
    }

    static VkResult VKAPI_CALL vkGetPhysicalDeviceQueueFamilyDataGraphEngineOperationPropertiesARM(
        VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex,
        const VkQueueFamilyDataGraphPropertiesARM *pQueueFamilyDataGraphProperties, VkBaseOutStructure *pProperties) {
        auto handle = VulkanLayerImpl::getHandle(physicalDevice);
        uint32_t familyCount = 0;
        handle->loader->vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, nullptr);
        if (queueFamilyIndex >= familyCount || pQueueFamilyDataGraphProperties == nullptr || pProperties == nullptr) {
            return VK_ERROR_UNKNOWN;
        }

        if ((pQueueFamilyDataGraphProperties->operation.operationType ==
             VK_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_TYPE_OPTICAL_FLOW_ARM) &&
            (pProperties->sType == VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_OPTICAL_FLOW_PROPERTIES_ARM)) {
            auto *opticalFlowProps = reinterpret_cast<VkQueueFamilyDataGraphOpticalFlowPropertiesARM *>(pProperties);

            VkDataGraphOpticalFlowGridSizeFlagsARM gridSizes = 0;
            for (size_t lvl : OpticalFlow::Spec::supportedLevelOfLastEstimation) {
                gridSizes = static_cast<VkDataGraphOpticalFlowGridSizeFlagsARM>(gridSizes | (1u << lvl));
            }
            opticalFlowProps->supportedOutputGridSizes = gridSizes;
            opticalFlowProps->supportedHintGridSizes = gridSizes;
            opticalFlowProps->hintSupported = OpticalFlow::Spec::hintSupported;
            opticalFlowProps->costSupported = OpticalFlow::Spec::costSupported;
            opticalFlowProps->minWidth = OpticalFlow::Spec::minWidth;
            opticalFlowProps->minHeight = OpticalFlow::Spec::minHeight;
            opticalFlowProps->maxWidth = OpticalFlow::Spec::maxWidth;
            opticalFlowProps->maxHeight = OpticalFlow::Spec::maxHeight;

            return VK_SUCCESS;
        }

        if (pQueueFamilyDataGraphProperties->engine.type !=
                VK_PHYSICAL_DEVICE_DATA_GRAPH_PROCESSING_ENGINE_TYPE_DEFAULT_ARM ||
            pQueueFamilyDataGraphProperties->operation.operationType !=
                VK_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_TYPE_SPIRV_EXTENDED_INSTRUCTION_SET_ARM) {
            return VK_ERROR_UNKNOWN;
        }

        auto *tosaProperties = findTypeMutable<VkQueueFamilyDataGraphTOSAPropertiesARM>(
            pProperties, VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_TOSA_PROPERTIES_ARM);
        if (tosaProperties == nullptr) {
            return VK_SUCCESS;
        }

        const static VkDataGraphTOSANameQualityARM profile = {"Emulation Layer",
                                                              VK_DATA_GRAPH_TOSA_QUALITY_CONFORMANT_ARM};

        tosaProperties->profileCount = 1;
        tosaProperties->pProfiles = &profile;
        tosaProperties->extensionCount = 0;
        tosaProperties->pExtensions = nullptr;
        tosaProperties->level = VK_DATA_GRAPH_TOSA_LEVEL_8K_ARM;

        return VK_SUCCESS;
    }

    static VkResult VKAPI_CALL vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM(
        VkPhysicalDevice physicalDevice, uint32_t queueFamilyIndex, uint32_t *pQueueFamilyDataGraphPropertyCount,
        VkQueueFamilyDataGraphPropertiesARM *pQueueFamilyDataGraphProperties) {
        auto handle = VulkanLayerImpl::getHandle(physicalDevice);
        uint32_t familyCount = 0;
        handle->loader->vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, nullptr);
        if (queueFamilyIndex >= familyCount) {
            return VK_ERROR_UNKNOWN;
        }

        constexpr uint32_t propertyCount = 2;

        if (pQueueFamilyDataGraphProperties == nullptr) {
            *pQueueFamilyDataGraphPropertyCount = propertyCount;
            return VK_SUCCESS;
        }

        const auto capacity = *pQueueFamilyDataGraphPropertyCount;
        const uint32_t toWrite = std::min(capacity, propertyCount);

        const VkPhysicalDeviceDataGraphProcessingEngineARM processingEngine = {
            VK_PHYSICAL_DEVICE_DATA_GRAPH_PROCESSING_ENGINE_TYPE_DEFAULT_ARM,
            VK_FALSE,
        };

        const VkPhysicalDeviceDataGraphOperationSupportARM operationSupportTOSA = {
            VK_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_TYPE_SPIRV_EXTENDED_INSTRUCTION_SET_ARM,
            "TOSA.001000.1",
            {},
        };

        const VkPhysicalDeviceDataGraphOperationSupportARM operationSupportOF = {
            VK_PHYSICAL_DEVICE_DATA_GRAPH_OPERATION_TYPE_OPTICAL_FLOW_ARM,
            "OpticalFlow",
            {},
        };

        const VkQueueFamilyDataGraphPropertiesARM availableProperties[propertyCount] = {
            {
                VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_PROPERTIES_ARM,
                nullptr,
                processingEngine,
                operationSupportTOSA,
            },
            {
                VK_STRUCTURE_TYPE_QUEUE_FAMILY_DATA_GRAPH_PROPERTIES_ARM,
                nullptr,
                processingEngine,
                operationSupportOF,
            },
        };

        for (uint32_t i = 0; i < toWrite; ++i) {
            pQueueFamilyDataGraphProperties[i] = availableProperties[i];
        }
        *pQueueFamilyDataGraphPropertyCount = toWrite;

        return (toWrite < propertyCount) ? VK_INCOMPLETE : VK_SUCCESS;
    }

    /**************************************************************************
     * DescriptorSet
     **************************************************************************/

    static VkResult VKAPI_CALL vkAllocateDescriptorSets(VkDevice device,
                                                        const VkDescriptorSetAllocateInfo *allocateInfo,
                                                        VkDescriptorSet *descriptorSets) {
        const auto deviceHandle = VulkanLayerImpl::getHandle(device);
        return allocateGraphDescriptorSets(
            deviceHandle->descriptorSetMap, globalMutex, allocateInfo, descriptorSets,
            [](VkDescriptorSetLayout layout) {
                return std::make_shared<DataGraphDescriptorSet>(VulkanLayerImpl::getHandle(layout));
            },
            [&](const VkDescriptorSetAllocateInfo *info, VkDescriptorSet *sets) {
                return deviceHandle->loader->vkAllocateDescriptorSets(device, info, sets);
            });
    }

    static VkResult VKAPI_CALL vkFreeDescriptorSets(VkDevice device, VkDescriptorPool descriptorPool,
                                                    uint32_t descriptorSetCount,
                                                    const VkDescriptorSet *descriptorSets) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        auto res =
            deviceHandle->loader->vkFreeDescriptorSets(device, descriptorPool, descriptorSetCount, descriptorSets);

        while (descriptorSetCount-- > 0) {
            scopedMutex l(globalMutex);
            deviceHandle->descriptorSetMap.erase(descriptorSets[descriptorSetCount]);
        }

        return res;
    }

    static void updateDescriptorSet(const std::shared_ptr<GraphDevice> &deviceHandle,
                                    const std::vector<VkTensorViewARM> &tensorViews, const uint32_t arrayIndex,
                                    const std::shared_ptr<GraphPipeline> &graphPipeline, const uint32_t set,
                                    const uint32_t binding, const ComputeDescriptorSetMap &computeDescriptorSetMap) {
        const auto tensorView = getHandle(deviceHandle, tensorViews[arrayIndex]);

        // Get tensor descriptor associated with this set, binding and array index
        const auto tensorDescriptor = graphPipeline->getTensor(set, binding, arrayIndex);

        // Find and update all descriptor sets with matching tensor descriptor
        for ([[maybe_unused]] const auto &[_, descSet] : computeDescriptorSetMap) {
            // Store tensor and tensor view and update descriptor set
            (void)descSet->updateDescriptorSet(tensorDescriptor, tensorView->info.tensor, tensorViews[arrayIndex]);
        }
    }

    static void VKAPI_CALL vkUpdateDescriptorSets(VkDevice device, uint32_t descriptorWriteCount,
                                                  const VkWriteDescriptorSet *descriptorWrites,
                                                  uint32_t descriptorCopyCount,
                                                  const VkCopyDescriptorSet *descriptorCopies) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        deviceHandle->loader->vkUpdateDescriptorSets(device, descriptorWriteCount, descriptorWrites,
                                                     descriptorCopyCount, descriptorCopies);

        for (uint32_t i = 0; i < descriptorWriteCount; i++) {
            const auto &vkWriteDescriptorSet = descriptorWrites[i];
            const auto descriptorSet = getHandle(deviceHandle, vkWriteDescriptorSet.dstSet);
            descriptorSet->update(vkWriteDescriptorSet);

            for (const auto &[pipelineSet, computeDescriptorSetMap] : descriptorSet->externalDescriptorSets) {
                const auto &[vkPipeline, set] = pipelineSet;

                std::shared_ptr<DataGraphPipelineARM> dataGraphPipelineArm;
                {
                    scopedMutex l(globalMutex);
                    const auto it = deviceHandle->dataGraphPipelineMap.find(vkPipeline);
                    if (it == deviceHandle->dataGraphPipelineMap.end()) {
                        continue; // To avoid adding nullptr
                    }
                    dataGraphPipelineArm = it->second;
                }

                const auto binding = vkWriteDescriptorSet.dstBinding;
                const auto arrayIndex = vkWriteDescriptorSet.dstArrayElement;

                updateDescriptorSet(deviceHandle, descriptorSet->tensorViews[binding], arrayIndex,
                                    dataGraphPipelineArm->graphPipeline, set, binding, computeDescriptorSetMap);
            }
        }
    }

    /**************************************************************************
     * Command buffer
     **************************************************************************/

    static void VKAPI_CALL vkCmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                                             VkPipeline pipeline) {
        auto handle = VulkanLayerImpl::getHandle(commandBuffer);

        if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM) {
            handle->loader->vkCmdBindPipeline(commandBuffer, pipelineBindPoint, pipeline);
            return;
        }
    }

    static void VKAPI_CALL vkCmdBindDescriptorSets(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                                                   VkPipelineLayout layout, uint32_t firstSet,
                                                   uint32_t descriptorSetCount, const VkDescriptorSet *descriptorSets,
                                                   uint32_t dynamicOffsetCount, const uint32_t *dynamicOffsets) {
        auto handle = VulkanLayerImpl::getHandle(commandBuffer);

        if (pipelineBindPoint != VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM) {
            handle->loader->vkCmdBindDescriptorSets(commandBuffer, pipelineBindPoint, layout, firstSet,
                                                    descriptorSetCount, descriptorSets, dynamicOffsetCount,
                                                    dynamicOffsets);
            return;
        }

        // Clear descriptor set map if pipeline layout changes
        if (handle->pipelineLayout != layout) {
            handle->descriptorSets.clear();
        }

        // Remember current pipeline layout
        handle->pipelineLayout = layout;

        // Graph pipeline
        for (uint32_t i = 0; i < descriptorSetCount; i++) {
            auto set = firstSet + i;

            // Store reference to descriptor set
            handle->descriptorSets[set] = descriptorSets[i];
        }
    }

    static VkResult VKAPI_CALL vkBeginCommandBuffer(VkCommandBuffer commandBuffer,
                                                    const VkCommandBufferBeginInfo *pBeginInfo) {
        auto handle = VulkanLayerImpl::getHandle(commandBuffer);
        auto deviceHandle = VulkanLayerImpl::getHandle(handle->device->device);
        if (deviceHandle->profiler) {
            deviceHandle->profiler->clearCommandBuffer(commandBuffer);
        }
        return handle->loader->vkBeginCommandBuffer(commandBuffer, pBeginInfo);
    }

    static VkResult VKAPI_CALL vkResetCommandBuffer(VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
        auto handle = VulkanLayerImpl::getHandle(commandBuffer);
        auto deviceHandle = VulkanLayerImpl::getHandle(handle->device->device);
        if (deviceHandle->profiler) {
            deviceHandle->profiler->clearCommandBuffer(commandBuffer);
        }
        return handle->loader->vkResetCommandBuffer(commandBuffer, flags);
    }

    static void VKAPI_CALL vkFreeCommandBuffers(VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount,
                                                const VkCommandBuffer *commandBuffers) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        if (deviceHandle->profiler) {
            for (uint32_t i = 0; i < commandBufferCount; ++i) {
                deviceHandle->profiler->clearCommandBuffer(commandBuffers[i]);
            }
        }
        VulkanLayerImpl::vkFreeCommandBuffers(device, commandPool, commandBufferCount, commandBuffers);
    }

    static void VKAPI_CALL vkDestroyCommandPool(VkDevice device, VkCommandPool commandPool,
                                                const VkAllocationCallbacks *allocator) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        if (deviceHandle->profiler) {
            std::vector<VkCommandBuffer> commandBuffers;
            {
                scopedMutex l(globalMutex);
                for (const auto &[commandBuffer, commandBufferHandle] : commandBufferMap) {
                    if (commandBufferHandle->device == deviceHandle &&
                        commandBufferHandle->commandPool == commandPool) {
                        commandBuffers.push_back(commandBuffer);
                    }
                }
            }
            for (auto *const commandBuffer : commandBuffers) {
                deviceHandle->profiler->clearCommandBuffer(commandBuffer);
            }
        }
        VulkanLayerImpl::vkDestroyCommandPool(device, commandPool, allocator);
    }

    static void VKAPI_CALL vkCmdExecuteCommands(VkCommandBuffer commandBuffer, uint32_t commandBufferCount,
                                                const VkCommandBuffer *pCommandBuffers) {
        auto handle = VulkanLayerImpl::getHandle(commandBuffer);
        auto deviceHandle = VulkanLayerImpl::getHandle(handle->device->device);
        if (deviceHandle->profiler) {
            deviceHandle->profiler->registerExecuteCommands(commandBuffer, commandBufferCount, pCommandBuffers);
        }
        handle->loader->vkCmdExecuteCommands(commandBuffer, commandBufferCount, pCommandBuffers);
    }

    static void VKAPI_CALL vkCmdDispatchDataGraphARM(VkCommandBuffer commandBuffer,
                                                     VkDataGraphPipelineSessionARM _session,
                                                     const VkDataGraphPipelineDispatchInfoARM *pInfo) {
        auto handle = VulkanLayerImpl::getHandle(commandBuffer);
        const auto *session = reinterpret_cast<DataGraphPipelineSessionARM *>(_session);
        const auto &pipeline = session->pipeline;
        auto *vkPipeline = reinterpret_cast<VkPipeline>(pipeline.get());
        auto deviceHandle = VulkanLayerImpl::getHandle(handle->device->device);

        if (pipeline->isGraph()) {
            const auto &graphPipeline = pipeline->graphPipeline;
            /*
             * Merge descriptor sets, they can have three different origins:
             * - Constants owned by the pipeline
             * - Session ram owned by the session
             * - External owned by the application
             */
            ComputeDescriptorSetMap allDescriptorSetMap;

            for (const auto &[set, vkDescriptorSet] : handle->descriptorSets) {
                auto descriptorSet = getHandle(deviceHandle, vkDescriptorSet);

                auto &externalDescriptorSets = descriptorSet->externalDescriptorSets;
                if (externalDescriptorSets.find({vkPipeline, set}) == externalDescriptorSets.end()) {
                    /*
                     * A resource bound to the graph with {set, binding} can be used by multiple compute jobs,
                     * with different {set, binding}.
                     *
                     * The list of compute jobs is first known when the pipeline is dispatched. A DescriptorSet is bound
                     * to a PipelineLayout, which is why the compute DescriptorSets must be created here.
                     *
                     *               <- Defined by the PipelineLayout ->
                     * +----------+    +----------+     +------------+
                     * | GRAPH    |    | COMPUTE1 |     | COMPUTE<n> |
                     * +----------+    +----------+     +------------+
                     * | set      | => | set1     | ... | set<n>     |
                     * | binding  |    | binding1 |     | binding<n> |
                     * | resource |    | resource |     | resource   |
                     * +----------+    +----------+     +------------+
                     */

                    // Create compute descriptor sets
                    auto descriptorSetMapTemp = graphPipeline->makeExternalDescriptorSets(set);
                    auto &computeDescriptorSetMap = externalDescriptorSets[{vkPipeline, set}];
                    computeDescriptorSetMap.merge(descriptorSetMapTemp);

                    for (const auto &[binding, tensorViews] : descriptorSet->tensorViews) {
                        for (uint32_t arrayIndex = 0; arrayIndex < tensorViews.size(); arrayIndex++) {
                            if (tensorViews[arrayIndex] == nullptr) {
                                continue;
                            }
                            updateDescriptorSet(deviceHandle, tensorViews, arrayIndex, graphPipeline, set, binding,
                                                computeDescriptorSetMap);
                        }
                    }
                } // end if no entry

                auto &externals = descriptorSet->externalDescriptorSets.at({vkPipeline, set});
                allDescriptorSetMap.insert(externals.begin(), externals.end());
            }

            allDescriptorSetMap.insert(pipeline->constantsDescriptorSets.begin(),
                                       pipeline->constantsDescriptorSets.end());
            allDescriptorSetMap.insert(session->sessionRamDescriptorSets.begin(),
                                       session->sessionRamDescriptorSets.end());

            if (deviceHandle->profiler) {
                const auto dispatchDecorator = deviceHandle->profiler->makeDispatchDecorator(
                    vkPipeline, commandBuffer, handle->queueFamilyIndex,
                    static_cast<uint32_t>(graphPipeline->getPipelines().size()), pipeline->profilingPipelineKind);
                graphPipeline->cmdBindAndDispatch(commandBuffer, allDescriptorSetMap, dispatchDecorator);
            } else {
                graphPipeline->cmdBindAndDispatch(commandBuffer, allDescriptorSetMap);
            }
        } else if (pipeline->isOpticalFlow()) {
            const auto &opticalFlowSession = session->opticalFlowSession;

            VkDataGraphOpticalFlowExecuteFlagsARM opticalFlowFlags = 0;
            uint32_t meanFlowL1NormHint = 0;
            if (pInfo != nullptr) {
                const auto *opticalFlowDispatchInfo = findType<VkDataGraphPipelineOpticalFlowDispatchInfoARM>(
                    pInfo, VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_OPTICAL_FLOW_DISPATCH_INFO_ARM);
                if (opticalFlowDispatchInfo) {
                    opticalFlowFlags = opticalFlowDispatchInfo->flags;
                    meanFlowL1NormHint = opticalFlowDispatchInfo->meanFlowL1NormHint;
                }
            }

            constexpr VkDataGraphOpticalFlowExecuteFlagsARM cacheDependentExecuteFlags =
                VK_DATA_GRAPH_OPTICAL_FLOW_EXECUTE_INPUT_UNCHANGED_BIT_ARM |
                VK_DATA_GRAPH_OPTICAL_FLOW_EXECUTE_REFERENCE_UNCHANGED_BIT_ARM |
                VK_DATA_GRAPH_OPTICAL_FLOW_EXECUTE_INPUT_IS_PREVIOUS_REFERENCE_BIT_ARM |
                VK_DATA_GRAPH_OPTICAL_FLOW_EXECUTE_REFERENCE_IS_PREVIOUS_INPUT_BIT_ARM;
            constexpr VkDataGraphOpticalFlowExecuteFlagsARM supportedExecuteFlags =
                VK_DATA_GRAPH_OPTICAL_FLOW_EXECUTE_DISABLE_TEMPORAL_HINTS_BIT_ARM | cacheDependentExecuteFlags;

            if (opticalFlowFlags & ~supportedExecuteFlags) {
                graphLog(Severity::Error) << "Unsupported OF execute flags" << std::endl;
                return;
            }
            if (!session->transientMemoryBound) {
                graphLog(Severity::Error) << "OF session transient memory is not bound" << std::endl;
                return;
            }
            if ((opticalFlowFlags & cacheDependentExecuteFlags) && !session->hasOpticalFlowCache()) {
                graphLog(Severity::Error) << "OF execute flags require session create OF cache flag" << std::endl;
                return;
            }
            if ((opticalFlowFlags & cacheDependentExecuteFlags) && !session->opticalFlowCacheMemoryBound) {
                graphLog(Severity::Error) << "OF execute flags require OF cache memory to be bound" << std::endl;
                return;
            }

            OpticalFlowDescriptorMap descriptorMap;
            for (const auto &[set, vkDescriptorSet] : handle->descriptorSets) {
                auto descriptorSet = getHandle(deviceHandle, vkDescriptorSet);
                for (const auto &[binding, imageViews] : descriptorSet->imageViews) {
                    for (uint32_t arrayIndex = 0; arrayIndex < imageViews.size(); arrayIndex++) {
                        if (imageViews[arrayIndex] == VK_NULL_HANDLE) {
                            continue;
                        }
                        descriptorMap[{set, binding, arrayIndex}] = {vkDescriptorSet, imageViews[arrayIndex]};
                    }
                }
            }
            opticalFlowSession->updateDescriptorSets(descriptorMap);
            if (deviceHandle->profiler) {
                const auto dispatchDecorator = deviceHandle->profiler->makeOpticalFlowDispatchDecorator(
                    vkPipeline, commandBuffer, handle->queueFamilyIndex,
                    opticalFlowSession->getMaxDispatchPipelineCount());
                opticalFlowSession->cmdBindAndDispatch(commandBuffer, opticalFlowFlags, meanFlowL1NormHint,
                                                       dispatchDecorator);
            } else {
                opticalFlowSession->cmdBindAndDispatch(commandBuffer, opticalFlowFlags, meanFlowL1NormHint);
            }
        }
    }

    /*******************************************************************************
     * TensorView
     *******************************************************************************/

    static VkResult VKAPI_CALL vkCreateTensorViewARM(VkDevice device, const VkTensorViewCreateInfoARM *createInfo,
                                                     const VkAllocationCallbacks *allocator,
                                                     VkTensorViewARM *tensorView) {
        *tensorView = VK_NULL_HANDLE;
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        VkTensorViewARM view = VK_NULL_HANDLE;
        const auto result = deviceHandle->loader->vkCreateTensorViewARM(device, createInfo, allocator, &view);
        if (result != VK_SUCCESS) {
            return result;
        }
        try {
            scopedMutex l(globalMutex);
            deviceHandle->tensorViewMap[view] = std::make_shared<TensorView>(createInfo);
        } catch (const std::bad_alloc &) {
            deviceHandle->loader->vkDestroyTensorViewARM(device, view, allocator);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        *tensorView = view;
        return VK_SUCCESS;
    }

    static void VKAPI_CALL vkDestroyTensorViewARM(VkDevice device, VkTensorViewARM tensorView,
                                                  const VkAllocationCallbacks *allocator) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        deviceHandle->loader->vkDestroyTensorViewARM(device, tensorView, allocator);

        {
            scopedMutex l(globalMutex);
            deviceHandle->tensorViewMap.erase(tensorView);
        }
    }

    /*******************************************************************************
     * ShaderModule
     *******************************************************************************/

    static VkResult VKAPI_CALL vkCreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo *pCreateInfo,
                                                    const VkAllocationCallbacks *pAllocator,
                                                    VkShaderModule *pShaderModule) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        const uint32_t *spirvCode = pCreateInfo->pCode;
        const size_t spirvSize = pCreateInfo->codeSize / sizeof(uint32_t);
        auto isGraph = isGraphSpirv(spirvCode, spirvSize);
        if (!isGraph.has_value()) {
            return VK_ERROR_UNKNOWN;
        }
        if (isGraph.value()) {
            auto shaderModule = std::make_shared<ShaderModule>(pCreateInfo);
            *pShaderModule = reinterpret_cast<VkShaderModule>(shaderModule.get());
            {
                scopedMutex l(globalMutex);
                deviceHandle->shaderModuleMap[*pShaderModule] = std::move(shaderModule);
            }
            return VK_SUCCESS;
        }
        return deviceHandle->loader->vkCreateShaderModule(device, pCreateInfo, pAllocator, pShaderModule);
    }

    static void VKAPI_CALL vkDestroyShaderModule(VkDevice device, VkShaderModule shaderModule,
                                                 const VkAllocationCallbacks *allocator) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);
        scopedMutex l(globalMutex);
        if (deviceHandle->shaderModuleMap.count(shaderModule)) {
            deviceHandle->shaderModuleMap.erase(shaderModule);
        } else {
            deviceHandle->loader->vkDestroyShaderModule(device, shaderModule, allocator);
        }
    }

    /*******************************************************************************
     * Timestamps
     *******************************************************************************/

    static void VKAPI_CALL vkCmdWriteTimestamp2(VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage,
                                                VkQueryPool queryPool, uint32_t query) {
        const auto handle = VulkanLayerImpl::getHandle(commandBuffer);
        const auto write = handle->loader->vkCmdWriteTimestamp2 ? handle->loader->vkCmdWriteTimestamp2
                                                                : handle->loader->vkCmdWriteTimestamp2KHR;
        write(commandBuffer, replaceGraphStage(stage), queryPool, query);
    }

    static void VKAPI_CALL vkCmdWriteTimestamp2KHR(VkCommandBuffer commandBuffer, VkPipelineStageFlags2 stage,
                                                   VkQueryPool queryPool, uint32_t query) {
        const auto handle = VulkanLayerImpl::getHandle(commandBuffer);
        const auto write = handle->loader->vkCmdWriteTimestamp2KHR ? handle->loader->vkCmdWriteTimestamp2KHR
                                                                   : handle->loader->vkCmdWriteTimestamp2;
        write(commandBuffer, replaceGraphStage(stage), queryPool, query);
    }

    /*******************************************************************************
     * Barrier
     *******************************************************************************/

    static void VKAPI_CALL vkCmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                                                 const VkDependencyInfo *pDependencyInfo) {
        auto handle = VulkanLayerImpl::getHandle(commandBuffer);

        const auto *tensorDependencyInfo =
            findType<VkTensorDependencyInfoARM>(pDependencyInfo->pNext, VK_STRUCTURE_TYPE_TENSOR_DEPENDENCY_INFO_ARM);
        if (tensorDependencyInfo == nullptr && pDependencyInfo->pMemoryBarriers == nullptr &&
            pDependencyInfo->pImageMemoryBarriers == nullptr && pDependencyInfo->pBufferMemoryBarriers == nullptr) {
            handle->loader->vkCmdPipelineBarrier2(commandBuffer, pDependencyInfo);
            return;
        }

        auto replaceAccessFlag = [](const auto flag) {
            auto newFlag = flag;
            if (newFlag & VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM) {
                newFlag = (newFlag ^ VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM) | VK_ACCESS_2_SHADER_READ_BIT;
            }
            if (newFlag & VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM) {
                newFlag = (newFlag ^ VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM) | VK_ACCESS_2_SHADER_WRITE_BIT;
            }
            return newFlag;
        };

        auto replaceBarriersGraphFlag = [&](auto &barriers) {
            for (auto &barrier : barriers) {
                barrier.srcAccessMask = replaceAccessFlag(barrier.srcAccessMask);
                barrier.srcStageMask = replaceGraphStage(barrier.srcStageMask);

                barrier.dstAccessMask = replaceAccessFlag(barrier.dstAccessMask);
                barrier.dstStageMask = replaceGraphStage(barrier.dstStageMask);
            }
        };

        // replace pipeline memory barrier graph flag
        std::vector<VkMemoryBarrier2> memoryBarriers{
            pDependencyInfo->pMemoryBarriers, pDependencyInfo->pMemoryBarriers + pDependencyInfo->memoryBarrierCount};
        replaceBarriersGraphFlag(memoryBarriers);

        // replace image memory barrier graph flag
        std::vector<VkImageMemoryBarrier2> imageBarriers{pDependencyInfo->pImageMemoryBarriers,
                                                         pDependencyInfo->pImageMemoryBarriers +
                                                             pDependencyInfo->imageMemoryBarrierCount};
        replaceBarriersGraphFlag(imageBarriers);

        std::vector<VkBufferMemoryBarrier2> bufferBarriers{pDependencyInfo->pBufferMemoryBarriers,
                                                           pDependencyInfo->pBufferMemoryBarriers +
                                                               pDependencyInfo->bufferMemoryBarrierCount};
        replaceBarriersGraphFlag(bufferBarriers);

        // replace tensor memory barrier graph flag
        if (tensorDependencyInfo != nullptr) {
            std::vector<VkTensorMemoryBarrierARM> tensorMemoryBarriers{
                tensorDependencyInfo->pTensorMemoryBarriers,
                tensorDependencyInfo->pTensorMemoryBarriers + tensorDependencyInfo->tensorMemoryBarrierCount};

            replaceBarriersGraphFlag(tensorMemoryBarriers);

            const VkTensorDependencyInfoARM newTensorDependencyInfo{
                VK_STRUCTURE_TYPE_TENSOR_DEPENDENCY_INFO_ARM,       // sType
                nullptr,                                            // pNext
                static_cast<uint32_t>(tensorMemoryBarriers.size()), // tensorMemoryBarrierCount
                tensorMemoryBarriers.data()                         // pTensorMemoryBarriers
            };

            const VkDependencyInfo newDependencyInfo{
                VK_STRUCTURE_TYPE_DEPENDENCY_INFO,            // sType
                &newTensorDependencyInfo,                     // pNext
                pDependencyInfo->dependencyFlags,             // dependencyFlags
                static_cast<uint32_t>(memoryBarriers.size()), // memoryBarrierCount
                memoryBarriers.data(),                        // pMemoryBarriers
                static_cast<uint32_t>(bufferBarriers.size()), // bufferMemoryBarrierCount
                bufferBarriers.data(),                        // pBufferMemoryBarriers
                static_cast<uint32_t>(imageBarriers.size()),  // imageMemoryBarrierCount
                imageBarriers.data()                          // pImageMemoryBarriers
            };
            handle->loader->vkCmdPipelineBarrier2(commandBuffer, &newDependencyInfo);
        } else {
            const VkDependencyInfo newDependencyInfo{
                VK_STRUCTURE_TYPE_DEPENDENCY_INFO,            // sType
                pDependencyInfo->pNext,                       // pNext
                pDependencyInfo->dependencyFlags,             // dependencyFlags
                static_cast<uint32_t>(memoryBarriers.size()), // memoryBarrierCount
                memoryBarriers.data(),                        // pMemoryBarriers
                static_cast<uint32_t>(bufferBarriers.size()), // bufferMemoryBarrierCount
                bufferBarriers.data(),                        // pBufferMemoryBarriers
                static_cast<uint32_t>(imageBarriers.size()),  // imageMemoryBarrierCount
                imageBarriers.data()                          // pImageMemoryBarriers
            };
            handle->loader->vkCmdPipelineBarrier2(commandBuffer, &newDependencyInfo);
        }
    }

    /*******************************************************************************
     * Debugging
     *******************************************************************************/

    static VkResult VKAPI_CALL vkSetDebugUtilsObjectNameEXT(VkDevice device,
                                                            const VkDebugUtilsObjectNameInfoEXT *pNameInfo) {
        auto deviceHandle = VulkanLayerImpl::getHandle(device);

        switch (pNameInfo->objectType) {
        case VK_OBJECT_TYPE_PIPELINE: {
            auto *pipeline = reinterpret_cast<VkPipeline>(pNameInfo->objectHandle);
            scopedMutex l(globalMutex);
            if (deviceHandle->dataGraphPipelineMap.find(pipeline) != deviceHandle->dataGraphPipelineMap.end()) {
                return VK_SUCCESS;
            }
        } break;
        case VK_OBJECT_TYPE_SHADER_MODULE: {
            auto *shaderModule = reinterpret_cast<VkShaderModule>(pNameInfo->objectHandle);
            scopedMutex l(globalMutex);
            if (deviceHandle->shaderModuleMap.find(shaderModule) != deviceHandle->shaderModuleMap.end()) {
                return VK_SUCCESS;
            }
        } break;
        default:
            break;
        }
        return deviceHandle->loader->vkSetDebugUtilsObjectNameEXT(device, pNameInfo);
    }

    static VkResult VKAPI_CALL vkGetPhysicalDeviceToolPropertiesEXT(VkPhysicalDevice device, uint32_t *pToolCount,
                                                                    VkPhysicalDeviceToolProperties *pToolProperties) {
        auto handle = VulkanLayerImpl::getHandle(device);

        VkPhysicalDeviceToolProperties tool = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TOOL_PROPERTIES_EXT,
                                               nullptr,
                                               "Graph Layer",
                                               "1.0",
                                               VK_TOOL_PURPOSE_ADDITIONAL_FEATURES_BIT,
                                               "Graph Layer",
                                               "VK_LAYER_ML_Graph_Emulation"};

        // Query mode
        if (pToolProperties == nullptr) {
            VkResult result = handle->loader->vkGetPhysicalDeviceToolPropertiesEXT(device, pToolCount, nullptr);

            if (result == VK_SUCCESS) {
                *pToolCount += 1;
            }
            return result;
        }

        const uint32_t capacity = *pToolCount;
        if (capacity == 0) {
            *pToolCount = 0;
            return VK_INCOMPLETE;
        }

        // Reserve one slot
        uint32_t downstreamCapacity = capacity - 1;

        VkResult result =
            handle->loader->vkGetPhysicalDeviceToolPropertiesEXT(device, &downstreamCapacity, pToolProperties);

        const uint32_t written = downstreamCapacity;

        if (result == VK_SUCCESS) {
            pToolProperties[written] = tool;
            *pToolCount = written + 1;
            return VK_SUCCESS;
        }

        *pToolCount = written;
        return result;
    }

    /**************************************************************************
     * Handles
     **************************************************************************/

    static std::shared_ptr<DataGraphDescriptorSet> getHandle(const std::shared_ptr<GraphDevice> &graphDevice,
                                                             const VkDescriptorSet handle) {
        scopedMutex l(globalMutex);
        return graphDevice->descriptorSetMap[handle];
    }

    static std::shared_ptr<DataGraphPipelineARM> getHandle(const std::shared_ptr<GraphDevice> &graphDevice,
                                                           const VkPipeline handle) {
        scopedMutex l(globalMutex);
        return graphDevice->dataGraphPipelineMap[handle];
    }

    static std::shared_ptr<TensorView> getHandle(const std::shared_ptr<GraphDevice> &graphDevice,
                                                 const VkTensorViewARM handle) {
        scopedMutex l(globalMutex);
        return graphDevice->tensorViewMap[handle];
    }

    static std::shared_ptr<ShaderModule> getHandle(const std::shared_ptr<GraphDevice> &graphDevice,
                                                   const VkShaderModule handle) {
        scopedMutex l(globalMutex);
        return graphDevice->shaderModuleMap[handle];
    }
    static std::shared_ptr<PipelineCache> getHandle(const VkPipelineCache handle) {
        scopedMutex l(globalMutex);
        if (handle != VK_NULL_HANDLE) {
            graphLog(Severity::Warning) << "Using an externally provided pipeline cache is not supported" << std::endl;
        }
        // Each wrapper retains its Vulkan pipeline-cache handle.
        return std::make_shared<PipelineCache>(nullptr, 0, handle);
    }
};

} // namespace
} // namespace mlsdk::el::layer

/*******************************************************************************
 * External functions
 *******************************************************************************/
extern "C" {
using namespace mlsdk::el::layer;

MLEL_EXPORT PFN_vkVoidFunction VKAPI_CALL vk_layerGetPhysicalDeviceProcAddr(VkInstance instance, const char *name) {
    return GraphLayer::vk_layerGetPhysicalDeviceProcAddr(instance, name);
}

MLEL_EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *pNegotiateLayerInterface) {
    if (!pNegotiateLayerInterface || pNegotiateLayerInterface->sType != LAYER_NEGOTIATE_INTERFACE_STRUCT) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    if (pNegotiateLayerInterface->loaderLayerInterfaceVersion < 2) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    graphLog(Severity::Info) << mlsdk::el::details::version << std::endl;

    pNegotiateLayerInterface->loaderLayerInterfaceVersion = 2;
    pNegotiateLayerInterface->pfnGetInstanceProcAddr = GraphLayer::vkGetInstanceProcAddr;
    pNegotiateLayerInterface->pfnGetDeviceProcAddr = GraphLayer::vkGetDeviceProcAddr;
    pNegotiateLayerInterface->pfnGetPhysicalDeviceProcAddr = GraphLayer::vk_layerGetPhysicalDeviceProcAddr;

    return VK_SUCCESS;
}

MLEL_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *name) {
    return GraphLayer::vkGetInstanceProcAddr(instance, name);
}

MLEL_EXPORT PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char *name) {
    return GraphLayer::vkGetDeviceProcAddr(device, name);
}

MLEL_EXPORT VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(uint32_t *pPropertyCount,
                                                                   VkLayerProperties *pProperties) {
    return GraphLayer::vkEnumerateInstanceLayerProperties(pPropertyCount, pProperties);
}

#ifdef __ANDROID__
MLEL_EXPORT VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(const char *pLayerName, uint32_t *pPropertyCount,
                                                                       VkExtensionProperties *pProperties) {
    return GraphLayer::vkEnumerateInstanceExtensionProperties(pLayerName, pPropertyCount, pProperties);
}
#endif

MLEL_EXPORT VkResult VKAPI_CALL vkEnumerateDeviceLayerProperties(VkPhysicalDevice physicalDevice,
                                                                 uint32_t *pPropertyCount,
                                                                 VkLayerProperties *pProperties) {
    return GraphLayer::vkEnumerateDeviceLayerProperties(physicalDevice, pPropertyCount, pProperties);
}

MLEL_EXPORT VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice,
                                                                     const char *pLayerName, uint32_t *pPropertyCount,
                                                                     VkExtensionProperties *pProperties) {
    return GraphLayer::vkEnumerateDeviceExtensionProperties(physicalDevice, pLayerName, pPropertyCount, pProperties);
}
}
