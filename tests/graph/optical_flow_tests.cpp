/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "mlel/utils.hpp"
#include <gtest/gtest.h>

#include "test_utils.hpp"

#include "mlel/device.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace mlsdk::el::utilities;
using mlsdk::el::tests::computeQueueSupportsTimestampQueries;
using mlsdk::el::tests::ScopedEnvironment;

namespace {

std::shared_ptr<Device> createDevice() {
    std::vector<const char *> layers = {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"};
    std::vector<const char *> extensions = {
        VK_ARM_DATA_GRAPH_EXTENSION_NAME,
        VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME,
        VK_ARM_TENSORS_EXTENSION_NAME,
    };

    auto *const envValidation = std::getenv("VMEL_VALIDATION");
    if (envValidation && !std::string(envValidation).empty() && std::string(envValidation) != "0") {
        layers.emplace_back("VK_LAYER_KHRONOS_validation");
    }

    vk::PhysicalDeviceFeatures baseFeatures = {};
    baseFeatures.robustBufferAccess = VK_TRUE;
    baseFeatures.shaderInt64 = VK_TRUE;
    baseFeatures.shaderFloat64 = VK_TRUE;

    vk::PhysicalDeviceFeatures2 features2 = {};
    features2.setFeatures(baseFeatures);

    auto context = std::make_shared<vk::raii::Context>();
    auto instance = std::make_shared<Instance>(context, layers);
    auto physicalDevice = std::make_shared<PhysicalDevice>(instance, extensions);

    const auto &physical = &(*physicalDevice);
    const auto available = physical.enumerateDeviceExtensionProperties();
    for (const char *name : {VK_KHR_MAINTENANCE_5_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME}) {
        if (mlsdk::el::utils::hasExtension(available, name)) {
            extensions.push_back(name);
        }
    }
    vk::PhysicalDeviceSynchronization2Features synchronization{};
    synchronization.synchronization2 = VK_TRUE;
    vk::PhysicalDeviceDataGraphOpticalFlowFeaturesARM opticalFlow{};
    opticalFlow.dataGraphOpticalFlow = VK_TRUE;
    opticalFlow.pNext = &synchronization;
    vk::PhysicalDeviceDataGraphFeaturesARM graph{};
    graph.dataGraph = VK_TRUE;
    graph.pNext = &opticalFlow;
    features2.pNext = &graph;
    return std::make_shared<Device>(physicalDevice, extensions, &features2);
}

VKAPI_ATTR vk::Bool32 VKAPI_CALL collectOpticalFlowValidationError(vk::DebugUtilsMessageSeverityFlagBitsEXT,
                                                                   vk::DebugUtilsMessageTypeFlagsEXT,
                                                                   const vk::DebugUtilsMessengerCallbackDataEXT *data,
                                                                   void *userData) {
    static_cast<std::vector<std::string> *>(userData)->emplace_back(data->pMessage);
    return VK_TRUE;
}

class MLEmulationLayerOpticalFlowSharedDevice : public testing::Test {
  protected:
    static void SetUpTestSuite() { device = createDevice(); }
    static void TearDownTestSuite() { device.reset(); }
    inline static std::shared_ptr<Device> device;
};

std::string queryPipelineTextProperty(const std::shared_ptr<Device> &device, VkPipeline pipeline,
                                      vk::DataGraphPipelinePropertyARM property) {
    const auto &vkDevice = &(*device);
    vk::DataGraphPipelineInfoARM info{pipeline};
    vk::DataGraphPipelinePropertyQueryResultARM queryResult{property};
    auto result = vkDevice.getDataGraphPipelinePropertiesARM(&info, 1, &queryResult);
    EXPECT_EQ(result, vk::Result::eSuccess);
    if (queryResult.dataSize == 0) {
        return {};
    }

    std::vector<char> data(queryResult.dataSize);
    queryResult.pData = data.data();
    queryResult.dataSize = data.size();
    result = vkDevice.getDataGraphPipelinePropertiesARM(&info, 1, &queryResult);
    EXPECT_EQ(result, vk::Result::eSuccess);
    EXPECT_EQ(queryResult.isText, VK_TRUE);
    return std::string{data.data(), queryResult.dataSize};
}

std::optional<vk::DataGraphPipelinePropertyARM> getProfilingProperty(const std::shared_ptr<Device> &device,
                                                                     VkPipeline pipeline) {
    const auto &vkDevice = &(*device);
    const vk::DataGraphPipelineInfoARM info{pipeline};
    const auto properties = vkDevice.getDataGraphPipelineAvailablePropertiesARM(info);
    const auto it = std::find_if(properties.begin(), properties.end(), [](const auto property) {
        return property != vk::DataGraphPipelinePropertyARM::eCreationLog;
    });
    if (it == properties.end()) {
        return std::nullopt;
    }
    return *it;
}

void expectProfilePropertyContains(const std::string &json, const std::vector<std::string> &needles) {
    for (const auto &needle : needles) {
        EXPECT_NE(json.find(needle), std::string::npos) << needle;
    }
}

struct ImageResource {
    vk::raii::Image image{nullptr};
    vk::raii::DeviceMemory memory{nullptr};
    vk::raii::ImageView view{nullptr};
};

ImageResource createImageResource(const std::shared_ptr<Device> &device, vk::Format format, uint32_t width,
                                  uint32_t height, vk::ImageUsageFlags usage) {
    const vk::ImageCreateInfo imageCreateInfo{
        {},
        vk::ImageType::e2D,
        format,
        vk::Extent3D{width, height, 1},
        1,
        1,
        vk::SampleCountFlagBits::e1,
        vk::ImageTiling::eOptimal,
        usage,
        vk::SharingMode::eExclusive,
        0,
        nullptr,
        vk::ImageLayout::eUndefined,
    };

    ImageResource out;
    out.image = vk::raii::Image(&(*device), imageCreateInfo);

    const auto memReq = out.image.getMemoryRequirements();
    const auto memoryTypeIndices = device->getPhysicalDevice()->getMemoryTypeIndices(
        vk::MemoryPropertyFlagBits::eDeviceLocal, memReq.memoryTypeBits);
    if (memoryTypeIndices.empty()) {
        throw std::runtime_error("Failed to find device local memory type for image");
    }

    out.memory = vk::raii::DeviceMemory(&(*device), vk::MemoryAllocateInfo{memReq.size, memoryTypeIndices[0]});
    out.image.bindMemory(*out.memory, 0);

    const vk::ImageViewCreateInfo imageViewCreateInfo{
        {},
        *out.image,
        vk::ImageViewType::e2D,
        format,
        vk::ComponentMapping{},
        vk::ImageSubresourceRange{vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1},
    };
    out.view = vk::raii::ImageView(&(*device), imageViewCreateInfo);

    return out;
}

class OpticalFlow {
  public:
    struct Config {
        VkDataGraphOpticalFlowGridSizeFlagsARM outputGridSize = VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_ARM;
        VkDataGraphOpticalFlowPerformanceLevelARM performanceLevel =
            VK_DATA_GRAPH_OPTICAL_FLOW_PERFORMANCE_LEVEL_MEDIUM_ARM;
        bool enableHint = false;
        bool enableCost = false;
        bool enableCache = true;
    };

    OpticalFlow(const std::shared_ptr<Device> &device, uint32_t width, uint32_t height, const Config &config)
        : device_(device), vkDevice_(&(*device)), config_(config) {
        std::vector<vk::DescriptorSetLayoutBinding> bindings;
        bindings.reserve(descriptorCount());
        for (uint32_t binding = 0; binding < descriptorCount(); binding++) {
            bindings.emplace_back(binding, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eAll);
        }

        const vk::DescriptorSetLayoutCreateInfo dsLayoutCI{{}, static_cast<uint32_t>(bindings.size()), bindings.data()};
        descriptorSetLayout_ = vk::raii::DescriptorSetLayout{&(*device), dsLayoutCI};

        constexpr uint32_t descriptorSetCount = 2;
        const vk::DescriptorPoolSize poolSize{vk::DescriptorType::eStorageImage,
                                              descriptorSetCount * descriptorCount()};
        const vk::DescriptorPoolCreateInfo descriptorPoolCreateInfo{
            vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, descriptorSetCount, 1, &poolSize};
        descriptorPool_ = vk::raii::DescriptorPool{&(*device), descriptorPoolCreateInfo};

        const vk::DescriptorSetLayout layouts[] = {*descriptorSetLayout_, *descriptorSetLayout_};
        const vk::DescriptorSetAllocateInfo descriptorSetAllocateInfo{*descriptorPool_, descriptorSetCount,
                                                                      &layouts[0]};
        descriptorSets_ = vk::raii::DescriptorSets{&(*device), descriptorSetAllocateInfo};

        const vk::PipelineLayoutCreateInfo pipelineLayoutCI{{}, 1, &layouts[0]};
        pipelineLayout_ = vk::raii::PipelineLayout{&(*device), pipelineLayoutCI};

        std::vector<VkDataGraphPipelineResourceInfoImageLayoutARM> resourceLayouts(descriptorCount());
        std::vector<VkDataGraphPipelineResourceInfoARM> resourceInfos(descriptorCount());
        for (uint32_t i = 0; i < descriptorCount(); i++) {
            resourceLayouts[i] = {
                VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_IMAGE_LAYOUT_ARM,
                nullptr,
                VK_IMAGE_LAYOUT_GENERAL,
            };
            resourceInfos[i] = {
                VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_ARM, &resourceLayouts[i], 0, i, 0,
            };
        }

        std::vector<VkDataGraphPipelineSingleNodeConnectionARM> connections;
        connections.push_back({VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SINGLE_NODE_CONNECTION_ARM, nullptr, 0, 0,
                               VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_INPUT_ARM});
        connections.push_back({VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SINGLE_NODE_CONNECTION_ARM, nullptr, 0, 1,
                               VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_REFERENCE_ARM});
        connections.push_back({VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SINGLE_NODE_CONNECTION_ARM, nullptr, 0, 2,
                               VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_FLOW_VECTOR_ARM});
        if (config_.enableHint) {
            connections.push_back({VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SINGLE_NODE_CONNECTION_ARM, nullptr, 0,
                                   hintBinding(), VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_HINT_ARM});
        }
        if (config_.enableCost) {
            connections.push_back({VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SINGLE_NODE_CONNECTION_ARM, nullptr, 0,
                                   costBinding(), VK_DATA_GRAPH_PIPELINE_NODE_CONNECTION_TYPE_OPTICAL_FLOW_COST_ARM});
        }

        VkDataGraphPipelineOpticalFlowCreateInfoARM opticalFlowCreateInfo{};
        opticalFlowCreateInfo.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_OPTICAL_FLOW_CREATE_INFO_ARM;
        opticalFlowCreateInfo.flags = 0;
        if (config_.enableHint) {
            opticalFlowCreateInfo.flags |= VK_DATA_GRAPH_OPTICAL_FLOW_CREATE_ENABLE_HINT_BIT_ARM;
        }
        if (config_.enableCost) {
            opticalFlowCreateInfo.flags |= VK_DATA_GRAPH_OPTICAL_FLOW_CREATE_ENABLE_COST_BIT_ARM;
        }
        opticalFlowCreateInfo.outputGridSize = config_.outputGridSize;
        opticalFlowCreateInfo.hintGridSize = config_.enableHint ? config_.outputGridSize : 0;
        opticalFlowCreateInfo.performanceLevel = config_.performanceLevel;
        opticalFlowCreateInfo.imageFormat = VK_FORMAT_R8_UNORM;
        opticalFlowCreateInfo.flowVectorFormat = VK_FORMAT_R16G16_SFLOAT;
        opticalFlowCreateInfo.costFormat = VK_FORMAT_R16_UINT;
        opticalFlowCreateInfo.width = width;
        opticalFlowCreateInfo.height = height;

        VkDataGraphPipelineSingleNodeCreateInfoARM singleNodeCreateInfo{};
        singleNodeCreateInfo.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SINGLE_NODE_CREATE_INFO_ARM;
        singleNodeCreateInfo.pNext = &opticalFlowCreateInfo;
        singleNodeCreateInfo.nodeType = VK_DATA_GRAPH_PIPELINE_NODE_TYPE_OPTICAL_FLOW_ARM;
        singleNodeCreateInfo.connectionCount = static_cast<uint32_t>(connections.size());
        singleNodeCreateInfo.pConnections = connections.data();

        VkDataGraphPipelineCreateInfoARM createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CREATE_INFO_ARM;
        createInfo.pNext = &singleNodeCreateInfo;
        createInfo.layout = *pipelineLayout_;
        createInfo.resourceInfoCount = static_cast<uint32_t>(resourceInfos.size());
        createInfo.pResourceInfos = resourceInfos.data();

        VkResult result = vkDevice_.getDispatcher()->vkCreateDataGraphPipelinesARM(
            *vkDevice_, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &createInfo, nullptr, &pipeline_);
        if (result != VK_SUCCESS) {
            throw std::runtime_error("Failed to create data graph optical flow pipeline");
        }

        VkDataGraphPipelineSessionCreateInfoARM sessionCreateInfo{};
        sessionCreateInfo.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_CREATE_INFO_ARM;
        sessionCreateInfo.flags =
            config_.enableCache ? VK_DATA_GRAPH_PIPELINE_SESSION_CREATE_OPTICAL_FLOW_CACHE_BIT_ARM : 0;
        sessionCreateInfo.dataGraphPipeline = pipeline_;

        result = vkDevice_.getDispatcher()->vkCreateDataGraphPipelineSessionARM(*vkDevice_, &sessionCreateInfo, nullptr,
                                                                                &session_);
        if (result != VK_SUCCESS) {
            throw std::runtime_error("Failed to create data graph optical flow session_");
        }

        allocateAndBindSessionMemory();
    }

    ~OpticalFlow() {
        for (auto *additionalSession : additionalSessions_) {
            vkDevice_.getDispatcher()->vkDestroyDataGraphPipelineSessionARM(*vkDevice_, additionalSession, nullptr);
        }
        if (session_ != VK_NULL_HANDLE) {
            vkDevice_.getDispatcher()->vkDestroyDataGraphPipelineSessionARM(*vkDevice_, session_, nullptr);
        }
        if (pipeline_ != VK_NULL_HANDLE) {
            vkDevice_.getDispatcher()->vkDestroyPipeline(*vkDevice_, pipeline_, nullptr);
        }
    }
    OpticalFlow(const OpticalFlow &) = delete;
    OpticalFlow &operator=(const OpticalFlow &) = delete;
    OpticalFlow(OpticalFlow &&) = delete;
    OpticalFlow &operator=(OpticalFlow &&) = delete;

    void bindImages(vk::ImageView inputView, vk::ImageView referenceView, vk::ImageView flowVectorView,
                    std::optional<vk::ImageView> hintView = std::nullopt,
                    std::optional<vk::ImageView> costView = std::nullopt, uint32_t descriptorSetIndex = 0) {
        std::vector<vk::DescriptorImageInfo> imageInfos;
        imageInfos.reserve(descriptorCount());
        imageInfos.emplace_back(VK_NULL_HANDLE, inputView, vk::ImageLayout::eGeneral);
        imageInfos.emplace_back(VK_NULL_HANDLE, referenceView, vk::ImageLayout::eGeneral);
        imageInfos.emplace_back(VK_NULL_HANDLE, flowVectorView, vk::ImageLayout::eGeneral);

        if (config_.enableHint) {
            if (!hintView.has_value()) {
                throw std::runtime_error("Hint image view is required when hint is enabled");
            }
            imageInfos.emplace_back(VK_NULL_HANDLE, *hintView, vk::ImageLayout::eGeneral);
        }
        if (config_.enableCost) {
            if (!costView.has_value()) {
                throw std::runtime_error("Cost image view is required when cost output is enabled");
            }
            imageInfos.emplace_back(VK_NULL_HANDLE, *costView, vk::ImageLayout::eGeneral);
        }

        std::vector<vk::WriteDescriptorSet> descriptorWrites;
        descriptorWrites.reserve(descriptorCount());
        for (uint32_t i = 0; i < descriptorCount(); i++) {
            descriptorWrites.emplace_back(*descriptorSets_[descriptorSetIndex], i, 0, 1,
                                          vk::DescriptorType::eStorageImage, &imageInfos[i]);
        }

        vkDevice_.updateDescriptorSets(descriptorWrites, {});
    }

    void dispatchSubmit(const std::vector<vk::Image> &images,
                        VkDataGraphOpticalFlowExecuteFlagsARM opticalFlowFlags = 0, uint32_t meanFlowL1NormHint = 0,
                        VkDataGraphPipelineSessionARM dispatchSession = VK_NULL_HANDLE) {
        const vk::CommandPoolCreateInfo commandPoolCreateInfo{{},
                                                              device_->getPhysicalDevice()->getComputeFamilyIndex()};
        vk::raii::CommandPool commandPool{&(*device_), commandPoolCreateInfo};
        const vk::CommandBufferAllocateInfo commandBufferAllocInfo{*commandPool, vk::CommandBufferLevel::ePrimary, 1};
        vk::raii::CommandBuffers commandBuffers{&(*device_), commandBufferAllocInfo};
        auto commandBuffer = std::move(commandBuffers.front());

        commandBuffer.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
        recordDispatch(*commandBuffer, images, dispatchSession == VK_NULL_HANDLE ? session_ : dispatchSession, 0,
                       opticalFlowFlags, meanFlowL1NormHint);
        commandBuffer.end();

        vk::raii::Queue queue(&(*device_), device_->getPhysicalDevice()->getComputeFamilyIndex(), 0);
        vk::raii::Fence fence(&(*device_), vk::FenceCreateInfo{});
        const vk::SubmitInfo submitInfo{0, nullptr, nullptr, 1, &(*commandBuffer), 0, nullptr};
        queue.submit({1, &submitInfo}, *fence);
        const auto waitResult = (&(*device_)).waitForFences({*fence}, vk::True, uint64_t(-1));
        if (waitResult != vk::Result::eSuccess) {
            throw std::runtime_error("Failed waiting for optical flow dispatch completion");
        }
    }

    void recordDispatch(VkCommandBuffer commandBuffer, const std::vector<vk::Image> &images,
                        VkDataGraphPipelineSessionARM dispatchSession, uint32_t descriptorSetIndex = 0,
                        VkDataGraphOpticalFlowExecuteFlagsARM opticalFlowFlags = 0, uint32_t meanFlowL1NormHint = 0) {

        for (const auto &image : images) {
            VkImageMemoryBarrier2 imageBarrier{};
            imageBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            imageBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            imageBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            imageBarrier.dstStageMask = VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM;
            imageBarrier.dstAccessMask = VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM | VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM;
            imageBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            imageBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            imageBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imageBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imageBarrier.image = image;
            imageBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

            VkDependencyInfo depInfo{};
            depInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            depInfo.imageMemoryBarrierCount = 1;
            depInfo.pImageMemoryBarriers = &imageBarrier;
            vkDevice_.getDispatcher()->vkCmdPipelineBarrier2(commandBuffer, &depInfo);
        }

        vkDevice_.getDispatcher()->vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM, pipeline_);
        const VkDescriptorSet vkDescriptorSet = *descriptorSets_[descriptorSetIndex];
        vkDevice_.getDispatcher()->vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM,
                                                           *pipelineLayout_, 0, 1, &vkDescriptorSet, 0, nullptr);

        VkDataGraphPipelineOpticalFlowDispatchInfoARM opticalFlowDispatchInfo{};
        opticalFlowDispatchInfo.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_OPTICAL_FLOW_DISPATCH_INFO_ARM;
        opticalFlowDispatchInfo.flags = opticalFlowFlags;
        opticalFlowDispatchInfo.meanFlowL1NormHint = meanFlowL1NormHint;

        VkDataGraphPipelineDispatchInfoARM dispatchInfo{};
        dispatchInfo.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_DISPATCH_INFO_ARM;
        dispatchInfo.pNext = &opticalFlowDispatchInfo;

        const VkDataGraphPipelineDispatchInfoARM *pDispatchInfo =
            (opticalFlowFlags == 0 && meanFlowL1NormHint == 0) ? nullptr : &dispatchInfo;
        vkDevice_.getDispatcher()->vkCmdDispatchDataGraphARM(commandBuffer, dispatchSession, pDispatchInfo);
    }

    VkPipeline pipeline() const { return pipeline_; }
    VkDataGraphPipelineSessionARM session() const { return session_; }

    std::vector<VkDataGraphPipelineSessionBindPointRequirementARM>
    getBindPointRequirements(VkDataGraphPipelineSessionARM session) const {
        const VkDataGraphPipelineSessionBindPointRequirementsInfoARM info = {
            VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENTS_INFO_ARM,
            nullptr,
            session,
        };

        uint32_t count = 0;
        VkResult result = vkDevice_.getDispatcher()->vkGetDataGraphPipelineSessionBindPointRequirementsARM(
            *vkDevice_, &info, &count, nullptr);
        if (result != VK_SUCCESS || count == 0) {
            throw std::runtime_error("Failed querying optical flow bind point requirements");
        }

        std::vector<VkDataGraphPipelineSessionBindPointRequirementARM> requirements(count);
        for (auto &requirement : requirements) {
            requirement.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENT_ARM;
        }
        result = vkDevice_.getDispatcher()->vkGetDataGraphPipelineSessionBindPointRequirementsARM(
            *vkDevice_, &info, &count, requirements.data());
        if (result != VK_SUCCESS || count != requirements.size()) {
            throw std::runtime_error("Failed retrieving optical flow bind point requirements");
        }
        return requirements;
    }

    VkDataGraphPipelineSessionARM createAdditionalSession(bool enableCache) {
        VkDataGraphPipelineSessionCreateInfoARM createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_CREATE_INFO_ARM;
        createInfo.flags = enableCache ? VK_DATA_GRAPH_PIPELINE_SESSION_CREATE_OPTICAL_FLOW_CACHE_BIT_ARM : 0;
        createInfo.dataGraphPipeline = pipeline_;

        VkDataGraphPipelineSessionARM additionalSession = VK_NULL_HANDLE;
        const auto result = vkDevice_.getDispatcher()->vkCreateDataGraphPipelineSessionARM(*vkDevice_, &createInfo,
                                                                                           nullptr, &additionalSession);
        if (result != VK_SUCCESS) {
            throw std::runtime_error("Failed to create additional data graph optical flow session");
        }

        additionalSessions_.push_back(additionalSession);
        additionalSessionMemories_.emplace_back();
        allocateAndBindSessionMemory(additionalSession, additionalSessionMemories_.back());
        return additionalSession;
    }

  private:
    void allocateAndBindSessionMemory() { allocateAndBindSessionMemory(session_, sessionMemories_); }

    void allocateAndBindSessionMemory(VkDataGraphPipelineSessionARM session,
                                      std::vector<vk::raii::DeviceMemory> &sessionMemories) {
        const auto bindPointRequirements = getBindPointRequirements(session);

        std::vector<VkBindDataGraphPipelineSessionMemoryInfoARM> bindInfos;
        for (const auto &req : bindPointRequirements) {
            for (uint32_t objectIndex = 0; objectIndex < req.numObjects; objectIndex++) {
                VkMemoryRequirements2 memReq{};
                memReq.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;

                VkDataGraphPipelineSessionMemoryRequirementsInfoARM memReqInfo{};
                memReqInfo.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_MEMORY_REQUIREMENTS_INFO_ARM;
                memReqInfo.session = session;
                memReqInfo.bindPoint = req.bindPoint;
                memReqInfo.objectIndex = objectIndex;
                vkDevice_.getDispatcher()->vkGetDataGraphPipelineSessionMemoryRequirementsARM(*vkDevice_, &memReqInfo,
                                                                                              &memReq);

                const auto memoryTypeIndices = device_->getPhysicalDevice()->getMemoryTypeIndices(
                    vk::MemoryPropertyFlagBits::eDeviceLocal, memReq.memoryRequirements.memoryTypeBits);
                if (memoryTypeIndices.empty()) {
                    throw std::runtime_error("Failed finding optical flow session_ memory type index");
                }

                sessionMemories.emplace_back(
                    &(*device_), vk::MemoryAllocateInfo{memReq.memoryRequirements.size, memoryTypeIndices[0]});

                VkBindDataGraphPipelineSessionMemoryInfoARM bindInfo{};
                bindInfo.sType = VK_STRUCTURE_TYPE_BIND_DATA_GRAPH_PIPELINE_SESSION_MEMORY_INFO_ARM;
                bindInfo.session = session;
                bindInfo.bindPoint = req.bindPoint;
                bindInfo.objectIndex = objectIndex;
                bindInfo.memory = *sessionMemories.back();
                bindInfo.memoryOffset = 0;
                bindInfos.push_back(bindInfo);
            }
        }

        const auto result = vkDevice_.getDispatcher()->vkBindDataGraphPipelineSessionMemoryARM(
            *vkDevice_, static_cast<uint32_t>(bindInfos.size()), bindInfos.data());
        if (result != VK_SUCCESS) {
            throw std::runtime_error("Failed binding optical flow session_ memory");
        }
    }

    uint32_t descriptorCount() const { return 3u + (config_.enableHint ? 1u : 0u) + (config_.enableCost ? 1u : 0u); }
    uint32_t hintBinding() const { return 3u; }
    uint32_t costBinding() const { return config_.enableHint ? 4u : 3u; }

    std::shared_ptr<Device> device_;
    const vk::raii::Device &vkDevice_;
    Config config_;
    vk::raii::DescriptorSetLayout descriptorSetLayout_{nullptr};
    vk::raii::DescriptorPool descriptorPool_{nullptr};
    vk::raii::DescriptorSets descriptorSets_{nullptr};
    vk::raii::PipelineLayout pipelineLayout_{nullptr};
    VkPipeline pipeline_{VK_NULL_HANDLE};
    VkDataGraphPipelineSessionARM session_{VK_NULL_HANDLE};
    std::vector<vk::raii::DeviceMemory> sessionMemories_;
    std::vector<VkDataGraphPipelineSessionARM> additionalSessions_;
    std::vector<std::vector<vk::raii::DeviceMemory>> additionalSessionMemories_;
};

void initializeImages(const std::shared_ptr<Device> &device, vk::Image input, vk::Image reference, vk::Image flow,
                      uint8_t inputValue, uint8_t referenceValue, uint8_t flowSeedValue) {
    const vk::CommandPoolCreateInfo commandPoolCreateInfo{{}, device->getPhysicalDevice()->getComputeFamilyIndex()};
    vk::raii::CommandPool commandPool{&(*device), commandPoolCreateInfo};
    const vk::CommandBufferAllocateInfo commandBufferAllocInfo{*commandPool, vk::CommandBufferLevel::ePrimary, 1};
    vk::raii::CommandBuffers commandBuffers{&(*device), commandBufferAllocInfo};
    auto commandBuffer = std::move(commandBuffers.front());

    commandBuffer.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});

    // Hint/cost initialization passes the same image for all three roles. Clear each image once.
    std::map<vk::Image, uint8_t> initialValues;
    initialValues[input] = inputValue;
    initialValues[reference] = referenceValue;
    initialValues[flow] = flowSeedValue;
    const VkImageSubresourceRange subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    for (const auto &[image, value] : initialValues) {
        VkImageMemoryBarrier2 barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_NONE;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = subresourceRange;

        VkDependencyInfo depInfo{};
        depInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        depInfo.imageMemoryBarrierCount = 1;
        depInfo.pImageMemoryBarriers = &barrier;
        (&(*device)).getDispatcher()->vkCmdPipelineBarrier2(*commandBuffer, &depInfo);
        const VkClearColorValue color = {{float(value) / 255.0f, 0.0f, 0.0f, 0.0f}};
        (&(*device))
            .getDispatcher()
            ->vkCmdClearColorImage(*commandBuffer, image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &subresourceRange);
    }

    commandBuffer.end();

    vk::raii::Queue queue(&(*device), device->getPhysicalDevice()->getComputeFamilyIndex(), 0);
    vk::raii::Fence fence(&(*device), vk::FenceCreateInfo{});
    const vk::SubmitInfo submitInfo{0, nullptr, nullptr, 1, &(*commandBuffer), 0, nullptr};
    queue.submit({1, &submitInfo}, *fence);
    const auto waitResult = (&(*device)).waitForFences({*fence}, vk::True, uint64_t(-1));
    if (waitResult != vk::Result::eSuccess) {
        throw std::runtime_error("Failed waiting for image initialization");
    }
}

std::vector<uint8_t> readFlowImage(const std::shared_ptr<Device> &device, vk::Image image, uint32_t width,
                                   uint32_t height) {
    const auto byteSize = vk::DeviceSize(width) * vk::DeviceSize(height) * 4;
    const vk::BufferCreateInfo bufferCreateInfo{
        {}, byteSize, vk::BufferUsageFlagBits::eTransferDst, vk::SharingMode::eExclusive, 0, nullptr};
    vk::raii::Buffer stagingBuffer{&(*device), bufferCreateInfo};

    const auto memReq = stagingBuffer.getMemoryRequirements();
    const auto memoryTypeIndices = device->getPhysicalDevice()->getMemoryTypeIndices(
        vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent, memReq.memoryTypeBits);
    if (memoryTypeIndices.empty()) {
        throw std::runtime_error("Failed to find host visible memory type for readback");
    }

    vk::raii::DeviceMemory stagingMemory{&(*device), vk::MemoryAllocateInfo{memReq.size, memoryTypeIndices[0]}};
    stagingBuffer.bindMemory(*stagingMemory, 0);

    const vk::CommandPoolCreateInfo commandPoolCreateInfo{{}, device->getPhysicalDevice()->getComputeFamilyIndex()};
    vk::raii::CommandPool commandPool{&(*device), commandPoolCreateInfo};
    const vk::CommandBufferAllocateInfo commandBufferAllocInfo{*commandPool, vk::CommandBufferLevel::ePrimary, 1};
    vk::raii::CommandBuffers commandBuffers{&(*device), commandBufferAllocInfo};
    auto commandBuffer = std::move(commandBuffers.front());

    commandBuffer.begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});

    VkImageMemoryBarrier2 imageBarrier{};
    imageBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    imageBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    imageBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    imageBarrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    imageBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    imageBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    imageBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    imageBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imageBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    imageBarrier.image = image;
    imageBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    VkDependencyInfo depInfo{};
    depInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depInfo.imageMemoryBarrierCount = 1;
    depInfo.pImageMemoryBarriers = &imageBarrier;
    (&(*device)).getDispatcher()->vkCmdPipelineBarrier2(*commandBuffer, &depInfo);

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {width, height, 1};

    (&(*device))
        .getDispatcher()
        ->vkCmdCopyImageToBuffer(*commandBuffer, image, VK_IMAGE_LAYOUT_GENERAL, *stagingBuffer, 1, &region);

    commandBuffer.end();

    vk::raii::Queue queue(&(*device), device->getPhysicalDevice()->getComputeFamilyIndex(), 0);
    vk::raii::Fence fence(&(*device), vk::FenceCreateInfo{});
    const vk::SubmitInfo submitInfo{0, nullptr, nullptr, 1, &(*commandBuffer), 0, nullptr};
    queue.submit({1, &submitInfo}, *fence);
    const auto waitResult = (&(*device)).waitForFences({*fence}, vk::True, uint64_t(-1));
    if (waitResult != vk::Result::eSuccess) {
        throw std::runtime_error("Failed waiting for flow readback");
    }

    std::vector<uint8_t> out(static_cast<size_t>(byteSize));
    const void *mapped = stagingMemory.mapMemory(0, byteSize);
    std::memcpy(out.data(), mapped, out.size());
    stagingMemory.unmapMemory();
    return out;
}

uint32_t granularityFromGrid(VkDataGraphOpticalFlowGridSizeFlagsARM gridSize) {
    switch (gridSize) {
    case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_ARM:
        return 1;
    case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_2X2_BIT_ARM:
        return 2;
    case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_ARM:
        return 4;
    case VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_8X8_BIT_ARM:
        return 8;
    default:
        throw std::runtime_error("Unsupported optical flow grid size");
    }
}

void runOpticalFlowAndExpectOutputChange(const std::shared_ptr<Device> &device, const OpticalFlow::Config &cfg,
                                         std::string_view contextName,
                                         VkDataGraphOpticalFlowExecuteFlagsARM secondDispatchFlags = 0,
                                         std::string *profileJson = nullptr, bool dispatchUncachedSibling = false) {
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 64;
    const uint32_t granularity = granularityFromGrid(cfg.outputGridSize);
    const uint32_t flowWidth = width / granularity;
    const uint32_t flowHeight = height / granularity;

    auto srcInput = createImageResource(device, vk::Format::eR8Unorm, width, height,
                                        vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
                                            vk::ImageUsageFlagBits::eTransferDst);
    auto srcReference = createImageResource(device, vk::Format::eR8Unorm, width, height,
                                            vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
                                                vk::ImageUsageFlagBits::eTransferDst);
    auto dstFlow = createImageResource(device, vk::Format::eR16G16Sfloat, flowWidth, flowHeight,
                                       vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                                           vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst);

    std::optional<ImageResource> srcHint;
    std::optional<ImageResource> dstCost;

    if (cfg.enableHint) {
        srcHint = createImageResource(device, vk::Format::eR16G16Sfloat, flowWidth, flowHeight,
                                      vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
                                          vk::ImageUsageFlagBits::eTransferDst);
    }
    if (cfg.enableCost) {
        dstCost = createImageResource(device, vk::Format::eR16Uint, flowWidth, flowHeight,
                                      vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                                          vk::ImageUsageFlagBits::eTransferDst);
    }

    initializeImages(device, *srcInput.image, *srcReference.image, *dstFlow.image, 48, 176, 255);
    if (srcHint.has_value()) {
        initializeImages(device, *srcHint->image, *srcHint->image, *srcHint->image, 5, 5, 5);
    }
    if (dstCost.has_value()) {
        initializeImages(device, *dstCost->image, *dstCost->image, *dstCost->image, 255, 255, 255);
    }

    OpticalFlow opticalFlow{device, width, height, cfg};
    const auto bindPointRequirements = opticalFlow.getBindPointRequirements(opticalFlow.session());
    ASSERT_EQ(bindPointRequirements.size(), cfg.enableCache ? 2u : 1u);
    EXPECT_TRUE(std::any_of(bindPointRequirements.begin(), bindPointRequirements.end(), [](const auto &requirement) {
        return requirement.bindPoint == VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TRANSIENT_ARM;
    }));
    EXPECT_EQ(std::any_of(bindPointRequirements.begin(), bindPointRequirements.end(),
                          [](const auto &requirement) {
                              return requirement.bindPoint ==
                                     VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_OPTICAL_FLOW_CACHE_ARM;
                          }),
              cfg.enableCache);
    opticalFlow.bindImages(*srcInput.view, *srcReference.view, *dstFlow.view,
                           srcHint.has_value() ? std::optional<vk::ImageView>{*srcHint->view} : std::nullopt,
                           dstCost.has_value() ? std::optional<vk::ImageView>{*dstCost->view} : std::nullopt);

    std::vector<vk::Image> images = {*srcInput.image, *srcReference.image, *dstFlow.image};
    if (srcHint.has_value()) {
        images.push_back(*srcHint->image);
    }
    if (dstCost.has_value()) {
        images.push_back(*dstCost->image);
    }

    opticalFlow.dispatchSubmit(images);
    if (dispatchUncachedSibling) {
        auto *const uncachedSession = opticalFlow.createAdditionalSession(false);
        const auto uncachedRequirements = opticalFlow.getBindPointRequirements(uncachedSession);
        ASSERT_EQ(uncachedRequirements.size(), 1u);
        EXPECT_EQ(uncachedRequirements.front().bindPoint, VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TRANSIENT_ARM);
        opticalFlow.dispatchSubmit(images, 0, 0, uncachedSession);
    }
    if (secondDispatchFlags != 0) {
        opticalFlow.dispatchSubmit(images, secondDispatchFlags);
    }

    const auto flowOutput = readFlowImage(device, *dstFlow.image, flowWidth, flowHeight);
    ASSERT_FALSE(flowOutput.empty()) << contextName;
    ASSERT_TRUE(std::any_of(flowOutput.begin(), flowOutput.end(), [](uint8_t value) { return value != 0xFF; }))
        << contextName;

    if (profileJson != nullptr) {
        const auto property = getProfilingProperty(device, opticalFlow.pipeline());
        ASSERT_TRUE(property.has_value());
        *profileJson = queryPipelineTextProperty(device, opticalFlow.pipeline(), *property);
    }
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, RGBToYSmokeGrid4x4) { // cppcheck-suppress syntaxError
    runOpticalFlowAndExpectOutputChange(device, OpticalFlow::Config{}, "RGBToY smoke");
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, UncachedSession) {
    OpticalFlow::Config cfg;
    cfg.enableCache = false;
    runOpticalFlowAndExpectOutputChange(device, cfg, "uncached session");
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, CachedAndUncachedSessionsSharePipeline) {
    runOpticalFlowAndExpectOutputChange(device, OpticalFlow::Config{}, "cached and uncached sessions", 0, nullptr,
                                        true);
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, SessionsRecordedBeforeOverlappingSubmit) {
    constexpr uint32_t width = 64;
    constexpr uint32_t height = 64;
    constexpr uint32_t flowWidth = 16;
    constexpr uint32_t flowHeight = 16;

    const auto makeInput = [&]() {
        return createImageResource(device, vk::Format::eR8Unorm, width, height,
                                   vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
                                       vk::ImageUsageFlagBits::eTransferDst);
    };
    const auto makeOutput = [&]() {
        return createImageResource(device, vk::Format::eR16G16Sfloat, flowWidth, flowHeight,
                                   vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
                                       vk::ImageUsageFlagBits::eTransferSrc | vk::ImageUsageFlagBits::eTransferDst);
    };

    auto input0 = makeInput();
    auto reference0 = makeInput();
    auto output0 = makeOutput();
    auto input1 = makeInput();
    auto reference1 = makeInput();
    auto output1 = makeOutput();
    initializeImages(device, *input0.image, *reference0.image, *output0.image, 48, 176, 255);
    initializeImages(device, *input1.image, *reference1.image, *output1.image, 64, 192, 255);

    OpticalFlow opticalFlow{device, width, height, OpticalFlow::Config{}};
    auto *const uncachedSession = opticalFlow.createAdditionalSession(false);
    opticalFlow.bindImages(*input0.view, *reference0.view, *output0.view, std::nullopt, std::nullopt, 0);
    opticalFlow.bindImages(*input1.view, *reference1.view, *output1.view, std::nullopt, std::nullopt, 1);

    const vk::CommandPoolCreateInfo commandPoolCreateInfo{{}, device->getPhysicalDevice()->getComputeFamilyIndex()};
    vk::raii::CommandPool commandPool{&(*device), commandPoolCreateInfo};
    const vk::CommandBufferAllocateInfo commandBufferAllocateInfo{*commandPool, vk::CommandBufferLevel::ePrimary, 2};
    vk::raii::CommandBuffers commandBuffers{&(*device), commandBufferAllocateInfo};

    commandBuffers[0].begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    opticalFlow.recordDispatch(*commandBuffers[0], {*input0.image, *reference0.image, *output0.image},
                               opticalFlow.session(), 0);
    commandBuffers[0].end();

    commandBuffers[1].begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    opticalFlow.recordDispatch(*commandBuffers[1], {*input1.image, *reference1.image, *output1.image}, uncachedSession,
                               1);
    commandBuffers[1].end();

    const std::array<vk::CommandBuffer, 2> submittedCommandBuffers{*commandBuffers[0], *commandBuffers[1]};
    const vk::SubmitInfo submitInfo{
        0, nullptr, nullptr, static_cast<uint32_t>(submittedCommandBuffers.size()), submittedCommandBuffers.data(),
        0, nullptr};
    vk::raii::Queue queue{&(*device), device->getPhysicalDevice()->getComputeFamilyIndex(), 0};
    vk::raii::Fence fence{&(*device), vk::FenceCreateInfo{}};
    queue.submit({1, &submitInfo}, *fence);
    ASSERT_EQ((&(*device)).waitForFences({*fence}, vk::True, uint64_t(-1)), vk::Result::eSuccess);

    for (const auto *output : {&output0, &output1}) {
        const auto flow = readFlowImage(device, *output->image, flowWidth, flowHeight);
        ASSERT_TRUE(std::any_of(flow.begin(), flow.end(), [](uint8_t value) { return value != 0xFF; }));
    }
}

TEST(MLEmulationLayerOpticalFlowForVulkan, SameSessionRecordedTwiceWithoutSubmission) {
    vk::raii::Context context;
    const auto layers = context.enumerateInstanceLayerProperties();
    if (std::none_of(layers.begin(), layers.end(), [](const auto &layer) {
            return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0;
        })) {
        GTEST_SKIP() << "Validation layer is required to detect command buffer invalidation";
    }

    const ScopedEnvironment validation{"VMEL_VALIDATION", "1"};
    const auto device = createDevice();
    std::vector<std::string> errors;
    const vk::DebugUtilsMessengerCreateInfoEXT messengerInfo{{},
                                                             vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
                                                             vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
                                                             collectOpticalFlowValidationError,
                                                             &errors};
    const auto &instance = &(*device->getPhysicalDevice()->getInstance());
    const vk::raii::DebugUtilsMessengerEXT messenger{instance, messengerInfo};

    constexpr uint32_t width = 64;
    constexpr uint32_t height = 64;
    const auto makeInput = [&]() {
        return createImageResource(device, vk::Format::eR8Unorm, width, height,
                                   vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage);
    };
    const auto makeOutput = [&]() {
        return createImageResource(device, vk::Format::eR16G16Sfloat, width / 4, height / 4,
                                   vk::ImageUsageFlagBits::eStorage);
    };
    auto input0 = makeInput();
    auto reference0 = makeInput();
    auto output0 = makeOutput();
    auto input1 = makeInput();
    auto reference1 = makeInput();
    auto output1 = makeOutput();

    OpticalFlow opticalFlow{device, width, height, OpticalFlow::Config{}};
    // Populate separate application descriptor sets before recording either dispatch.
    opticalFlow.bindImages(*input0.view, *reference0.view, *output0.view, std::nullopt, std::nullopt, 0);
    opticalFlow.bindImages(*input1.view, *reference1.view, *output1.view, std::nullopt, std::nullopt, 1);
    ASSERT_TRUE(errors.empty()) << testing::PrintToString(errors);

    const vk::CommandPoolCreateInfo commandPoolInfo{{}, device->getPhysicalDevice()->getComputeFamilyIndex()};
    vk::raii::CommandPool commandPool{&(*device), commandPoolInfo};
    const vk::CommandBufferAllocateInfo allocateInfo{*commandPool, vk::CommandBufferLevel::ePrimary, 3};
    vk::raii::CommandBuffers commandBuffers{&(*device), allocateInfo};

    // No commands are submitted: image initialization, layout transitions, and GPU synchronization are unnecessary.
    // Keep the first command buffer recording so vkEndCommandBuffer can expose invalidation without a queue submit.
    commandBuffers[0].begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    opticalFlow.recordDispatch(*commandBuffers[0], {}, opticalFlow.session(), 0);
    ASSERT_TRUE(errors.empty()) << testing::PrintToString(errors);

    commandBuffers[1].begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    opticalFlow.recordDispatch(*commandBuffers[1], {}, opticalFlow.session(), 1);
    commandBuffers[1].end();

    const auto result = (&(*device)).getDispatcher()->vkEndCommandBuffer(*commandBuffers[0]);
    EXPECT_EQ(result, VK_SUCCESS) << "Recording a second dispatch must preserve the first command buffer";

    commandBuffers[2].begin({vk::CommandBufferUsageFlagBits::eOneTimeSubmit});
    opticalFlow.recordDispatch(*commandBuffers[2], {}, opticalFlow.session(), 0);
    opticalFlow.recordDispatch(*commandBuffers[2], {}, opticalFlow.session(), 1);
    commandBuffers[2].end();
    EXPECT_TRUE(errors.empty()) << testing::PrintToString(errors);
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, RGBToYGrid1x1) {
    OpticalFlow::Config cfg;
    cfg.outputGridSize = VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_1X1_BIT_ARM;
    runOpticalFlowAndExpectOutputChange(device, cfg, "RGBToY class path");
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, DownsampleGrid8x8) {
    OpticalFlow::Config cfg;
    cfg.outputGridSize = VK_DATA_GRAPH_OPTICAL_FLOW_GRID_SIZE_8X8_BIT_ARM;
    runOpticalFlowAndExpectOutputChange(device, cfg, "Downsample class path");
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, DenseWarpWithHint) {
    OpticalFlow::Config cfg;
    cfg.enableHint = true;
    runOpticalFlowAndExpectOutputChange(device, cfg, "DenseWarp class path");
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, MedianFilterFast) {
    OpticalFlow::Config cfg;
    cfg.performanceLevel = VK_DATA_GRAPH_OPTICAL_FLOW_PERFORMANCE_LEVEL_FAST_ARM;
    runOpticalFlowAndExpectOutputChange(device, cfg, "MedianFilter class path");
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, BilateralFilterMedium) {
    OpticalFlow::Config cfg;
    cfg.performanceLevel = VK_DATA_GRAPH_OPTICAL_FLOW_PERFORMANCE_LEVEL_MEDIUM_ARM;
    runOpticalFlowAndExpectOutputChange(device, cfg, "BilateralFilter class path");
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, MVReplaceWithHintAndCost) {
    OpticalFlow::Config cfg;
    cfg.enableHint = true;
    cfg.enableCost = true;
    runOpticalFlowAndExpectOutputChange(device, cfg, "MVReplace class path");
}

TEST_F(MLEmulationLayerOpticalFlowSharedDevice, BlockMatchCostEnabled) {
    OpticalFlow::Config cfg;
    cfg.enableCost = true;
    runOpticalFlowAndExpectOutputChange(device, cfg, "BlockMatch class path");
}

TEST(MLEmulationLayerOpticalFlowForVulkan, ProfilingPropertyIncludesOpticalFlowStages) {
    ScopedEnvironment enableProfiling{"VMEL_GRAPH_PROFILING", "1"};

    const auto device = createDevice();
    if (!computeQueueSupportsTimestampQueries(device)) {
        GTEST_SKIP() << "Compute queue family does not support timestamp queries";
    }
    OpticalFlow::Config cfg;
    cfg.enableHint = true;
    cfg.enableCost = true;

    constexpr VkDataGraphOpticalFlowExecuteFlagsARM unchangedFlags =
        VK_DATA_GRAPH_OPTICAL_FLOW_EXECUTE_INPUT_UNCHANGED_BIT_ARM |
        VK_DATA_GRAPH_OPTICAL_FLOW_EXECUTE_REFERENCE_UNCHANGED_BIT_ARM;
    std::string json;
    runOpticalFlowAndExpectOutputChange(device, cfg, "Optical flow profiling", unchangedFlags, &json);

    expectProfilePropertyContains(json, {
                                            "\"samples\"",
                                            "\"by_operator\"",
                                            "\"pipeline_kind\": \"optical_flow\"",
                                            "\"operator_name\": \"RGBtoY_L0\"",
                                            "\"operator_name\": \"Downsample_L1\"",
                                            "\"operator_name\": \"MVProcessAndWarp_L4\"",
                                            "\"operator_name\": \"DenseWarp_L2\"",
                                            "\"operator_name\": \"MedianFilter_L2\"",
                                            "\"operator_name\": \"BilateralFilter_L2\"",
                                            "\"operator_name\": \"SubpixelME_L2\"",
                                            "\"operator_name\": \"MVReplace_L2\"",
                                            "\"operator_name\": \"BlockMatch_L2\"",
                                            "\"cycle_count_before\"",
                                            "\"cycle_count_after\"",
                                            "\"time_ms\"",
                                        });
}

} // namespace
