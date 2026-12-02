/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "mlel/pipeline.hpp"
#include "mlel/tensor.hpp"
#include "mlel/utils.hpp"
#include "vulkan_test_utils.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include <vulkan/vulkan_beta.h>

namespace mlsdk::el::tests {

using namespace utilities;

namespace {

using mlsdk::el::tests::createDevice;

vk::raii::Instance createInstance(vk::raii::Context &ctx, std::vector<const char *> enabledLayers = {},
                                  std::vector<const char *> enabledExtensions = {}) {
    const vk::ApplicationInfo applicationInfo{
        "ML Emulation Layer",            // application name
        VK_MAKE_API_VERSION(1, 3, 0, 0), // application version
        "ML Emulation Layer",            // engine name
        VK_MAKE_API_VERSION(1, 3, 0, 0), // engine version
        VK_API_VERSION_1_3,              // api version
    };
    vk::InstanceCreateFlags flags{};
    const auto extensionProperties = ctx.enumerateInstanceExtensionProperties();
    if (mlsdk::el::utils::hasExtension(extensionProperties, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        enabledExtensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        flags = vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
    }

    const vk::InstanceCreateInfo instanceCreateInfo{
        flags,                                           // flags
        &applicationInfo,                                // application info
        static_cast<uint32_t>(enabledLayers.size()),     // enabled layer count
        enabledLayers.data(),                            // enabled layers
        static_cast<uint32_t>(enabledExtensions.size()), // enabled extension count
        enabledExtensions.data(),                        // enabled extensions
    };

    return vk::raii::Instance{ctx, instanceCreateInfo};
}

bool hasExtensionProperties(const vk::raii::PhysicalDevice &physicalDevice,
                            const std::vector<const char *> &extensions) {
    const auto extensionProperties = physicalDevice.enumerateDeviceExtensionProperties();
    return std::all_of(extensions.begin(), extensions.end(), [&](const auto &extension) {
        return mlsdk::el::utils::hasExtension(extensionProperties, extension);
    });
}

std::array<const float, 16> queuePriorities = {1.0f};

std::vector<vk::DeviceQueueCreateInfo> getQueueCreateInfo(const vk::raii::PhysicalDevice &physicalDevice,
                                                          const vk::QueueFlags flags) {
    std::vector<vk::DeviceQueueCreateInfo> queueCreateInfo;
    const auto queueFamilyProperties = physicalDevice.getQueueFamilyProperties();

    for (uint32_t i = 0; i < queueFamilyProperties.size(); i++) {
        const auto &property = queueFamilyProperties[i];

        if (property.queueFlags & flags) {
            queueCreateInfo.push_back(vk::DeviceQueueCreateInfo{
                {},                     // flags
                i,                      // queue family index
                property.queueCount,    // queue count
                queuePriorities.data(), // queue priorities
            });
        }
    }

    return queueCreateInfo;
}

std::tuple<vk::raii::Device, vk::raii::PhysicalDevice>
createDevice(vk::raii::Instance &instance, const std::vector<const char *> &enabledExtensions = {}) {
    for (const auto &physicalDevice : vk::raii::PhysicalDevices{instance}) {
        // Verify that device supports compute queues
        const auto queueCreateInfo = getQueueCreateInfo(physicalDevice, vk::QueueFlagBits::eCompute);
        if (queueCreateInfo.empty()) {
            continue;
        }
        auto deviceExtensions = enabledExtensions;
        const auto extensionProperties = physicalDevice.enumerateDeviceExtensionProperties();
        if (mlsdk::el::utils::hasExtension(extensionProperties, VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME)) {
            deviceExtensions.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
        }

        // Verify that device supports all enabled extensions
        if (!hasExtensionProperties(physicalDevice, deviceExtensions)) {
            continue;
        }

        vk::DeviceCreateInfo deviceCreateInfo{
            {},                                             // flags
            static_cast<uint32_t>(queueCreateInfo.size()),  // queue create info count
            queueCreateInfo.data(),                         // queue create infos
            0,                                              // enabled layer count
            nullptr,                                        // enabled layers
            static_cast<uint32_t>(deviceExtensions.size()), // enabled extension count
            deviceExtensions.data(),                        // enabled extensions
        };

        vk::PhysicalDeviceTensorFeaturesARM tensors{};
        if (std::any_of(deviceExtensions.begin(), deviceExtensions.end(), [](const char *extension) {
                return std::strcmp(extension, VK_ARM_TENSORS_EXTENSION_NAME) == 0;
            })) {
            tensors.tensors = VK_TRUE;
            tensors.shaderTensorAccess = VK_TRUE;
            deviceCreateInfo.pNext = &tensors;
        }

        return {vk::raii::Device{physicalDevice, deviceCreateInfo}, physicalDevice};
    };
    throw std::runtime_error("Could not create device");
}

vk::raii::TensorARM createTensor(vk::raii::Device &device, const std::vector<int64_t> &dimensions,
                                 const std::vector<int64_t> &strides) {
    vk::TensorDescriptionARM tensorDescription{
        vk::TensorTilingARM::eLinear,        // tiling
        vk::Format::eR8Sint,                 // format
        uint32_t(dimensions.size()),         // dimensions count
        dimensions.data(),                   // dimensions
        nullptr,                             // strides
        vk::TensorUsageFlagBitsARM::eShader, // usage flags
    };

    if (!strides.empty()) {
        tensorDescription.setPStrides(strides.data());
    }

    const vk::TensorCreateInfoARM tensorCreateInfo{
        {},                          // flags
        &tensorDescription,          // tensor description
        vk::SharingMode::eExclusive, // sharing mode
        0,                           // queue family index count
        nullptr                      // queue family indices
    };

    return {device, tensorCreateInfo};
}

vk::MemoryRequirements2 getTensorMemoryRequirements(vk::raii::Device &device, const vk::raii::TensorARM &tensor) {
    const vk::TensorMemoryRequirementsInfoARM requirementsInfo{
        *tensor,
    };
    vk::MemoryRequirements2 memoryRequirements = device.getTensorMemoryRequirementsARM(requirementsInfo);

    return memoryRequirements;
}

vk::raii::DeviceMemory allocateTensorMemory(vk::raii::Device &device, vk::raii::PhysicalDevice &physicalDevice,
                                            const vk::raii::TensorARM &tensor) {
    const auto requirements = getTensorMemoryRequirements(device, tensor);
    const auto memoryProperties = physicalDevice.getMemoryProperties();

    uint32_t memoryTypeIndex = 0;
    for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
        if (!((1U << i) & requirements.memoryRequirements.memoryTypeBits)) {
            continue;
        }
        if (memoryProperties.memoryTypes[i].propertyFlags & vk::MemoryPropertyFlagBits::eHostCoherent) {
            memoryTypeIndex = i;
            break;
        }
    }
    // Allocate memory
    const vk::MemoryAllocateInfo allocateInfo{
        requirements.memoryRequirements.size, // size
        memoryTypeIndex,                      // memory type index
    };
    vk::raii::DeviceMemory deviceMemory{device, allocateInfo};

    return deviceMemory;
}

void bindTensor(vk::raii::Device &device, const vk::raii::TensorARM &tensor, const vk::raii::DeviceMemory &memory) {
    const vk::BindTensorMemoryInfoARM bindInfo{
        *tensor, // tensor
        *memory, // device memory
        {}       // memory offset
    };

    device.bindTensorMemoryARM(bindInfo);
}

vk::raii::TensorViewARM createTensorView(vk::raii::Device &device, const vk::raii::TensorARM &tensor,
                                         vk::Format format) {
    const vk::TensorViewCreateInfoARM tensorViewCreateInfo{
        {},      // flags
        *tensor, // tensor
        format,  // format
    };
    vk::raii::TensorViewARM tensorView{device, tensorViewCreateInfo};

    return tensorView;
}

TEST(MLEmulationLayerForVulkan, EnumerateLayers) { // cppcheck-suppress syntaxError
    vk::raii::Context ctx{};

    const auto layerProperties = ctx.enumerateInstanceLayerProperties();

    for (const auto &property : layerProperties) {
        std::cout << "name=" << property.layerName << ", description=" << property.description << std::endl;
    }
}

TEST(MLEmulationLayerForVulkan, EnumerateInstanceExtensions) {
    vk::raii::Context ctx{};

    const auto extensionProperties = ctx.enumerateInstanceExtensionProperties();

    for (const auto &property : extensionProperties) {
        std::cout << "name=" << property.extensionName << std::endl;
    }
}

TEST(MLEmulationLayerForVulkan, CreateInstance) {
    vk::raii::Context ctx{};
    [[maybe_unused]] auto instance = createInstance(ctx, {"VK_LAYER_ML_Tensor_Emulation"});
}

TEST(MLEmulationLayerForVulkan, EnumeratePhysicalDevices) {
    vk::raii::Context ctx{};
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Tensor_Emulation"}, {});
    auto physicalDevices = vk::raii::PhysicalDevices{instance};

    std::cout << "Physical devices:" << std::endl;
    for (auto &physicalDevice : physicalDevices) {
        std::cout << "  Handle=" << (*physicalDevice) << std::endl;

        vk::PhysicalDeviceProperties physicalDeviceProperties = physicalDevice.getProperties();
        std::cout << "  Name=" << physicalDeviceProperties.deviceName << std::endl;
        std::cout << "  Type=" << vk::to_string(physicalDeviceProperties.deviceType) << std::endl;

        std::cout << "  Queue families:" << std::endl;
        auto queueFamilyProperties = physicalDevice.getQueueFamilyProperties();
        for (auto &property : queueFamilyProperties) {
            std::cout << "    flags=" << vk::to_string(property.queueFlags) << ", count=" << property.queueCount
                      << std::endl;
        }

        std::cout << "  Extensions:" << std::endl;
        auto extensionProperties = physicalDevice.enumerateDeviceExtensionProperties();
        for (const auto &property : extensionProperties) {
            std::cout << "    name=" << property.extensionName << std::endl;
        }
    }
}

TEST(MLEmulationLayerForVulkan, CreateDevice) {
    vk::raii::Context ctx{};
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Tensor_Emulation"});
    auto [device, physicalDevice] = createDevice(instance);
}

TEST(MLEmulationLayerForVulkan, CreateDeviceWithUnifiedFeatureStructs) {
    const std::vector<const char *> layers = {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"};
    const std::vector<const char *> extensions = {
        VK_ARM_DATA_GRAPH_EXTENSION_NAME,
        VK_ARM_DATA_GRAPH_INSTRUCTION_SET_TOSA_EXTENSION_NAME,
        VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME,
        VK_ARM_TENSORS_EXTENSION_NAME,
    };

    auto context = std::make_shared<vk::raii::Context>();
    auto instance = std::make_shared<Instance>(context, layers);
    auto physicalDevice = std::make_shared<PhysicalDevice>(instance, extensions);

    vk::PhysicalDeviceVulkan13Features unified13{};
    vk::PhysicalDeviceVulkan12Features unified12{};
    unified12.shaderFloat16 = VK_TRUE;
    unified12.pNext = &unified13;
    auto graphFeatures = (&(*physicalDevice))
                             .getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceTensorFeaturesARM,
                                           vk::PhysicalDeviceDataGraphFeaturesARM>();
    unified13.pNext = &graphFeatures.get<vk::PhysicalDeviceTensorFeaturesARM>();
    vk::PhysicalDeviceVulkan11Features unified11{};
    unified11.pNext = &unified12;
    vk::PhysicalDeviceFeatures2 features2{};
    features2.pNext = &unified11;

    auto device = std::make_shared<Device>(physicalDevice, extensions, &features2);

    auto graph = makeMaxPoolProfilingGraph(device);
    submitGraphWithoutFence(device, graph, true);
}

TEST(MLEmulationLayerForVulkan, CreateDeviceWithIndividualPromotedFeatureStructs) {
    const std::vector<const char *> layers = {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"};
    const std::vector<const char *> extensions = {
        VK_ARM_DATA_GRAPH_EXTENSION_NAME,
        VK_ARM_DATA_GRAPH_INSTRUCTION_SET_TOSA_EXTENSION_NAME,
        VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME,
        VK_ARM_TENSORS_EXTENSION_NAME,
    };

    auto context = std::make_shared<vk::raii::Context>();
    auto instance = std::make_shared<Instance>(context, layers);
    auto physicalDevice = std::make_shared<PhysicalDevice>(instance, extensions);

    vk::PhysicalDeviceShaderFloat16Int8Features individualFloat16Int8{};
    individualFloat16Int8.shaderFloat16 = VK_TRUE;
    auto graphFeatures = (&(*physicalDevice))
                             .getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceTensorFeaturesARM,
                                           vk::PhysicalDeviceDataGraphFeaturesARM>();
    individualFloat16Int8.pNext = &graphFeatures.get<vk::PhysicalDeviceTensorFeaturesARM>();
    vk::PhysicalDeviceFeatures2 features2{};
    features2.pNext = &individualFloat16Int8;

    auto device = std::make_shared<Device>(physicalDevice, extensions, &features2);

    auto graph = makeMaxPoolProfilingGraph(device);
    submitGraphWithoutFence(device, graph, true);
}

TEST(MLEmulationLayerForVulkan, ToolingInfo) {
    vk::raii::Context ctx{};
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"});
    auto [device, physicalDevice] = createDevice(instance, {VK_EXT_TOOLING_INFO_EXTENSION_NAME});

    auto tools = physicalDevice.getToolPropertiesEXT();

    bool graphLayerTool = false;
    bool tensorLayerTool = false;

    for (auto t : tools) {
        tensorLayerTool |= std::strcmp(t.name, "Tensor Layer") == 0;
        graphLayerTool |= std::strcmp(t.name, "Graph Layer") == 0;
    }

    ASSERT_TRUE(graphLayerTool && tensorLayerTool) << "Tooling Info feature failed!";
}

TEST(MLEmulationLayerForVulkan, CheckTensorFeature) {
    vk::raii::Context ctx{};
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Tensor_Emulation"});
    auto [device, physicalDevice] = createDevice(instance);
    auto features = physicalDevice.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceTensorFeaturesARM,
                                                vk::PhysicalDeviceVulkan12Features>();
    const auto &tensorFeature = features.template get<vk::PhysicalDeviceTensorFeaturesARM>();
    const auto &nativeFeatures = features.get<vk::PhysicalDeviceVulkan12Features>();
    const bool supportsTensors =
        nativeFeatures.bufferDeviceAddress && features.get<vk::PhysicalDeviceFeatures2>().features.shaderInt64;
    EXPECT_EQ(tensorFeature.tensors, supportsTensors);
    EXPECT_EQ(tensorFeature.tensorNonPacked, supportsTensors);
    EXPECT_EQ(tensorFeature.shaderTensorAccess, supportsTensors);
    EXPECT_EQ(tensorFeature.shaderStorageTensorArrayDynamicIndexing,
              features.get<vk::PhysicalDeviceFeatures2>().features.shaderUniformBufferArrayDynamicIndexing);
    EXPECT_EQ(tensorFeature.shaderStorageTensorArrayNonUniformIndexing,
              features.get<vk::PhysicalDeviceVulkan12Features>().shaderUniformBufferArrayNonUniformIndexing);
    auto updateAfterBind = nativeFeatures.descriptorBindingUniformBufferUpdateAfterBind;
    EXPECT_EQ(tensorFeature.descriptorBindingStorageTensorUpdateAfterBind, updateAfterBind);
}

TEST(MLEmulationLayerForVulkan, CheckGraphShaderModuleFeatures) {
    vk::raii::Context ctx{};
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"},
                                   {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME});
    const auto physicalDevices = vk::raii::PhysicalDevices{instance};
    ASSERT_FALSE(physicalDevices.empty());
    for (const auto &physical : physicalDevices) {
        const auto *dispatch = physical.getDispatcher();
        for (const auto query : {dispatch->vkGetPhysicalDeviceFeatures2, dispatch->vkGetPhysicalDeviceFeatures2KHR}) {
            ASSERT_NE(query, nullptr);
            VkPhysicalDeviceVulkan12Features native{};
            native.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &native, {}};
            query(*physical, &features);
            const bool supported = features.features.shaderInt64 && native.bufferDeviceAddress && native.shaderInt8 &&
                                   native.storageBuffer8BitAccess;
            const auto updateAfterBind = native.descriptorBindingUniformBufferUpdateAfterBind;
            const auto shaderInt64 = features.features.shaderInt64;
            EXPECT_EQ(features.pNext, &native);
            EXPECT_EQ(native.pNext, nullptr);

            VkPhysicalDeviceFeatures2 coreOnly{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, nullptr, {}};
            query(*physical, &coreOnly);
            EXPECT_EQ(coreOnly.features.shaderInt64, shaderInt64);
            EXPECT_EQ(coreOnly.pNext, nullptr);

            VkPhysicalDeviceDataGraphFeaturesARM graph{};
            graph.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM;
            graph.pNext = &native;
            features.pNext = &graph;
            query(*physical, &features);
            EXPECT_TRUE(graph.dataGraph);
            EXPECT_EQ(graph.dataGraphShaderModule, supported);
            EXPECT_EQ(graph.dataGraphUpdateAfterBind, updateAfterBind);
            EXPECT_EQ(features.features.shaderInt64, shaderInt64);
            EXPECT_EQ(features.pNext, &graph);
            EXPECT_EQ(graph.pNext, &native);
            EXPECT_EQ(native.pNext, nullptr);
        }
    }
}

VKAPI_ATTR vk::Bool32 VKAPI_CALL collectFeatureValidationError(vk::DebugUtilsMessageSeverityFlagBitsEXT,
                                                               vk::DebugUtilsMessageTypeFlagsEXT,
                                                               const vk::DebugUtilsMessengerCallbackDataEXT *data,
                                                               void *userData) {
    static_cast<std::vector<std::string> *>(userData)->emplace_back(data->pMessage);
    return VK_TRUE;
}

TEST(MLEmulationLayerForVulkan, TensorDynamicIndexingEnablesUniformBufferFeature) {
    vk::raii::Context ctx{};
    const auto layers = ctx.enumerateInstanceLayerProperties();
    if (std::none_of(layers.begin(), layers.end(), [](const auto &layer) {
            return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0;
        })) {
        GTEST_SKIP() << "Validation layer is required to check enabled downstream features";
    }
    // Validation must see the device and shader after the tensor layer has translated them.
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Tensor_Emulation", "VK_LAYER_KHRONOS_validation"},
                                   {VK_EXT_DEBUG_UTILS_EXTENSION_NAME});
    std::vector<std::string> errors;
    const vk::DebugUtilsMessengerCreateInfoEXT messengerInfo{{},
                                                             vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
                                                             vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
                                                             collectFeatureValidationError,
                                                             &errors};
    const vk::raii::DebugUtilsMessengerEXT messenger{instance, messengerInfo};

    for (const auto &physicalDevice : vk::raii::PhysicalDevices{instance}) {
        const auto supported =
            physicalDevice.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceTensorFeaturesARM>();
        if (!supported.get<vk::PhysicalDeviceTensorFeaturesARM>().shaderStorageTensorArrayDynamicIndexing) {
            continue;
        }
        const auto queueInfos = getQueueCreateInfo(physicalDevice, vk::QueueFlagBits::eCompute);
        if (queueInfos.empty()) {
            continue;
        }
        std::vector<const char *> extensions{VK_ARM_TENSORS_EXTENSION_NAME};
        if (mlsdk::el::utils::hasExtension(physicalDevice.enumerateDeviceExtensionProperties(),
                                           VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME)) {
            extensions.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
        }
        const auto spirv = compileGlsl(R"(
#version 460
layout(local_size_x = 1) in;
layout(set = 0, binding = 0) uniform Source { uint value; } sources[2];
layout(set = 0, binding = 1) buffer Result { uint value; } result;
layout(push_constant) uniform Selection { uint index; } selection;
void main() { result.value = sources[selection.index].value; }
)");
        // Cover both ways to supply core features, and the case where none were supplied.
        enum class FeatureSource { Features2, EnabledFeatures, None };
        for (const auto featureSource :
             {FeatureSource::Features2, FeatureSource::EnabledFeatures, FeatureSource::None}) {
            SCOPED_TRACE(static_cast<int>(featureSource));
            vk::PhysicalDeviceFeatures coreFeatures{};
            vk::PhysicalDeviceFeatures2 features2{};
            vk::PhysicalDeviceTensorFeaturesARM tensors{};
            tensors.tensors = VK_TRUE;
            tensors.shaderTensorAccess = VK_TRUE;
            tensors.shaderStorageTensorArrayDynamicIndexing = VK_TRUE;
            features2.pNext = &tensors;
            vk::DeviceCreateInfo createInfo{};
            createInfo.queueCreateInfoCount = static_cast<uint32_t>(queueInfos.size());
            createInfo.pQueueCreateInfos = queueInfos.data();
            createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
            createInfo.ppEnabledExtensionNames = extensions.data();
            createInfo.pNext = featureSource == FeatureSource::Features2 ? static_cast<void *>(&features2) : &tensors;
            createInfo.pEnabledFeatures = featureSource == FeatureSource::EnabledFeatures ? &coreFeatures : nullptr;
            const vk::raii::Device device{physicalDevice, createInfo};
            // This native shader probes the actual enabled feature. It must be valid even
            // though the application requested only the corresponding tensor feature.
            const vk::ShaderModuleCreateInfo shaderInfo{{}, spirv.size() * sizeof(uint32_t), spirv.data()};
            EXPECT_NO_THROW((vk::raii::ShaderModule{device, shaderInfo}));
            EXPECT_FALSE(features2.features.shaderUniformBufferArrayDynamicIndexing);
            EXPECT_FALSE(coreFeatures.shaderUniformBufferArrayDynamicIndexing);
            EXPECT_EQ(features2.pNext, &tensors);
            EXPECT_EQ(tensors.pNext, nullptr);
            for (const auto &error : errors) {
                ADD_FAILURE() << error;
            }
            errors.clear();
        }
        return;
    }
    GTEST_SKIP() << "Dynamic tensor descriptor indexing is not supported";
}

TEST(MLEmulationLayerForVulkan, TensorNonUniformIndexingEnablesUniformBufferFeature) {
    vk::raii::Context ctx{};
    const auto layers = ctx.enumerateInstanceLayerProperties();
    if (std::none_of(layers.begin(), layers.end(), [](const auto &layer) {
            return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0;
        })) {
        GTEST_SKIP() << "Validation layer is required to check enabled downstream features";
    }
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Tensor_Emulation", "VK_LAYER_KHRONOS_validation"},
                                   {VK_EXT_DEBUG_UTILS_EXTENSION_NAME});
    std::vector<std::string> errors;
    const vk::DebugUtilsMessengerCreateInfoEXT messengerInfo{{},
                                                             vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
                                                             vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
                                                             collectFeatureValidationError,
                                                             &errors};
    const vk::raii::DebugUtilsMessengerEXT messenger{instance, messengerInfo};

    for (const auto &physicalDevice : vk::raii::PhysicalDevices{instance}) {
        const auto supported =
            physicalDevice.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceTensorFeaturesARM>();
        const auto &tensorFeatures = supported.get<vk::PhysicalDeviceTensorFeaturesARM>();
        if (!tensorFeatures.shaderStorageTensorArrayNonUniformIndexing) {
            continue;
        }
        const auto queueInfos = getQueueCreateInfo(physicalDevice, vk::QueueFlagBits::eCompute);
        if (queueInfos.empty()) {
            continue;
        }
        std::vector<const char *> extensions{VK_ARM_TENSORS_EXTENSION_NAME};
        if (mlsdk::el::utils::hasExtension(physicalDevice.enumerateDeviceExtensionProperties(),
                                           VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME)) {
            extensions.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
        }
        for (const bool dynamicIndexing : {false, true}) {
            if (dynamicIndexing && !tensorFeatures.shaderStorageTensorArrayDynamicIndexing) {
                continue;
            }
            SCOPED_TRACE(dynamicIndexing);
            std::string shader = R"(
#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(local_size_x = 2) in;
layout(set = 0, binding = 0) uniform Source { uint value; } sources[2];
layout(set = 0, binding = 1) buffer Result { uint values[2]; } result;
layout(push_constant) uniform Selection { uint index; } selection;
void main() {
    uint value = sources[nonuniformEXT(gl_LocalInvocationID.x)].value;
)";
            if (dynamicIndexing) {
                shader += "value += sources[selection.index].value;\n";
            }
            shader += "result.values[gl_LocalInvocationID.x] = value; }\n";
            const auto spirv = compileGlsl(shader);
            enum class FeatureSource { Vulkan12, DescriptorIndexing, None };
            for (const auto featureSource :
                 {FeatureSource::Vulkan12, FeatureSource::DescriptorIndexing, FeatureSource::None}) {
                SCOPED_TRACE(static_cast<int>(featureSource));
                vk::PhysicalDeviceFeatures2 features2{};
                vk::PhysicalDeviceVulkan12Features vulkan12{};
                vk::PhysicalDeviceDescriptorIndexingFeatures indexing{};
                vk::PhysicalDeviceTensorFeaturesARM tensors{};
                tensors.tensors = VK_TRUE;
                tensors.shaderTensorAccess = VK_TRUE;
                tensors.shaderStorageTensorArrayDynamicIndexing = dynamicIndexing;
                tensors.shaderStorageTensorArrayNonUniformIndexing = VK_TRUE;
                if (featureSource == FeatureSource::Vulkan12) {
                    tensors.pNext = &vulkan12;
                } else if (featureSource == FeatureSource::DescriptorIndexing) {
                    tensors.pNext = &indexing;
                }
                features2.pNext = &tensors;
                vk::DeviceCreateInfo createInfo{};
                createInfo.queueCreateInfoCount = static_cast<uint32_t>(queueInfos.size());
                createInfo.pQueueCreateInfos = queueInfos.data();
                createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
                createInfo.ppEnabledExtensionNames = extensions.data();
                createInfo.pNext = &features2;
                const auto originalFeatures = features2;
                const auto originalTensors = tensors;
                const auto originalVulkan12 = vulkan12;
                const auto originalIndexing = indexing;
                const vk::raii::Device device{physicalDevice, createInfo};
                // A native shader checks the actual downstream features independently
                // of TensorARM shader lowering. Only tensor features were requested.
                const vk::ShaderModuleCreateInfo shaderInfo{{}, spirv.size() * sizeof(uint32_t), spirv.data()};
                EXPECT_NO_THROW((vk::raii::ShaderModule{device, shaderInfo}));
                EXPECT_EQ(features2, originalFeatures);
                EXPECT_EQ(tensors, originalTensors);
                EXPECT_EQ(vulkan12, originalVulkan12);
                EXPECT_EQ(indexing, originalIndexing);
                for (const auto &error : errors) {
                    ADD_FAILURE() << error;
                }
                errors.clear();
            }
        }
        return;
    }
    GTEST_SKIP() << "Non-uniform tensor descriptor indexing is not supported";
}

TEST(MLEmulationLayerForVulkan, TensorUpdateAfterBindEnablesUniformBufferFeature) {
    vk::raii::Context ctx{};
    const auto layers = ctx.enumerateInstanceLayerProperties();
    if (std::none_of(layers.begin(), layers.end(), [](const auto &layer) {
            return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0;
        })) {
        GTEST_SKIP() << "Validation layer is required to check enabled downstream features";
    }
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Tensor_Emulation", "VK_LAYER_KHRONOS_validation"},
                                   {VK_EXT_DEBUG_UTILS_EXTENSION_NAME});
    std::vector<std::string> errors;
    const vk::DebugUtilsMessengerCreateInfoEXT messengerInfo{{},
                                                             vk::DebugUtilsMessageSeverityFlagBitsEXT::eError,
                                                             vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation,
                                                             collectFeatureValidationError,
                                                             &errors};
    const vk::raii::DebugUtilsMessengerEXT messenger{instance, messengerInfo};

    for (const auto &physicalDevice : vk::raii::PhysicalDevices{instance}) {
        const auto supported =
            physicalDevice.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceTensorFeaturesARM>();
        const auto &tensorFeatures = supported.get<vk::PhysicalDeviceTensorFeaturesARM>();
        if (!tensorFeatures.descriptorBindingStorageTensorUpdateAfterBind) {
            continue;
        }
        const auto queueInfos = getQueueCreateInfo(physicalDevice, vk::QueueFlagBits::eCompute);
        if (queueInfos.empty()) {
            continue;
        }
        std::vector<const char *> extensions{VK_ARM_TENSORS_EXTENSION_NAME};
        if (mlsdk::el::utils::hasExtension(physicalDevice.enumerateDeviceExtensionProperties(),
                                           VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME)) {
            extensions.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
        }
        enum class FeatureSource { Vulkan12, DescriptorIndexing, None };
        for (const auto featureSource :
             {FeatureSource::Vulkan12, FeatureSource::DescriptorIndexing, FeatureSource::None}) {
            for (const bool nonUniform : {false, true}) {
                if (nonUniform && !tensorFeatures.shaderStorageTensorArrayNonUniformIndexing) {
                    continue;
                }
                SCOPED_TRACE(static_cast<int>(featureSource));
                SCOPED_TRACE(nonUniform);
                vk::PhysicalDeviceFeatures2 features2{};
                vk::PhysicalDeviceVulkan12Features vulkan12{};
                vk::PhysicalDeviceDescriptorIndexingFeatures indexing{};
                vk::PhysicalDeviceTensorFeaturesARM tensors{};
                tensors.tensors = VK_TRUE;
                tensors.shaderTensorAccess = VK_TRUE;
                tensors.descriptorBindingStorageTensorUpdateAfterBind = VK_TRUE;
                tensors.shaderStorageTensorArrayNonUniformIndexing = nonUniform;
                if (featureSource == FeatureSource::Vulkan12) {
                    tensors.pNext = &vulkan12;
                } else if (featureSource == FeatureSource::DescriptorIndexing) {
                    tensors.pNext = &indexing;
                }
                features2.pNext = &tensors;
                const vk::DeviceCreateInfo createInfo{{}, queueInfos, {}, extensions, nullptr, &features2};
                const auto originalFeatures = features2;
                const auto originalTensors = tensors;
                const auto originalVulkan12 = vulkan12;
                const auto originalIndexing = indexing;
                const vk::raii::Device device{physicalDevice, createInfo};
                // Use a native uniform-buffer binding so validation checks the enabled
                // feature even if the tensor layer were to strip the binding flag.
                const vk::DescriptorSetLayoutBinding binding{0, vk::DescriptorType::eUniformBuffer, 1,
                                                             vk::ShaderStageFlagBits::eCompute};
                const vk::DescriptorBindingFlags flag = vk::DescriptorBindingFlagBits::eUpdateAfterBind;
                const vk::DescriptorSetLayoutBindingFlagsCreateInfo flags{1, &flag};
                const vk::DescriptorSetLayoutCreateInfo layoutInfo{
                    vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool, 1, &binding, &flags};
                EXPECT_NO_THROW((vk::raii::DescriptorSetLayout{device, layoutInfo}));
                EXPECT_EQ(features2, originalFeatures);
                EXPECT_EQ(tensors, originalTensors);
                EXPECT_EQ(vulkan12, originalVulkan12);
                EXPECT_EQ(indexing, originalIndexing);
                for (const auto &error : errors) {
                    ADD_FAILURE() << error;
                }
                errors.clear();
            }
        }
        return;
    }
    GTEST_SKIP() << "Tensor update-after-bind is not supported";
}

TEST(MLEmulationLayerForVulkan, CreateTensor) {
    vk::raii::Context ctx{};
    auto instance = createInstance(ctx, {"VK_LAYER_ML_Tensor_Emulation"});
    auto [device, physicalDevice] = createDevice(instance, {VK_ARM_TENSORS_EXTENSION_NAME});

    vk::raii::TensorARM tensor = createTensor(device, {1, 32, 32, 3}, {});
    vk::raii::DeviceMemory memory = allocateTensorMemory(device, physicalDevice, tensor);
    bindTensor(device, tensor, memory);

    [[maybe_unused]] auto tensorView = createTensorView(device, tensor, vk::Format::eR8Sint);
}

TEST(MLEmulationLayerForVulkan, ApplicationFixedAddressAllocation) {
    auto device = createDevice();
    const auto &vkDevice = &(*device);
    const auto &vkPhysicalDevice = &(*device->getPhysicalDevice());

    const auto features =
        vkPhysicalDevice.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan12Features>();
    if (!features.template get<vk::PhysicalDeviceVulkan12Features>().bufferDeviceAddressCaptureReplay) {
        GTEST_SKIP() << "Device does not support BDA capture/replay";
    }

    const auto memSize = 0x4000;
    auto memAddr = uint64_t{};
    auto goodIndex = uint32_t{};

    // First allocate freely so we can get a valid GPU address and index
    auto flagsInfo = vk::MemoryAllocateFlagsInfo{vk::MemoryAllocateFlagBits::eDeviceAddress |
                                                 vk::MemoryAllocateFlagBits::eDeviceAddressCaptureReplay};
    auto addrInfo = vk::MemoryOpaqueCaptureAddressAllocateInfo{0x0, &flagsInfo};

    const auto memoryTypeIndices =
        device->getPhysicalDevice()->getMemoryTypeIndices(vk::MemoryPropertyFlagBits::eDeviceLocal, 0xffffffff);
    for (auto index : memoryTypeIndices) {
        try {
            const auto memoryAllocateInfo = vk::MemoryAllocateInfo{memSize, index, &addrInfo};
            const auto devMem = vk::raii::DeviceMemory{vkDevice, memoryAllocateInfo};

            memAddr = vkDevice.getMemoryOpaqueCaptureAddress(vk::DeviceMemoryOpaqueCaptureAddressInfo{devMem});
            goodIndex = index;
            break;
        } catch (const vk::OutOfDeviceMemoryError &) {
            // Ignore exception and try next memory index
        }
    }

    ASSERT_TRUE(memAddr != 0x0) << "Failed to allocate any memory or failed to acquire initial memory address";

    // Allocate at the fixed address
    {
        addrInfo.opaqueCaptureAddress = memAddr;
        const auto memoryAllocateInfo = vk::MemoryAllocateInfo{memSize, goodIndex, &addrInfo};
        const auto devMem = vk::raii::DeviceMemory{vkDevice, memoryAllocateInfo};

        const auto newMemAddr =
            vkDevice.getMemoryOpaqueCaptureAddress(vk::DeviceMemoryOpaqueCaptureAddressInfo{devMem});
        ASSERT_TRUE(newMemAddr == memAddr) << "Memory address does not match requested";
    }

    // Allocate again but with allocation pNext chain reversed
    {
        addrInfo = vk::MemoryOpaqueCaptureAddressAllocateInfo{memAddr};
        flagsInfo = vk::MemoryAllocateFlagsInfo{vk::MemoryAllocateFlagBits::eDeviceAddress |
                                                    vk::MemoryAllocateFlagBits::eDeviceAddressCaptureReplay,
                                                0x0, &addrInfo};
        const auto memoryAllocateInfo = vk::MemoryAllocateInfo{memSize, goodIndex, &flagsInfo};
        const auto devMem = vk::raii::DeviceMemory{vkDevice, memoryAllocateInfo};

        const auto newMemAddr =
            vkDevice.getMemoryOpaqueCaptureAddress(vk::DeviceMemoryOpaqueCaptureAddressInfo{devMem});
        ASSERT_TRUE(newMemAddr == memAddr) << "Memory address does not match requested";
    }
}

} // namespace
} // namespace mlsdk::el::tests
