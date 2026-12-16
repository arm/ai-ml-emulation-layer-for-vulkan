/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

/*******************************************************************************
 * Includes
 *******************************************************************************/

#include "mlel/log.hpp"
#include "mlel/vulkan_allocator.hpp"

#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.hpp>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

/*****************************************************************************
 * Vulkan Layer
 *****************************************************************************/

namespace mlsdk::el::layer {

#if defined(_WIN32)
#    define MLEL_EXPORT
#else
#    define MLEL_EXPORT __attribute__((visibility("default")))
#endif

static inline mlsdk::el::log::Log layerLog("VMEL_COMMON_SEVERITY", "Layer");

template <typename T> struct LinkedType {
    LinkedType() : parent(nullptr), current(nullptr) {}
    LinkedType(VkBaseOutStructure *parent, T *current) : parent(parent), current(current) {}
    VkBaseOutStructure *parent;
    T *current;
};

template <class T, class U> static T *findTypeMutable(U *ptr, VkStructureType type) {
    auto *p = reinterpret_cast<VkBaseOutStructure *>(ptr);

    while (p != nullptr) {
        if (p->sType == type) {
            return reinterpret_cast<T *>(p);
        }
        p = p->pNext;
    }

    return nullptr;
}

template <class T, class U> static const T *findType(const U *ptr, const VkStructureType type) {
    const auto *p = reinterpret_cast<const VkBaseInStructure *>(ptr);

    while (p != nullptr) {
        if (p->sType == type) {
            return reinterpret_cast<const T *>(p);
        }
        p = p->pNext;
    }

    return nullptr;
}

template <typename T, class U> static LinkedType<T> findLinkedType(U *ptr, const VkStructureType type) {
    auto *p = reinterpret_cast<VkBaseOutStructure *>(ptr);

    VkBaseOutStructure *previous = nullptr;
    while (p != nullptr) {
        if (p->sType == type) {
            return {previous, reinterpret_cast<T *>(p)};
        }
        previous = p;
        p = p->pNext;
    }

    return {};
}

template <class T, class U> static T getType(const U *ptr, const VkStructureType type, const T &defaultType) {
    auto p = findType<T>(ptr, type);
    if (p) {
        return *p;
    }
    return defaultType;
}

template <class T, class U> static const T *removeType(U *ptr, const VkStructureType type) {
    auto *p = reinterpret_cast<VkBaseOutStructure *>(ptr);
    // remove VkStructureType from the pNext chain, header will not be checked
    while (p) {
        if (p->pNext && p->pNext->sType == type) {
            auto typeToRemove = reinterpret_cast<const T *>(p->pNext);
            p->pNext = p->pNext->pNext;
            return typeToRemove;
        }
        p = p->pNext;
    }
    return nullptr;
}

template <class T, class U> static void appendType(T *list, U *node) {
    auto *p = reinterpret_cast<VkBaseOutStructure *>(list);
    while (p->pNext) {
        p = p->pNext;
    }
    p->pNext = reinterpret_cast<VkBaseOutStructure *>(node);
    node->pNext = nullptr;
}

template <class T, class U, class F>
static void replaceOrAppendFeature(U *list, const VkStructureType type, T &storage, const F &apply) {
    const auto *existing = removeType<T>(list, type);
    storage.sType = type;
    if (existing) {
        storage = *existing;
        storage.pNext = nullptr;
    }
    apply(storage);
    appendType(list, &storage);
}

template <typename T, class U> static LinkedType<T> findAndRemoveType(U *ptr, const VkStructureType type) {
    auto node = findLinkedType<T>(ptr, type);
    if (node.current == nullptr) {
        return {};
    }
    node.parent->pNext =
        const_cast<VkBaseOutStructure *>(reinterpret_cast<const VkBaseOutStructure *>(node.current->pNext));
    return node;
}

template <typename T> static void insertType(LinkedType<T> &node) {
    if (node.parent != nullptr) {
        node.parent->pNext = reinterpret_cast<VkBaseOutStructure *>(node.current);
    }
}

template <class T> static std::vector<const VkBaseOutStructure *> dumpVkStructureList(const T *list) {
    std::vector<const VkBaseOutStructure *> vec;
    const auto *p = reinterpret_cast<const VkBaseOutStructure *>(list);
    while (p) {
        p = p->pNext;
        vec.emplace_back(p);
    }
    return vec;
}

template <class T> static void loadVkStructureList(T *list, const std::vector<const VkBaseOutStructure *> &vec) {
    auto *tail = reinterpret_cast<VkBaseOutStructure *>(list);
    for (const auto &pNode : vec) {
        tail->pNext = const_cast<VkBaseOutStructure *>(pNode);
        tail = tail->pNext;
    }
}

template <typename DispatchableType> void checkDispatchable(DispatchableType) {
    static_assert(std::is_same_v<DispatchableType, VkInstance> || std::is_same_v<DispatchableType, VkPhysicalDevice> ||
                      std::is_same_v<DispatchableType, VkDevice> || std::is_same_v<DispatchableType, VkQueue> ||
                      std::is_same_v<DispatchableType, VkCommandBuffer>,
                  "unrecognized dispatchable type");
}

template <typename DispatchableType> void setDispatchTableKey(DispatchableType dispatchable, void *data) {
    checkDispatchable(dispatchable);
    *reinterpret_cast<void **>(dispatchable) = data;
}

template <typename DispatchableType> void *getDispatchTableKey(DispatchableType dispatchable) {
    checkDispatchable(dispatchable);
    return *reinterpret_cast<void **>(dispatchable);
}

/*****************************************************************************
 * Loader
 *****************************************************************************/

class Loader {
  public:
    Loader(const Loader &_loader) = default;
    Loader &operator=(const Loader &) = default;
    ~Loader() = default;

    explicit Loader(std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &_loader) : loader{_loader} {}

    explicit Loader(const VkAllocationCallbacks *_callbacks, VkInstance _instance, PFN_vkGetInstanceProcAddr _gipr)
        : loader{allocateObject<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic>(_callbacks),
                 [=](VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic *toDelete) {
                     destroyObject(_callbacks, toDelete);
                 }} {
        loader->vkGetInstanceProcAddr = _gipr;

        // Manually resolve the *few* instance functions you actually use
        loader->vkEnumeratePhysicalDevices =
            reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(_gipr(_instance, "vkEnumeratePhysicalDevices"));

        loader->vkEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
            _gipr(_instance, "vkEnumerateDeviceExtensionProperties"));

        loader->vkGetPhysicalDeviceProperties =
            reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(_gipr(_instance, "vkGetPhysicalDeviceProperties"));

        loader->vkGetPhysicalDeviceProperties2 =
            reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(_gipr(_instance, "vkGetPhysicalDeviceProperties2"));

        loader->vkGetPhysicalDeviceQueueFamilyProperties =
            reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
                _gipr(_instance, "vkGetPhysicalDeviceQueueFamilyProperties"));

        loader->vkGetPhysicalDeviceFeatures2 =
            reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(_gipr(_instance, "vkGetPhysicalDeviceFeatures2"));

        loader->vkDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(_gipr(_instance, "vkDestroyInstance"));

        loader->vkGetPhysicalDeviceMemoryProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            _gipr(_instance, "vkGetPhysicalDeviceMemoryProperties"));

        loader->vkGetPhysicalDeviceExternalBufferProperties =
            reinterpret_cast<PFN_vkGetPhysicalDeviceExternalBufferProperties>(
                _gipr(_instance, "vkGetPhysicalDeviceExternalBufferProperties"));

        loader->vkGetPhysicalDeviceQueueFamilyProperties2 =
            reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties2>(
                _gipr(_instance, "vkGetPhysicalDeviceQueueFamilyProperties2"));

        loader->vkGetPhysicalDeviceFormatProperties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
            _gipr(_instance, "vkGetPhysicalDeviceFormatProperties2"));

        loader->vkGetPhysicalDeviceImageFormatProperties =
            reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties>(
                _gipr(_instance, "vkGetPhysicalDeviceImageFormatProperties"));

        loader->vkGetPhysicalDeviceImageFormatProperties2 =
            reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
                _gipr(_instance, "vkGetPhysicalDeviceImageFormatProperties2"));

        loader->vkGetPhysicalDeviceToolPropertiesEXT = reinterpret_cast<PFN_vkGetPhysicalDeviceToolPropertiesEXT>(
            _gipr(_instance, "vkGetPhysicalDeviceToolPropertiesEXT"));
    }

    explicit Loader(const VkAllocationCallbacks *_callbacks, VkInstance _instance, PFN_vkGetInstanceProcAddr _gipr,
                    VkDevice _device, PFN_vkGetDeviceProcAddr _gdpr)
        : Loader(_callbacks, _instance, _gipr) {
        loader->vkGetDeviceProcAddr = _gdpr;
        loader->init(VULKAN_HPP_NAMESPACE::Device(_device));
    }

    std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> loader;
};

/*****************************************************************************
 * Instance
 *****************************************************************************/

class Instance : public Loader {
  public:
    explicit Instance(VkInstance _instance, PFN_vkGetInstanceProcAddr _gipr, const VkAllocationCallbacks *_callbacks,
                      PFN_vkGetInstanceProcAddr _nextGetInstanceProcAddr,
                      PFN_GetPhysicalDeviceProcAddr _nextGetPhysicalDevice)
        : Loader(_callbacks, _instance, _gipr), instance{_instance}, callbacks{_callbacks},
          nextGetInstanceProcAddr{_nextGetInstanceProcAddr}, nextGetPhysicalDeviceProcAddr{_nextGetPhysicalDevice} {}
    VkInstance instance;
    const VkAllocationCallbacks *callbacks;
    PFN_vkGetInstanceProcAddr nextGetInstanceProcAddr;
    PFN_GetPhysicalDeviceProcAddr nextGetPhysicalDeviceProcAddr;
};

/*****************************************************************************
 * PhysicalDevice
 *****************************************************************************/

class PhysicalDevice : public Loader {
  public:
    explicit PhysicalDevice(const std::shared_ptr<Instance> &_instance, VkPhysicalDevice _physicalDevice)
        : Loader(*_instance), instance{_instance}, physicalDevice{_physicalDevice} {}

    std::shared_ptr<Instance> instance;
    VkPhysicalDevice physicalDevice;
};

/*****************************************************************************
 * Device
 *****************************************************************************/

class Device : public Loader {
  public:
    explicit Device(const std::shared_ptr<PhysicalDevice> &_physicalDevice, VkDevice _device,
                    PFN_vkGetInstanceProcAddr _gipr, PFN_vkGetDeviceProcAddr _gdpr,
                    const VkAllocationCallbacks *_callbacks)
        : Loader(_callbacks, _physicalDevice->instance->instance, _gipr, _device, _gdpr),
          physicalDevice{_physicalDevice}, device{_device}, callbacks{_callbacks} {}

    std::shared_ptr<PhysicalDevice> physicalDevice;
    VkDevice device;
    const VkAllocationCallbacks *callbacks;
};

/*****************************************************************************
 * CommandPool
 *****************************************************************************/

class CommandPool {
  public:
    explicit CommandPool(const std::shared_ptr<Device> &_device, const VkCommandPoolCreateInfo *_info)
        : device{_device}, queueFamilyIndex{_info->queueFamilyIndex} {}

    std::shared_ptr<Device> device;
    uint32_t queueFamilyIndex;
};

/*****************************************************************************
 * CommandBuffer
 *****************************************************************************/

class CommandBuffer : public Loader {
  public:
    explicit CommandBuffer(const std::shared_ptr<Device> &_device, VkCommandBuffer _commandBuffer,
                           VkCommandPool _commandPool, uint32_t _queueFamilyIndex)
        : Loader(_device->loader), device{_device}, commandBuffer{_commandBuffer}, commandPool{_commandPool},
          queueFamilyIndex{_queueFamilyIndex} {}

    CommandBuffer(const CommandBuffer &) = delete;
    CommandBuffer &operator=(const CommandBuffer &) = delete;

    virtual ~CommandBuffer() { releaseSecondaryCommandBuffers(); }

    template <typename Record> void recordSecondaryCommandBuffer(Record &&record) {
        const VkCommandBuffer secondary = createSecondaryCommandBuffer();
        secondaryCommandBuffers.push_back(secondary);
        VkCommandBufferInheritanceInfo commandBufferInheritanceInfo{};
        commandBufferInheritanceInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        commandBufferInheritanceInfo.pNext = nullptr;
        const VkCommandBufferBeginInfo beginInfo = {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, // type
            nullptr,                                     // next
            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, // flag
            &commandBufferInheritanceInfo                // pInheritanceInfo
        };

        if (loader->vkBeginCommandBuffer(secondary, &beginInfo) != VK_SUCCESS) {
            throw std::runtime_error("Failed to begin recording secondary command buffer!");
        }

        std::forward<Record>(record)(secondary);

        if (loader->vkEndCommandBuffer(secondary) != VK_SUCCESS) {
            throw std::runtime_error("Failed to end secondary command buffer!");
        }
        loader->vkCmdExecuteCommands(commandBuffer, 1, &secondary);
    }

    virtual void resetRecording() {
        releaseSecondaryCommandBuffers();
        secondaryCommandBuffers.clear();
    }

    std::shared_ptr<Device> device;
    VkCommandBuffer commandBuffer;
    VkCommandPool commandPool;
    uint32_t queueFamilyIndex;

    VkPipelineLayout pipelineLayout = {};
    std::map<uint32_t, VkDescriptorSet> descriptorSets;

  private:
    std::vector<VkCommandBuffer> secondaryCommandBuffers;

    void releaseSecondaryCommandBuffers() {
        if (!secondaryCommandBuffers.empty()) {
            loader->vkFreeCommandBuffers(device->device, commandPool,
                                         static_cast<uint32_t>(secondaryCommandBuffers.size()),
                                         secondaryCommandBuffers.data());
        }
    }

    VkCommandBuffer createSecondaryCommandBuffer() const {
        VkCommandBuffer cmd;
        const VkCommandBufferAllocateInfo allocInfo = {
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, // type
            nullptr,                                        // next
            commandPool,                                    // commandPool
            VK_COMMAND_BUFFER_LEVEL_SECONDARY,              // level
            1                                               // count
        };
        if (loader->vkAllocateCommandBuffers(device->device, &allocInfo, &cmd) != VK_SUCCESS) {
            throw std::runtime_error("Failed to allocate secondary command buffer!");
        }
        // initialize internal created dispatchable command buffer with device dispatch table key
        setDispatchTableKey(cmd, getDispatchTableKey(device->device));
        return cmd;
    }
};

/*****************************************************************************
 * ShaderModule
 *****************************************************************************/

class ShaderModule {
  public:
    explicit ShaderModule(const VkShaderModuleCreateInfo *info)
        : code{info->pCode, std::next(info->pCode, static_cast<std::ptrdiff_t>(info->codeSize / sizeof(uint32_t)))} {}

    const std::vector<uint32_t> code;
};

/*****************************************************************************
 * DescriptorSetLayout
 *****************************************************************************/

class DescriptorSetLayout {
  public:
    explicit DescriptorSetLayout(const VkDescriptorSetLayoutCreateInfo *info) : bindings{createBindings(info)} {}

    using Bindings = std::map<uint32_t, VkDescriptorSetLayoutBinding>;
    const Bindings bindings;

  private:
    static Bindings createBindings(const VkDescriptorSetLayoutCreateInfo *info) {
        Bindings newBindings;

        for (uint32_t i = 0; i < info->bindingCount; i++) {
            newBindings[info->pBindings[i].binding] = info->pBindings[i];
        }

        return newBindings;
    }
};

/*****************************************************************************
 * DescriptorSet
 *****************************************************************************/

class DescriptorSet {
  public:
    explicit DescriptorSet(const std::shared_ptr<DescriptorSetLayout> &_descriptorSetLayout)
        : descriptorSetLayout{_descriptorSetLayout} {}

    std::shared_ptr<DescriptorSetLayout> descriptorSetLayout;
};

/*****************************************************************************
 * VulkanLayer
 *****************************************************************************/

template <const auto &layerProperties, const auto &extensions, const auto &requiredExtensions,
          typename DeviceImpl = Device, typename CommandBufferImpl = CommandBuffer>
class VulkanLayer {
  public:
    VulkanLayer() = delete;

    // Enable heterogeneous lookup, e.g. const char*
    using vTable = std::map<std::string, PFN_vkVoidFunction, std::less<>>;

    /*******************************************************************************
     * GetProcAddress
     *******************************************************************************/

    static PFN_vkVoidFunction VKAPI_CALL vkGetInstanceProcAddr(VkInstance instance, const char *name) {
        static const vTable vtable = {
            // Instance functions
            {"vkGetInstanceProcAddr", PFN_vkVoidFunction(vkGetInstanceProcAddr)},
            {"vkCreateInstance", PFN_vkVoidFunction(vkCreateInstance)},
            {"vkDestroyInstance", PFN_vkVoidFunction(vkDestroyInstance)},
            {"vkEnumeratePhysicalDevices", PFN_vkVoidFunction(vkEnumeratePhysicalDevices)},

            // PhysicalDevice functions
            {"vkEnumerateDeviceExtensionProperties", PFN_vkVoidFunction(vkEnumerateDeviceExtensionProperties)},
            {"vkCreateDevice", PFN_vkVoidFunction(vkCreateDevice)},
            {"vk_layerGetPhysicalDeviceProcAddr", PFN_vkVoidFunction(vk_layerGetPhysicalDeviceProcAddr)}};

        if (auto it = vtable.find(name); it != vtable.end()) {
            return it->second;
        }

        auto handle = getHandle(instance);
        if (handle != nullptr) {
            return handle->loader->vkGetInstanceProcAddr(instance, name);
        }

        return nullptr;
    }

    static PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice device, const char *name) {
        static const vTable vtable = {
            // Device functions
            {"vkGetDeviceProcAddr", PFN_vkVoidFunction(vkGetDeviceProcAddr)},
            {"vkDestroyDevice", PFN_vkVoidFunction(vkDestroyDevice)},
            {"vkCreateCommandPool", PFN_vkVoidFunction(vkCreateCommandPool)},
            {"vkDestroyCommandPool", PFN_vkVoidFunction(vkDestroyCommandPool)},
            {"vkResetCommandPool", PFN_vkVoidFunction(vkResetCommandPool)},

            // DescriptorSetLayout
            {"vkCreateDescriptorSetLayout", PFN_vkVoidFunction(vkCreateDescriptorSetLayout)},
            {"vkDestroyDescriptorSetLayout", PFN_vkVoidFunction(vkDestroyDescriptorSetLayout)},

            // Device queue
            {"vkGetDeviceQueue", PFN_vkVoidFunction(vkGetDeviceQueue)},
            {"vkGetDeviceQueue2", PFN_vkVoidFunction(vkGetDeviceQueue2)},

            // Command buffers
            {"vkAllocateCommandBuffers", PFN_vkVoidFunction(vkAllocateCommandBuffers)},
            {"vkFreeCommandBuffers", PFN_vkVoidFunction(vkFreeCommandBuffers)},
            {"vkBeginCommandBuffer", PFN_vkVoidFunction(vkBeginCommandBuffer)},
            {"vkResetCommandBuffer", PFN_vkVoidFunction(vkResetCommandBuffer)}};

        if (auto it = vtable.find(name); it != vtable.end()) {
            return it->second;
        }

        auto handle = getHandle(device);
        if (handle != nullptr) {
            return handle->loader->vkGetDeviceProcAddr(device, name);
        }

        return nullptr;
    }

    static PFN_vkVoidFunction VKAPI_CALL vk_layerGetPhysicalDeviceProcAddr(VkInstance instance, const char *name) {
        static const vTable vtable = {
            {"vk_layerGetPhysicalDeviceProcAddr", PFN_vkVoidFunction(vk_layerGetPhysicalDeviceProcAddr)},
            // PhysicalDevice functions
            {"vkCreateDevice", PFN_vkVoidFunction(vkCreateDevice)}};

        if (auto it = vtable.find(name); it != vtable.end()) {
            return it->second;
        }

        if (instance == VK_NULL_HANDLE) {
            return nullptr;
        }

        if (auto handle = getHandle(instance); handle) {
            PFN_vkGetInstanceProcAddr getInstanceProcAddr = handle->nextGetInstanceProcAddr;
            PFN_GetPhysicalDeviceProcAddr nextPhysicalDeviceProcAddr = nullptr;

            // Default to propagating through Instance Proc Address
            if (getInstanceProcAddr) {
                nextPhysicalDeviceProcAddr = reinterpret_cast<PFN_GetPhysicalDeviceProcAddr>(
                    getInstanceProcAddr(instance, "vk_layerGetPhysicalDeviceProcAddr"));
            }
            // Fallback to using stored next physical device proc address
            if (!nextPhysicalDeviceProcAddr) {
                nextPhysicalDeviceProcAddr = handle->nextGetPhysicalDeviceProcAddr;
            }

            // Block against recursive calls
            if (nextPhysicalDeviceProcAddr && nextPhysicalDeviceProcAddr != vk_layerGetPhysicalDeviceProcAddr) {
                return nextPhysicalDeviceProcAddr(instance, name);
            }
        }
        return nullptr;
    }

    /**************************************************************************
     * Introspection functions
     **************************************************************************/
#ifdef __ANDROID__
    // Android requires this function to be present on layer loading
    static VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(const char *pLayerName, uint32_t *pPropertyCount,
                                                                      VkExtensionProperties *) {
        if (pLayerName == nullptr || std::string(pLayerName) != layerProperties.layerName) {
            return VK_ERROR_LAYER_NOT_PRESENT;
        }
        if (pPropertyCount) {
            *pPropertyCount = 0;
        }
        return VK_SUCCESS;
    }
#endif

    static VkResult VKAPI_CALL vkEnumerateInstanceLayerProperties(uint32_t *pPropertyCount,
                                                                  VkLayerProperties *pProperties) {
        if (pProperties == nullptr) {
            *pPropertyCount = 1;
            return VK_SUCCESS;
        }
        std::copy(&layerProperties, &layerProperties + 1, pProperties);
        *pPropertyCount = 1;
        return VK_SUCCESS;
    }

    static VkResult VKAPI_CALL vkEnumerateDeviceLayerProperties(VkPhysicalDevice, uint32_t *pPropertyCount,
                                                                VkLayerProperties *pProperties) {
        return vkEnumerateInstanceLayerProperties(pPropertyCount, pProperties);
    }

    static VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice,
                                                                    const char *layerName, uint32_t *propertyCount,
                                                                    VkExtensionProperties *properties) {
        if (layerName && std::string(layerName) == static_cast<const char *>(layerProperties.layerName)) {
            if (properties == nullptr || extensions.size() == 0) {
                *propertyCount = static_cast<uint32_t>(extensions.size());
                return VK_SUCCESS;
            }

            const uint32_t copySize = std::min(*propertyCount, static_cast<uint32_t>(extensions.size()));
            std::copy_n(extensions.begin(), copySize, properties);
            *propertyCount = copySize;
            if (copySize < extensions.size()) {
                return VK_INCOMPLETE;
            }

            return VK_SUCCESS;
        }

        auto handle = getHandle(physicalDevice);
        if (handle == nullptr) {
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }

        if (!properties) {
            uint32_t lowerLayerPropertyCount = 0;
            auto res = handle->loader->vkEnumerateDeviceExtensionProperties(physicalDevice, layerName,
                                                                            &lowerLayerPropertyCount, nullptr);
            if (res != VK_SUCCESS) {
                return res;
            }
            *propertyCount = lowerLayerPropertyCount + static_cast<uint32_t>(extensions.size());
        } else {
            uint32_t lowerLayerQueryCount = *propertyCount;
            auto res = handle->loader->vkEnumerateDeviceExtensionProperties(physicalDevice, layerName,
                                                                            &lowerLayerQueryCount, properties);
            if (res != VK_SUCCESS) {
                *propertyCount = lowerLayerQueryCount;
                return res;
            }

            const uint32_t copySize =
                std::min(*propertyCount - lowerLayerQueryCount, static_cast<uint32_t>(extensions.size()));
            std::copy_n(extensions.begin(), copySize, &properties[lowerLayerQueryCount]);
            *propertyCount = lowerLayerQueryCount + copySize;
            if (copySize < extensions.size()) {
                return VK_INCOMPLETE;
            }
        }
        return VK_SUCCESS;
    }

    /*******************************************************************************
     * Instance
     *******************************************************************************/

    static VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo *createInfo,
                                                const VkAllocationCallbacks *allocator, VkInstance *instance) {
        auto *layerCreateInfo = findInstanceCreateInfo(createInfo);
        if (layerCreateInfo == nullptr) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }

        auto getInstanceProcAddr = layerCreateInfo->u.pLayerInfo->pfnNextGetInstanceProcAddr;
        auto getNextPhysicalDeviceProcAddr = layerCreateInfo->u.pLayerInfo->pfnNextGetPhysicalDeviceProcAddr;

        layerCreateInfo->u.pLayerInfo = layerCreateInfo->u.pLayerInfo->pNext;

        auto createInstance = reinterpret_cast<PFN_vkCreateInstance>(getInstanceProcAddr(nullptr, "vkCreateInstance"));
        auto ret = createInstance(createInfo, allocator, instance);
        if (ret != VK_SUCCESS) {
            return ret;
        }

        try {
            auto created =
                std::allocate_shared<Instance>(Allocator<Instance>{allocator}, *instance, getInstanceProcAddr,
                                               allocator, getInstanceProcAddr, getNextPhysicalDeviceProcAddr);
            scopedMutex l(globalMutex);
            instanceMap[*instance] = std::move(created);
        } catch (const std::bad_alloc &) {
            auto destroyInstance =
                reinterpret_cast<PFN_vkDestroyInstance>(getInstanceProcAddr(*instance, "vkDestroyInstance"));
            destroyInstance(*instance, allocator);
            *instance = VK_NULL_HANDLE;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        return VK_SUCCESS;
    }

    static void VKAPI_CALL vkDestroyInstance(VkInstance instance, const VkAllocationCallbacks *allocator) {
        auto handle = getHandle(instance);
        handle->loader->vkDestroyInstance(instance, allocator);

        {
            scopedMutex l(globalMutex);

            instanceMap.erase(instance);

            // Erase physical devices referencing handle
            for (auto it = physicalDeviceMap.begin(); it != physicalDeviceMap.end();) {
                if (it->second->instance == handle) {
                    it = physicalDeviceMap.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }

    static VkResult VKAPI_CALL vkEnumeratePhysicalDevices(VkInstance instance, uint32_t *physicalDeviceCount,
                                                          VkPhysicalDevice *physicalDevices) {
        auto handle = getHandle(instance);

        auto res = handle->loader->vkEnumeratePhysicalDevices(instance, physicalDeviceCount, physicalDevices);
        if (res != VK_SUCCESS) {
            return res;
        }

        {
            scopedMutex l(globalMutex);

            if (physicalDevices != nullptr) {
                for (uint32_t i = 0; i < *physicalDeviceCount; i++) {
                    physicalDeviceMap[physicalDevices[i]] = std::allocate_shared<PhysicalDevice>(
                        Allocator<PhysicalDevice>{handle->callbacks}, handle, physicalDevices[i]);
                }
            }
        }

        return VK_SUCCESS;
    }

    /*******************************************************************************
     * PhysicalDevice
     *******************************************************************************/

    static VkResult VKAPI_CALL vkCreateDevice(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *createInfo,
                                              const VkAllocationCallbacks *allocator, VkDevice *device) {
        auto handle = getHandle(physicalDevice);
        if (handle == nullptr) {
            return VK_ERROR_INVALID_EXTERNAL_HANDLE;
        }

        // Search if at least one extension from 'extensions' is present in 'createInfo->ppEnabledExtensionNames'
        std::vector<const char *> deviceExtensions{createInfo->ppEnabledExtensionNames,
                                                   createInfo->ppEnabledExtensionNames +
                                                       createInfo->enabledExtensionCount};

        const bool hasExtension =
            std::any_of(extensions.begin(), extensions.end(), [deviceExtensions](const auto &left) {
                return std::any_of(deviceExtensions.begin(), deviceExtensions.end(), [&left](const char *const right) {
                    return std::strcmp(right, static_cast<const char *>(left.extensionName)) == 0;
                });
            });

        if (hasExtension) {
            // Remove layer implemented extensions
            deviceExtensions.erase(
                std::remove_if(deviceExtensions.begin(), deviceExtensions.end(),
                               [](const char *const left) {
                                   return std::any_of(extensions.begin(), extensions.end(), [left](const auto &right) {
                                       return std::strcmp(left, static_cast<const char *>(right.extensionName)) == 0;
                                   });
                               }),
                deviceExtensions.end());

            VkPhysicalDeviceProperties physicalDeviceProperties;
            handle->loader->vkGetPhysicalDeviceProperties(physicalDevice, &physicalDeviceProperties);
            if (physicalDeviceProperties.apiVersion < VK_MAKE_VERSION(1, 3, 0)) {
                layerLog(mlsdk::el::log::Severity::Error)
                    << "ML Emulation Layer for Vulkan requires at least API version 1.3" << std::endl;
                return VK_ERROR_INITIALIZATION_FAILED;
            }
        }

        if constexpr (requiredExtensions.size() > 0) {
            // check layer required extensions and add to device create info.
            uint32_t count = 0;
            handle->loader->vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr);
            std::vector<VkExtensionProperties> supportedExtensions(count);
            handle->loader->vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count,
                                                                 supportedExtensions.data());

            for (const auto &requiredExt : requiredExtensions) {
                auto it = std::find_if(
                    supportedExtensions.begin(), supportedExtensions.end(), [&requiredExt](const auto &supportExt) {
                        return std::strcmp(static_cast<const char *>(supportExt.extensionName),
                                           static_cast<const char *>(requiredExt.extensionName)) == 0;
                    });
                if (it == supportedExtensions.end()) {
                    layerLog(mlsdk::el::log::Severity::Error)
                        << "ML Emulation Layer for Vulkan requires extension: " << requiredExt.extensionName
                        << std::endl;
                    return VK_ERROR_FEATURE_NOT_PRESENT;
                }
                auto it2 = std::find_if(deviceExtensions.begin(), deviceExtensions.end(),
                                        [&requiredExt](const std::string &ext) {
                                            return ext == static_cast<const char *>(requiredExt.extensionName);
                                        });
                if (it2 == deviceExtensions.end()) {
                    deviceExtensions.emplace_back(static_cast<const char *>(requiredExt.extensionName));
                }
            }
        }

        auto *layerCreateInfo = findDeviceLayerCreateInfo(createInfo);
        if (layerCreateInfo == nullptr) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }

        // query device feature
        VkPhysicalDeviceVulkan11Features queryVulkan11Feature{};
        queryVulkan11Feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        queryVulkan11Feature.pNext = nullptr;
        VkPhysicalDeviceVulkan12Features queryVulkan12Feature{};
        queryVulkan12Feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        queryVulkan12Feature.pNext = &queryVulkan11Feature;
        VkPhysicalDeviceVulkan13Features queryVulkan13Feature{};
        queryVulkan13Feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        queryVulkan13Feature.pNext = &queryVulkan12Feature;
        VkPhysicalDeviceDescriptorIndexingFeatures queryVulkanIndexingFeature{};
        queryVulkanIndexingFeature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES;
        queryVulkanIndexingFeature.pNext = &queryVulkan13Feature;
        VkPhysicalDeviceFeatures2 queryFeatures2{};
        queryFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        queryFeatures2.pNext = &queryVulkanIndexingFeature;
        handle->loader->vkGetPhysicalDeviceFeatures2(physicalDevice, &queryFeatures2);

        // store origin deviceCreateInfo chain and modify to enable features
        auto originCreateInfoChain = dumpVkStructureList(createInfo);
        VkDeviceCreateInfo newCreateInfo{
            createInfo->sType,
            createInfo->pNext,
            createInfo->flags,
            createInfo->queueCreateInfoCount,
            createInfo->pQueueCreateInfos,
            createInfo->enabledLayerCount,
            createInfo->ppEnabledLayerNames,
            static_cast<uint32_t>(deviceExtensions.size()), // enabledExtensionCount
            deviceExtensions.data(),                        // ppEnabledExtensionNames
            nullptr,                                        // pEnabledFeatures
        };

        const auto *pDeviceFeature2 =
            removeType<VkPhysicalDeviceFeatures2>(&newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
        VkPhysicalDeviceFeatures deviceFeatures{};
        VkPhysicalDeviceFeatures2 layerPhysicalDeviceFeatures2{};
        if (pDeviceFeature2) {
            // Copy feature flags from VkPhysicalDeviceFeatures2 in createInfo->pNext chain
            layerPhysicalDeviceFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            layerPhysicalDeviceFeatures2 = *pDeviceFeature2;
            layerPhysicalDeviceFeatures2.pNext = nullptr;
            layerPhysicalDeviceFeatures2.features.shaderInt64 = queryFeatures2.features.shaderInt64;
            layerPhysicalDeviceFeatures2.features.shaderInt16 = queryFeatures2.features.shaderInt16;
            layerPhysicalDeviceFeatures2.features.shaderFloat64 = queryFeatures2.features.shaderFloat64;
            appendType(&newCreateInfo, &layerPhysicalDeviceFeatures2);
        } else if (createInfo->pEnabledFeatures) {
            // Copy feature flags from createInfo->pEnabledFeatures
            // Using an `else if` is fine because the vulkan specification states pEnableFeatures must be NULL if the
            // pNext chain includes a VkPhysicalDeviceFeatures2
            deviceFeatures = *(createInfo->pEnabledFeatures);
            deviceFeatures.shaderInt64 = queryFeatures2.features.shaderInt64;
            deviceFeatures.shaderInt16 = queryFeatures2.features.shaderInt16;
            deviceFeatures.shaderFloat64 = queryFeatures2.features.shaderFloat64;
            newCreateInfo.pEnabledFeatures = &deviceFeatures;
        }

        const auto *pDeviceFeature11 = removeType<VkPhysicalDeviceVulkan11Features>(
            &newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
        VkPhysicalDeviceVulkan11Features layerVulkan11Feature{};
        VkPhysicalDevice16BitStorageFeatures layer16BitStorageFeature{};
        if (pDeviceFeature11) {
            layerVulkan11Feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
            layerVulkan11Feature = *pDeviceFeature11;
            layerVulkan11Feature.pNext = nullptr;
            layerVulkan11Feature.storageBuffer16BitAccess = queryVulkan11Feature.storageBuffer16BitAccess;
            appendType(&newCreateInfo, &layerVulkan11Feature);
        } else {
            replaceOrAppendFeature(&newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
                                   layer16BitStorageFeature, [&](VkPhysicalDevice16BitStorageFeatures &feature) {
                                       feature.storageBuffer16BitAccess = queryVulkan11Feature.storageBuffer16BitAccess;
                                   });
        }

        const auto *pDeviceFeature12 = removeType<VkPhysicalDeviceVulkan12Features>(
            &newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
        VkPhysicalDeviceVulkan12Features layerVulkan12Feature{};
        VkPhysicalDeviceShaderFloat16Int8Features layerFloat16Int8Feature{};
        VkPhysicalDevice8BitStorageFeatures layer8BitStorageFeature{};
        VkPhysicalDeviceBufferDeviceAddressFeatures layerBufferDeviceAddressFeature{};
        VkPhysicalDeviceDescriptorIndexingFeatures layerDescriptorIndexingFeature{};
        if (pDeviceFeature12) {
            layerVulkan12Feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
            layerVulkan12Feature = *pDeviceFeature12;
            layerVulkan12Feature.pNext = nullptr;
            layerVulkan12Feature.shaderInt8 = queryVulkan12Feature.shaderInt8;
            layerVulkan12Feature.shaderFloat16 = queryVulkan12Feature.shaderFloat16;
            layerVulkan12Feature.storageBuffer8BitAccess = queryVulkan12Feature.storageBuffer8BitAccess;
            layerVulkan12Feature.bufferDeviceAddress = queryVulkan12Feature.bufferDeviceAddress;
            layerVulkan12Feature.descriptorBindingStorageBufferUpdateAfterBind =
                queryVulkan12Feature.descriptorBindingStorageBufferUpdateAfterBind;
            layerVulkan12Feature.descriptorBindingStorageImageUpdateAfterBind =
                queryVulkan12Feature.descriptorBindingStorageImageUpdateAfterBind;
            layerVulkan12Feature.descriptorBindingSampledImageUpdateAfterBind =
                queryVulkan12Feature.descriptorBindingSampledImageUpdateAfterBind;
            appendType(&newCreateInfo, &layerVulkan12Feature);
        } else {
            replaceOrAppendFeature(&newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                                   layerFloat16Int8Feature, [&](VkPhysicalDeviceShaderFloat16Int8Features &feature) {
                                       feature.shaderInt8 = queryVulkan12Feature.shaderInt8;
                                       feature.shaderFloat16 = queryVulkan12Feature.shaderFloat16;
                                   });
            replaceOrAppendFeature(&newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
                                   layer8BitStorageFeature, [&](VkPhysicalDevice8BitStorageFeatures &feature) {
                                       feature.storageBuffer8BitAccess = queryVulkan12Feature.storageBuffer8BitAccess;
                                   });
            replaceOrAppendFeature(&newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
                                   layerBufferDeviceAddressFeature,
                                   [&](VkPhysicalDeviceBufferDeviceAddressFeatures &feature) {
                                       feature.bufferDeviceAddress = queryVulkan12Feature.bufferDeviceAddress;
                                   });
            replaceOrAppendFeature(&newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
                                   layerDescriptorIndexingFeature,
                                   [&](VkPhysicalDeviceDescriptorIndexingFeatures &feature) {
                                       feature.descriptorBindingStorageBufferUpdateAfterBind =
                                           queryVulkan12Feature.descriptorBindingStorageBufferUpdateAfterBind;
                                       feature.descriptorBindingStorageImageUpdateAfterBind =
                                           queryVulkan12Feature.descriptorBindingStorageImageUpdateAfterBind;
                                       feature.descriptorBindingSampledImageUpdateAfterBind =
                                           queryVulkan12Feature.descriptorBindingSampledImageUpdateAfterBind;
                                   });
        }

        const auto *pDeviceFeature13 = removeType<VkPhysicalDeviceVulkan13Features>(
            &newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
        VkPhysicalDeviceVulkan13Features layerVulkan13Feature{};
        VkPhysicalDeviceSynchronization2Features layerSynchronization2Feature{};
        VkPhysicalDeviceMaintenance4Features layerMaintenance4Feature{};
        if (pDeviceFeature13) {
            layerVulkan13Feature.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
            layerVulkan13Feature = *pDeviceFeature13;
            layerVulkan13Feature.pNext = nullptr;
            layerVulkan13Feature.synchronization2 = queryVulkan13Feature.synchronization2;
            layerVulkan13Feature.maintenance4 = queryVulkan13Feature.maintenance4;
            appendType(&newCreateInfo, &layerVulkan13Feature);
        } else {
            replaceOrAppendFeature(&newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
                                   layerSynchronization2Feature,
                                   [&](VkPhysicalDeviceSynchronization2Features &feature) {
                                       feature.synchronization2 = queryVulkan13Feature.synchronization2;
                                   });
            replaceOrAppendFeature(&newCreateInfo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
                                   layerMaintenance4Feature, [&](VkPhysicalDeviceMaintenance4Features &feature) {
                                       feature.maintenance4 = queryVulkan13Feature.maintenance4;
                                   });
        }

        auto getInstanceProcAddr = layerCreateInfo->u.pLayerInfo->pfnNextGetInstanceProcAddr;
        auto getDeviceProcAddr = layerCreateInfo->u.pLayerInfo->pfnNextGetDeviceProcAddr;
        layerCreateInfo->u.pLayerInfo = layerCreateInfo->u.pLayerInfo->pNext;

        auto createDevice =
            reinterpret_cast<PFN_vkCreateDevice>(getInstanceProcAddr(handle->instance->instance, "vkCreateDevice"));
        if (createDevice == nullptr) {
            return VK_ERROR_INITIALIZATION_FAILED;
        }
        auto res = createDevice(physicalDevice, &newCreateInfo, allocator, device);

        // recover deviceCreateInfo chain
        loadVkStructureList(const_cast<VkDeviceCreateInfo *>(createInfo), originCreateInfoChain);

        if (res != VK_SUCCESS) {
            return res;
        }

        try {
            auto created = std::allocate_shared<DeviceImpl>(Allocator<DeviceImpl>{allocator}, handle, *device,
                                                            getInstanceProcAddr, getDeviceProcAddr, allocator);
            scopedMutex l(globalMutex);
            deviceMap[*device] = std::move(created);
        } catch (const std::bad_alloc &) {
            auto destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(getDeviceProcAddr(*device, "vkDestroyDevice"));
            destroyDevice(*device, allocator);
            *device = VK_NULL_HANDLE;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        return VK_SUCCESS;
    }

    /*******************************************************************************
     * Device
     *******************************************************************************/

    template <typename T, typename U, typename Pred> static void erase_if(std::map<T, U> &map, const Pred &pred) {
        for (auto it = map.begin(); it != map.end();) {
            if (pred(it)) {
                it = map.erase(it);
            } else {
                it++;
            }
        }
    }

    static void VKAPI_CALL vkDestroyDevice(VkDevice device, const VkAllocationCallbacks *allocator) {
        std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> loader;

        {
            // declare handle here to ensure no references to DeviceImpl escape this scope
            auto handle = getHandle(device);
            loader = handle->loader;
            scopedMutex l(globalMutex);

            // Erase device map
            deviceMap.erase(device);

            // Erase queue maps
            erase_if(queueMap, [handle](auto it) { return it->second == handle; });

            // Erase command pool maps
            erase_if(commandPoolMap, [handle](auto it) { return it->second->device == handle; });

            // Erase command buffer maps
            erase_if(commandBufferMap, [handle](auto it) { return it->second->device == handle; });

            // Assert no more references to this device exist
            assert(handle.use_count() == 1);
        }

        loader->vkDestroyDevice(device, allocator);
    }

    /*******************************************************************************
     * CommandPools
     *******************************************************************************/

    static VkResult VKAPI_CALL vkCreateCommandPool(VkDevice device, const VkCommandPoolCreateInfo *createInfo,
                                                   const VkAllocationCallbacks *allocator, VkCommandPool *commandPool) {
        auto handle = getHandle(device);
        auto result = handle->loader->vkCreateCommandPool(device, createInfo, allocator, commandPool);
        if (result != VK_SUCCESS) {
            return result;
        }

        try {
            auto created = std::make_shared<CommandPool>(handle, createInfo);
            scopedMutex l(globalMutex);
            commandPoolMap[*commandPool] = std::move(created);
        } catch (const std::bad_alloc &) {
            handle->loader->vkDestroyCommandPool(device, *commandPool, allocator);
            *commandPool = VK_NULL_HANDLE;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        return VK_SUCCESS;
    }

    static void VKAPI_CALL vkDestroyCommandPool(VkDevice device, VkCommandPool commandPool,
                                                const VkAllocationCallbacks *allocator) {
        auto handle = getHandle(device);

        {
            scopedMutex l(globalMutex);
            erase_if(commandBufferMap, [handle, commandPool](auto it) {
                return it->second->device == handle && it->second->commandPool == commandPool;
            });
            commandPoolMap.erase(commandPool);
        }

        handle->loader->vkDestroyCommandPool(device, commandPool, allocator);
    }

    static VkResult VKAPI_CALL vkResetCommandPool(VkDevice device, VkCommandPool commandPool,
                                                  VkCommandPoolResetFlags flags) {
        auto handle = getHandle(device);
        const auto result = handle->loader->vkResetCommandPool(device, commandPool, flags);
        if (result == VK_SUCCESS) {
            scopedMutex l(globalMutex);
            for (auto &[commandBuffer, recorded] : commandBufferMap) {
                if (recorded->device == handle && recorded->commandPool == commandPool) {
                    recorded->resetRecording();
                }
            }
        }
        return result;
    }

    /*******************************************************************************
     * DeviceQueue
     *******************************************************************************/

    static void VKAPI_CALL vkGetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex,
                                            VkQueue *queue) {
        auto handle = getHandle(device);
        handle->loader->vkGetDeviceQueue(device, queueFamilyIndex, queueIndex, queue);

        {
            scopedMutex l(globalMutex);
            queueMap[*queue] = std::move(handle);
        }
    }

    static void VKAPI_CALL vkGetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2 *queueInfo, VkQueue *queue) {
        auto handle = getHandle(device);
        handle->loader->vkGetDeviceQueue2(device, queueInfo, queue);

        {
            scopedMutex l(globalMutex);
            queueMap[*queue] = std::move(handle);
        }
    }

    /**************************************************************************
     * DescriptorSetLayout
     **************************************************************************/

    static VkResult VKAPI_CALL vkCreateDescriptorSetLayout(VkDevice device,
                                                           const VkDescriptorSetLayoutCreateInfo *createInfo,
                                                           const VkAllocationCallbacks *allocator,
                                                           VkDescriptorSetLayout *setLayout) {
        auto handle = getHandle(device);
        auto res = handle->loader->vkCreateDescriptorSetLayout(device, createInfo, allocator, setLayout);

        if (res != VK_SUCCESS) {
            return res;
        }

        try {
            auto created = std::make_shared<DescriptorSetLayout>(createInfo);
            scopedMutex l(globalMutex);
            descriptorSetLayoutMap[*setLayout] = std::move(created);
        } catch (const std::bad_alloc &) {
            handle->loader->vkDestroyDescriptorSetLayout(device, *setLayout, allocator);
            *setLayout = VK_NULL_HANDLE;
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        return VK_SUCCESS;
    }

    static void VKAPI_CALL vkDestroyDescriptorSetLayout(VkDevice device, VkDescriptorSetLayout descriptorSetLayout,
                                                        const VkAllocationCallbacks *allocator) {
        auto handle = getHandle(device);
        handle->loader->vkDestroyDescriptorSetLayout(device, descriptorSetLayout, allocator);

        {
            scopedMutex l(globalMutex);
            descriptorSetLayoutMap.erase(descriptorSetLayout);
        }
    }

    /*******************************************************************************
     * CommandBuffers
     *******************************************************************************/

    static VkResult VKAPI_CALL vkAllocateCommandBuffers(VkDevice device,
                                                        const VkCommandBufferAllocateInfo *allocateInfo,
                                                        VkCommandBuffer *commandBuffers) {
        auto handle = getHandle(device);
        auto result = handle->loader->vkAllocateCommandBuffers(device, allocateInfo, commandBuffers);
        if (result != VK_SUCCESS) {
            return result;
        }

        uint32_t registeredCount = 0;
        try {
            scopedMutex l(globalMutex);

            uint32_t queueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            if (const auto it = commandPoolMap.find(allocateInfo->commandPool); it != commandPoolMap.end()) {
                queueFamilyIndex = it->second->queueFamilyIndex;
            }

            for (; registeredCount < allocateInfo->commandBufferCount; ++registeredCount) {
                auto *const commandBuffer = commandBuffers[registeredCount];
                commandBufferMap[commandBuffer] = std::make_shared<CommandBufferImpl>(
                    handle, commandBuffer, allocateInfo->commandPool, queueFamilyIndex);
            }
        } catch (const std::bad_alloc &) {
            {
                scopedMutex l(globalMutex);
                for (uint32_t i = 0; i < registeredCount; ++i) {
                    commandBufferMap.erase(commandBuffers[i]);
                }
            }
            handle->loader->vkFreeCommandBuffers(device, allocateInfo->commandPool, allocateInfo->commandBufferCount,
                                                 commandBuffers);
            std::fill_n(commandBuffers, allocateInfo->commandBufferCount, VK_NULL_HANDLE);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }

        return VK_SUCCESS;
    }

    static void VKAPI_CALL vkFreeCommandBuffers(VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount,
                                                const VkCommandBuffer *commandBuffers) {
        auto handle = getHandle(device);
        handle->loader->vkFreeCommandBuffers(device, commandPool, commandBufferCount, commandBuffers);

        {
            scopedMutex l(globalMutex);

            for (unsigned int i = 0; i < commandBufferCount; i++) {
                commandBufferMap.erase(commandBuffers[i]);
            }
        }
    }

    static VkResult VKAPI_CALL vkBeginCommandBuffer(VkCommandBuffer commandBuffer,
                                                    const VkCommandBufferBeginInfo *beginInfo) {
        auto handle = getHandle(commandBuffer);
        const auto result = handle->loader->vkBeginCommandBuffer(commandBuffer, beginInfo);
        if (result == VK_SUCCESS) {
            handle->resetRecording();
        }
        return result;
    }

    static VkResult VKAPI_CALL vkResetCommandBuffer(VkCommandBuffer commandBuffer, VkCommandBufferResetFlags flags) {
        auto handle = getHandle(commandBuffer);
        const auto result = handle->loader->vkResetCommandBuffer(commandBuffer, flags);
        if (result == VK_SUCCESS) {
            handle->resetRecording();
        }
        return result;
    }

  protected:
    static std::shared_ptr<Instance> getHandle(const VkInstance handle) {
        scopedMutex l(globalMutex);
        return instanceMap[handle];
    }

    static std::shared_ptr<PhysicalDevice> getHandle(const VkPhysicalDevice handle) {
        scopedMutex l(globalMutex);
        return physicalDeviceMap[handle];
    }

    static std::shared_ptr<DeviceImpl> getHandle(const VkDevice handle) {
        scopedMutex l(globalMutex);
        return deviceMap[handle];
    }

    static std::shared_ptr<DescriptorSetLayout> getHandle(const VkDescriptorSetLayout handle) {
        scopedMutex l(globalMutex);
        return descriptorSetLayoutMap[handle];
    }

    static std::shared_ptr<DeviceImpl> getHandle(const VkQueue handle) {
        scopedMutex l(globalMutex);
        return queueMap[handle];
    }

    static std::shared_ptr<CommandBufferImpl> getHandle(const VkCommandBuffer handle) {
        scopedMutex l(globalMutex);
        return commandBufferMap[handle];
    }

    static VkLayerInstanceCreateInfo *findInstanceCreateInfo(const VkInstanceCreateInfo *createInfo) {
        const auto *info = reinterpret_cast<const VkLayerInstanceCreateInfo *>(createInfo->pNext);
        while (info != nullptr) {
            if (info->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && info->function == VK_LAYER_LINK_INFO) {
                return const_cast<VkLayerInstanceCreateInfo *>(info);
            }

            info = reinterpret_cast<const VkLayerInstanceCreateInfo *>(info->pNext);
        }

        return nullptr;
    }

    static VkLayerDeviceCreateInfo *findDeviceLayerCreateInfo(const VkDeviceCreateInfo *createInfo) {
        const auto *info = reinterpret_cast<const VkLayerDeviceCreateInfo *>(createInfo->pNext);
        while (info != nullptr) {
            if (info->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && info->function == VK_LAYER_LINK_INFO) {
                return const_cast<VkLayerDeviceCreateInfo *>(info);
            }

            info = reinterpret_cast<const VkLayerDeviceCreateInfo *>(info->pNext);
        }

        return nullptr;
    }

    static inline std::recursive_mutex globalMutex;
    using scopedMutex = std::lock_guard<std::recursive_mutex>;

    static inline std::map<VkInstance, std::shared_ptr<Instance>> instanceMap;
    static inline std::map<VkPhysicalDevice, std::shared_ptr<PhysicalDevice>> physicalDeviceMap;
    static inline std::map<VkDevice, std::shared_ptr<DeviceImpl>> deviceMap;
    static inline std::map<VkDescriptorSetLayout, std::shared_ptr<DescriptorSetLayout>> descriptorSetLayoutMap;
    static inline std::map<VkQueue, std::shared_ptr<DeviceImpl>> queueMap;
    static inline std::map<VkCommandPool, std::shared_ptr<CommandPool>> commandPoolMap;
    static inline std::map<VkCommandBuffer, std::shared_ptr<CommandBufferImpl>> commandBufferMap;
};

} // namespace mlsdk::el::layer
