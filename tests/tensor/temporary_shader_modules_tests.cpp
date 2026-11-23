/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "temporary_shader_modules.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

namespace {
using testing::_;
using testing::DoAll;
using testing::Return;
using testing::SetArgPointee;

template <typename Handle> Handle fakeHandle(uintptr_t value) {
    if constexpr (std::is_pointer_v<Handle>) {
        return reinterpret_cast<Handle>(value);
    } else {
        return static_cast<Handle>(value);
    }
}

class ShaderModuleMock {
  public:
    MOCK_METHOD(VkResult, create, (const VkShaderModuleCreateInfo *, const VkAllocationCallbacks *, VkShaderModule *));
    MOCK_METHOD(void, destroy, (VkShaderModule, const VkAllocationCallbacks *));

    VkDevice device() { return reinterpret_cast<VkDevice>(this); }

    // Keep Vulkan's calling convention at the callback boundary; forward to the
    // mock selected by the fake device rather than storing global test state.
    static VKAPI_ATTR VkResult VKAPI_CALL createShader(VkDevice device, const VkShaderModuleCreateInfo *info,
                                                       const VkAllocationCallbacks *allocator, VkShaderModule *module) {
        return reinterpret_cast<ShaderModuleMock *>(device)->create(info, allocator, module);
    }
    static VKAPI_ATTR void VKAPI_CALL destroyShader(VkDevice device, VkShaderModule module,
                                                    const VkAllocationCallbacks *allocator) {
        reinterpret_cast<ShaderModuleMock *>(device)->destroy(module, allocator);
    }
};

VkResult failWithoutWritingModule(const VkShaderModuleCreateInfo *, const VkAllocationCallbacks *,
                                  const VkShaderModule *module) {
    // Model a driver which does not write the output on failure.
    EXPECT_EQ(*module, VK_NULL_HANDLE);
    return VK_ERROR_OUT_OF_HOST_MEMORY;
}

TEST(TemporaryShaderModules, CreationFailurePropagatesAndCleansEarlierModules) {
    for (const unsigned failAt : {1u, 2u}) {
        SCOPED_TRACE(failAt);
        testing::StrictMock<ShaderModuleMock> driver;
        const VkAllocationCallbacks allocator{};
        const VkShaderModuleCreateInfo infos[2]{};
        const auto handle = fakeHandle<VkShaderModule>(1);
        const testing::InSequence sequence;
        if (failAt == 2) {
            EXPECT_CALL(driver, create(&infos[0], &allocator, _))
                .WillOnce(DoAll(SetArgPointee<2>(handle), Return(VK_SUCCESS)));
        }
        EXPECT_CALL(driver, create(&infos[failAt - 1], &allocator, _)).WillOnce(failWithoutWritingModule);
        if (failAt == 2) {
            EXPECT_CALL(driver, destroy(handle, &allocator)).Times(1);
        }

        const auto result = [&] {
            mlsdk::el::layer::TemporaryShaderModules modules(
                driver.device(), &allocator, ShaderModuleMock::createShader, ShaderModuleMock::destroyShader);
            for (const auto &info : infos) {
                VkShaderModule module = VK_NULL_HANDLE;
                const auto status = modules.create(&info, info, module);
                if (status != VK_SUCCESS) {
                    return status;
                }
            }
            return VK_SUCCESS;
        }();
        EXPECT_EQ(result, VK_ERROR_OUT_OF_HOST_MEMORY);
    }
}

TEST(TemporaryShaderModules, FailedCreationCanBeRetried) {
    testing::StrictMock<ShaderModuleMock> driver;
    VkShaderModuleCreateInfo info{};
    const auto handle = fakeHandle<VkShaderModule>(2);
    EXPECT_CALL(driver, create(&info, nullptr, _))
        .WillOnce(failWithoutWritingModule)
        .WillOnce(DoAll(SetArgPointee<2>(handle), Return(VK_SUCCESS)));
    EXPECT_CALL(driver, destroy(_, _)).Times(0);
    {
        mlsdk::el::layer::TemporaryShaderModules modules(driver.device(), nullptr, ShaderModuleMock::createShader,
                                                         ShaderModuleMock::destroyShader);
        VkShaderModule module = VK_NULL_HANDLE;
        EXPECT_EQ(modules.create(&info, info, module), VK_ERROR_OUT_OF_HOST_MEMORY);
        EXPECT_EQ(modules.find(&info), VK_NULL_HANDLE);
        EXPECT_EQ(modules.create(&info, info, module), VK_SUCCESS);
        EXPECT_EQ(module, handle);
        EXPECT_EQ(modules.find(&info), module);

        // Verify the live-object phase before allowing its one cleanup call.
        EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&driver));
        EXPECT_CALL(driver, destroy(handle, nullptr)).Times(1);
    }
}

TEST(TemporaryShaderModules, ReuseDestroysOnceOnEveryExit) {
    for (const VkResult result : {VK_SUCCESS, VK_ERROR_UNKNOWN, VK_ERROR_DEVICE_LOST}) {
        SCOPED_TRACE(result);
        testing::StrictMock<ShaderModuleMock> driver;
        VkShaderModuleCreateInfo info{};
        const auto handle = fakeHandle<VkShaderModule>(1);
        EXPECT_CALL(driver, create(&info, nullptr, _)).WillOnce(DoAll(SetArgPointee<2>(handle), Return(VK_SUCCESS)));
        EXPECT_CALL(driver, destroy(_, _)).Times(0);
        const auto run = [&] {
            mlsdk::el::layer::TemporaryShaderModules modules(driver.device(), nullptr, ShaderModuleMock::createShader,
                                                             ShaderModuleMock::destroyShader);
            VkShaderModule first = VK_NULL_HANDLE;
            VkShaderModule reused = VK_NULL_HANDLE;
            EXPECT_EQ(modules.create(&info, info, first), VK_SUCCESS);
            EXPECT_EQ(modules.create(&info, info, reused), VK_SUCCESS);
            EXPECT_EQ(first, reused);
            EXPECT_EQ(modules.find(&info), first);
            EXPECT_TRUE(testing::Mock::VerifyAndClearExpectations(&driver));
            EXPECT_CALL(driver, destroy(handle, nullptr)).Times(1);
            return result;
        }();
        EXPECT_EQ(run, result);
    }
}
} // namespace
