/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include <gtest/gtest.h>

#include "allocation_test_utils.hpp"
#include "mlel/float.hpp"
#include "mlel/log.hpp"
#include "mlel/utils.hpp"
#include "mlel/vulkan_allocator.hpp"
#include "mlel/vulkan_layer.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <vulkan/vulkan.h>

using namespace mlsdk::el::log;
using namespace mlsdk::el::utils;

namespace {

constexpr VkLayerProperties rollbackLayerProperties{};
constexpr std::array<VkExtensionProperties, 0> rollbackExtensions{};

struct CommandBufferRegistrationFailure : mlsdk::el::layer::CommandBuffer {
    static inline std::array<int, 2> bufferStorage{};
    static inline unsigned freeCalls = 0;

    CommandBufferRegistrationFailure(const std::shared_ptr<mlsdk::el::layer::Device> &device,
                                     VkCommandBuffer commandBuffer, VkCommandPool commandPool, uint32_t queueFamily)
        : CommandBuffer(device, commandBuffer, commandPool, queueFamily) {
        if (commandBuffer == buffer(1)) {
            throw std::bad_alloc{};
        }
    }

    static VkCommandBuffer buffer(size_t index) { return reinterpret_cast<VkCommandBuffer>(&bufferStorage[index]); }

    static VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice, const VkCommandBufferAllocateInfo *info,
                                                   VkCommandBuffer *output) {
        EXPECT_EQ(info->commandBufferCount, bufferStorage.size());
        output[0] = buffer(0);
        output[1] = buffer(1);
        return VK_SUCCESS;
    }

    static VKAPI_ATTR void VKAPI_CALL free(VkDevice, VkCommandPool, uint32_t count, const VkCommandBuffer *buffers) {
        ++freeCalls;
        ASSERT_EQ(count, bufferStorage.size());
        EXPECT_EQ(buffers[0], buffer(0));
        EXPECT_EQ(buffers[1], buffer(1));
    }

    static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL instanceProcAddr(VkInstance, const char *) { return nullptr; }
    static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL deviceProcAddr(VkDevice, const char *) { return nullptr; }
};

struct RollbackTestLayer
    : mlsdk::el::layer::VulkanLayer<rollbackLayerProperties, rollbackExtensions, rollbackExtensions,
                                    mlsdk::el::layer::Device, CommandBufferRegistrationFailure> {
    using VulkanLayer::commandBufferMap;
    using VulkanLayer::deviceMap;
};

TEST(MLEmulationLayerAllocator, RollsBackCommandBufferBatchWhenRegistrationFails) {
    using Mock = CommandBufferRegistrationFailure;
    using namespace mlsdk::el::layer;

    int deviceStorage = 0;
    const auto deviceHandle = reinterpret_cast<VkDevice>(&deviceStorage);
    const auto instance = std::make_shared<Instance>(VK_NULL_HANDLE, Mock::instanceProcAddr, nullptr, nullptr, nullptr);
    const auto physical = std::make_shared<PhysicalDevice>(instance, VK_NULL_HANDLE);
    const auto device =
        std::make_shared<Device>(physical, deviceHandle, Mock::instanceProcAddr, Mock::deviceProcAddr, nullptr);
    device->loader->vkAllocateCommandBuffers = Mock::allocate;
    device->loader->vkFreeCommandBuffers = Mock::free;
    RollbackTestLayer::deviceMap.emplace(deviceHandle, device);

    Mock::freeCalls = 0;
    const VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, VK_NULL_HANDLE,
                                           VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
    std::array<VkCommandBuffer, 2> buffers{Mock::buffer(0), Mock::buffer(1)};

    EXPECT_EQ(RollbackTestLayer::vkAllocateCommandBuffers(deviceHandle, &info, buffers.data()),
              VK_ERROR_OUT_OF_HOST_MEMORY);
    EXPECT_EQ(Mock::freeCalls, 1u);
    EXPECT_EQ(buffers[0], VK_NULL_HANDLE);
    EXPECT_EQ(buffers[1], VK_NULL_HANDLE);
    EXPECT_TRUE(RollbackTestLayer::commandBufferMap.empty());
    RollbackTestLayer::deviceMap.erase(deviceHandle);
}

struct AllocationTestObject {
    AllocationTestObject(bool &constructorCalled, bool shouldThrow) {
        constructorCalled = true;
        if (shouldThrow) {
            throw std::bad_alloc{};
        }
    }
};

TEST(MLEmulationLayerAllocator, FreesStorageWhenConstructorThrows) {
    mlsdk::el::tests::SingleAllocation allocation;
    auto callbacks = allocation.callbacks();
    bool constructorCalled = false;

    EXPECT_THROW(mlsdk::el::layer::allocateObject<AllocationTestObject>(&callbacks, constructorCalled, true),
                 std::bad_alloc);
    EXPECT_TRUE(constructorCalled);
    EXPECT_EQ(allocation.attempts, 1u);
    EXPECT_EQ(allocation.frees, 1u);
    EXPECT_EQ(allocation.unexpectedFrees, 0u);
}

TEST(MLEmulationLayerLog, DefaultLogLevelHighSeverity) {
    Log testLog("VMEL_TEST_SEVERITY", "TestLog");

    testLog(Severity::Debug) << "Serverity is Debug(3)\n";
}

TEST(MLEmulationLayerLog, DefaultLogLevelLowSeverity) { // cppcheck-suppress syntaxError
    Log testLog("VMEL_TEST_SEVERITY", "TestLog");

    testLog(Severity::Error) << "Serverity is Error(0)\n";
}

TEST(MLEmulationLayerLog, StdFunctions) {
    Log testLog("VMEL_TEST_SEVERITY", "TestLog");

    testLog(Severity::Error) << "Serverity is Error(0)" << std::endl;
    testLog(Severity::Info) << "Serverity is Info(2)" << std::endl;
    testLog(Severity::Error) << "Serverity is Error(0)" << std::endl;
}

TEST(MLEmulationLayerLog, Vectors) {
    Log testLog("VMEL_TEST_SEVERITY", "TestLog");
    const std::vector<std::string> strVector{"Hello", "World", "!"};
    const std::vector<int> intVector{1, 2, 3, 4, 5};

    testLog(Severity::Error) << strVector << '\n';
    testLog(Severity::Error) << intVector << '\n';
}

TEST(MLEmulationLayerLog, LineNumbers) {
    Log testLog("VMEL_TEST_SEVERITY", "TestLog");
    const std::string str("Hello world\nThis is line 2\nFinal line");

    testLog(Severity::Error) << StringLineNumber(str) << std::endl;
}

TEST(MLEmulationLayerLog, HexDump) {
    Log testLog("VMEL_TEST_SEVERITY", "TestLog");
    const uint8_t testchar[]{"Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor "
                             "incididunt ut labore et dolore magna "
                             "aliqua."};
    const auto *charPointer{&testchar[0]};

    testLog(Severity::Error) << HexDump(charPointer, sizeof(testchar));
}

template <typename T> void checkFloat(T v) {
    float8_e4m3 f8{v};
    float16 f16{v};
    float32 f32{v};
    float64 f64{v};

    EXPECT_NEAR(double(f8), double(v), 0.5);
    ASSERT_EQ(double(f16), v);
    ASSERT_EQ(double(f32), v);
    ASSERT_EQ(double(f64), v);

    v += 1;
    f8 = v;
    f16 = v;
    f32 = v;
    f64 = v;

    EXPECT_NEAR(double(f8), double(v), 0.5);
    ASSERT_EQ(double(f16), v);
    ASSERT_EQ(double(f32), v);
    ASSERT_EQ(double(f64), v);
}

TEST(MLEmulationLayerFloat, StorageSizes) {
    ASSERT_EQ(sizeof(float8_e4m3), 1);
    ASSERT_EQ(sizeof(float16), 2);
    ASSERT_EQ(sizeof(float32), 4);
    ASSERT_EQ(sizeof(float64), 8);
}

TEST(MLEmulationLayerFloat, ConstructAndAssignFromNegativeFloat) { checkFloat(float(-10.5)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromNegativeFraction) { checkFloat(float(-0.5)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromZero) { checkFloat(float(0)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromPositiveFraction) { checkFloat(float(0.5)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromPositiveFloat) { checkFloat(float(10.0)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromInt8) { checkFloat(int8_t(1)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromUint8) { checkFloat(uint8_t(2)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromInt16) { checkFloat(int16_t(3)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromUint16) { checkFloat(uint16_t(4)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromInt32) { checkFloat(int32_t(5)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromUint32) { checkFloat(uint32_t(6)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromInt64) { checkFloat(int64_t(7)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromUint64) { checkFloat(uint64_t(8)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromFloat8) { checkFloat(float8_e4m3(10.5)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromFloat16) { checkFloat(float16(11.5)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromFloat32) { checkFloat(float32(12.5)); }

TEST(MLEmulationLayerFloat, ConstructAndAssignFromFloat64) { checkFloat(float64(13.5)); }

TEST(MLEmulationLayerFloat, CastFloat16ToFloat32) {
    auto f = float(float16(10.5));
    ASSERT_EQ(double(f), 10.5);
}

TEST(MLEmulationLayerFloat, Float16Add) {
    float16 f16;
    f16 = f16 + 10;
    ASSERT_EQ(double(f16), 10);
}

TEST(MLEmulationLayerFloat, Float16AddAssign) {
    float16 f16{10};
    f16 += 10;
    ASSERT_EQ(double(f16), 20);
}

TEST(MLEmulationLayerFloat, Float16Subtract) {
    float16 f16{20};
    f16 = f16 - 5;
    ASSERT_EQ(double(f16), 15);
}

TEST(MLEmulationLayerFloat, Float16SubtractAssign) {
    float16 f16{15};
    f16 -= 5;
    ASSERT_EQ(double(f16), 10);
}

TEST(MLEmulationLayerFloat, Float16Multiply) {
    float16 f16{10};
    f16 = f16 * 2;
    ASSERT_EQ(double(f16), 20);
}

TEST(MLEmulationLayerFloat, Float16MultiplyAssign) {
    float16 f16{20};
    f16 *= 2;
    ASSERT_EQ(double(f16), 40);
}

TEST(MLEmulationLayerFloat, Float16Divide) {
    float16 f16{40};
    f16 = f16 / 4;
    ASSERT_EQ(double(f16), 10);
}

TEST(MLEmulationLayerFloat, Float16DivideAssign) {
    float16 f16{10};
    f16 /= 4;
    ASSERT_EQ(double(f16), 2.5);
}

TEST(MLEmulationLayerFloat, Float16Less) {
    float16 f16{2.5};
    ASSERT_TRUE(f16 < 5);
    ASSERT_FALSE(5 < f16);
}

TEST(MLEmulationLayerFloat, Float16LessEqual) {
    float16 f16{2.5};
    ASSERT_TRUE(f16 <= 5);
    ASSERT_FALSE(5 <= f16);
}

TEST(MLEmulationLayerFloat, Float16Greater) {
    float16 f16{2.5};
    ASSERT_FALSE(f16 > 5);
    ASSERT_TRUE(5 > f16);
}

TEST(MLEmulationLayerFloat, Float16GreaterEqual) {
    float16 f16{2.5};
    ASSERT_FALSE(f16 >= 5);
    ASSERT_TRUE(5 >= f16);
}

TEST(MLEmulationLayerFloat, Float16Equal) {
    float16 f16{2.5};
    ASSERT_FALSE(f16 == 5);
    ASSERT_TRUE(f16 == 2.5);
}

TEST(MLEmulationLayerFloat, Float16NotEqual) {
    float16 f16{2.5};
    ASSERT_TRUE(f16 != 5);
    ASSERT_FALSE(f16 != 2.5);
}

TEST(MLEmulationLayerFloat, Float16OverflowBecomesInfinity) {
    float16 f16;
    uint32_t overflow = (250U << 23) | (1U << 22);
    void *overflowPtr = &overflow;
    f16 = *reinterpret_cast<float *>(overflowPtr);
    ASSERT_FALSE(f16.isnan());
    ASSERT_TRUE(f16.isinf());
    ASSERT_FALSE(std::isnan(f16));
    ASSERT_TRUE(std::isinf(f16));
    ASSERT_FALSE(std::isnormal(float(f16)));
}

TEST(MLEmulationLayerFloat, Float16Nan) {
    float16 f16;
    uint32_t nan = 0xffffffff;
    void *nanPtr = &nan;
    f16 = *reinterpret_cast<float *>(nanPtr);
    ASSERT_TRUE(f16.isnan());
    ASSERT_FALSE(f16.isinf());
    ASSERT_TRUE(std::isnan(f16));
    ASSERT_FALSE(std::isinf(f16));
    ASSERT_FALSE(std::isnormal(float(f16)));
}

TEST(MLEmulationLayerFloat, Float16PositiveInfinity) {
    float16 f16;
    uint32_t pinf = 0xffU << 23;
    void *pinfPtr = &pinf;
    f16 = *reinterpret_cast<float *>(pinfPtr);
    ASSERT_FALSE(f16.isnan());
    ASSERT_TRUE(f16.isinf());
    ASSERT_FALSE(std::isnan(f16));
    ASSERT_TRUE(std::isinf(f16));
    ASSERT_FALSE(std::isnormal(float(f16)));
}

TEST(MLEmulationLayerFloat, Float16NegativeInfinity) {
    float16 f16;
    uint32_t ninf = (1U << 31) | (0xffU << 23);
    void *ninfPtr = &ninf;
    f16 = *reinterpret_cast<float *>(ninfPtr);
    ASSERT_FALSE(f16.isnan());
    ASSERT_TRUE(f16.isinf());
    ASSERT_FALSE(std::isnan(f16));
    ASSERT_TRUE(std::isinf(f16));
    ASSERT_FALSE(std::isnormal(float(f16)));
}

struct ExpectedFormatInfo {
    VkFormat format;
    bool isInteger;
    bool isSigned;
    std::string lowest;
    std::string max;
    std::string_view glslType;
    uint64_t typeId;
    std::string_view compType;
};

template <typename T> constexpr int legacyCharType() {
    if constexpr (std::numeric_limits<T>::is_integer) {
        if constexpr (std::numeric_limits<T>::digits == 1) {
            return 'b';
        } else if constexpr (std::numeric_limits<T>::is_signed) {
            return 'i';
        } else {
            return 'u';
        }
    } else {
        return 'f';
    }
}

template <typename T>
ExpectedFormatInfo legacyFormat(VkFormat format, std::string_view glslType, std::string_view literalSuffix = "",
                                std::string_view compType = "") {
    constexpr auto typeId = uint64_t(legacyCharType<T>()) << 8 | ('0' + sizeof(T));
    return {
        format,
        std::numeric_limits<T>::is_integer,
        std::numeric_limits<T>::is_signed,
        std::to_string(std::numeric_limits<T>::lowest()) + std::string(literalSuffix),
        std::to_string(std::numeric_limits<T>::max()) + std::string(literalSuffix),
        glslType,
        typeId,
        compType.empty() ? glslType : compType,
    };
}

uint64_t parseTypeId(std::string_view typeId) { return std::stoull(std::string(typeId), nullptr, 0); }

void expectFormatInfo(const ExpectedFormatInfo &expected) {
    const auto *storage = getFormatInfo(expected.format);
    ASSERT_NE(storage, nullptr);
    EXPECT_EQ(storage->glslType, expected.glslType);
    EXPECT_EQ(storage->isInteger, expected.isInteger);
    const auto *actual = getArithmeticTypeInfo(storage->encoding);

    ASSERT_NE(actual, nullptr);
    EXPECT_EQ(actual->isInteger, expected.isInteger);
    EXPECT_EQ(actual->isSigned, expected.isSigned);
    EXPECT_EQ(actual->lowest, expected.lowest);
    EXPECT_EQ(actual->max, expected.max);
    EXPECT_EQ(actual->glslType, expected.glslType);
    EXPECT_EQ(parseTypeId(actual->typeId), expected.typeId);
    EXPECT_EQ(actual->compType, expected.compType);
}

TEST(MLEmulationLayerUtils, StorageEncodingAndArithmeticTypesMatchNumericProperties) {
    const std::vector<ExpectedFormatInfo> expectedFormats = {
        legacyFormat<int8_t>(VK_FORMAT_R8_SINT, "int8_t"),
        legacyFormat<uint8_t>(VK_FORMAT_R8_UINT, "uint8_t", "u"),
        legacyFormat<uint8_t>(VK_FORMAT_S8_UINT, "uint8_t", "u"),
        legacyFormat<bool>(VK_FORMAT_R8_BOOL_ARM, "bool"),
        legacyFormat<int16_t>(VK_FORMAT_R16_SINT, "int16_t"),
        legacyFormat<uint16_t>(VK_FORMAT_R16_UINT, "uint16_t", "u"),
        legacyFormat<float16>(VK_FORMAT_R16_SFLOAT, "float16_t"),
        {VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM, false, true, "-3.3895313892515355e+38", "3.3895313892515355e+38",
         "bfloat16_t", 0x6642, "float"},
        {VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM, false, true, "-57344", "57344", "float8_e5m2_t", 0x664D,
         "float16_t"},
        {VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, false, true, "-448", "448", "float8_e4m3_t", 0x664E,
         "float16_t"},
#ifdef VK_ARM_tensors2
        {VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM, false, true, "-2.0", "1.984375", "mxint8_t", 0x6649, "float"},
#endif
        legacyFormat<int32_t>(VK_FORMAT_R32_SINT, "int"),
        legacyFormat<uint32_t>(VK_FORMAT_R32_UINT, "uint32_t", "u"),
        legacyFormat<float>(VK_FORMAT_R32_SFLOAT, "float"),
        legacyFormat<int64_t>(VK_FORMAT_R64_SINT, "int64_t", "ll"),
        legacyFormat<uint64_t>(VK_FORMAT_R64_UINT, "uint64_t", "ull"),
        legacyFormat<double>(VK_FORMAT_R64_SFLOAT, "double", "ll"),
    };

    for (const auto &expected : expectedFormats) {
        SCOPED_TRACE(std::to_string(expected.format));
        expectFormatInfo(expected);
    }
}

#ifdef VK_ARM_tensors2
TEST(MLEmulationLayerUtils, PackedFloatStorageHasNoStandaloneArithmeticType) {
    for (const auto format : {VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM,
                              VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM,
                              VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM}) {
        SCOPED_TRACE(format);
        const auto *storage = getFormatInfo(format);
        const auto block = getFormatStorageBlock(format);
        EXPECT_EQ(storage->bitWidth * block.elementCount, 8 * block.byteSize);
        EXPECT_FALSE(storage->isInteger);
        EXPECT_THROW(getArithmeticTypeInfo(storage->encoding), std::runtime_error);
    }
}
#endif

TEST(MLEmulationLayerUtils, IntegerInterpretationIsIndependentOfTensorBinding) {
    for (auto formats :
         {std::make_pair(VK_FORMAT_R8_SINT, VK_FORMAT_R8_UINT), std::make_pair(VK_FORMAT_R16_SINT, VK_FORMAT_R16_UINT),
          std::make_pair(VK_FORMAT_R32_SINT, VK_FORMAT_R32_UINT),
          std::make_pair(VK_FORMAT_R64_SINT, VK_FORMAT_R64_UINT)}) {
        const auto *signedStorage = getFormatInfo(formats.first);
        const auto *unsignedStorage = getFormatInfo(formats.second);
        EXPECT_NE(signedStorage->encoding, unsignedStorage->encoding);
        EXPECT_EQ(signedStorage->bitWidth, unsignedStorage->bitWidth);
        EXPECT_EQ(getTensorInterfaceGlslType(formats.first), getTensorInterfaceGlslType(formats.second));
        for (auto format : {formats.first, formats.second}) {
            const auto width = getFormatInfo(format)->bitWidth;
            EXPECT_EQ(getIntegerArithmeticType(width, IntegerInterpretation::Signed), signedStorage->encoding);
            EXPECT_EQ(getIntegerArithmeticType(width, IntegerInterpretation::Unsigned), unsignedStorage->encoding);
        }
    }
    EXPECT_EQ(getTensorInterfaceGlslType(VK_FORMAT_R8_BOOL_ARM), "bool");
    for (auto format : {VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM,
                        VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM, VK_FORMAT_R16_SFLOAT}) {
        EXPECT_EQ(getTensorInterfaceGlslType(format), getFormatInfo(format)->glslType);
    }
}

TEST(MLEmulationLayerUtils, MakeFormatThrowsForUnsupportedFormat) {
    EXPECT_THROW(static_cast<void>(getFormatInfo(VK_FORMAT_UNDEFINED)), std::runtime_error);
}

TEST(MLEmulationLayerFloat, DecodeReducedFloatConstants) {
    EXPECT_EQ(decodeReducedFloat(0x01, VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM), std::ldexp(1.0f, -9));
    EXPECT_EQ(decodeReducedFloat(0x78, VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM), 256.0f);
    EXPECT_EQ(decodeReducedFloat(0x7e, VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM), 448.0f);
    EXPECT_TRUE(std::isnan(decodeReducedFloat(0x7f, VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM)));
    EXPECT_EQ(decodeReducedFloat(0x01, VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM), std::ldexp(1.0f, -16));
    EXPECT_TRUE(std::isinf(decodeReducedFloat(0x7c, VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM)));
    EXPECT_EQ(decodeReducedFloat(0x0001, VK_FORMAT_R16_SFLOAT), std::ldexp(1.0f, -24));
    EXPECT_EQ(decodeReducedFloat(0x3f80, VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM), 1.0f);
    EXPECT_EQ(decodeReducedFloat(0x0001, VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM), std::ldexp(1.0f, -133));
    EXPECT_TRUE(std::signbit(decodeReducedFloat(0x80, VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM)));
    EXPECT_TRUE(std::signbit(decodeReducedFloat(0x8000, VK_FORMAT_R16_SFLOAT)));
}

} // namespace
