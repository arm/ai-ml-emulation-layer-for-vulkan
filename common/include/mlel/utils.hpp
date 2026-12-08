/*
 * SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

/*******************************************************************************
 * Includes
 *******************************************************************************/
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <vulkan/vulkan.hpp>

#ifdef EXPERIMENTAL_MOLTEN_VK_SUPPORT
namespace mlsdk::el {
constexpr int EXPERIMENTAL_MVK_BUFFER_BINDING_OFFSET = 1000;
}
#endif

namespace mlsdk::el::utils {

template <typename T> T roundUp(const T data, size_t multiple) {
    return static_cast<T>(((data + multiple - 1) / multiple) * multiple);
}

inline uint32_t divideRoundUp(const uint32_t value, const uint32_t divide) { return (value + divide - 1) / divide; }

inline void replaceAll(std::string &str, std::string_view pattern, std::string_view replacement) {
    if (pattern.empty()) {
        return;
    }

    for (size_t pos = str.find(pattern.data(), 0, pattern.size()); pos != std::string::npos;
         pos = str.find(pattern.data(), pos, pattern.size())) {
        str.replace(pos, pattern.size(), replacement.data(), replacement.size());
        pos += replacement.size();
    }
}

bool hasExtension(const std::vector<vk::ExtensionProperties> &extensionProperties, std::string_view extension);

/// Gets the total number of elements in a tensor given its dimensions, throws if result is negative.
size_t getElementCount(vk::ArrayProxy<const int64_t> dimensions);

struct FormatStorageBlock {
    uint32_t byteSize;
    uint32_t elementCount;
};

FormatStorageBlock getFormatStorageBlock(VkFormat format);
bool isMxValueFormat(VkFormat format);

/// Returns the tensor payload size in bytes.
size_t getTensorSize(const VkTensorDescriptionARM &description);

#ifdef VK_ARM_tensors2
// Validate the OCP microscaling value and E8M0 scale layouts and resolve both planes' strides.
void deriveBlockScaledStrides(const VkTensorDescriptionARM &values, const VkTensorDescriptionARM &scales,
                              std::vector<int64_t> &valueStrides, std::vector<int64_t> &scaleStrides);
#endif

std::vector<uint32_t> glslToSpirv(const std::string &glsl);

// Decode FP8, FP16, and BF16 payloads, including subnormals and special values.
float decodeReducedFloat(uint32_t rawValue, VkFormat format);

// Scalar encodings and arithmetic types share names, but are selected independently.
enum class ScalarType {
    Bool,
    Int8,
    Uint8,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Int64,
    Uint64,
    Float8E4M3,
    Float8E5M2,
    Float16,
    BFloat16,
    Float32,
    Float64,
    MxInt8,
    Float4E2M1,
    Float6E2M3,
    Float6E3M2,
};

// Properties of the actual Vulkan storage format. No operation semantics.
struct FormatInfo {
    ScalarType encoding;
    uint32_t bitWidth;
    bool isInteger;
    std::string_view glslType;
};

// Numeric interpretation and GLSL arithmetic for an operation's scalar type.
// Reduced floats retain their encoding type and use compType for computation.
struct ArithmeticTypeInfo {
    bool isInteger;
    bool isSigned;
    std::string_view lowest;
    std::string_view max;
    std::string_view glslType;
    std::string_view typeId;
    std::string_view compType;
};

enum class IntegerInterpretation { Signed, Unsigned };

const FormatInfo *getFormatInfo(VkFormat format);
const ArithmeticTypeInfo *getArithmeticTypeInfo(ScalarType type);
ScalarType getIntegerArithmeticType(uint32_t bitWidth, IntegerInterpretation interpretation);

// Integer tensor interfaces use unsigned declarations to support both SINT and
// UINT bindings. This choice does not determine the operation's signedness.
std::string_view getTensorInterfaceGlslType(VkFormat format);

template <typename T> class Span {
  private:
    const T *m_data;
    const size_t m_size;

  public:
    Span(const T *_data, const size_t _size) : m_data{_data}, m_size{_size} {}
    const T *data() const { return m_data; }
    size_t size() const { return m_size; }
};

void setDebugUtilsObjectName(const std::shared_ptr<VULKAN_HPP_NAMESPACE::detail::DispatchLoaderDynamic> &loader,
                             VkDevice device, VkObjectType type, uint64_t handle, const std::string &name);

} // namespace mlsdk::el::utils
