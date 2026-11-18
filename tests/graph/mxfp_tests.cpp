/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "compute_graph_op.hpp"
#include "vulkan_test_utils.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mlsdk::el::tests {
namespace {

#ifdef VK_ARM_tensors2

constexpr VkFormat e4m3 = VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM;
constexpr VkFormat e5m2 = VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM;

class MxShaders : public testing::Test {
  protected:
    struct Operand {
        std::vector<vk::raii::DeviceMemory> memories;
        vk::raii::TensorARM tensor{nullptr};
        vk::raii::TensorViewARM view{nullptr};
        std::shared_ptr<compute::Tensor> graphTensor;
        VkFormat format;
        std::vector<void *> mapped;
        std::vector<std::vector<int64_t>> dimensions;
        std::vector<std::vector<int64_t>> strides;

        ~Operand() {
            for (size_t plane = 0; plane < mapped.size(); ++plane) {
                memories[plane].unmapMemory();
            }
        }

        template <typename T> T &element(size_t plane, size_t index) const {
            size_t offset = 0;
            for (size_t axis = dimensions[plane].size(); axis-- > 0;) {
                const auto dimension = size_t(dimensions[plane][axis]);
                offset += (index % dimension) * size_t(strides[plane][axis]);
                index /= dimension;
            }
            return *reinterpret_cast<T *>(static_cast<uint8_t *>(mapped[plane]) + offset);
        }
    };

    void SetUp() override {
#    ifdef EXPERIMENTAL_MOLTEN_VK_SUPPORT
        GTEST_SKIP() << "MXFP plane probes require native Vulkan device addresses";
#    endif
        auto context = std::make_shared<vk::raii::Context>();
        auto instance =
            std::make_shared<utilities::Instance>(context, std::vector<const char *>{"VK_LAYER_ML_Tensor_Emulation"});
        const std::vector<const char *> extensions{VK_ARM_TENSORS_EXTENSION_NAME, VK_ARM_TENSORS_2_EXTENSION_NAME};
        auto physical = std::make_shared<utilities::PhysicalDevice>(instance, extensions);
        vk::PhysicalDeviceFeatures2 features{};
        features.features.shaderInt64 = VK_TRUE;
        vk::PhysicalDeviceTensors2FeaturesARM tensors2{};
        tensors2.tensorBlockScaled = VK_TRUE;
        vk::PhysicalDeviceTensorFeaturesARM tensors{};
        tensors.tensors = VK_TRUE;
        tensors.tensorNonPacked = VK_TRUE;
        tensors.shaderTensorAccess = VK_TRUE;
        tensors.pNext = &tensors2;
        features.pNext = &tensors;
        device = std::make_shared<utilities::Device>(physical, extensions, &features);
    }

    Operand &tensor(VkFormat format, const std::vector<int64_t> &shape, bool scaled = false, int64_t rowPadding = 0) {
        const auto &dev = &(*device);
        auto operand = std::make_unique<Operand>();
        operand->format = format;
        operand->dimensions.push_back(shape);
        if (scaled) {
            auto scaleShape = shape;
            scaleShape.back() /= 32;
            operand->dimensions.push_back(std::move(scaleShape));
        }
        std::vector<VkTensorDescriptionARM> descriptions;
        for (size_t plane = 0; plane < operand->dimensions.size(); ++plane) {
            const auto &dimensions = operand->dimensions[plane];
            auto &strides = operand->strides.emplace_back(dimensions.size());
            strides.back() = plane == 0 ? utils::getFormatInfo(format)->bitWidth / 8 : 1;
            for (size_t axis = dimensions.size() - 1; axis > 0; --axis) {
                strides[axis - 1] = strides[axis] * dimensions[axis];
                if (axis + 1 == dimensions.size()) {
                    strides[axis - 1] += rowPadding / (plane == 0 ? 1 : 32);
                }
            }
            descriptions.push_back({VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM, nullptr, VK_TENSOR_TILING_LINEAR_ARM,
                                    plane == 0 ? format : VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM,
                                    uint32_t(dimensions.size()), dimensions.data(), strides.data(),
                                    VK_TENSOR_USAGE_SHADER_BIT_ARM});
        }
        const VkTensorPlaneARM roles[]{VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
        const VkBlockScaledTensorDescriptionARM blockScaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                            nullptr,
                                                            VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                            2,
                                                            roles,
                                                            descriptions.data()};
        const VkTensorCreateInfoARM create{VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM,
                                           scaled ? &blockScaled : nullptr,
                                           0,
                                           scaled ? nullptr : descriptions.data(),
                                           VK_SHARING_MODE_EXCLUSIVE,
                                           0,
                                           nullptr};
        operand->tensor = vk::raii::TensorARM(dev, vk::TensorCreateInfoARM(create));
        for (uint32_t plane = 0; plane < descriptions.size(); ++plane) {
            const VkTensorPlaneInfoARM selector{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, plane};
            const VkTensorMemoryRequirementsInfoARM query{VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM,
                                                          scaled ? &selector : nullptr, *operand->tensor};
            VkMemoryRequirements2 requirements{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, nullptr, {}};
            dev.getDispatcher()->vkGetTensorMemoryRequirementsARM(*dev, &query, &requirements);
            const auto &req = requirements.memoryRequirements;
            const auto types = device->getPhysicalDevice()->getMemoryTypeIndices(
                vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent,
                req.memoryTypeBits);
            if (types.empty()) {
                throw std::runtime_error("MXFP probe requires host-visible coherent tensor memory");
            }
            const vk::MemoryAllocateFlagsInfo flags{vk::MemoryAllocateFlagBits::eDeviceAddress};
            auto &memory = operand->memories.emplace_back(dev, vk::MemoryAllocateInfo{req.size, types.front(), &flags});
            const VkBindTensorMemoryInfoARM bind{VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM,
                                                 scaled ? &selector : nullptr, *operand->tensor, *memory, 0};
            if (dev.getDispatcher()->vkBindTensorMemoryARM(*dev, 1, &bind) != VK_SUCCESS) {
                throw std::runtime_error("Failed to bind MXFP probe plane");
            }
            auto *mapped = memory.mapMemory(0, req.size);
            operand->mapped.push_back(mapped);
            std::memset(mapped, 0, req.size);
        }
        operand->view =
            vk::raii::TensorViewARM(dev, vk::TensorViewCreateInfoARM({}, *operand->tensor, vk::Format(format)));
        operands.push_back(std::move(operand));
        return *operands.back();
    }

    Operand &ones(VkFormat format, const std::vector<int64_t> &shape, const std::vector<uint8_t> &scales = {},
                  int64_t rowPadding = 0) {
        auto &operand = tensor(format, shape, !scales.empty(), rowPadding);
        const uint32_t bits = format == e4m3                                           ? 0x38u
                              : format == e5m2                                         ? 0x3cu
                              : format == VK_FORMAT_R16_SFLOAT                         ? 0x3c00u
                              : format == VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM ? 0x3f80u
                                                                                       : 0x3f800000u;
        for (size_t i = 0; i < utils::getElementCount(shape); ++i) {
            std::memcpy(&operand.element<uint8_t>(0, i), &bits, utils::getFormatInfo(format)->bitWidth / 8);
        }
        for (size_t i = 0; i < scales.size(); ++i) {
            operand.element<uint8_t>(1, i) = scales[i];
        }
        return operand;
    }

    void runConv2D(Operand &input, Operand &weights, Operand &bias, Operand &output,
                   const std::vector<int32_t> &pad = {0, 0, 0, 0}, const std::vector<int32_t> &stride = {1, 1},
                   const std::vector<int32_t> &dilation = {1, 1},
                   const std::array<uint32_t, 3> &maxGroupCount = {1, 1, 1},
                   const std::array<int8_t, 2> &zeroPoints = {0, 0}) {
        namespace op = compute::graph_op;
        const auto &dev = &(*device);
        const auto &instance = &(*device->getPhysicalDevice()->getInstance());
        const auto loader = std::make_shared<vk::detail::DispatchLoaderDynamic>(
            *instance, instance.getDispatcher()->vkGetInstanceProcAddr, *dev, dev.getDispatcher()->vkGetDeviceProcAddr);
        op::TensorDescriptorMap tensors;
        for (auto *operand : {&input, &weights, &bias, &output}) {
            if (!operand->graphTensor) {
                const auto description = std::make_shared<compute::TensorDescriptor>(
                    loader, *(&(*device->getPhysicalDevice())), *dev, operand->format, operand->dimensions[0],
                    operand->strides[0]);
                if (operand->dimensions.size() == 2) {
                    description->setBlockScaling({VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM, {32}});
                }
                operand->graphTensor =
                    std::make_shared<compute::Tensor>(loader, *dev, description, *operand->tensor, *operand->view);
                (void)operand->tensor.release();
                (void)operand->view.release();
            }
            tensors.emplace(operand->graphTensor->getTensorDescriptor(), operand->graphTensor);
        }
        op::Conv2D pipeline(loader, *dev, cache, input.graphTensor->getTensorDescriptor(),
                            output.graphTensor->getTensorDescriptor(), weights.graphTensor->getTensorDescriptor(),
                            bias.graphTensor->getTensorDescriptor(), pad, stride, dilation, zeroPoints[0],
                            zeroPoints[1], 3, maxGroupCount, "MXFP8 Conv2D test");
        op::ComputeDescriptorSetMap descriptors;
        pipeline.getComputePipelineLayout()->makeDescriptorSets(descriptors, tensors);
        for (const auto &[key, descriptor] : descriptors) {
            (void)key;
            descriptor->updateDescriptorSet();
        }
        submit([&](const auto &command) { pipeline.cmdBindAndDispatch(*command, descriptors); });
    }

    void run(VkFormat format, bool scaled, const Operand &input, const Operand &output, const Operand &decoded) {
        const auto &dev = &(*device);
        const vk::DescriptorSetLayoutBinding binding{0, vk::DescriptorType::eTensorARM, 1,
                                                     vk::ShaderStageFlagBits::eCompute};
        const vk::raii::DescriptorSetLayout descriptorLayout(dev, vk::DescriptorSetLayoutCreateInfo{{}, 1, &binding});
        const std::array<vk::DescriptorSetLayout, 3> layouts{*descriptorLayout, *descriptorLayout, *descriptorLayout};
        const vk::raii::PipelineLayout layout(dev, vk::PipelineLayoutCreateInfo({}, layouts));
        const vk::DescriptorPoolSize poolSize{vk::DescriptorType::eTensorARM, 3};
        const vk::raii::DescriptorPool pool(
            dev, vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, 3, poolSize));
        const vk::raii::DescriptorSets sets(dev, vk::DescriptorSetAllocateInfo(*pool, layouts));
        const Operand *bindings[]{&output, &input, &decoded};
        for (size_t set = 0; set < layouts.size(); ++set) {
            const VkTensorViewARM view = *bindings[set]->view;
            const VkWriteDescriptorSetTensorARM tensorInfo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM, nullptr,
                                                           1, &view};
            const VkWriteDescriptorSet write{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &tensorInfo, *sets[set], 0,      0, 1,
                VK_DESCRIPTOR_TYPE_TENSOR_ARM,          nullptr,     nullptr,    nullptr};
            dev.getDispatcher()->vkUpdateDescriptorSets(*dev, 1, &write, 0, nullptr);
        }
        const std::string type = format == e4m3 ? "float8_e4m3_t" : "float8_e5m2_t";
        const auto code = cache->lookup("access_mxfp", {scaled ? "mx32_e8m0_" + type : type});
        const vk::raii::ShaderModule module(
            dev, vk::ShaderModuleCreateInfo({}, code.size() * sizeof(uint32_t), code.data()));
        const uint32_t rank = uint32_t(input.dimensions[0].size());
        const vk::SpecializationMapEntry entry{0, 0, sizeof(rank)};
        const vk::SpecializationInfo specialization(1, &entry, sizeof(rank), &rank);
        const vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *module, "main",
                                                      &specialization);
        const vk::raii::Pipeline pipeline(dev, nullptr, vk::ComputePipelineCreateInfo({}, stage, *layout));
        submit([&](const auto &command) {
            command.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
            for (uint32_t set = 0; set < layouts.size(); ++set) {
                command.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, set, *sets[set], {});
            }
            command.dispatch(1 + uint32_t(utils::getElementCount(input.dimensions[0])) / 64, 1, 1);
        });
    }

    template <typename Record> void submit(Record record) {
        const auto &dev = &(*device);
        const uint32_t family = device->getPhysicalDevice()->getComputeFamilyIndex();
        const vk::raii::CommandPool pool(dev, vk::CommandPoolCreateInfo({}, family));
        vk::raii::CommandBuffers commands(dev,
                                          vk::CommandBufferAllocateInfo(*pool, vk::CommandBufferLevel::ePrimary, 1));
        auto &command = commands.front();
        command.begin(vk::CommandBufferBeginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit));
        record(command);
        const vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eHostRead);
        command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eHost, {},
                                barrier, {}, {});
        command.end();
        const vk::raii::Queue queue(dev, family, 0);
        const vk::raii::Fence fence(dev, vk::FenceCreateInfo{});
        queue.submit(vk::SubmitInfo({}, {}, *command), *fence);
        ASSERT_EQ(dev.waitForFences(*fence, true, UINT64_MAX), vk::Result::eSuccess);
    }

    std::shared_ptr<utilities::Device> device;
    std::vector<std::unique_ptr<Operand>> operands;
    std::shared_ptr<compute::PipelineCache> cache =
        std::make_shared<compute::PipelineCache>(nullptr, 0, VK_NULL_HANDLE);
};

// Independent arithmetic reference: no production codec or half conversion.
double fp8Reference(uint8_t bits, VkFormat format) {
    const int fractionBits = format == e4m3 ? 3 : 2;
    const int bias = format == e4m3 ? 7 : 15;
    const int exponent = (bits & 127) >> fractionBits;
    const int fraction = bits & ((1 << fractionBits) - 1);
    double value;
    if ((format == e4m3 && exponent == 15 && fraction == 7) || (format == e5m2 && exponent == 31 && fraction != 0)) {
        value = std::numeric_limits<double>::quiet_NaN();
    } else if (format == e5m2 && exponent == 31) {
        value = std::numeric_limits<double>::infinity();
    } else {
        value = exponent == 0 ? std::ldexp(double(fraction), 1 - bias - fractionBits)
                              : std::ldexp(1.0 + double(fraction) / (1 << fractionBits), exponent - bias);
    }
    return bits & 128 ? -value : value;
}

TEST_F(MxShaders, OrdinaryFp8ProbeUsesOnePlane) {
    for (const auto format : {e4m3, e5m2}) {
        auto &input = tensor(format, {256});
        auto &output = tensor(format, {256});
        auto &decoded = tensor(VK_FORMAT_R32_SFLOAT, {256});
        for (size_t i = 0; i < 256; ++i) {
            input.element<uint8_t>(0, i) = uint8_t(i);
        }
        run(format, false, input, output, decoded);
        for (size_t i = 0; i < 256; ++i) {
            EXPECT_EQ(output.element<uint8_t>(0, i), uint8_t(i));
            const auto expected = float(fp8Reference(uint8_t(i), format));
            const auto actual = decoded.element<float>(0, i);
            if (std::isnan(expected)) {
                EXPECT_TRUE(std::isnan(actual)) << i;
            } else {
                EXPECT_EQ(actual, expected) << i;
                EXPECT_EQ(std::signbit(actual), std::signbit(expected)) << i;
            }
        }
    }
}

TEST_F(MxShaders, ReadsAndCopiesBothPlanes) {
    for (const auto format : {e4m3, e5m2}) {
        const std::vector<uint8_t> scaleCases{0, 1, 126, 127, 128, 254, 255};
        const std::vector<int64_t> shape{7, 256};
        auto &input = tensor(format, shape, true, 32);
        auto &output = tensor(format, shape, true, 64);
        auto &decoded = tensor(VK_FORMAT_R32_SFLOAT, shape);
        for (size_t row = 0; row < scaleCases.size(); ++row) {
            for (uint32_t bits = 0; bits < 256; ++bits) {
                input.element<uint8_t>(0, row * 256 + bits) = uint8_t(bits);
            }
            for (size_t block = 0; block < 8; ++block) {
                input.element<uint8_t>(1, row * 8 + block) = scaleCases[(row + block) % scaleCases.size()];
            }
        }
        run(format, true, input, output, decoded);
        for (size_t i = 0; i < 7 * 8; ++i) {
            EXPECT_EQ(output.element<uint8_t>(1, i), input.element<uint8_t>(1, i)) << i;
        }
        for (size_t i = 0; i < 7 * 256; ++i) {
            const auto value = input.element<uint8_t>(0, i);
            const auto scale = input.element<uint8_t>(1, i / 32);
            EXPECT_EQ(output.element<uint8_t>(0, i), value) << i;
            const float expected = scale == 255 ? std::numeric_limits<float>::quiet_NaN()
                                                : float(std::ldexp(fp8Reference(value, format), int(scale) - 127));
            const float actual = decoded.element<float>(0, i);
            if (std::isnan(expected)) {
                ASSERT_TRUE(std::isnan(actual)) << i;
            } else {
                ASSERT_EQ(actual, expected) << "element " << i;
                EXPECT_EQ(std::signbit(actual), std::signbit(expected)) << i;
            }
        }
    }
}

#    if VMEL_ENABLE_TOSA_1X
TEST_F(MxShaders, Conv2DFloat32OperandCombinations) {
    const std::vector<VkFormat> formats{e4m3, e5m2, VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM,
                                        VK_FORMAT_R32_SFLOAT};
    for (const auto inputFormat : formats) {
        for (const auto weightFormat : formats) {
            for (const auto scaled : {1, 2, 3}) {
                if (((scaled & 1) && inputFormat != e4m3 && inputFormat != e5m2) ||
                    ((scaled & 2) && weightFormat != e4m3 && weightFormat != e5m2)) {
                    continue;
                }
                for (const int64_t channels : {32, 64}) {
                    SCOPED_TRACE(testing::Message()
                                 << inputFormat << " " << weightFormat << " " << scaled << " " << channels);
                    const std::vector<uint8_t> scales =
                        channels == 32 ? std::vector<uint8_t>{128} : std::vector<uint8_t>{127, 128};
                    const std::vector<uint8_t> weightScales = scaled != 3      ? scales
                                                              : channels == 32 ? std::vector<uint8_t>{127}
                                                                               : std::vector<uint8_t>{128, 127};
                    auto &input = ones(inputFormat, {1, 1, 1, channels}, scaled & 1 ? scales : std::vector<uint8_t>{});
                    auto &weights =
                        ones(weightFormat, {1, 1, 1, channels}, scaled & 2 ? weightScales : std::vector<uint8_t>{});
                    auto &bias = tensor(VK_FORMAT_R32_SFLOAT, {1});
                    auto &output = tensor(VK_FORMAT_R32_SFLOAT, {1, 1, 1, 1});
                    runConv2D(input, weights, bias, output);
                    EXPECT_EQ(output.element<float>(0, 0), channels == 32 ? 64.0f : scaled == 3 ? 128.0f : 96.0f);
                }
            }
        }
    }
}

TEST_F(MxShaders, Conv2DGeometryAndTiling) {
    auto &input = ones(e4m3, {2, 19, 19, 64}, std::vector<uint8_t>(2 * 19 * 19 * 2, 128), 32);
    auto &weights = ones(e5m2, {9, 3, 3, 64}, std::vector<uint8_t>(9 * 3 * 3 * 2, 127), 64);
    for (const int64_t biasChannels : {1, 9}) {
        auto &bias = tensor(VK_FORMAT_R32_SFLOAT, {biasChannels});
        for (int64_t c = 0; c < biasChannels; ++c) {
            bias.element<float>(0, size_t(c)) = float(c + 1);
        }
        auto &output = tensor(VK_FORMAT_R32_SFLOAT, {2, 9, 9, 9}, false, 16);
        runConv2D(input, weights, bias, output, {1, 1, 1, 1}, {2, 2}, {2, 2});
        for (size_t n = 0; n < 2; ++n) {
            for (size_t y = 0; y < 9; ++y) {
                for (size_t x = 0; x < 9; ++x) {
                    const auto height = y == 0 || y == 8 ? 2u : 3u;
                    const auto width = x == 0 || x == 8 ? 2u : 3u;
                    for (size_t c = 0; c < 9; ++c) {
                        EXPECT_EQ(output.element<float>(0, ((n * 9 + y) * 9 + x) * 9 + c),
                                  float(height * width * 128 + (biasChannels == 1 ? 1 : c + 1)));
                    }
                }
            }
        }
        EXPECT_THROW(runConv2D(input, weights, bias, output, {1, 1, 1, 1}, {2, 2}, {2, 2}, {1, 1, 1}, {1, 0}),
                     std::invalid_argument);
        EXPECT_THROW(runConv2D(input, weights, bias, output, {1, 1, 1, 1}, {2, 2}, {2, 2}, {1, 1, 1}, {0, 1}),
                     std::invalid_argument);
    }
    auto &badBias = tensor(e4m3, {1});
    auto &output = tensor(VK_FORMAT_R32_SFLOAT, {2, 9, 9, 9});
    EXPECT_THROW(runConv2D(input, weights, badBias, output), std::invalid_argument);
}

#    endif

#endif // VK_ARM_tensors2

} // namespace
} // namespace mlsdk::el::tests
