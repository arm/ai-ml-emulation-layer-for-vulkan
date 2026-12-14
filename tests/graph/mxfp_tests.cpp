/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mlel/float.hpp"
#include "pipeline_cache.hpp"
#include "vulkan_test_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <spirv-tools/libspirv.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mlsdk::el::tests {
namespace {

#if VMEL_ENABLE_TOSA_1X && defined(VK_ARM_tensors2)

constexpr VkFormat mxint8 = VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM;
constexpr VkFormat e4m3 = VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM;
constexpr VkFormat e5m2 = VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM;

constexpr VkFormat fp4 = VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM;
constexpr VkFormat fp6e2 = VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM;
constexpr VkFormat fp6e3 = VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM;

struct FloatFormat {
    const char *spirvType;
    uint32_t oneBits;
};
const std::map<VkFormat, FloatFormat> floatFormats{
    {fp4, {"%fp4", 2}},
    {fp6e2, {"%fp6e2", 8}},
    {fp6e3, {"%fp6e3", 12}},
    {e4m3, {"%e4", 0x38}},
    {e5m2, {"%e5", 0x3c}},
    {mxint8, {"%i8", 0x40}},
    {VK_FORMAT_R16_SFLOAT, {"%f16", 0x3c00}},
    {VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM, {"%bf16", 0x3f80}},
    {VK_FORMAT_R32_SFLOAT, {"%f32", 0x3f800000}},
};

class MxShaders : public testing::Test {
  protected:
    struct Operand {
        std::vector<vk::raii::DeviceMemory> memories;
        vk::raii::TensorARM tensor{nullptr};
        vk::raii::TensorViewARM view{nullptr};
        VkFormat format;
        std::vector<void *> mapped;
        std::vector<std::vector<int64_t>> dimensions;
        std::vector<std::vector<int64_t>> strides;
        std::array<VkTensorDescriptionARM, 2> planes{};
        static constexpr VkTensorPlaneARM roles[]{VK_TENSOR_PLANE_VALUES_ARM, VK_TENSOR_PLANE_SCALES_ARM};
        const VkBlockScaledTensorDescriptionARM blockScaled{VK_STRUCTURE_TYPE_BLOCK_SCALED_TENSOR_DESCRIPTION_ARM,
                                                            nullptr,
                                                            VK_TENSOR_BLOCK_SCALING_SCHEME_PLANAR_OCP_MICROSCALING_ARM,
                                                            2,
                                                            roles,
                                                            planes.data()};

        VkFormat zeroPointFormat() const { return dimensions.size() == 2 ? VK_FORMAT_R32_SFLOAT : format; }

        void writeDescriptor(const vk::raii::Device &dev, vk::DescriptorSet set, uint32_t binding) const {
            const vk::WriteDescriptorSetTensorARM tensorInfo(1, &*view);
            const vk::WriteDescriptorSet write(set, binding, 0, 1, vk::DescriptorType::eTensorARM, nullptr, nullptr,
                                               nullptr, &tensorInfo);
            dev.updateDescriptorSets(write, {});
        }

        ~Operand() {
            for (size_t plane = 0; plane < mapped.size(); ++plane) {
                memories[plane].unmapMemory();
            }
        }

        template <typename T> T &element(size_t plane, size_t index) const {
            size_t offset = 0;
            for (size_t axis = dimensions[plane].size(); axis-- > 0;) {
                auto dimension = size_t(dimensions[plane][axis]);
                if (plane == 0 && axis + 1 == dimensions[plane].size()) {
                    dimension /= utils::getFormatStorageBlock(format).elementCount;
                }
                offset += (index % dimension) * size_t(strides[plane][axis]);
                index /= dimension;
            }
            return *reinterpret_cast<T *>(static_cast<uint8_t *>(mapped[plane]) + offset);
        }

        uint8_t *valueBlock(size_t block) const {
            return &element<uint8_t>(0, block * 32 / utils::getFormatStorageBlock(format).elementCount);
        }
    };

    void SetUp() override { setUpDevice(false); }

    void setUpDevice(bool graph) {
        auto context = std::make_shared<vk::raii::Context>();
        graphDevice = graph;
        std::vector<const char *> layers{"VK_LAYER_ML_Tensor_Emulation"};
        std::vector<const char *> extensions{VK_ARM_TENSORS_EXTENSION_NAME, VK_ARM_TENSORS_2_EXTENSION_NAME};
        if (graph) {
            layers.insert(layers.begin(), "VK_LAYER_ML_Graph_Emulation");
            extensions.push_back(VK_ARM_DATA_GRAPH_EXTENSION_NAME);
            extensions.push_back(VK_ARM_DATA_GRAPH_INSTRUCTION_SET_TOSA_EXTENSION_NAME);
        }
        auto instance = std::make_shared<utilities::Instance>(context, layers);
        auto physical = std::make_shared<utilities::PhysicalDevice>(instance, extensions);
        const auto supported =
            (&*physical).getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceVulkan12Features>();
        const auto &vulkan12 = supported.get<vk::PhysicalDeviceVulkan12Features>();
        if (!vulkan12.bufferDeviceAddress || !supported.get<vk::PhysicalDeviceFeatures2>().features.shaderInt64 ||
            !vulkan12.storageBuffer8BitAccess || !vulkan12.shaderInt8) {
            GTEST_SKIP() << "MXFP shaders require buffer device addresses, 64-bit integer arithmetic and "
                            "8-bit storage and arithmetic";
        }
        vk::PhysicalDeviceFeatures2 features{};
        features.features.shaderInt64 = VK_TRUE;
        VkPhysicalDeviceTensors2FeaturesARM tensors2{};
        tensors2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSORS_2_FEATURES_ARM;
        tensors2.tensorBlockScaled = VK_TRUE;
        vk::PhysicalDeviceDataGraphFeaturesARM dataGraph{};
        dataGraph.dataGraph = VK_TRUE;
        dataGraph.dataGraphShaderModule = VK_TRUE;
        tensors2.pNext = graph ? &dataGraph : nullptr;
        vk::PhysicalDeviceTensorFeaturesARM tensors{};
        tensors.tensors = VK_TRUE;
        tensors.tensorNonPacked = VK_TRUE;
        tensors.shaderTensorAccess = VK_TRUE;
        tensors.pNext = &tensors2;
        vk::PhysicalDeviceVulkan12Features enabled12{};
        enabled12.bufferDeviceAddress = VK_TRUE;
        enabled12.storageBuffer8BitAccess = VK_TRUE;
        enabled12.shaderInt8 = VK_TRUE;
        enabled12.pNext = &tensors;
        features.pNext = &enabled12;
        device = std::make_shared<utilities::Device>(physical, extensions, &features);
    }

    vk::raii::DeviceMemory allocateMemory(const vk::MemoryRequirements &requirements,
                                          vk::MemoryPropertyFlags properties = {}) const {
        const auto types = device->getPhysicalDevice()->getMemoryTypeIndices(properties, requirements.memoryTypeBits);
        if (types.empty()) {
            throw std::runtime_error("No compatible memory type for the requested allocation");
        }
        const vk::MemoryAllocateFlagsInfo flags(vk::MemoryAllocateFlagBits::eDeviceAddress);
        return {&(*device), vk::MemoryAllocateInfo(requirements.size, types.front(), &flags)};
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
        for (size_t plane = 0; plane < operand->dimensions.size(); ++plane) {
            const auto &dimensions = operand->dimensions[plane];
            auto &strides = operand->strides.emplace_back(dimensions.size());
            const auto storage = utils::getFormatStorageBlock(format);
            strides.back() = plane == 0 ? storage.byteSize : 1;
            for (size_t axis = dimensions.size() - 1; axis > 0; --axis) {
                strides[axis - 1] = strides[axis] * dimensions[axis];
                if (axis + 1 == dimensions.size()) {
                    if (plane == 0) {
                        strides[axis - 1] /= storage.elementCount;
                    }
                    strides[axis - 1] += rowPadding / (plane == 0 ? 1 : 32 * storage.byteSize / storage.elementCount);
                }
            }
            operand->planes[plane] = {VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
                                      nullptr,
                                      VK_TENSOR_TILING_LINEAR_ARM,
                                      plane == 0 ? format : VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM,
                                      uint32_t(dimensions.size()),
                                      dimensions.data(),
                                      strides.data(),
                                      VK_TENSOR_USAGE_SHADER_BIT_ARM |
                                          (graphDevice ? VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM : 0)};
        }
        VkTensorCreateInfoARM create{};
        create.sType = VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM;
        create.pNext = scaled ? &operand->blockScaled : nullptr;
        create.pDescription = scaled ? nullptr : operand->planes.data();
        operand->tensor = vk::raii::TensorARM(dev, vk::TensorCreateInfoARM(create));
        for (uint32_t plane = 0; plane < operand->dimensions.size(); ++plane) {
            const VkTensorPlaneInfoARM selector{VK_STRUCTURE_TYPE_TENSOR_PLANE_INFO_ARM, nullptr, plane};
            const auto *planeInfo = scaled ? &selector : nullptr;
            const auto req = dev.getTensorMemoryRequirementsARM({*operand->tensor, planeInfo}).memoryRequirements;
            auto &memory = operand->memories.emplace_back(allocateMemory(
                req, vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent));
            dev.bindTensorMemoryARM(vk::BindTensorMemoryInfoARM(*operand->tensor, *memory, 0, planeInfo));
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
        const uint32_t bits = floatFormats.at(format).oneBits;
        const auto storage = utils::getFormatStorageBlock(format);
        for (size_t i = 0; i < utils::getElementCount(shape) / storage.elementCount; ++i) {
            auto *bytes = &operand.element<uint8_t>(0, i);
            if (storage.elementCount == 1) {
                std::memcpy(bytes, &bits, storage.byteSize);
            } else {
                const auto width = storage.byteSize * 8 / storage.elementCount;
                // Repeat the bit pattern for one across the packed block.
                for (unsigned bit = 0; bit < storage.byteSize * 8u; ++bit) {
                    bytes[bit / 8] |= ((bits >> (bit % width)) & 1u) << (bit % 8);
                }
            }
        }
        for (size_t i = 0; i < scales.size(); ++i) {
            operand.element<uint8_t>(1, i) = scales[i];
        }
        return operand;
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
            bindings[set]->writeDescriptor(dev, *sets[set], 0);
        }
        const auto type = std::string(utils::getFormatInfo(format)->glslType);
        const auto code = cache.lookup("access_mxfp", {scaled ? "mx32_e8m0_" + type : type});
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
    bool graphDevice = false;
    std::vector<std::unique_ptr<Operand>> operands;
    compute::PipelineCache cache{nullptr, 0, VK_NULL_HANDLE};
};

class MxGraphs : public MxShaders {
  protected:
    using Bindings = std::array<Operand *, 4>;
    void SetUp() override { setUpDevice(true); }

    static void writeTensorDeclaration(std::ostream &source, const Operand &operand, size_t i,
                                       const std::string &elementType) {
        const auto &shape = operand.dimensions[0];
        for (size_t axis = 0; axis < shape.size(); ++axis) {
            source << "%dim" << i << '_' << axis << " = OpConstant %u32 " << shape[axis] << '\n';
        }
        source << "%shape" << i << " = OpConstantComposite %array" << shape.size();
        for (size_t axis = 0; axis < shape.size(); ++axis) {
            source << " %dim" << i << '_' << axis;
        }
        source << "\n%type" << i << " = OpTypeTensorARM " << elementType << " %u" << shape.size() << " %shape" << i
               << "\n%ptr" << i << " = OpTypePointer UniformConstant %type" << i << "\n%var" << i
               << " = OpVariable %ptr" << i << " UniformConstant\n";
    }

    static std::string graphSource(const Bindings &bindings, uint32_t accType = 3, uint32_t pad = 0,
                                   uint32_t stride = 1, uint32_t dilation = 1) {
        std::ostringstream source;
        source << R"(
OpCapability Shader
OpCapability GraphARM
OpCapability TensorsARM
OpCapability TensorsBlockScaledARM
OpCapability Float16
OpCapability Float4EXT
OpCapability Float6EXT
OpCapability Float8EXT
OpCapability Float8UnsignedE8M0EXT
OpCapability MXInt8EXT
OpCapability BFloat16TypeKHR
OpExtension "SPV_ARM_graph"
OpExtension "SPV_ARM_tensors"
OpExtension "SPV_ARM_tensors_block_scaled"
OpExtension "SPV_EXT_float8"
OpExtension "SPV_EXT_ocp_microscaling_types"
OpExtension "SPV_KHR_bfloat16"
%tosa = OpExtInstImport "TOSA.1x.1"
OpMemoryModel Logical GLSL450
)";
        for (size_t i = 0; i < bindings.size(); ++i) {
            source << "OpDecorate %var" << i << " DescriptorSet 0\nOpDecorate %var" << i << " Binding " << i << '\n';
        }
        source << R"(
%u32 = OpTypeInt 32 0
%u0 = OpConstant %u32 0
%u1 = OpConstant %u32 1
%u2 = OpConstant %u32 2
%u4 = OpConstant %u32 4
%u32val = OpConstant %u32 32
%acc = OpConstant %u32 )"
               << accType << "\n%p = OpConstant %u32 " << pad << "\n%s = OpConstant %u32 " << stride
               << "\n%d = OpConstant %u32 " << dilation << R"(
%bool = OpTypeBool
%false = OpConstantFalse %bool
%f32 = OpTypeFloat 32
%f16 = OpTypeFloat 16
%bf16 = OpTypeFloat 16 BFloat16KHR
%e4 = OpTypeFloat 8 Float8E4M3EXT
%e5 = OpTypeFloat 8 Float8E5M2EXT
%fp4 = OpTypeFloat 4 Float4E2M1EXT
%fp6e2 = OpTypeFloat 6 Float6E2M3EXT
%fp6e3 = OpTypeFloat 6 Float6E3M2EXT
%e8 = OpTypeFloat 8 Float8UnsignedE8M0EXT
%i8 = OpTypeFloat 8 MXInt8EXT
%array1 = OpTypeArray %u32 %u1
%array2 = OpTypeArray %u32 %u2
%array4 = OpTypeArray %u32 %u4
%block = OpConstantComposite %array1 %u32val
%mx_e4 = OpTypeTensorScaledBlockARM %e4 %e8 %block
%mx_fp4 = OpTypeTensorScaledBlockARM %fp4 %e8 %block
%mx_fp6e2 = OpTypeTensorScaledBlockARM %fp6e2 %e8 %block
%mx_fp6e3 = OpTypeTensorScaledBlockARM %fp6e3 %e8 %block
%mx_e5 = OpTypeTensorScaledBlockARM %e5 %e8 %block
%mx_i8 = OpTypeTensorScaledBlockARM %i8 %e8 %block
%one_shape = OpConstantComposite %array1 %u1
%two_shape = OpConstantComposite %array1 %u2
%four_shape = OpConstantComposite %array1 %u4
%pad_type = OpTypeTensorARM %u32 %u1 %four_shape
%pad = OpConstantComposite %pad_type %p %p %p %p
%stride_type = OpTypeTensorARM %u32 %u1 %two_shape
%stride = OpConstantComposite %stride_type %s %s
%dilation = OpConstantComposite %stride_type %d %d
)";
        for (size_t i = 0; i < bindings.size(); ++i) {
            const auto &operand = *bindings[i];
            std::string type = floatFormats.at(operand.format).spirvType;
            if (operand.dimensions.size() == 2) {
                type.insert(1, "mx_");
            }
            writeTensorDeclaration(source, operand, i, type);
            if (i < 2) {
                const auto format = operand.zeroPointFormat();
                const auto typeIndex = i == 1 && format == bindings[0]->zeroPointFormat() ? 0 : i;
                if (typeIndex == i) {
                    source << "%zp_type" << i << " = OpTypeTensorARM " << floatFormats.at(format).spirvType
                           << " %u1 %one_shape\n";
                }
                source << "%zp" << i << " = OpConstantNull %zp_type" << typeIndex << '\n';
            }
        }
        source << R"(
%graph_type = OpTypeGraphARM 3 %type0 %type1 %type2 %type3
OpGraphEntryPointARM %graph "main" %var0 %var1 %var2 %var3
%graph = OpGraphARM %graph_type
%input = OpGraphInputARM %type0 %u0
%weight = OpGraphInputARM %type1 %u1
%bias = OpGraphInputARM %type2 %u2
%result = OpExtInst %type3 %tosa CONV2D %pad %stride %dilation %acc %false %input %weight %bias %zp0 %zp1
OpGraphSetOutputARM %result %u0
OpGraphEndARM
)";
        return source.str();
    }

    static std::string castGraphSource(VkFormat ordinaryFormat, VkFormat mxFormat, bool inputScaled, uint32_t rows,
                                       uint32_t columns) {
        std::ostringstream source;
        source << R"(
OpCapability Shader
OpCapability GraphARM
OpCapability TensorsARM
OpCapability TensorsBlockScaledARM
OpCapability Float16
OpCapability BFloat16TypeKHR
OpCapability Float4EXT
OpCapability Float6EXT
OpCapability Float8EXT
OpCapability Float8UnsignedE8M0EXT
OpCapability MXInt8EXT
OpExtension "SPV_KHR_bfloat16"
OpExtension "SPV_ARM_graph"
OpExtension "SPV_ARM_tensors"
OpExtension "SPV_ARM_tensors_block_scaled"
OpExtension "SPV_EXT_float8"
OpExtension "SPV_EXT_ocp_microscaling_types"
%tosa = OpExtInstImport "TOSA.1x.1"
OpMemoryModel Logical GLSL450
OpDecorate %input_var DescriptorSet 0
OpDecorate %input_var Binding 0
OpDecorate %output_var DescriptorSet 0
OpDecorate %output_var Binding 1
%u32 = OpTypeInt 32 0
%u0 = OpConstant %u32 0
%u1 = OpConstant %u32 1
%u2 = OpConstant %u32 2
%rows = OpConstant %u32 )"
               << rows << R"(
%columns = OpConstant %u32 )"
               << columns << R"(
%u32val = OpConstant %u32 32
%f32 = OpTypeFloat 32
%f16 = OpTypeFloat 16
%bf16 = OpTypeFloat 16 BFloat16KHR
%fp4 = OpTypeFloat 4 Float4E2M1EXT
%fp6e2 = OpTypeFloat 6 Float6E2M3EXT
%fp6e3 = OpTypeFloat 6 Float6E3M2EXT
%e4 = OpTypeFloat 8 Float8E4M3EXT
%e5 = OpTypeFloat 8 Float8E5M2EXT
%e8 = OpTypeFloat 8 Float8UnsignedE8M0EXT
%i8 = OpTypeFloat 8 MXInt8EXT
%array1 = OpTypeArray %u32 %u1
%array2 = OpTypeArray %u32 %u2
%block = OpConstantComposite %array1 %u32val
%shape = OpConstantComposite %array2 %rows %columns
%mx_value = OpTypeTensorScaledBlockARM )"
               << floatFormats.at(mxFormat).spirvType << R"( %e8 %block
%type0 = OpTypeTensorARM )"
               << (inputScaled ? "%mx_value" : floatFormats.at(ordinaryFormat).spirvType) << R"( %u2 %shape
%type1 = OpTypeTensorARM )"
               << (inputScaled ? floatFormats.at(ordinaryFormat).spirvType : "%mx_value") << R"( %u2 %shape
%ptr0 = OpTypePointer UniformConstant %type0
%ptr1 = OpTypePointer UniformConstant %type1
%input_var = OpVariable %ptr0 UniformConstant
%output_var = OpVariable %ptr1 UniformConstant
%graph_type = OpTypeGraphARM 1 %type0 %type1
OpGraphEntryPointARM %graph "main" %input_var %output_var
%graph = OpGraphARM %graph_type
%input = OpGraphInputARM %type0 %u0
%result = OpExtInst %type1 %tosa CAST %input
OpGraphSetOutputARM %result %u0
OpGraphEndARM
)";
        return source.str();
    }

    template <size_t N>
    void expectGraphEditRejected(const std::array<Operand *, N> &bindings, std::string source, const std::string &from,
                                 const std::string &to, const std::string &diagnostic = {}) {
        SCOPED_TRACE(from + " -> " + to);
        const auto position = source.find(from);
        ASSERT_NE(position, std::string::npos);
        source.replace(position, from.size(), to);
        runGraph(bindings, source, VK_ERROR_UNKNOWN, diagnostic);
    }

    template <size_t N>
    void runGraph(const std::array<Operand *, N> &bindings, const std::string &source, VkResult expected = VK_SUCCESS,
                  const std::string &diagnostic = {}) {
        const auto &dev = &(*device);
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
        tools.SetMessageConsumer([](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
            ADD_FAILURE() << message;
        });
        std::vector<uint32_t> code;
        ASSERT_TRUE(tools.Assemble(source, &code));
        if (expected == VK_SUCCESS) {
            ASSERT_TRUE(tools.Validate(code));
        }
        const vk::raii::ShaderModule module(
            dev, vk::ShaderModuleCreateInfo({}, code.size() * sizeof(uint32_t), code.data()));
        std::array<vk::DescriptorSetLayoutBinding, N> layoutBindings;
        std::array<vk::DataGraphPipelineResourceInfoARM, N> resources;
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            layoutBindings[i] = {i, vk::DescriptorType::eTensorARM, 1, vk::ShaderStageFlagBits::eAll};
            const auto &operand = *bindings[i];
            const void *description = operand.dimensions.size() == 2 ? static_cast<const void *>(&operand.blockScaled)
                                                                     : operand.planes.data();
            resources[i] = {0, i, 0, description};
        }
        const vk::raii::DescriptorSetLayout descriptorLayout(dev,
                                                             vk::DescriptorSetLayoutCreateInfo({}, layoutBindings));
        const vk::raii::PipelineLayout layout(dev, vk::PipelineLayoutCreateInfo({}, *descriptorLayout));
        const vk::DataGraphPipelineShaderModuleCreateInfoARM shader(*module, "main");
        const vk::DataGraphPipelineCreateInfoARM create({}, *layout, resources, &shader);
        vk::Pipeline handle;
        if (!diagnostic.empty()) {
            testing::internal::CaptureStdout();
        }
        const auto result =
            (*dev).createDataGraphPipelinesARM({}, {}, 1, &create, nullptr, &handle, *dev.getDispatcher());
        if (!diagnostic.empty()) {
            const auto log = testing::internal::GetCapturedStdout();
            EXPECT_NE(log.find(diagnostic), std::string::npos) << log;
        }
        ASSERT_EQ(result, vk::Result(expected));
        if (result != vk::Result::eSuccess) {
            EXPECT_FALSE(handle);
            return;
        }
        const vk::raii::Pipeline pipeline(dev, handle);
        const vk::DescriptorPoolSize poolSize{vk::DescriptorType::eTensorARM, uint32_t(bindings.size())};
        const vk::raii::DescriptorPool pool(
            dev, vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet, 1, poolSize));
        const vk::raii::DescriptorSets sets(dev, vk::DescriptorSetAllocateInfo(*pool, *descriptorLayout));
        for (uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i]->writeDescriptor(dev, *sets.front(), i);
        }
        std::vector<vk::raii::DeviceMemory> memories;
        const vk::raii::DataGraphPipelineSessionARM session(dev,
                                                            vk::DataGraphPipelineSessionCreateInfoARM({}, *pipeline));
        const auto bindPoints = dev.getDataGraphPipelineSessionBindPointRequirementsARM({*session});
        for (const auto &bindPoint : bindPoints) {
            const auto requirements =
                dev.getDataGraphPipelineSessionMemoryRequirementsARM({*session, bindPoint.bindPoint})
                    .memoryRequirements;
            if (requirements.size == 0) {
                continue;
            }
            auto &memory = memories.emplace_back(allocateMemory(requirements));
            dev.bindDataGraphPipelineSessionMemoryARM(
                vk::BindDataGraphPipelineSessionMemoryInfoARM(*session, bindPoint.bindPoint, 0, *memory, 0));
        }
        submit([&](const auto &command) {
            command.bindPipeline(vk::PipelineBindPoint::eDataGraphARM, *pipeline);
            command.bindDescriptorSets(vk::PipelineBindPoint::eDataGraphARM, *layout, 0, *sets.front(), {});
            command.dispatchDataGraphARM(*session);
        });
    }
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

TEST_F(MxShaders, MxInt8SignedDecodeAndPlaneCopy) {
    // Use arithmetic on the raw unsigned byte so the reference never relies on
    // implementation-defined uint8_t-to-int8_t conversion or a production codec.
    const std::vector<uint8_t> scales{0, 1, 126, 127, 128, 129, 254, 255};
    const std::vector<int64_t> shape{int64_t(scales.size()), 256};
    auto &input = tensor(mxint8, shape, true, 32);
    auto &output = tensor(mxint8, shape, true, 64);
    auto &decoded = tensor(VK_FORMAT_R32_SFLOAT, shape);
    for (size_t row = 0; row < scales.size(); ++row) {
        for (size_t byte = 0; byte < 256; ++byte) {
            input.element<uint8_t>(0, row * 256 + byte) = uint8_t(byte);
        }
        for (size_t block = 0; block < 8; ++block) {
            input.element<uint8_t>(1, row * 8 + block) = scales[row];
        }
    }
    run(mxint8, true, input, output, decoded);
    for (size_t row = 0; row < scales.size(); ++row) {
        for (size_t byte = 0; byte < 256; ++byte) {
            const auto index = row * 256 + byte;
            EXPECT_EQ(output.element<uint8_t>(0, index), byte);
            const auto actual = decoded.element<float>(0, index);
            if (scales[row] == 255) {
                EXPECT_TRUE(std::isnan(actual)) << index;
            } else {
                const auto signedValue = byte < 128 ? int(byte) : int(byte) - 256;
                const auto expected = float(std::ldexp(double(signedValue) / 64.0, int(scales[row]) - 127));
                EXPECT_EQ(actual, expected) << index;
            }
        }
        for (size_t block = 0; block < 8; ++block) {
            EXPECT_EQ(output.element<uint8_t>(1, row * 8 + block), scales[row]);
        }
    }
    EXPECT_EQ(decoded.element<float>(0, 4 * 256 + 0x40), 2.0f);
    EXPECT_EQ(decoded.element<float>(0, 3 * 256 + 0x80), -2.0f);
}

TEST_F(MxGraphs, Conv2DOperandAndPrecisionCombinations) {
    constexpr VkFormat fp16 = VK_FORMAT_R16_SFLOAT;
    constexpr VkFormat bf16 = VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM;
    constexpr VkFormat fp32 = VK_FORMAT_R32_SFLOAT;
    struct Case {
        VkFormat input, weight, output;
        uint32_t accType, scaled;
    };
    const std::array<Case, 15> cases{{
        {fp4, fp6e2, fp32, 3, 3},
        {fp6e2, fp16, fp16, 2, 1},
        {bf16, fp6e3, bf16, 5, 2},
        {e4m3, fp32, fp32, 3, 1},
        {fp16, e5m2, fp32, 3, 2},
        {e4m3, e5m2, fp32, 3, 3},
        {e5m2, fp16, fp16, 2, 1},
        {fp16, e4m3, fp16, 3, 2},
        {e4m3, e5m2, bf16, 5, 3},
        {bf16, e4m3, bf16, 3, 2},
        {e4m3, e5m2, fp16, 2, 0},
        {e5m2, fp16, fp16, 3, 0},
        {e4m3, bf16, bf16, 3, 0},
        {bf16, fp16, fp32, 3, 0},
        {fp32, fp32, fp32, 3, 0},
    }};
    for (const auto &test : cases) {
        SCOPED_TRACE(testing::Message() << test.input << " " << test.weight << " " << test.output << " " << test.accType
                                        << " " << test.scaled);
        auto &input =
            ones(test.input, {1, 1, 1, 64}, test.scaled & 1 ? std::vector<uint8_t>{127, 128} : std::vector<uint8_t>{});
        auto &weight =
            ones(test.weight, {1, 1, 1, 64}, test.scaled & 2 ? std::vector<uint8_t>{128, 127} : std::vector<uint8_t>{});
        auto &bias = ones(test.output, {1});
        auto &output = tensor(test.output, {1, 1, 1, 1});
        const Bindings bindings{&input, &weight, &bias, &output};
        ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings, test.accType)));
        const auto actual = test.output == fp32
                                ? output.element<float>(0, 0)
                                : float(utils::decodeReducedFloat(output.element<uint16_t>(0, 0), test.output));
        EXPECT_EQ(actual, test.scaled == 0 ? 65.0f : test.scaled == 3 ? 129.0f : 97.0f);
        operands.clear();
    }
}

TEST_F(MxGraphs, MxInt8Conv2DLegalRowsAndSignedValues) {
    constexpr VkFormat fp16 = VK_FORMAT_R16_SFLOAT;
    constexpr VkFormat bf16 = VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM;
    constexpr VkFormat fp32 = VK_FORMAT_R32_SFLOAT;
    struct Case {
        VkFormat input, weight, output;
        uint32_t accType, scaled;
    };
    // Authored rows from the TOSA operand/output sets, independent of shader generation.
    const Case cases[] = {
        {mxint8, fp32, fp32, 3, 1},   {fp32, mxint8, fp32, 3, 2},   {mxint8, mxint8, fp32, 3, 3},
        {mxint8, e4m3, fp32, 3, 3},   {e5m2, mxint8, fp32, 3, 3},   {mxint8, fp16, fp16, 2, 1},
        {fp16, mxint8, fp16, 3, 2},   {mxint8, bf16, bf16, 5, 1},   {bf16, mxint8, bf16, 3, 2},
        {mxint8, mxint8, fp16, 3, 3}, {mxint8, mxint8, bf16, 5, 3},
    };
    for (const auto &test : cases) {
        for (const int64_t channels : {32, 64}) {
            SCOPED_TRACE(testing::Message() << test.input << " " << test.weight << " " << test.output << " "
                                            << test.accType << " " << channels);
            const auto count = size_t(channels / 32);
            auto &input = ones(test.input, {1, 1, 1, channels},
                               test.scaled & 1 ? std::vector<uint8_t>(count, 127) : std::vector<uint8_t>{}, 32);
            auto &weight = ones(test.weight, {1, 1, 1, channels},
                                test.scaled & 2 ? std::vector<uint8_t>(count, 127) : std::vector<uint8_t>{}, 64);
            auto &signedOperand = test.input == mxint8 ? input : weight;
            for (size_t i = 0; i < 32; ++i) {
                signedOperand.element<uint8_t>(0, i) = 0x80;
            }
            if (channels == 64) {
                signedOperand.element<uint8_t>(1, 1) = 128;
            }
            auto &bias = ones(test.output, {1});
            auto &output = tensor(test.output, {1, 1, 1, 1});
            const Bindings bindings{&input, &weight, &bias, &output};
            ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings, test.accType)));
            const auto actual = test.output == fp32
                                    ? output.element<float>(0, 0)
                                    : float(utils::decodeReducedFloat(output.element<uint16_t>(0, 0), test.output));
            EXPECT_EQ(actual, channels == 32 ? -63.0f : 1.0f);
            operands.clear();
        }
    }
    for (const auto ordinary : {bf16, fp32}) {
        auto &input = ones(ordinary, {1, 1, 1, 32});
        auto &weight = ones(mxint8, {1, 1, 1, 32}, {127});
        auto &bias = tensor(fp16, {1});
        auto &output = tensor(fp16, {1, 1, 1, 1});
        const Bindings bindings{&input, &weight, &bias, &output};
        runGraph(bindings, graphSource(bindings), VK_ERROR_UNKNOWN);
        operands.clear();
    }
}

TEST_F(MxGraphs, Conv2DReadsSignedPackedChannelsAcrossBlocks) {
    struct Case {
        VkFormat format;
        std::vector<uint8_t> fourValues;
        std::array<float, 4> decoded;
    };
    const std::array<Case, 3> cases{{
        {fp4, {0x1a, 0xd7}, {-1, 0.5f, 6, -3}},
        {fp6e2, {0x68, 0xf0, 0xd5}, {-1, 0.125f, 7.5f, -3.25f}},
        {fp6e3, {0x6c, 0xf0, 0xd5}, {-1, 0.0625f, 28, -5}},
    }};
    const std::array<uint8_t, 4> scales{127, 128, 126, 129};
    for (const auto &test : cases) {
        SCOPED_TRACE(test.format);
        const auto blockBytes = utils::getFormatStorageBlock(test.format).byteSize;
        auto &input = tensor(test.format, {1, 1, 2, 64}, true, blockBytes);
        for (size_t block = 0; block < scales.size(); ++block) {
            input.element<uint8_t>(1, block) = scales[block];
            auto *bytes = &input.element<uint8_t>(0, block);
            for (size_t offset = 0; offset < blockBytes; offset += test.fourValues.size()) {
                std::memcpy(bytes + offset, test.fourValues.data(), test.fourValues.size());
            }
        }
        // Identity weights expose every input channel through one CONV2D dispatch.
        auto &weight = tensor(VK_FORMAT_R32_SFLOAT, {64, 1, 1, 64});
        auto &bias = tensor(VK_FORMAT_R32_SFLOAT, {64});
        auto &output = tensor(VK_FORMAT_R32_SFLOAT, {1, 1, 2, 64});
        for (size_t channel = 0; channel < 64; ++channel) {
            weight.element<float>(0, channel * 64 + channel) = 1;
        }
        const Bindings bindings{&input, &weight, &bias, &output};
        ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings)));
        for (size_t i = 0; i < 128; ++i) {
            EXPECT_EQ(output.element<float>(0, i), std::ldexp(test.decoded[i % 4], int(scales[i / 32]) - 127)) << i;
        }
        operands.clear();
    }
}

TEST_F(MxGraphs, Conv2DBfloat16StridedOutput) {
    constexpr auto bf16 = VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM;
    auto &input = ones(e5m2, {1, 1, 2, 32}, {127, 128});
    auto &weight = ones(e4m3, {5, 1, 1, 32});
    auto &bias = tensor(bf16, {5});
    constexpr uint16_t biasBits[] = {0, 0x3f80, 0x4000, 0x4040, 0x4080}; // BF16 values 0 through 4
    for (size_t c = 0; c < 5; ++c) {
        bias.element<uint16_t>(0, c) = biasBits[c];
    }
    auto &output = tensor(bf16, {1, 1, 2, 5}, false, 16);
    const Bindings bindings{&input, &weight, &bias, &output};
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings)));
    for (size_t x = 0; x < 2; ++x) {
        for (size_t c = 0; c < 5; ++c) {
            EXPECT_EQ(utils::decodeReducedFloat(output.element<uint16_t>(0, x * 5 + c), bf16), (x + 1) * 32 + c);
        }
    }
}

TEST_F(MxGraphs, CastBlockScalesSpecialValuesAndPackedStrides) {
    struct Case {
        VkFormat format;
        uint8_t unitScale;
        float threshold;
        float roundedThreshold;
    };
    const Case cases[] = {{fp4, 125, 7.0f, 8.0f},          {fp6e2, 125, 7.75f, 8.0f},
                          {fp6e3, 123, 30.0f, 32.0f},      {e4m3, 119, 464.0f, 448.0f},
                          {e5m2, 112, 61440.0f, 65536.0f}, {mxint8, 127, 1.9921875f, 2.0f}};
    for (const auto &test : cases) {
        SCOPED_TRACE(floatFormats.at(test.format).spirvType);
        auto &input = tensor(VK_FORMAT_R32_SFLOAT, {8, 32}, false, 16);
        auto &encoded = tensor(test.format, {8, 32}, true, 96);
        auto &decoded = tensor(VK_FORMAT_R32_SFLOAT, {8, 32}, false, 32);
        for (size_t lane = 0; lane < 32; ++lane) {
            input.element<float>(0, lane) = 1.0f;
            input.element<float>(0, 64 + lane) = lane % 2 ? -1.0f : 1.0f;
            input.element<float>(0, 160 + lane) = test.threshold;
            input.element<float>(0, 192 + lane) = std::numeric_limits<float>::denorm_min();
            input.element<float>(0, 224 + lane) = std::ldexp(1.0f, -127);
        }
        input.element<float>(0, 96) = std::numeric_limits<float>::quiet_NaN();
        input.element<float>(0, 128) = std::numeric_limits<float>::infinity();
        for (const bool inputScaled : {false, true}) {
            const std::array bindings{inputScaled ? &encoded : &input, inputScaled ? &decoded : &encoded};
            ASSERT_NO_FATAL_FAILURE(
                runGraph(bindings, castGraphSource(VK_FORMAT_R32_SFLOAT, test.format, inputScaled, 8, 32)));
        }
        EXPECT_EQ(encoded.element<uint8_t>(1, 0), test.unitScale);
        EXPECT_EQ(encoded.element<uint8_t>(1, 1), 0);
        EXPECT_EQ(encoded.element<uint8_t>(1, 2), test.unitScale);
        EXPECT_EQ(encoded.element<uint8_t>(1, 3), 255);
        EXPECT_EQ(encoded.element<uint8_t>(1, 4), 255);
        EXPECT_EQ(encoded.element<uint8_t>(1, 5), test.format == e4m3 ? 127 : 128);
        EXPECT_EQ(encoded.element<uint8_t>(1, 6), 0);
        EXPECT_EQ(encoded.element<uint8_t>(1, 7), 0);
        for (size_t lane = 0; lane < 32; ++lane) {
            EXPECT_EQ(decoded.element<float>(0, lane), 1.0f);
            EXPECT_EQ(decoded.element<float>(0, 32 + lane), 0.0f);
            EXPECT_EQ(decoded.element<float>(0, 64 + lane), lane % 2 ? -1.0f : 1.0f);
            EXPECT_TRUE(std::isnan(decoded.element<float>(0, 96 + lane)));
            EXPECT_TRUE(std::isnan(decoded.element<float>(0, 128 + lane)));
            EXPECT_EQ(decoded.element<float>(0, 160 + lane), test.roundedThreshold);
            EXPECT_EQ(decoded.element<float>(0, 192 + lane), 0.0f);
            // TOSA permits FP32 subnormal results to be flushed to zero.
            const auto subnormal = decoded.element<float>(0, 224 + lane);
            EXPECT_TRUE(subnormal == std::ldexp(1.0f, -127) || subnormal == 0.0f) << subnormal;
        }
        operands.clear();
    }
}

struct CastFormatCase {
    VkFormat ordinary;
    VkFormat mx;
    bool inputScaled;
};

class MxCastGraphs : public MxGraphs, public testing::WithParamInterface<CastFormatCase> {};

TEST_P(MxCastGraphs, ConvertsIndependentBlocksAndPreservesPadding) {
    const auto test = GetParam();
    // Four blocks with maxima 0.5, 1, 2 and 4, including two blocks in each row.
    // Use exact bit patterns for both operands so neither direction relies on
    // a round trip or a production codec to supply its expected result.
    auto &ordinary = tensor(test.ordinary, {2, 64}, false, 16);
    auto &scaled = tensor(test.mx, {2, 64}, true, 96);
    struct MxEncoding {
        uint8_t unitScale;
        uint8_t maximum;
        uint8_t half;
        unsigned width;
    };
    const std::map<VkFormat, MxEncoding> encodings{
        {fp4, {125, 6, 4, 4}}, // At scale 2^-2, 1 and 0.5 encode as 4 and 2.
        {fp6e2, {125, 24, 16, 6}},    {fp6e3, {123, 28, 24, 6}},  {e4m3, {119, 0x78, 0x70, 8}},
        {e5m2, {112, 0x78, 0x74, 8}}, {mxint8, {127, 64, 32, 8}},
    };
    const auto encoding = encodings.at(test.mx);
    const unsigned fractionBits = test.ordinary == VK_FORMAT_R32_SFLOAT                           ? 23u
                                  : test.ordinary == VK_FORMAT_R16_SFLOAT                         ? 10u
                                  : test.ordinary == VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM ? 7u
                                  : test.ordinary == e4m3                                         ? 3u
                                                                                                  : 2u;
    const auto ordinaryBytes = utils::getFormatStorageBlock(test.ordinary).byteSize;
    const size_t payloadBytes = 64 * encoding.width / 8;
    constexpr uint8_t sentinel = 0xa5;
    // Include the first row's padding, but do not assume trailing allocation padding.
    std::vector<uint8_t> ordinaryExpected(size_t(ordinary.strides[0][0]) + 64 * ordinaryBytes, sentinel);
    std::vector<uint8_t> valuesExpected(size_t(scaled.strides[0][0]) + payloadBytes, sentinel);
    std::vector<uint8_t> scalesExpected(size_t(scaled.strides[1][0]) + 2, sentinel);
    for (size_t row = 0; row < 2; ++row) {
        std::fill_n(valuesExpected.data() + row * size_t(scaled.strides[0][0]), payloadBytes, uint8_t(0));
        for (size_t block = 0; block < 2; ++block) {
            const int power = int(row * 2 + block) - 1;
            scalesExpected[row * size_t(scaled.strides[1][0]) + block] = uint8_t(int(encoding.unitScale) + power);
            for (size_t lane = 0; lane < 32; ++lane) {
                // Repeat +maximum, -maximum, +half, -half, +zero.
                const size_t pattern = lane % 5;
                const bool negative = pattern == 1 || pattern == 3;
                uint32_t ordinaryBits = 0;
                uint32_t mxBits = 0;
                if (pattern != 4) {
                    const int valuePower = power - (pattern >= 2 ? 1 : 0);
                    ordinaryBits = uint32_t(int64_t(floatFormats.at(test.ordinary).oneBits) +
                                            int64_t(valuePower) * (int64_t(1) << fractionBits));
                    ordinaryBits |= uint32_t(negative) << (ordinaryBytes * 8 - 1);
                    mxBits = pattern >= 2 ? encoding.half : encoding.maximum;
                    if (negative) {
                        mxBits = test.mx == mxint8 ? (256u - mxBits) : mxBits | (1u << (encoding.width - 1));
                    }
                }
                const size_t element = block * 32 + lane;
                std::memcpy(ordinaryExpected.data() + row * size_t(ordinary.strides[0][0]) + element * ordinaryBytes,
                            &ordinaryBits, ordinaryBytes);
                // Construct the reference payload bit by bit, independently of the shader's byte accumulator.
                for (unsigned bit = 0; bit < encoding.width; ++bit) {
                    const size_t position = element * encoding.width + bit;
                    valuesExpected[row * size_t(scaled.strides[0][0]) + position / 8] |=
                        uint8_t(((mxBits >> bit) & 1u) << (position % 8));
                }
            }
        }
    }
    if (test.inputScaled) {
        std::memcpy(scaled.mapped[0], valuesExpected.data(), valuesExpected.size());
        std::memcpy(scaled.mapped[1], scalesExpected.data(), scalesExpected.size());
        std::memset(ordinary.mapped[0], sentinel, ordinaryExpected.size());
    } else {
        std::memcpy(ordinary.mapped[0], ordinaryExpected.data(), ordinaryExpected.size());
        std::memset(scaled.mapped[0], sentinel, valuesExpected.size());
        std::memset(scaled.mapped[1], sentinel, scalesExpected.size());
    }
    const std::array bindings{test.inputScaled ? &scaled : &ordinary, test.inputScaled ? &ordinary : &scaled};
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, castGraphSource(test.ordinary, test.mx, test.inputScaled, 2, 64)));
    // Also ensure the source and padding bytes were preserved.
    const auto expectBytes = [](const void *mapped, const std::vector<uint8_t> &expected) {
        const auto *actual = static_cast<const uint8_t *>(mapped);
        EXPECT_EQ(std::vector<uint8_t>(actual, actual + expected.size()), expected);
    };
    expectBytes(ordinary.mapped[0], ordinaryExpected);
    expectBytes(scaled.mapped[0], valuesExpected);
    expectBytes(scaled.mapped[1], scalesExpected);
}

INSTANTIATE_TEST_SUITE_P(Formats, MxCastGraphs, testing::ValuesIn([] {
                             std::vector<CastFormatCase> cases;
                             for (const auto ordinary :
                                  {VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM,
                                   VK_FORMAT_R32_SFLOAT, e4m3, e5m2}) {
                                 for (const auto mx : {fp4, fp6e2, fp6e3, e4m3, e5m2, mxint8}) {
                                     for (const bool inputScaled : {false, true}) {
                                         cases.push_back({ordinary, mx, inputScaled});
                                     }
                                 }
                             }
                             return cases;
                         }()),
                         [](const testing::TestParamInfo<CastFormatCase> &info) {
                             return std::string(floatFormats.at(info.param.ordinary).spirvType + 1) + "_" +
                                    (info.param.inputScaled ? "From_" : "To_") +
                                    (floatFormats.at(info.param.mx).spirvType + 1);
                         });

TEST_F(MxGraphs, Conv2DAccumulatorRounding) {
    // Exercise per-add rounding with a large first product followed by 31 ones.
    struct Case {
        VkFormat format;
        uint32_t reducedAcc;
        uint8_t firstWeightE5M2;
        float reducedSum;
        float fp32SumAtOutputPrecision;
    };
    const Case cases[] = {{VK_FORMAT_R16_SFLOAT, 2, 0x68, 2048, 2080},
                          {VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM, 5, 0x5c, 256, 288}};
    for (const auto &test : cases) {
        auto &input = ones(test.format, {1, 1, 1, 32});
        auto &bias = tensor(test.format, {1});
        auto &output = tensor(test.format, {1, 1, 1, 1});
        for (const auto &scales : {std::vector<uint8_t>{}, std::vector<uint8_t>{127}}) {
            auto &weight = ones(e5m2, {1, 1, 1, 32}, scales);
            weight.element<uint8_t>(0, 0) = test.firstWeightE5M2;
            const Bindings bindings{&input, &weight, &bias, &output};
            for (const auto acc : {test.reducedAcc, 3u}) {
                SCOPED_TRACE(testing::Message() << "format " << test.format << ", accumulator " << acc
                                                << ", scaled weight " << !scales.empty());
                ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings, acc)));
                EXPECT_EQ(utils::decodeReducedFloat(output.element<uint16_t>(0, 0), test.format),
                          acc == test.reducedAcc ? test.reducedSum : test.fp32SumAtOutputPrecision);
            }
        }
    }
}

TEST_F(MxGraphs, Conv2DUnscaledBfloat16ProductRounding) {
    constexpr VkFormat bf16 = VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM;
    auto &input = ones(bf16, {1, 1, 1, 2});
    auto &weight = tensor(e5m2, {1, 1, 1, 2});
    auto &bias = tensor(bf16, {1});
    auto &output = tensor(bf16, {1, 1, 1, 1});
    input.element<uint16_t>(0, 1) = 0x3f81; // 1 + 1/128
    weight.element<uint8_t>(0, 0) = 0xbe;   // -1.5
    weight.element<uint8_t>(0, 1) = 0x3e;   // +1.5
    const Bindings bindings{&input, &weight, &bias, &output};

    // The second product is 1.5 + 3/256. BF16 rounds it to 1.5 + 4/256 before cancellation.
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings, 5)));
    EXPECT_EQ(utils::decodeReducedFloat(output.element<uint16_t>(0, 0), bf16), 4.0f / 256);
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings, 3)));
    EXPECT_EQ(utils::decodeReducedFloat(output.element<uint16_t>(0, 0), bf16), 3.0f / 256);
}

TEST_F(MxGraphs, Conv2DMultipliesScaledOperandsBeforeFp16Rounding) {
    constexpr VkFormat fp16 = VK_FORMAT_R16_SFLOAT;
    for (const auto format : {fp4, fp6e2, fp6e3}) {
        SCOPED_TRACE(floatFormats.at(format).spirvType);
        // Each product is 2^16 * 2^-14 = 4. Only the scaled operand exceeds FP16 range.
        auto &large = ones(format, {1, 1, 1, 32}, {143});
        auto &small = tensor(fp16, {1, 1, 1, 32});
        std::fill_n(&small.element<uint16_t>(0, 0), 32, 0x0400u);
        auto &bias = tensor(fp16, {1});
        auto &output = tensor(fp16, {1, 1, 1, 1});
        for (const auto &bindings :
             {Bindings{&large, &small, &bias, &output}, Bindings{&small, &large, &bias, &output}}) {
            SCOPED_TRACE(bindings[0] == &large ? "scaled input" : "scaled weight");
            output.element<uint16_t>(0, 0) = 0;
            ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings, 2)));
            EXPECT_EQ(utils::decodeReducedFloat(output.element<uint16_t>(0, 0), fp16), 128.0f);
        }
        operands.clear();
    }
}

TEST_F(MxGraphs, Conv2DGeometryAndTiling) {
    // Each batch has its own scale. Both planes and the output have padded outer strides.
    const size_t blocksPerBatch = 19 * 19 * 2;
    std::vector<uint8_t> scales(blocksPerBatch, 127);
    scales.resize(2 * blocksPerBatch, 128);
    auto &input = ones(e4m3, {2, 19, 19, 64}, scales, 32);
    auto &weight = ones(e5m2, {9, 3, 3, 64}, std::vector<uint8_t>(9 * 3 * 3 * 2, 127), 64);
    for (const int64_t biasChannels : {1, 9}) {
        auto &bias = tensor(VK_FORMAT_R32_SFLOAT, {biasChannels});
        for (int64_t c = 0; c < biasChannels; ++c) {
            bias.element<float>(0, size_t(c)) = float(c + 1);
        }
        auto &output = tensor(VK_FORMAT_R32_SFLOAT, {2, 9, 9, 9}, false, 16);
        const Bindings bindings{&input, &weight, &bias, &output};
        ASSERT_NO_FATAL_FAILURE(runGraph(bindings, graphSource(bindings, 3, 1, 2, 2)));
        for (size_t n = 0; n < 2; ++n) {
            for (size_t y = 0; y < 9; ++y) {
                for (size_t x = 0; x < 9; ++x) {
                    const size_t height = y == 0 || y == 8 ? 2 : 3;
                    const size_t width = x == 0 || x == 8 ? 2 : 3;
                    const float sum = float(height * width * 64 * (n + 1));
                    for (size_t c = 0; c < 9; ++c) {
                        const size_t index = ((n * 9 + y) * 9 + x) * 9 + c;
                        ASSERT_EQ(output.element<float>(0, index), sum + float(biasChannels == 1 ? 1 : c + 1))
                            << "index " << index << ", bias channels " << biasChannels;
                    }
                }
            }
        }
    }
}

TEST_F(MxGraphs, Conv2DRejectsMismatchedMetadataAndZeroPoints) {
    auto &input = ones(e4m3, {1, 1, 1, 64}, {127, 128});
    auto &weight = ones(e5m2, {1, 1, 1, 64}, {128, 127});
    auto &bias = tensor(VK_FORMAT_R32_SFLOAT, {1});
    auto &output = tensor(VK_FORMAT_R32_SFLOAT, {1, 1, 1, 1});
    const Bindings bindings{&input, &weight, &bias, &output};
    const auto original = graphSource(bindings);
    const std::array<std::pair<std::string, std::string>, 9> edits{{
        {"%u32val = OpConstant %u32 32", "%u32val = OpConstant %u32 16"},
        {"%mx_e4 = OpTypeTensorScaledBlockARM %e4 %e8", "%mx_e4 = OpTypeTensorScaledBlockARM %e5 %e8"},
        {"%mx_e4 = OpTypeTensorScaledBlockARM %e4 %e8", "%mx_e4 = OpTypeTensorScaledBlockARM %e4 %e4"},
        {"%zp0 = OpConstantNull %zp_type0", "%half = OpConstant %f32 0.5\n%zp0 = OpConstantComposite %zp_type0 %half"},
        {"%zp1 = OpConstantNull %zp_type0", "%half = OpConstant %f32 0.5\n%zp1 = OpConstantComposite %zp_type0 %half"},
        {"%zp0 = OpConstantNull %zp_type0",
         "%wrong = OpTypeTensorARM %e4 %u1 %one_shape\n%zp0 = OpConstantNull %wrong"},
        {"%zp1 = OpConstantNull %zp_type0",
         "%wrong = OpTypeTensorARM %e5 %u1 %one_shape\n%zp1 = OpConstantNull %wrong"},
        {"%type0 = OpTypeTensorARM %mx_e4", "%type0 = OpTypeTensorARM %e4"},
        {"%dim0_3 = OpConstant %u32 64", "%dim0_3 = OpConstant %u32 32"},
    }};
    for (const auto &[from, to] : edits) {
        ASSERT_NO_FATAL_FAILURE(expectGraphEditRejected(bindings, original, from, to));
    }
    runGraph(bindings, graphSource(bindings, 2), VK_ERROR_UNKNOWN);
    // The resource description must contain dimensions for the scale plane.
    input.planes[1].dimensionCount = 0;
    runGraph(bindings, original, VK_ERROR_UNKNOWN);
}

class MxLayoutGraphs : public MxGraphs, public testing::WithParamInterface<VkFormat> {
  protected:
    static void expectBlockEqual(const Operand &output, size_t outputBlock, const Operand &input, size_t inputBlock) {
        SCOPED_TRACE(testing::Message() << "output block " << outputBlock << ", input block " << inputBlock);
        ASSERT_EQ(output.format, input.format);
        const auto storage = utils::getFormatStorageBlock(input.format);
        const size_t blockBytes = 32 / storage.elementCount * storage.byteSize;
        for (size_t byte = 0; byte < blockBytes; ++byte) {
            EXPECT_EQ(output.valueBlock(outputBlock)[byte], input.valueBlock(inputBlock)[byte])
                << "value byte " << byte;
        }
        EXPECT_EQ(output.element<uint8_t>(1, outputBlock), input.element<uint8_t>(1, inputBlock)) << "scale";
    }

    template <size_t N> static std::string layoutGraphDeclarations(const std::array<Operand *, N> &bindings) {
        const auto format = GetParam();
        std::ostringstream source;
        source << R"(
OpCapability Shader
OpCapability GraphARM
OpCapability TensorsARM
OpCapability TensorsBlockScaledARM
OpCapability Float4EXT
OpCapability Float6EXT
OpCapability Float8EXT
OpCapability Float8UnsignedE8M0EXT
OpCapability MXInt8EXT
OpExtension "SPV_ARM_graph"
OpExtension "SPV_ARM_tensors"
OpExtension "SPV_ARM_tensors_block_scaled"
OpExtension "SPV_EXT_float8"
OpExtension "SPV_EXT_ocp_microscaling_types"
%tosa = OpExtInstImport "TOSA.1x.1"
%legacy = OpExtInstImport "TOSA.001000.1"
OpMemoryModel Logical GLSL450
OpName %mx_value "scaled element"
)";
        for (size_t i = 0; i < bindings.size(); ++i) {
            source << "OpDecorate %var" << i << " DescriptorSet 0\nOpDecorate %var" << i << " Binding " << i << '\n';
        }
        source << R"(
%u32 = OpTypeInt 32 0
%u0 = OpConstant %u32 0
%u1 = OpConstant %u32 1
%u2 = OpConstant %u32 2
%u3 = OpConstant %u32 3
%u4 = OpConstant %u32 4
%u32val = OpConstant %u32 32
%fp4 = OpTypeFloat 4 Float4E2M1EXT
%fp6e2 = OpTypeFloat 6 Float6E2M3EXT
%fp6e3 = OpTypeFloat 6 Float6E3M2EXT
%e4 = OpTypeFloat 8 Float8E4M3EXT
%e5 = OpTypeFloat 8 Float8E5M2EXT
%e8 = OpTypeFloat 8 Float8UnsignedE8M0EXT
%i8 = OpTypeFloat 8 MXInt8EXT
%array1 = OpTypeArray %u32 %u1
%array2 = OpTypeArray %u32 %u2
%array3 = OpTypeArray %u32 %u3
%array4 = OpTypeArray %u32 %u4
%block = OpConstantComposite %array1 %u32val
)";
        source << "%mx_value = OpTypeTensorScaledBlockARM " << floatFormats.at(format).spirvType << " %e8 %block\n";
        source << "%mx_other = OpTypeTensorScaledBlockARM " << (format == e4m3 ? "%e5" : "%e4") << " %e8 %block\n";
        for (size_t i = 0; i < bindings.size(); ++i) {
            const auto &operand = *bindings[i];
            const auto *elementType = operand.format == format ? "%mx_value" : "%mx_other";
            writeTensorDeclaration(source, operand, i, elementType);
        }
        return source.str();
    }

    static std::string reshapeGraphSource(const std::array<Operand *, 2> &bindings) {
        const auto rank = bindings[1]->dimensions[0].size();
        std::ostringstream source;
        source << layoutGraphDeclarations(bindings) << "%shape_shape = OpConstantComposite %array1 %u" << rank << '\n'
               << "%shape_type = OpTypeTensorARM %u32 %u1 %shape_shape\n"
               << "%shape = OpConstantComposite %shape_type";
        for (size_t axis = 0; axis < rank; ++axis) {
            source << " %dim1_" << axis;
        }
        source << R"(
%graph_type = OpTypeGraphARM 1 %type0 %type1
OpGraphEntryPointARM %graph "main" %var0 %var1
%graph = OpGraphARM %graph_type
%input = OpGraphInputARM %type0 %u0
%result = OpExtInst %type1 %tosa RESHAPE %input %shape
OpGraphSetOutputARM %result %u0
OpGraphEndARM
)";
        return source.str();
    }

    static constexpr const char *concatGraphEntry = R"(
%graph_type = OpTypeGraphARM 3 %type0 %type1 %type2 %type3
OpGraphEntryPointARM %graph "main" %var0 %var1 %var2 %var3
%graph = OpGraphARM %graph_type
%head = OpGraphInputARM %type0 %u0
%tail = OpGraphInputARM %type1 %u1
%right = OpGraphInputARM %type2 %u2
%left = OpExtInst %type2 %tosa CONCAT %u0 %head %tail
)";

    static std::string concatGraphSource(const Bindings &bindings) {
        return layoutGraphDeclarations(bindings) + concatGraphEntry + R"(
%joined = OpExtInst %type3 %tosa CONCAT %u1 %left %right
OpGraphSetOutputARM %joined %u0
OpGraphEndARM
)";
    }
};

TEST_P(MxLayoutGraphs, ReshapePreservesValuesAndScalesAcrossRanks) {
    const auto format = GetParam();
    const auto storage = utils::getFormatStorageBlock(format);
    const size_t blockBytes = 32 / storage.elementCount * storage.byteSize;
    auto &input = tensor(format, {8, 32}, true, static_cast<int64_t>(blockBytes));
    auto &output = tensor(format, {2, 2, 64}, true, static_cast<int64_t>(2 * blockBytes));
    constexpr std::array<uint8_t, 8> scales{120, 126, 128, 134, 0, 255, 127, 129};
    const size_t valueBytes = scales.size() * blockBytes;
    for (size_t i = 0; i < valueBytes; ++i) {
        input.valueBlock(i / blockBytes)[i % blockBytes] = static_cast<uint8_t>(i + 1);
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        input.element<uint8_t>(1, i) = scales[i];
    }

    const std::array bindings{&input, &output};
    const auto source = reshapeGraphSource(bindings);
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, source));

    for (size_t i = 0; i < valueBytes; ++i) {
        EXPECT_EQ(output.valueBlock(i / blockBytes)[i % blockBytes], static_cast<uint8_t>(i + 1)) << "value byte " << i;
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        EXPECT_EQ(output.element<uint8_t>(1, i), scales[i]) << "scale index " << i;
    }

    expectGraphEditRejected(bindings, source, "%tosa RESHAPE", "%legacy RESHAPE", "require TOSA.1x.1");
}

TEST_P(MxLayoutGraphs, BlockScaledConcat) {
    const auto format = GetParam();
    constexpr size_t headRows = 2;
    constexpr size_t rows = 3;
    constexpr size_t blockSize = 32;
    const auto storage = utils::getFormatStorageBlock(format);
    const size_t blockBytes = blockSize / storage.elementCount * storage.byteSize;
    auto &head = tensor(format, {headRows, blockSize}, true, static_cast<int64_t>(blockBytes));
    auto &tail = tensor(format, {rows - headRows, blockSize}, true);
    auto &right = tensor(format, {rows, blockSize}, true);
    auto &output = tensor(format, {rows, 2 * blockSize}, true, static_cast<int64_t>(2 * blockBytes));
    uint8_t value = 1;
    uint8_t scale = 120;
    for (const auto *input : {&head, &tail, &right}) {
        const auto inputRows = size_t(input->dimensions[0][0]);
        for (size_t i = 0; i < inputRows; ++i) {
            std::generate_n(input->valueBlock(i), blockBytes, [&] { return value++; });
            input->element<uint8_t>(1, i) = scale++;
        }
    }

    const Bindings bindings{&head, &tail, &right, &output};
    const auto source = concatGraphSource(bindings);
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, source));
    for (size_t row = 0; row < rows; ++row) {
        SCOPED_TRACE(row);
        const auto &left = row < headRows ? head : tail;
        const auto leftRow = row < headRows ? row : row - headRows;
        expectBlockEqual(output, 2 * row, left, leftRow);
        expectBlockEqual(output, 2 * row + 1, right, row);
    }

    const struct {
        const char *from;
        const char *to;
        const char *diagnostic;
    } invalid[] = {
        {"CONCAT %u1 %left %right", "CONCAT %u1", "at least one input"},
        {"CONCAT %u1", "CONCAT %u2", "valid axis"},
    };
    for (const auto &edit : invalid) {
        ASSERT_NO_FATAL_FAILURE(expectGraphEditRejected(bindings, source, edit.from, edit.to, edit.diagnostic));
    }
    auto &mismatchedRight = tensor(format == e4m3 ? e5m2 : e4m3, {rows, blockSize}, true);
    const Bindings mismatched{&head, &tail, &mismatchedRight, &output};
    runGraph(mismatched, concatGraphSource(mismatched), VK_ERROR_UNKNOWN, "matching scaled");
}

TEST_P(MxLayoutGraphs, BlockScaledReshape) {
    const auto format = GetParam();
    constexpr size_t blockSize = 32;
    constexpr size_t blockCount = 8;
    const auto storage = utils::getFormatStorageBlock(format);
    const size_t blockBytes = blockSize / storage.elementCount * storage.byteSize;
    const size_t valueBytes = blockCount * blockBytes;
    constexpr std::array<uint8_t, blockCount> scales{120, 126, 128, 134, 124, 132, 122, 130};
    auto &input = tensor(format, {2, 1, 2, 2 * blockSize}, true, static_cast<int64_t>(blockBytes));
    auto &output = tensor(format, {blockCount, blockSize}, true, static_cast<int64_t>(blockBytes));
    for (size_t i = 0; i < valueBytes; ++i) {
        input.valueBlock(i / blockBytes)[i % blockBytes] = static_cast<uint8_t>(i);
        output.valueBlock(i / blockBytes)[i % blockBytes] = static_cast<uint8_t>(valueBytes - 1 - i);
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        input.element<uint8_t>(1, i) = scales[i];
    }

    const std::array bindings{&input, &output};
    const auto source = reshapeGraphSource(bindings);
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, source));
    for (size_t i = 0; i < valueBytes; ++i) {
        EXPECT_EQ(output.valueBlock(i / blockBytes)[i % blockBytes], static_cast<uint8_t>(i)) << "value byte " << i;
    }
    for (size_t i = 0; i < scales.size(); ++i) {
        EXPECT_EQ(output.element<uint8_t>(1, i), scales[i]) << "scale index " << i;
    }
}

TEST_P(MxLayoutGraphs, ResizeCopiesNearestValuesAndScales) {
    const auto format = GetParam();
    constexpr size_t inputHeight = 2;
    constexpr size_t inputWidth = 3;
    constexpr size_t channels = 64;
    constexpr size_t blocksPerPixel = channels / 32;
    constexpr uint8_t firstScale = 120;
    // Scale {2, 1, 3, 2}, offset {-1, 1} and border {1, 1} exercise ties and edge clamping.
    constexpr std::array<size_t, 5> sourceRows{0, 0, 1, 1, 1};
    constexpr std::array<size_t, 4> sourceColumns{0, 1, 2, 2};
    const auto storage = utils::getFormatStorageBlock(format);
    const size_t blockBytes = 32 / storage.elementCount * storage.byteSize;
    auto &input = tensor(format, {1, inputHeight, inputWidth, channels}, true, static_cast<int64_t>(blockBytes));
    auto &output = tensor(format, {1, sourceRows.size(), sourceColumns.size(), channels}, true,
                          static_cast<int64_t>(2 * blockBytes));
    for (size_t block = 0; block < inputHeight * inputWidth * blocksPerPixel; ++block) {
        for (size_t byte = 0; byte < blockBytes; ++byte) {
            input.valueBlock(block)[byte] = static_cast<uint8_t>(1 + block * blockBytes + byte);
        }
        input.element<uint8_t>(1, block) = static_cast<uint8_t>(firstScale + block);
    }

    const std::array bindings{&input, &output};
    const std::string source = layoutGraphDeclarations(bindings) + R"(
%i32 = OpTypeInt 32 1
%i_minus1 = OpConstant %i32 -1
%i1 = OpConstant %i32 1
%i2 = OpConstant %i32 2
%i3 = OpConstant %i32 3
%scale_shape = OpConstantComposite %array1 %u4
%offset_shape = OpConstantComposite %array1 %u2
%scale_type = OpTypeTensorARM %i32 %u1 %scale_shape
%offset_type = OpTypeTensorARM %i32 %u1 %offset_shape
%scale = OpConstantComposite %scale_type %i2 %i1 %i3 %i2
%offset = OpConstantComposite %offset_type %i_minus1 %i1
%border = OpConstantComposite %offset_type %i1 %i1
%graph_type = OpTypeGraphARM 1 %type0 %type1
OpGraphEntryPointARM %graph "main" %var0 %var1
%graph = OpGraphARM %graph_type
%input = OpGraphInputARM %type0 %u0
%result = OpExtInst %type1 %tosa RESIZE %u1 %input %scale %offset %border
OpGraphSetOutputARM %result %u0
OpGraphEndARM
)";
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, source));

    for (size_t y = 0; y < sourceRows.size(); ++y) {
        for (size_t x = 0; x < sourceColumns.size(); ++x) {
            SCOPED_TRACE(testing::Message() << "output pixel (" << y << ", " << x << ")");
            const auto inputPixel = sourceRows[y] * inputWidth + sourceColumns[x];
            const auto outputPixel = y * sourceColumns.size() + x;
            for (size_t block = 0; block < blocksPerPixel; ++block) {
                const auto src = inputPixel * blocksPerPixel + block;
                const auto dst = outputPixel * blocksPerPixel + block;
                expectBlockEqual(output, dst, input, src);
            }
        }
    }

    expectGraphEditRejected(bindings, source, "RESIZE %u1", "RESIZE %u2", "RESIZE requires nearest mode");
}

class MxByteLayoutGraphs : public MxLayoutGraphs {
  protected:
    static std::string layoutChainSource(const Bindings &bindings, uint32_t scaleNumerator, uint32_t scaleDenominator) {
        std::ostringstream source;
        source << layoutGraphDeclarations(bindings) << "%reshape_channels = OpConstant %u32 "
               << bindings.back()->dimensions[0].back() << '\n'
               << "%num = OpConstant %u32 " << scaleNumerator << '\n'
               << "%den = OpConstant %u32 " << scaleDenominator << '\n';
        source << R"(
%two_shape = OpConstantComposite %array1 %u2
%four_shape = OpConstantComposite %array1 %u4
%u32x4_type = OpTypeTensorARM %u32 %u1 %four_shape
%u32x2_type = OpTypeTensorARM %u32 %u1 %two_shape
%joined_shape = OpConstantComposite %array2 %dim2_0 %dim3_3
%reshaped_shape = OpConstantComposite %array4 %u1 %u1 %dim2_0 %reshape_channels
%joined_type = OpTypeTensorARM %mx_value %u2 %joined_shape
%reshaped_type = OpTypeTensorARM %mx_value %u4 %reshaped_shape
%shape = OpConstantComposite %u32x4_type %u1 %u1 %dim2_0 %reshape_channels
%scale = OpConstantComposite %u32x4_type %u1 %u1 %num %den
%zero = OpConstantNull %u32x2_type
)" << concatGraphEntry
               << R"(
%joined = OpExtInst %joined_type %tosa CONCAT %u1 %left %right
%reshaped = OpExtInst %reshaped_type %tosa RESHAPE %joined %shape
%result = OpExtInst %type3 %tosa RESIZE %u1 %reshaped %scale %zero %zero
OpGraphSetOutputARM %result %u0
OpGraphEndARM
)";
        return source.str();
    }
};

TEST_P(MxByteLayoutGraphs, BlockScaledLayoutChain) {
    const auto format = GetParam();
    constexpr size_t blockSize = 32;
    constexpr size_t blocksPerPixel = 2;
    constexpr size_t channels = blocksPerPixel * blockSize;
    constexpr uint32_t scaleNumerator = 2048;
    constexpr uint32_t scaleDenominator = 2047;
    // Use five complete scale intervals between the first and last pixel.
    constexpr size_t resizeIntervals = 5;
    constexpr size_t inputWidth = resizeIntervals * scaleDenominator + 1;
    constexpr size_t outputWidth = resizeIntervals * scaleNumerator + 1;
    constexpr size_t halfPixelTie = 9216;
    constexpr size_t lastHeadRow = 9212;
    constexpr size_t headWidth = lastHeadRow + 1;
    auto &head = tensor(format, {headWidth, blockSize}, true, blockSize);
    auto &tail = tensor(format, {inputWidth - headWidth, blockSize}, true);
    auto &right = tensor(format, {inputWidth, blockSize}, true);
    auto &output = tensor(format, {1, 1, outputWidth, channels}, true);
    const Bindings bindings{&head, &tail, &right, &output};
    const auto source = layoutChainSource(bindings, scaleNumerator, scaleDenominator);

    // Give every sampled channel a distinct raw byte and every block its own scale.
    uint8_t value = 1;
    uint8_t scale = 120;
    const auto fillBlock = [&](Operand &operand, size_t row) {
        for (size_t channel = 0; channel < blockSize; ++channel) {
            operand.element<uint8_t>(0, row * blockSize + channel) = value++;
        }
        operand.element<uint8_t>(1, row) = scale++;
    };
    fillBlock(head, 0);
    fillBlock(right, 0);
    fillBlock(head, lastHeadRow);
    fillBlock(right, lastHeadRow);
    fillBlock(tail, 0);
    fillBlock(right, headWidth);
    ASSERT_NO_FATAL_FAILURE(runGraph(bindings, source));
    const auto checkPixel = [&](size_t x, size_t inputRow) {
        SCOPED_TRACE(testing::Message() << "output pixel " << x << ", input row " << inputRow);
        const bool inHead = inputRow < headWidth;
        const auto &left = inHead ? head : tail;
        const auto leftRow = inHead ? inputRow : inputRow - headWidth;
        expectBlockEqual(output, x * blocksPerPixel, left, leftRow);
        expectBlockEqual(output, x * blocksPerPixel + 1, right, inputRow);
    };
    checkPixel(0, 0);
    // The tie and next pixel select the last head row. At the next pixel, FP32 would round into tail.
    checkPixel(halfPixelTie, lastHeadRow);
    checkPixel(halfPixelTie + 1, lastHeadRow);
    checkPixel(halfPixelTie + 2, headWidth);

    // Four channels leave a partial block in the intermediate RESHAPE descriptor.
    expectGraphEditRejected(bindings, source, "%reshape_channels = OpConstant %u32 " + std::to_string(channels),
                            "%reshape_channels = OpConstant %u32 4", "plane dimensions");
}

const auto layoutFormatName = [](const testing::TestParamInfo<VkFormat> &info) {
    return info.param == mxint8 ? "MxInt8" : info.param == e4m3 ? "E4M3" : "E5M2";
};
INSTANTIATE_TEST_SUITE_P(Formats, MxLayoutGraphs, testing::Values(e4m3, e5m2, mxint8), layoutFormatName);
INSTANTIATE_TEST_SUITE_P(ByteFormats, MxByteLayoutGraphs, testing::Values(e4m3, e5m2, mxint8), layoutFormatName);

INSTANTIATE_TEST_SUITE_P(PackedFormats, MxLayoutGraphs, testing::Values(fp4, fp6e2, fp6e3),
                         [](const testing::TestParamInfo<VkFormat> &info) {
                             return std::string(floatFormats.at(info.param).spirvType).substr(1);
                         });

#endif // VMEL_ENABLE_TOSA_1X && defined(VK_ARM_tensors2)

} // namespace
} // namespace mlsdk::el::tests
