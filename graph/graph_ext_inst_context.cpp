/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

/*******************************************************************************
 * Includes
 *******************************************************************************/

#include "graph_ext_inst_context.hpp"
#include "graph_log.hpp"

#include "mlel/utils.hpp"

#include <algorithm>
#include <limits>

using namespace mlsdk::el::log;
using namespace mlsdk::el::compute;

namespace {

template <typename T, spv::FPEncoding encoding> bool isFloatEncoding(const spvtools::opt::analysis::Float *f) {
    return f && f->width() == (8 * sizeof(T)) && f->encoding() == encoding;
}

bool isBFloat16(const spvtools::opt::analysis::Float *type) {
    return isFloatEncoding<uint16_t, spv::FPEncoding::BFloat16KHR>(type);
}

bool isFloat8E5M2(const spvtools::opt::analysis::Float *type) {
    return isFloatEncoding<uint8_t, spv::FPEncoding::Float8E5M2EXT>(type);
}

bool isFloat8E4M3(const spvtools::opt::analysis::Float *type) {
    return isFloatEncoding<uint8_t, spv::FPEncoding::Float8E4M3EXT>(type);
}

#ifdef VK_ARM_tensors2
VkFormat getBlockScaledValueFormat(const spvtools::opt::analysis::Type *type) {
    const auto *floatType = type == nullptr ? nullptr : type->AsFloat();
    if (floatType != nullptr) {
        switch (floatType->width()) {
        case 4:
            if (floatType->encoding() == spv::FPEncoding::Float4E2M1EXT) {
                return VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM;
            }
            break;
        case 6:
            if (floatType->encoding() == spv::FPEncoding::Float6E2M3EXT) {
                return VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM;
            }
            if (floatType->encoding() == spv::FPEncoding::Float6E3M2EXT) {
                return VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM;
            }
            break;
        case 8:
            if (isFloat8E4M3(floatType)) {
                return VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM;
            }
            if (isFloat8E5M2(floatType)) {
                return VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM;
            }
            if (floatType->encoding() == spv::FPEncoding::MXInt8EXT) {
                return VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM;
            }
            break;
        default:
            break;
        }
    }
    throw std::runtime_error("Unsupported block-scaled graph value type");
}
#endif

template <typename T, spv::FPEncoding encoding>
void flattenFloatComposite(const spvtools::opt::analysis::CompositeConstant *composite, std::vector<T> &values) {
    const auto &components = composite->GetComponents();
    values.reserve(values.size() + components.size());
    for (const auto &component : components) {
        if (const auto *innerComposite = component->AsCompositeConstant()) {
            flattenFloatComposite<T, encoding>(innerComposite, values);
            continue;
        }

        if (!isFloatEncoding<T, encoding>(component->type()->AsFloat())) {
            throw std::runtime_error("Unsupported float constant encoding in composite constant");
        }
        if (component->AsNullConstant()) {
            values.push_back(T(0));
            continue;
        }
        const auto *floatConstant = component->AsFloatConstant();
        if (floatConstant == nullptr) {
            throw std::runtime_error("Unsupported float constant encoding in composite constant");
        }

        // Raw payload extraction
        values.push_back(T(floatConstant->words()[0]));
    }
}

} // namespace

/*******************************************************************************
 * Graph extended instruction lowering context
 *******************************************************************************/

namespace spvtools::opt {

int8_t GraphExtInstContext::getConstZeroPoint(const Operand &operand, const TensorDescriptor &dataTensor) const {
    const auto expectedFormat = isBlockScaled(dataTensor) ? VK_FORMAT_R32_SFLOAT : dataTensor.getFormat();
    if (mlsdk::el::utils::getFormatInfo(expectedFormat)->isInteger) {
        return getConstVector<int8_t>(operand).at(0);
    }

    const auto id = operand.AsId();
    const auto *constant = findConstant(id);
    const auto *tensor = constant ? constant->type()->AsTensorARM() : nullptr;
    if (!tensor || !tensor->is_shaped() || !tensor->element_type()->AsFloat() ||
        getVkFormat(tensor->element_type()) != expectedFormat ||
        getConstVector<int64_t>(tensor->shape_id()) != std::vector<int64_t>{1}) {
        throw std::invalid_argument("Zero point %" + std::to_string(id) +
                                    " must be a constant [1] tensor of the expected floating format");
    }
    const auto values = getConstVector<double>(operand);
    if (values.size() != 1 || values[0] != 0.0) {
        throw std::invalid_argument("Floating zero point %" + std::to_string(id) + " must be exactly zero");
    }
    return 0;
}

void GraphExtInstContext::handleGraphConstants() {
    for (const auto &instruction : irContext.module()->types_values()) {
        switch (instruction.opcode()) {
        case spv::Op::OpGraphConstantARM: {
            const auto resultId = instruction.result_id();
            const auto constantId = static_cast<uint32_t>(instruction.GetOperand(2).AsLiteralUint64());

            if (tensorMap.find(resultId) == tensorMap.end()) {
                auto tensor = graphPipeline.getConstTensor(constantId);
                checkTensorDescription(*tensor, getTensorType(resultId));
                auto &tensors = tensorMap[resultId];
                tensors[0] = std::move(tensor);
                graphLog(Severity::Info) << '%' << resultId << ": constId=" << constantId << ", tensor=" << tensors[0]
                                         << ", " << *tensors[0] << std::endl;
            }
            break;
        }
        default:
            break;
        }
    }
}

void GraphExtInstContext::handleInputsAndOutputs(const Instruction &opGraphEntryPoint) {
    // OpGraphEntryPointARM <graph id> <name> [inputTensorId:s] [outputTensorId:s]
    const auto *graph = getGraphById(opGraphEntryPoint.GetOperand(0));

    // Input- and output operators
    const auto &inputs = opGraphEntryPoint.begin() + 2;
    const auto &outputs = inputs + uint32_t(graph->inputs().size());

    // Connect OpGraphInputARM result id:s with input tensors listed by OpGraphEntryPointARM
    // OpGraphInputARM <result type> <result id> <input index> [<array index>]
    for (const auto &opGraphInputARM : graph->inputs()) {
        // The result id inside the local graph
        const auto resultId = opGraphInputARM->result_id();

        // External id from the graph entry point
        const auto inputIndex = getConstScalar<int64_t>(opGraphInputARM->GetOperand(2));
        const uint32_t arrayIndex =
            opGraphInputARM->NumOperands() > 3 ? getConstScalar<uint32_t>(opGraphInputARM->GetOperand(3)) : 0;
        auto inputTensor = getTensor(inputs[inputIndex], arrayIndex);
        checkTensorDescription(*inputTensor, getTensorType(resultId));

        // Seed OpGraphInputARM in the local cache before visiting graph ops.
        // Unlike OpVariable and OpGraphConstantARM, graph inputs do not have a GraphPipeline lookup path.
        graphLog(Severity::Info) << '%' << resultId << ": tensor=" << inputTensor << std::endl;
        graphPipeline.makeInput(inputTensor);
        tensorMap[resultId][0] = std::move(inputTensor);
    }

    // Create and connect output tensors
    for (const auto &opGraphSetOutputARM : graph->outputs()) {
        // OpGraphSetOutputARM <value id> <output index id> [<array index id>]

        assert(opGraphSetOutputARM->opcode() == spv::Op::OpGraphSetOutputARM);

        // Tensor that shall be bound to the output
        const auto *instruction = irContext.get_def_use_mgr()->GetDef(opGraphSetOutputARM->GetOperand(0).AsId());

        // The external tensor id from the graph entry point
        const auto outputIndex = getConstScalar<int64_t>(opGraphSetOutputARM->GetOperand(1));
        const uint32_t arrayIndex =
            opGraphSetOutputARM->NumOperands() > 2 ? getConstScalar<uint32_t>(opGraphSetOutputARM->GetOperand(2)) : 0;
        auto outputTensor = getTensor(outputs[outputIndex], arrayIndex);
        if (const auto *type = getTensorType(instruction->type_id())) {
            checkTensorDescription(*outputTensor, type);
        }

        graphPipeline.makeOutput(outputTensor);

        switch (instruction->opcode()) {
        case spv::Op::OpConstantComposite:
        case spv::Op::OpConstantCompositeReplicateEXT:
        case spv::Op::OpGraphInputARM:
        case spv::Op::OpGraphConstantARM: {
            const auto inputTensor = getTensor(*instruction);
            if (isBlockScaled(*outputTensor)) {
                // Use RESHAPE for MXFP passthrough until CAST can copy both value and scale planes.
                graphPipeline.makeReshape(inputTensor, outputTensor, debugName(instruction, "RESHAPE"));
            } else {
                graphPipeline.makeCast(inputTensor, outputTensor, debugName(instruction, "CAST"));
            }
            break;
        }
        case spv::Op::OpCompositeExtract: {
            const auto &compositeId = instruction->GetOperand(2);
            const auto compositeIndex = instruction->GetOperand(3).AsLiteralUint64();

            graphLog(Severity::Info) << '%' << compositeId.AsId() << '[' << compositeIndex
                                     << "]: tensor=" << outputTensor << std::endl;
            tensorMap[compositeId.AsId()][compositeIndex] = std::move(outputTensor);
            break;
        }
        default: {
            graphLog(Severity::Info) << '%' << instruction->result_id() << ": tensor=" << outputTensor << std::endl;
            tensorMap[instruction->result_id()][0] = std::move(outputTensor);
        }
        }
    }
}

const Graph *GraphExtInstContext::getGraphById(const Operand &operand) {
    // OpGraphARM <OpTypeGraphARM id>
    const auto *opGraphARM = irContext.get_def_use_mgr()->GetDef(operand.AsId());
    const auto &graphs = irContext.module()->graphs();
    const auto found =
        std::find_if(graphs.begin(), graphs.end(), [&](auto &graph) { return graph->DefInst() == *opGraphARM; });
    if (found != graphs.end()) {
        return found->get();
    }
    return nullptr;
}

const analysis::TensorARM *GraphExtInstContext::getTensorType(const Operand &operand) const {
    return getTensorType(operand.AsId());
}

const analysis::TensorARM *GraphExtInstContext::getTensorType(uint32_t id) const {
    if (id == 0) {
        throw std::runtime_error("SPIR-V tensor type id is zero");
    }
    const auto *instruction = irContext.get_def_use_mgr()->GetDef(id);
    if (instruction == nullptr) {
        throw std::runtime_error("Missing SPIR-V tensor type or instruction for id: " + std::to_string(id));
    }

    switch (instruction->opcode()) {
    case spv::Op::OpTypeTensorARM:
        break;
    case spv::Op::OpExtInst:
    case spv::Op::OpGraphInputARM:
    case spv::Op::OpGraphConstantARM:
    case spv::Op::OpConstantNull:
    case spv::Op::OpConstantComposite:
    case spv::Op::OpSpecConstantComposite:
    case spv::Op::OpConstantCompositeReplicateEXT:
    case spv::Op::OpSpecConstantCompositeReplicateEXT:
        id = instruction->GetOperand(0).AsId();
        break;
    case spv::Op::OpTypeStruct:
        id = instruction->GetInOperand(0).AsId();
        break;
    default:
        return nullptr;
    }

    const auto *type = irContext.get_type_mgr()->GetType(id);
    const auto *tensorType = type ? type->AsTensorARM() : nullptr;
    if (tensorType == nullptr) {
        throw std::runtime_error("Expected SPIR-V tensor type for id: " + std::to_string(id));
    }

    return tensorType;
}

std::tuple<uint64_t, uint64_t> GraphExtInstContext::getDescriptorSetAndBinding(const Operand &operand) {
    uint64_t descriptorSet = std::numeric_limits<uint64_t>::max();
    uint64_t binding = 0;

    for (const auto *decoration : irContext.get_decoration_mgr()->GetDecorationsFor(operand.AsId(), false)) {
        switch (static_cast<spv::Decoration>(decoration->GetSingleWordInOperand(1))) {
        case spv::Decoration::DescriptorSet:
            descriptorSet = decoration->GetOperand(2).AsLiteralUint64();
            break;
        case spv::Decoration::Binding:
            binding = decoration->GetOperand(2).AsLiteralUint64();
            break;
        default:
            break;
        }
    }

    return std::make_tuple(descriptorSet, binding);
}

std::tuple<uint64_t, uint64_t, std::shared_ptr<TensorDescriptor>>
GraphExtInstContext::getTensorByDecoration(const Operand &operand, const uint32_t arrayIndex) {
    const auto &[descriptorSet, binding] = getDescriptorSetAndBinding(operand);

    if (descriptorSet == std::numeric_limits<uint64_t>::max()) {
        return std::make_tuple(descriptorSet, binding, nullptr);
    }

    auto tensor =
        graphPipeline.getTensor(static_cast<uint32_t>(descriptorSet), static_cast<uint32_t>(binding), arrayIndex);
    return std::make_tuple(descriptorSet, binding, std::move(tensor));
}

std::shared_ptr<TensorDescriptor> GraphExtInstContext::getTensor(const Instruction &instruction,
                                                                 const uint32_t arrayIndex) {
    if (tensorMap[instruction.result_id()][arrayIndex] != nullptr) {
        return tensorMap[instruction.result_id()][arrayIndex];
    }

    switch (instruction.opcode()) {
    case spv::Op::OpCompositeExtract: {
        const auto &compositeId = instruction.GetOperand(2);
        const auto index = static_cast<uint32_t>(instruction.GetOperand(3).AsLiteralUint64());
        return getTensor(compositeId, index);
    }
    case spv::Op::OpGraphInputARM:
        throw std::runtime_error("OpGraphInputARM tensor requested before graph inputs were connected");
    case spv::Op::OpConstantComposite:
    case spv::Op::OpConstantCompositeReplicateEXT:
    case spv::Op::OpConstantNull: {
        auto tensor = makeCompositeTensor(instruction.result_id());
        tensorMap[instruction.result_id()][arrayIndex] = tensor;
        return tensor;
    }
    case spv::Op::OpExtInst: {
        auto tensor = makeTensor(getTensorType(instruction.GetOperand(1)));
        tensorMap[instruction.result_id()][arrayIndex] = tensor;

        graphLog(Severity::Info) << '%' << instruction.result_id() << '[' << arrayIndex << "]: tensor=" << tensor
                                 << ", " << *tensor << std::endl;

        return tensor;
    }
    case spv::Op::OpGraphConstantARM: {
        const auto constantId = static_cast<uint32_t>(instruction.GetOperand(2).AsLiteralUint64());
        // Graph constants are canonicalized in GraphPipeline, so resolve them there and mirror the
        // descriptor in the local cache for later result-id lookups.
        auto tensor = graphPipeline.getConstTensor(constantId);
        tensorMap[instruction.result_id()][arrayIndex] = tensor;
        return tensor;
    }
    case spv::Op::OpVariable: {
        const auto &[set, binding, tensor] = getTensorByDecoration(instruction.GetOperand(1), arrayIndex);
        // Descriptor-backed variables are owned by GraphPipeline's set/binding cache.
        // Store the descriptor locally as well so subsequent uses resolve through one code path.
        tensorMap[instruction.result_id()][arrayIndex] = tensor;
        graphLog(Severity::Info) << '%' << instruction.result_id() << '[' << arrayIndex << "]: set=" << set
                                 << ", binding=" << binding << ", tensor=" << tensor << ", " << *tensor << std::endl;
        return tensor;
    }
    default:
        throw std::runtime_error("Unsupported instruction type in getTensor: " +
                                 std::to_string(int(instruction.opcode())));
    }
}

std::shared_ptr<TensorDescriptor> GraphExtInstContext::getTensor(const Operand &operand, const uint32_t arrayIndex) {
    const auto *instruction = irContext.get_def_use_mgr()->GetDef(operand.AsId());
    return getTensor(*instruction, arrayIndex);
}

#ifdef VK_ARM_tensors2
std::vector<uint32_t> GraphExtInstContext::getBlockShape(const analysis::TensorScaledBlockARM &scaled) const {
    const auto id = scaled.block_shape_id();
    const auto *constant = findConstant(id);
    const auto *array = constant ? constant->type()->AsArray() : nullptr;
    if (!array || !array->element_type()->AsInteger()) {
        throw std::invalid_argument("Block shape must be an integer array constant");
    }
    auto shape = getIntegerConstVector<uint32_t>(id, "block shape");
    if (shape.size() != getIntegerConstScalar<uint32_t>(findConstant(array->LengthId()), "block shape length")) {
        throw std::invalid_argument("Block shape does not match its array length");
    }
    return shape;
}
#endif

std::shared_ptr<TensorDescriptor> GraphExtInstContext::makeTensor(const analysis::TensorARM *tensor) const {
    if (tensor == nullptr || tensor->element_type() == nullptr) {
        throw std::runtime_error("Missing SPIR-V graph tensor element type");
    }
    auto dimensions = tensor->is_shaped() ? getConstVector<int64_t>(tensor->shape_id()) : std::vector<int64_t>{};

#ifdef VK_ARM_tensors2
    if (const auto *scaled = tensor->element_type()->AsTensorScaledBlockARM()) {
        const auto scaleFormat = getVkFormat(scaled->scale_type());
        if (scaleFormat != VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM) {
            throw std::invalid_argument("Graph scaled tensor requires an E8M0 scale type");
        }
        auto description =
            graphPipeline.makeTensor(getBlockScaledValueFormat(scaled->value_type()), std::move(dimensions));
        description->setBlockScaling({scaleFormat, getBlockShape(*scaled)});
        return description;
    }
#endif
    return graphPipeline.makeTensor(getVkFormat(tensor->element_type()), std::move(dimensions));
}

void GraphExtInstContext::checkTensorDescription(const TensorDescriptor &description,
                                                 const analysis::TensorARM *type) const {
    if (type == nullptr || type->element_type() == nullptr) {
        throw std::invalid_argument("Missing SPIR-V graph tensor type");
    }
#ifdef VK_ARM_tensors2
    if (const auto *scaled = type->element_type()->AsTensorScaledBlockARM()) {
        if (!type->is_shaped()) {
            throw std::invalid_argument("Block-scaled graph tensor type requires a shape");
        }
        const auto shape = getConstVector<int64_t>(type->shape_id());
        const auto rank = getConstScalar<int64_t>(findConstant(type->rank_id()));
        if (rank <= 0 || static_cast<size_t>(rank) != shape.size()) {
            throw std::invalid_argument("Block-scaled graph tensor rank and shape disagree");
        }
        const auto &blockScaling = description.getBlockScaling();
        if (!blockScaling || description.getFormat() != getBlockScaledValueFormat(scaled->value_type()) ||
            blockScaling->scaleFormat != getVkFormat(scaled->scale_type()) ||
            blockScaling->blockShape != getBlockShape(*scaled) || description.getDimensions() != shape) {
            throw std::invalid_argument("Block-scaled graph resource does not match its SPIR-V tensor type");
        }
        return;
    }
#endif
    if (description.getBlockScaling()) {
        throw std::invalid_argument("Ordinary graph tensor cannot use a block-scaled resource description");
    }
}

std::shared_ptr<TensorDescriptor> GraphExtInstContext::getOrMakeCompositeTensor(const uint32_t id) {
    auto tensor = tensorMap[id][0];
    if (tensor != nullptr) {
        return tensor;
    }

    const auto *instruction = irContext.get_def_use_mgr()->GetDef(id);
    if (instruction->opcode() == spv::Op::OpGraphConstantARM) {
        const auto constantId = static_cast<uint32_t>(instruction->GetOperand(2).AsLiteralUint64());
        tensor = graphPipeline.getConstTensor(constantId);
    } else {
        tensor = makeCompositeTensor(instruction->result_id());
    }
    tensorMap[id][0] = tensor;
    return tensor;
}

std::shared_ptr<TensorDescriptor> GraphExtInstContext::makeCompositeTensor(const uint32_t id) const {
    const auto *instruction = irContext.get_def_use_mgr()->GetDef(id);
    const auto *tensorType = getTensorType(instruction->type_id());
    const auto format = getVkFormat(tensorType->element_type());
    auto dimensions = getConstVector<int64_t>(tensorType->shape_id());

    switch (format) {
    case VK_FORMAT_R8_BOOL_ARM:
    case VK_FORMAT_R8_SINT:
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions),
                                                      getConstVector<int8_t>(instruction->result_id()).data());
    case VK_FORMAT_R16_SINT:
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions),
                                                      getConstVector<int16_t>(instruction->result_id()).data());
    case VK_FORMAT_R32_SINT:
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions),
                                                      getConstVector<int32_t>(instruction->result_id()).data());
    case VK_FORMAT_R64_SINT:
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions),
                                                      getConstVector<int64_t>(instruction->result_id()).data());
    case VK_FORMAT_R16_SFLOAT: {
        const auto fp16Values = getConstVector<uint16_t, spv::FPEncoding::Max>(instruction, dimensions);
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions), fp16Values.data());
    }
    case VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM: {
        const auto bf16Values = getConstVector<uint16_t, spv::FPEncoding::BFloat16KHR>(instruction, dimensions);
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions), bf16Values.data());
    }
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM: {
        const auto f8Values = getConstVector<uint8_t, spv::FPEncoding::Float8E5M2EXT>(instruction, dimensions);
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions), f8Values.data());
    }
    case VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM: {
        const auto f8Values = getConstVector<uint8_t, spv::FPEncoding::Float8E4M3EXT>(instruction, dimensions);
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions), f8Values.data());
    }
    case VK_FORMAT_R32_SFLOAT:
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions),
                                                      getConstVector<float>(instruction->result_id()).data());
    case VK_FORMAT_R64_SFLOAT:
        return graphPipeline.makeConstCompositeTensor(format, std::move(dimensions),
                                                      getConstVector<double>(instruction->result_id()).data());
    default:
        throw std::runtime_error(std::string("Unsupported composite tensor format: " + std::to_string(format)));
    }
}

VkFormat GraphExtInstContext::getVkFormat(const analysis::Type *type) const {
    if (type == nullptr) {
        throw std::runtime_error("Missing SPIR-V scalar type for graph tensor");
    }
    const auto *integerType = type->AsInteger();
    if (integerType) {
        switch (integerType->width()) {
        case 8:
            return VK_FORMAT_R8_SINT;
        case 16:
            return VK_FORMAT_R16_SINT;
        case 32:
            return VK_FORMAT_R32_SINT;
        case 64:
            return VK_FORMAT_R64_SINT;
        default:
            throw std::runtime_error(std::string("Unsupported integer tensor format: " + type->str()));
        }
    }

    const auto *boolType = type->AsBool();
    if (boolType) {
        return VK_FORMAT_R8_BOOL_ARM;
    }

    const auto *floatType = type->AsFloat();
    if (floatType) {
#ifdef VK_ARM_tensors2
        if (isFloatEncoding<uint8_t, spv::FPEncoding::Float8UnsignedE8M0EXT>(floatType)) {
            return VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM;
        }
#endif
        if (isFloat8E5M2(floatType)) {
            return VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM;
        }
        if (isFloat8E4M3(floatType)) {
            return VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM;
        }
        switch (floatType->width()) {
        case 16:
            if (isBFloat16(floatType)) {
                return VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM;
            } else {
                return VK_FORMAT_R16_SFLOAT;
            }
        case 32:
            return VK_FORMAT_R32_SFLOAT;
        case 64:
            return VK_FORMAT_R64_SFLOAT;
        default:
            throw std::runtime_error(std::string("Unsupported float tensor format: " + type->str()));
        }
    }

    throw std::runtime_error(std::string("Unsupported tensor format: " + type->str()));
}

bool GraphExtInstContext::getBoolConstant(const Operand &operand) {
    const auto id = operand.AsId();
    const auto *constant = irContext.get_constant_mgr()->FindDeclaredConstant(id);
    if (constant == nullptr) {
        const auto *instruction = irContext.get_def_use_mgr()->GetDef(id);
        throw std::runtime_error("Expected boolean constant for id %" + std::to_string(id) + ", found opcode " +
                                 (instruction == nullptr
                                      ? std::string{"unknown"}
                                      : std::to_string(static_cast<uint32_t>(instruction->opcode()))));
    }

    const auto *boolConstant = constant->AsBoolConstant();
    if (boolConstant == nullptr) {
        throw std::runtime_error("Expected boolean constant for id %" + std::to_string(id) +
                                 ", found constant type kind " +
                                 std::to_string(static_cast<uint32_t>(constant->type()->kind())));
    }

    return boolConstant->value();
}

size_t GraphExtInstContext::getElementCount(const uint32_t id) const {
    const auto dimensions = getConstVector<int64_t>(id);
    return mlsdk::el::utils::getElementCount(dimensions);
}

bool GraphExtInstContext::isCompositeReplicateConstantOpcode(const spv::Op opcode) {
    return opcode == spv::Op::OpConstantCompositeReplicateEXT || opcode == spv::Op::OpSpecConstantCompositeReplicateEXT;
}

template <typename T, spv::FPEncoding fpEncoding>
std::vector<T> GraphExtInstContext::getConstVector(const spvtools::opt::Instruction *instruction,
                                                   const std::vector<int64_t> &dimensions) const {
    if (!instruction) {
        throw std::runtime_error("Missing definition for encoded float composite constant");
    }

    std::vector<T> values;
    const auto *constant = irContext.get_constant_mgr()->FindDeclaredConstant(instruction->result_id());
    if (constant == nullptr) {
        throw std::runtime_error("Missing declared encoded float constant for id: " +
                                 std::to_string(instruction->result_id()));
    }

    if (const auto *composite = constant->AsCompositeConstant()) {
        const bool isSplat = isCompositeReplicateConstantOpcode(instruction->opcode());
        flattenFloatComposite<T, fpEncoding>(composite, values);

        if (isSplat) {
            const auto compositeCount = mlsdk::el::utils::getElementCount(dimensions);
            if (!tryExpandReplicatedPattern(values, compositeCount)) {
                throw std::runtime_error("Unexpected replicated encoded float constant element count for id: " +
                                         std::to_string(instruction->result_id()) + ", expected " +
                                         std::to_string(compositeCount) + ", found " + std::to_string(values.size()));
            }
        }
    } else if (constant->AsNullConstant()) {
        const auto compositeCount = mlsdk::el::utils::getElementCount(dimensions);
        values.resize(compositeCount, 0);
    } else {
        throw std::runtime_error("Unsupported format " + std::to_string(int(fpEncoding)) +
                                 " constant kind for composite tensor");
    }

    return values;
}

} // namespace spvtools::opt
