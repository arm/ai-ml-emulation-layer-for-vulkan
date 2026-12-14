/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#include "spirv_tensor_lowering.hpp"
#include "spirv_tensor_access.hpp"
#include "tensor_descriptor_layout.hpp"

#include "source/opt/pass.h"
#include "source/opt/reflect.h"

#include <spirv-tools/optimizer.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>

namespace mlsdk::el::layer {
namespace {

using namespace tensor_spirv;

struct TensorModule {
    // Original OpTypeTensorARM result ID -> element type and rank information.
    std::map<uint32_t, TensorType> types;
    // Array type declarations used for tensor descriptor arrays.
    std::vector<Instruction *> arrayTypes;
    // Pointer type declarations for individual tensors and descriptor arrays.
    std::vector<Instruction *> pointerTypes;
    // Global tensor descriptor variables, including descriptor arrays.
    std::vector<Instruction *> variables;
    // Access chains selecting tensor descriptors from arrays.
    std::vector<Instruction *> accessChains;
    // Loads producing tensor values from descriptors or pointer parameters.
    std::vector<Instruction *> loads;
    // Tensor and pointer-to-tensor type IDs accepted as function parameters.
    std::set<uint32_t> parameterTypeIds;
    // Function type declarations containing those parameter types.
    std::vector<Instruction *> functionTypes;
    // Tensor value or pointer parameters to replace with metadata values.
    std::vector<Instruction *> parameters;
    // Call instruction and input-operand index of each tensor-pointer argument.
    std::vector<std::pair<Instruction *, uint32_t>> pointerArguments;
    // Read, write or size-query instruction paired with its original tensor type information.
    std::vector<std::pair<Instruction *, TensorType>> accesses;
    // Pairs of value IDs identifying the same descriptor across loads and calls.
    std::vector<std::pair<uint32_t, uint32_t>> descriptorAliases;
    // Descriptor value/pointer IDs requiring non-uniform metadata accesses.
    std::set<uint32_t> nonUniformDescriptors;
};

class TensorLoweringPass final : public spvtools::opt::Pass {
  public:
    explicit TensorLoweringPass(bool &loweredTensorCompute) : loweredTensorCompute(loweredTensorCompute) {}
    const char *name() const override { return "tensor-lowering"; }

  private:
    Status Process() override;

    bool reportError(const std::string &message);
    Instruction *definition(uint32_t id);
    // Success with no literal value denotes a specialization constant, not an error.
    bool integerConstant(uint32_t id, std::optional<uint64_t> &value);
    bool requireUses(uint32_t id, std::initializer_list<spv::Op> supported);
    bool collectTensors(TensorModule &tensors);
    bool transformInterfaces(AccessState &state, const TensorModule &tensors);
    bool transformFunctions(AccessState &state, const TensorModule &tensors);
    bool lowerAccesses(AccessState &state, const TensorModule &tensors);
    bool markByteStoresVolatile();
    bool removeTensorDeclarations(const TensorModule &tensors);

    bool &loweredTensorCompute;
};

bool isTensorAccess(spv::Op opcode) {
    return opcode == spv::Op::OpTensorReadARM || opcode == spv::Op::OpTensorWriteARM ||
           opcode == spv::Op::OpTensorQuerySizeARM;
}

bool TensorLoweringPass::reportError(const std::string &message) {
    if (consumer()) {
        consumer()(SPV_MSG_ERROR, nullptr, {}, message.c_str());
    }
    return false;
}

Instruction *TensorLoweringPass::definition(uint32_t id) {
    auto *inst = context()->get_def_use_mgr()->GetDef(id);
    if (!inst) {
        reportError("Malformed SPIR-V: Undefined TensorARM operand " + std::to_string(id));
    }
    return inst;
}

bool TensorLoweringPass::integerConstant(uint32_t id, std::optional<uint64_t> &value) {
    const auto *inst = definition(id);
    if (!inst) {
        return false;
    }
    const auto *type = definition(inst->type_id());
    if (!type) {
        return false;
    }
    if (type->opcode() != spv::Op::OpTypeInt) {
        return reportError("Malformed SPIR-V: Expected an integer TensorARM operand");
    }
    if (inst->opcode() == spv::Op::OpConstantNull) {
        value = 0;
        return true;
    }
    if (inst->opcode() == spv::Op::OpSpecConstant || inst->opcode() == spv::Op::OpSpecConstantOp) {
        value.reset();
        return true;
    }
    if (inst->opcode() != spv::Op::OpConstant) {
        return reportError("Malformed SPIR-V: Expected a constant TensorARM operand");
    }
    const auto &words = inst->GetInOperand(0).words;
    value = uint64_t(words[0]) | (words.size() == 2 ? uint64_t(words[1]) << 32 : 0);
    return true;
}

bool TensorLoweringPass::requireUses(uint32_t id, std::initializer_list<spv::Op> supported) {
    return context()->get_def_use_mgr()->WhileEachUser(id, [&](Instruction *user) {
        const auto opcode = user->opcode();
        if (opcode != spv::Op::OpName && opcode != spv::Op::OpDecorate &&
            std::find(supported.begin(), supported.end(), opcode) == supported.end()) {
            return reportError(std::string("Unsupported TensorARM use: Op") + spvOpcodeString(uint32_t(opcode)));
        }
        return true;
    });
}

void collectNonUniformDescriptors(IRContext &context, TensorModule &tensors) {
    auto *decorations = context.get_decoration_mgr();
    const auto collect = [&](Instruction *inst) {
        inst->ForEachId([&](const uint32_t *id) {
            if (decorations->HasDecoration(*id, spv::Decoration::NonUniform)) {
                tensors.nonUniformDescriptors.insert(inst->result_id());
            }
        });
    };
    for (auto *selection : tensors.accessChains) {
        collect(selection);
    }
    for (auto *load : tensors.loads) {
        collect(load);
    }
    for (auto *parameter : tensors.parameters) {
        collect(parameter);
    }
    // A tensor load and a function argument refer to the same descriptor as
    // their pointer and parameter. A NonUniform decoration on either side must
    // reach the metadata load, which can move from a callee to its call site.
    // Propagate across nested calls independently of function declaration order.
    bool changed;
    do {
        changed = false;
        for (const auto &[source, destination] : tensors.descriptorAliases) {
            if (tensors.nonUniformDescriptors.count(source) || tensors.nonUniformDescriptors.count(destination)) {
                changed |= tensors.nonUniformDescriptors.insert(source).second;
                changed |= tensors.nonUniformDescriptors.insert(destination).second;
            }
        }
        // An indexed selection inherits non-uniformity from its base, but not vice versa.
        for (auto *selection : tensors.accessChains) {
            if (tensors.nonUniformDescriptors.count(selection->GetSingleWordInOperand(0))) {
                changed |= tensors.nonUniformDescriptors.insert(selection->result_id()).second;
            }
        }
    } while (changed);
}

bool TensorLoweringPass::collectTensors(TensorModule &tensors) {
    auto &context = *this->context();
    for (auto &inst : context.types_values()) {
        if (inst.opcode() != spv::Op::OpTypeTensorARM) {
            continue;
        }
        if (inst.NumInOperands() != 2) {
            return reportError("TensorARM types require an element type and rank");
        }
        const auto rankId = inst.GetSingleWordInOperand(1);
        std::optional<uint64_t> rank;
        if (!integerConstant(rankId, rank)) {
            return false;
        }
        if (rank && (*rank == 0 || *rank > maxTensorRank)) {
            return reportError("TensorARM rank must be between 1 and 6");
        }
        const auto element = inst.GetSingleWordInOperand(0);
        const auto *elementType = definition(element);
        if (!elementType) {
            return false;
        }
        if (elementType->opcode() != spv::Op::OpTypeInt && elementType->opcode() != spv::Op::OpTypeFloat &&
            elementType->opcode() != spv::Op::OpTypeBool) {
            return reportError("Unsupported TensorARM scalar storage type");
        }
        const auto literalRank = rank ? std::optional<uint32_t>{static_cast<uint32_t>(*rank)} : std::nullopt;
        tensors.types.emplace(inst.result_id(), TensorType{element, rankId, literalRank});
        tensors.parameterTypeIds.insert(inst.result_id());
        if (!requireUses(inst.result_id(), {spv::Op::OpTypePointer, spv::Op::OpTypeArray, spv::Op::OpLoad,
                                            spv::Op::OpTypeFunction, spv::Op::OpFunctionParameter})) {
            return false;
        }
    }
    std::set<uint32_t> tensorAndArrayTypeIds;
    for (const auto &[id, type] : tensors.types) {
        tensorAndArrayTypeIds.insert(id);
    }
    for (auto &inst : context.types_values()) {
        if (inst.opcode() != spv::Op::OpTypeArray) {
            continue;
        }
        const auto elementTypeId = inst.GetSingleWordInOperand(0);
        if (tensorAndArrayTypeIds.count(elementTypeId)) {
            if (!requireUses(inst.result_id(), {spv::Op::OpTypePointer})) {
                return false;
            }
            tensorAndArrayTypeIds.insert(inst.result_id());
            tensors.arrayTypes.push_back(&inst);
        }
    }
    std::set<uint32_t> pointerTypeIds;
    for (auto &inst : context.types_values()) {
        if (inst.opcode() != spv::Op::OpTypePointer) {
            continue;
        }
        const auto pointeeTypeId = inst.GetSingleWordInOperand(1);
        if (tensorAndArrayTypeIds.count(pointeeTypeId) == 0) {
            continue;
        }
        if (inst.GetSingleWordInOperand(0) != static_cast<uint32_t>(spv::StorageClass::UniformConstant)) {
            return reportError("TensorARM pointers must refer to uniform tensor descriptors");
        }
        if (tensors.types.count(pointeeTypeId)) {
            tensors.parameterTypeIds.insert(inst.result_id());
            if (!requireUses(inst.result_id(),
                             {spv::Op::OpVariable, spv::Op::OpAccessChain, spv::Op::OpInBoundsAccessChain,
                              spv::Op::OpTypeFunction, spv::Op::OpFunctionParameter})) {
                return false;
            }
        } else {
            if (!requireUses(inst.result_id(),
                             {spv::Op::OpVariable, spv::Op::OpAccessChain, spv::Op::OpInBoundsAccessChain})) {
                return false;
            }
        }
        pointerTypeIds.insert(inst.result_id());
        tensors.pointerTypes.push_back(&inst);
    }
    for (auto &inst : context.types_values()) {
        if (inst.opcode() != spv::Op::OpTypeFunction) {
            continue;
        }
        if (tensors.parameterTypeIds.count(inst.GetSingleWordInOperand(0))) {
            return reportError("Unsupported TensorARM function return type");
        }
        for (uint32_t i = 1; i < inst.NumInOperands(); ++i) {
            if (tensors.parameterTypeIds.count(inst.GetSingleWordInOperand(i))) {
                if (!requireUses(inst.result_id(), {spv::Op::OpFunction})) {
                    return false;
                }
                tensors.functionTypes.push_back(&inst);
                break;
            }
        }
    }
    for (auto *pointer : tensors.pointerTypes) {
        if (!context.get_def_use_mgr()->WhileEachUser(pointer, [&](Instruction *inst) {
                if (inst->opcode() == spv::Op::OpVariable) {
                    if (!requireUses(inst->result_id(), {spv::Op::OpEntryPoint, spv::Op::OpLoad, spv::Op::OpAccessChain,
                                                         spv::Op::OpInBoundsAccessChain, spv::Op::OpFunctionCall})) {
                        return false;
                    }
                    tensors.variables.push_back(inst);
                }
                return true;
            })) {
            return false;
        }
    }
    for (auto &function : *context.module()) {
        if (!function.WhileEachInst([&](Instruction *inst) {
                if (inst->opcode() == spv::Op::OpFunctionParameter && tensors.parameterTypeIds.count(inst->type_id())) {
                    for (const auto *decoration :
                         context.get_decoration_mgr()->GetDecorationsFor(inst->result_id(), false)) {
                        const auto kind = static_cast<spv::Decoration>(decoration->GetSingleWordInOperand(1));
                        if (kind != spv::Decoration::NonReadable && kind != spv::Decoration::NonWritable &&
                            kind != spv::Decoration::NonUniform) {
                            return reportError("Unsupported TensorARM parameter decoration");
                        }
                    }
                    if (tensors.types.count(inst->type_id())) {
                        if (!requireUses(inst->result_id(), {spv::Op::OpTensorReadARM, spv::Op::OpTensorWriteARM,
                                                             spv::Op::OpTensorQuerySizeARM, spv::Op::OpFunctionCall})) {
                            return false;
                        }
                    } else {
                        if (!requireUses(inst->result_id(), {spv::Op::OpLoad, spv::Op::OpFunctionCall})) {
                            return false;
                        }
                    }
                    tensors.parameters.push_back(inst);
                } else if (inst->opcode() == spv::Op::OpFunctionCall) {
                    auto *callee = context.GetFunction(inst->GetSingleWordInOperand(0));
                    if (!callee) {
                        return reportError("Malformed SPIR-V: Undefined TensorARM callee");
                    }
                    std::vector<Instruction *> parameters;
                    callee->ForEachParam([&](Instruction *parameter) { parameters.push_back(parameter); });
                    for (size_t i = 0; i < parameters.size(); ++i) {
                        if (tensors.parameterTypeIds.count(parameters[i]->type_id())) {
                            if (i + 1 >= inst->NumInOperands()) {
                                return reportError("Malformed SPIR-V: Missing TensorARM function argument");
                            }
                            tensors.descriptorAliases.emplace_back(inst->GetSingleWordInOperand(uint32_t(i + 1)),
                                                                   parameters[i]->result_id());
                        }
                    }
                    for (uint32_t i = 1; i < inst->NumInOperands(); ++i) {
                        const auto *argument = definition(inst->GetSingleWordInOperand(i));
                        if (!argument) {
                            return false;
                        }
                        const auto type = argument->type_id();
                        if (tensors.parameterTypeIds.count(type) && !tensors.types.count(type)) {
                            tensors.pointerArguments.emplace_back(inst, i);
                        }
                    }
                }
                if (pointerTypeIds.count(inst->type_id()) &&
                    (inst->opcode() == spv::Op::OpAccessChain || inst->opcode() == spv::Op::OpInBoundsAccessChain)) {
                    if (!requireUses(inst->result_id(), {spv::Op::OpLoad, spv::Op::OpAccessChain,
                                                         spv::Op::OpInBoundsAccessChain, spv::Op::OpFunctionCall})) {
                        return false;
                    }
                    tensors.accessChains.push_back(inst);
                    // With no indices, both IDs name the same pointer; decorations on either apply to both.
                    if (inst->NumInOperands() == 1) {
                        tensors.descriptorAliases.emplace_back(inst->GetSingleWordInOperand(0), inst->result_id());
                    }
                }
                if (inst->opcode() == spv::Op::OpLoad && tensors.types.count(inst->type_id()) != 0) {
                    const auto *pointer = definition(inst->GetSingleWordInOperand(0));
                    if (!pointer) {
                        return false;
                    }
                    const bool indexed = pointerTypeIds.count(pointer->type_id()) &&
                                         (pointer->opcode() == spv::Op::OpAccessChain ||
                                          pointer->opcode() == spv::Op::OpInBoundsAccessChain);
                    const bool parameter =
                        pointer->opcode() == spv::Op::OpFunctionParameter && pointerTypeIds.count(pointer->type_id());
                    if (!indexed && !parameter &&
                        std::find(tensors.variables.begin(), tensors.variables.end(), pointer) ==
                            tensors.variables.end()) {
                        return reportError("TensorARM load must refer to a uniform tensor descriptor");
                    }
                    if (!requireUses(inst->result_id(), {spv::Op::OpTensorReadARM, spv::Op::OpTensorWriteARM,
                                                         spv::Op::OpTensorQuerySizeARM, spv::Op::OpFunctionCall})) {
                        return false;
                    }
                    tensors.loads.push_back(inst);
                    tensors.descriptorAliases.emplace_back(inst->result_id(), pointer->result_id());
                } else if (isTensorAccess(inst->opcode())) {
                    const auto *tensor = definition(inst->GetSingleWordInOperand(0));
                    if (!tensor) {
                        return false;
                    }
                    const auto it = tensors.types.find(tensor->type_id());
                    if (it == tensors.types.end() ||
                        (tensor->opcode() != spv::Op::OpLoad && tensor->opcode() != spv::Op::OpFunctionParameter)) {
                        return reportError("TensorARM access must use a loaded descriptor or tensor parameter");
                    }
                    tensors.accesses.emplace_back(inst, it->second);
                }
                return true;
            })) {
            return false;
        }
    }
    collectNonUniformDescriptors(context, tensors);
    return true;
}

std::map<uint32_t, uint32_t> createReplacementTypes(AccessState &state, const TensorModule &tensors) {
    auto &context = state.context;
    auto *types = context.get_type_mgr();
    const auto metadataBlockTypeId =
        context.get_def_use_mgr()->GetDef(state.interfacePointerType)->GetSingleWordInOperand(1);
    std::map<uint32_t, uint32_t> replacementTypeIds;
    for (const auto &[id, type] : tensors.types) {
        replacementTypeIds.emplace(id, metadataBlockTypeId);
    }
    // Each array element is a separate descriptor buffer, not a packed metadata
    // entry within one buffer. Keep array lengths and selection indices intact.
    for (auto *array : tensors.arrayTypes) {
        const auto elementTypeId = array->GetSingleWordInOperand(0);
        const auto replacementElementTypeId = replacementTypeIds.at(elementTypeId);
        const auto *arrayType = types->GetType(array->result_id())->AsArray();
        const spvtools::opt::analysis::Array replacement(types->GetType(replacementElementTypeId),
                                                         arrayType->length_info());
        replacementTypeIds.emplace(array->result_id(), types->GetTypeInstruction(&replacement));
    }
    for (auto *pointer : tensors.pointerTypes) {
        const auto pointeeTypeId = pointer->GetSingleWordInOperand(1);
        const auto replacementPointeeTypeId = replacementTypeIds.at(pointeeTypeId);
        const auto replacementPointerTypeId =
            types->FindPointerToType(replacementPointeeTypeId, spv::StorageClass::Uniform);
        replacementTypeIds.emplace(pointer->result_id(), replacementPointerTypeId);
    }
    return replacementTypeIds;
}

bool TensorLoweringPass::transformInterfaces(AccessState &state, const TensorModule &tensors) {
    auto &context = state.context;
    auto *decorations = context.get_decoration_mgr();
    const auto replacementTypeIds = createReplacementTypes(state, tensors);

    // Replace the tensor variables while preserving their descriptor set and binding.
    for (auto *variable : tensors.variables) {
        for (const auto *decoration : decorations->GetDecorationsFor(variable->result_id(), false)) {
            switch (static_cast<spv::Decoration>(decoration->GetSingleWordInOperand(1))) {
            case spv::Decoration::DescriptorSet:
            case spv::Decoration::Binding:
            case spv::Decoration::NonReadable:
            case spv::Decoration::NonWritable:
            case spv::Decoration::NonUniform:
                break;
            default:
                return reportError("Unsupported TensorARM variable decoration");
            }
        }
        const auto replacementVariableId = context.TakeNextId();
        const auto replacementPointerTypeId = replacementTypeIds.at(variable->type_id());
        context.AddGlobalValue(
            makeInstruction(context, spv::Op::OpVariable, replacementPointerTypeId, replacementVariableId,
                            {{SPV_OPERAND_TYPE_STORAGE_CLASS, {static_cast<uint32_t>(spv::StorageClass::Uniform)}}}));
        // Read/write restrictions apply to tensor data; descriptor metadata is always readable.
        decorations->CloneDecorations(
            variable->result_id(), replacementVariableId,
            {spv::Decoration::DescriptorSet, spv::Decoration::Binding, spv::Decoration::NonUniform});
        context.ReplaceAllUsesWithPredicate(variable->result_id(), replacementVariableId,
                                            [](Instruction *use) { return use->opcode() != spv::Op::OpDecorate; });
        context.KillInst(variable);
    }

    // Array selections keep their indices and acquire the replacement pointer types.
    for (auto *selection : tensors.accessChains) {
        selection->SetResultType(replacementTypeIds.at(selection->type_id()));
        context.UpdateDefUse(selection);
        if (tensors.nonUniformDescriptors.count(selection->result_id())) {
            context.AddCapability(spv::Capability::UniformBufferArrayNonUniformIndexing);
        } else {
            for (uint32_t i = 1; i < selection->NumInOperands(); ++i) {
                const auto *index = definition(selection->GetSingleWordInOperand(i));
                if (!index) {
                    return false;
                }
                const auto opcode = index->opcode();
                if (opcode != spv::Op::OpConstant && opcode != spv::Op::OpConstantNull &&
                    opcode != spv::Op::OpSpecConstant && opcode != spv::Op::OpSpecConstantOp) {
                    context.AddCapability(spv::Capability::UniformBufferArrayDynamicIndexing);
                }
            }
        }
    }
    // Each selected block contains its descriptor metadata at member zero.
    const auto descriptorMember = context.get_constant_mgr()->GetUIntConstId(0);
    for (auto *load : tensors.loads) {
        InstructionBuilder builder(&context, load, IRContext::kAnalysisDefUse);
        const auto selectedBlockPointer = load->GetSingleWordInOperand(0);
        const auto *selectedBlock = definition(selectedBlockPointer);
        if (!selectedBlock) {
            return false;
        }
        if (selectedBlock->opcode() == spv::Op::OpFunctionParameter) {
            // Tensor parameters become metadata values, so loading through one
            // becomes a direct use of that value.
            context.ReplaceAllUsesWith(load->result_id(), selectedBlockPointer);
            context.KillInst(load);
            continue;
        }
        const auto descriptorMemberPointer =
            builder.AddAccessChain(state.descriptorPointerType, selectedBlockPointer, {descriptorMember})->result_id();
        if (tensors.nonUniformDescriptors.count(load->result_id())) {
            // Uniform-buffer loads require NonUniform on the pointer they consume.
            decorations->AddDecoration(descriptorMemberPointer, static_cast<uint32_t>(spv::Decoration::NonUniform));
        }
        load->SetResultType(state.descriptorType);
        load->SetInOperand(0, {descriptorMemberPointer});
        context.UpdateDefUse(load);
    }
    return true;
}

bool TensorLoweringPass::transformFunctions(AccessState &state, const TensorModule &tensors) {
    auto &context = state.context;
    for (auto *parameter : tensors.parameters) {
        // Access restrictions describe tensor data, not the metadata value.
        context.get_decoration_mgr()->RemoveDecorationsFrom(parameter->result_id(), [](const Instruction &decoration) {
            return decoration.GetSingleWordInOperand(1) != static_cast<uint32_t>(spv::Decoration::NonUniform);
        });
        parameter->SetResultType(state.descriptorType);
        context.UpdateDefUse(parameter);
    }
    for (auto *functionType : tensors.functionTypes) {
        std::vector<uint32_t> signature{functionType->GetSingleWordInOperand(0)};
        signature.reserve(functionType->NumInOperands());
        for (uint32_t i = 1; i < functionType->NumInOperands(); ++i) {
            const auto type = functionType->GetSingleWordInOperand(i);
            signature.push_back(tensors.parameterTypeIds.count(type) ? state.descriptorType : type);
        }
        context.ReplaceAllUsesWith(functionType->result_id(), state.getOrCreateFunctionType(signature));
    }
    const auto member = context.get_constant_mgr()->GetUIntConstId(0);
    for (const auto &[call, operand] : tensors.pointerArguments) {
        const auto argument = call->GetSingleWordInOperand(operand);
        const auto *argumentValue = definition(argument);
        if (!argumentValue) {
            return false;
        }
        if (argumentValue->type_id() == state.descriptorType) {
            // A nested call forwards its caller's metadata value unchanged.
            continue;
        }
        // Load metadata at the call site, including when the argument selects
        // an array descriptor. No uniform-buffer pointer crosses the call.
        InstructionBuilder builder(&context, call, IRContext::kAnalysisDefUse);
        const auto pointer = builder.AddAccessChain(state.descriptorPointerType, argument, {member})->result_id();
        if (tensors.nonUniformDescriptors.count(argument)) {
            context.get_decoration_mgr()->AddDecoration(pointer, static_cast<uint32_t>(spv::Decoration::NonUniform));
        }
        const auto descriptor = builder.AddLoad(state.descriptorType, pointer)->result_id();
        call->SetInOperand(operand, {descriptor});
        context.UpdateDefUse(call);
    }
    return true;
}

bool TensorLoweringPass::lowerAccesses(AccessState &state, const TensorModule &tensors) {
    auto &context = state.context;
    const auto uintType = context.get_type_mgr()->GetUIntTypeId();
    for (const auto &[inst, tensor] : tensors.accesses) {
        InstructionBuilder builder(&context, inst, IRContext::kAnalysisDefUse);
        const auto descriptor = inst->GetSingleWordInOperand(0);
        uint32_t result;
        if (inst->opcode() == spv::Op::OpTensorQuerySizeARM) {
            if (inst->type_id() != uintType) {
                return reportError("TensorARM size queries must return uint32");
            }
            std::optional<uint64_t> dimension;
            if (!integerConstant(inst->GetSingleWordInOperand(1), dimension)) {
                return false;
            }
            if (!dimension) {
                return reportError("TensorARM query dimension must be a literal constant");
            }
            if (*dimension >= tensor.literalRank.value_or(maxTensorRank)) {
                return reportError("TensorARM query dimension exceeds the tensor rank");
            }
            result = emitSizeQuery(state, builder, descriptor, static_cast<uint32_t>(*dimension));
        } else {
            const bool write = inst->opcode() == spv::Op::OpTensorWriteARM;
            const uint32_t maskIndex = write ? 3 : 2;
            const auto operands = inst->NumInOperands() > maskIndex ? inst->GetSingleWordInOperand(maskIndex) : 0;
            constexpr auto nontemporal = static_cast<uint32_t>(spv::TensorOperandsMask::NontemporalARM);
            constexpr auto explicitBounds = static_cast<uint32_t>(spv::TensorOperandsMask::OutOfBoundsValueARM);
            const auto supportedOperands = nontemporal | (write ? 0 : explicitBounds);
            if ((operands & ~supportedOperands) != 0) {
                return reportError("Unsupported TensorARM access operands");
            }
            auto memoryAccess = spv::MemoryAccessMask::Aligned;
            if (operands & nontemporal) {
                memoryAccess = memoryAccess | spv::MemoryAccessMask::Nontemporal;
            }
            uint32_t outOfBoundsValue = 0;
            if (operands & explicitBounds) {
                if (inst->NumInOperands() <= maskIndex + 1) {
                    return reportError("Malformed SPIR-V: missing TensorARM out-of-bounds value");
                }
                outOfBoundsValue = inst->GetSingleWordInOperand(maskIndex + 1);
                const auto *value = definition(outOfBoundsValue);
                if (!value) {
                    return false;
                }
                if (value->type_id() != tensor.elementType || !spvtools::opt::IsConstantInst(value->opcode())) {
                    return reportError(
                        "Malformed SPIR-V: TensorARM out-of-bounds value must be a constant of the element type");
                }
            }
            if (!write && outOfBoundsValue == 0) {
                outOfBoundsValue =
                    context.get_constant_mgr()->GetNullConstId(context.get_type_mgr()->GetType(tensor.elementType));
            }
            const auto coordinates = inst->GetSingleWordInOperand(1);
            const auto *coordinateValue = definition(coordinates);
            if (!coordinateValue) {
                return false;
            }
            const auto coordinatesType = coordinateValue->type_id();
            const auto *array = definition(coordinatesType);
            if (!array) {
                return false;
            }
            if (array->opcode() != spv::Op::OpTypeArray || array->GetSingleWordInOperand(0) != uintType) {
                return reportError("TensorARM coordinates must be a uint32 array");
            }
            std::optional<uint64_t> count;
            if (!integerConstant(array->GetSingleWordInOperand(1), count)) {
                return false;
            }
            if (count && tensor.literalRank && *count != *tensor.literalRank) {
                return reportError("TensorARM coordinate count must match the rank");
            }
            auto valueType = inst->type_id();
            if (write) {
                const auto *value = definition(inst->GetSingleWordInOperand(2));
                if (!value) {
                    return false;
                }
                valueType = value->type_id();
            }
            uint32_t elementCount = 1;
            if (valueType != tensor.elementType) {
                const auto *valueArray = definition(valueType);
                if (!valueArray) {
                    return false;
                }
                if (valueArray->opcode() != spv::Op::OpTypeArray ||
                    valueArray->GetSingleWordInOperand(0) != tensor.elementType) {
                    return reportError("TensorARM access must use matching scalar or array elements");
                }
                std::optional<uint64_t> length;
                if (!integerConstant(valueArray->GetSingleWordInOperand(1), length)) {
                    return false;
                }
                if (!length) {
                    return reportError("TensorARM access array length must be a literal constant");
                }
                if (*length == 0 || *length > std::numeric_limits<uint8_t>::max()) {
                    return reportError("TensorARM access array length exceeds the supported limit");
                }
                elementCount = static_cast<uint32_t>(*length);
            }
            const bool scalar = valueType == tensor.elementType;
            if (scalar) {
                std::vector<uint32_t> arguments{descriptor, coordinates};
                if (write) {
                    arguments.push_back(inst->GetSingleWordInOperand(2));
                    const auto helper =
                        getOrCreateWriteHelper(state, tensor, coordinatesType, elementCount, 0, memoryAccess);
                    result = builder.AddFunctionCall(context.get_type_mgr()->GetVoidTypeId(), helper, arguments)
                                 ->result_id();
                } else {
                    arguments.push_back(outOfBoundsValue);
                    const auto helper =
                        getOrCreateReadHelper(state, tensor, coordinatesType, elementCount, 0, memoryAccess);
                    result = builder.AddFunctionCall(tensor.elementType, helper, arguments)->result_id();
                }
            } else if (write) {
                const auto value = inst->GetSingleWordInOperand(2);
                for (uint32_t element = 0; element < elementCount; ++element) {
                    const auto elementValue =
                        builder.AddCompositeExtract(tensor.elementType, value, {element})->result_id();
                    const auto helper =
                        getOrCreateWriteHelper(state, tensor, coordinatesType, elementCount, element, memoryAccess);
                    builder.AddFunctionCall(context.get_type_mgr()->GetVoidTypeId(), helper,
                                            {descriptor, coordinates, elementValue});
                }
                result = 0;
            } else {
                std::vector<uint32_t> elements;
                for (uint32_t element = 0; element < elementCount; ++element) {
                    const auto helper =
                        getOrCreateReadHelper(state, tensor, coordinatesType, elementCount, element, memoryAccess);
                    elements.push_back(
                        builder
                            .AddFunctionCall(tensor.elementType, helper, {descriptor, coordinates, outOfBoundsValue})
                            ->result_id());
                }
                result = builder.AddCompositeConstruct(inst->type_id(), elements)->result_id();
            }
        }
        if (inst->result_id() != 0) {
            context.ReplaceAllUsesWith(inst->result_id(), result);
        }
        context.KillInst(inst);
    }
    return true;
}

bool TensorLoweringPass::markByteStoresVolatile() {
    for (auto &function : *context()->module()) {
        if (!function.WhileEachInst([&](Instruction *inst) {
                if (inst->opcode() != spv::Op::OpStore) {
                    return true;
                }
                const auto *pointer = definition(inst->GetSingleWordInOperand(0));
                const auto *pointerType = pointer ? definition(pointer->type_id()) : nullptr;
                if (!pointerType) {
                    return false;
                }
                if (pointerType->opcode() != spv::Op::OpTypePointer ||
                    pointerType->GetSingleWordInOperand(0) != uint32_t(spv::StorageClass::StorageBuffer)) {
                    return true;
                }
                const auto *elementType = definition(pointerType->GetSingleWordInOperand(1));
                if (!elementType) {
                    return false;
                }
                if (elementType->opcode() != spv::Op::OpTypeInt || elementType->GetSingleWordInOperand(0) != 8) {
                    return true;
                }
                // Keep scalar byte output stores separate to avoid incorrect
                // packing of adjacent values during driver compilation.
                const auto volatileMask = uint32_t(spv::MemoryAccessMask::Volatile);
                if (inst->NumInOperands() > 2) {
                    inst->SetInOperand(2, {inst->GetSingleWordInOperand(2) | volatileMask});
                } else {
                    inst->AddOperand({SPV_OPERAND_TYPE_MEMORY_ACCESS, {volatileMask}});
                }
                return true;
            })) {
            return false;
        }
    }
    return true;
}

bool TensorLoweringPass::removeTensorDeclarations(const TensorModule &tensors) {
    auto &context = *this->context();
    for (auto *functionType : tensors.functionTypes) {
        context.KillInst(functionType);
    }
    for (auto *pointer : tensors.pointerTypes) {
        context.KillInst(pointer);
    }
    for (auto it = tensors.arrayTypes.rbegin(); it != tensors.arrayTypes.rend(); ++it) {
        context.KillInst(*it);
    }
    for (const auto &[id, type] : tensors.types) {
        auto *inst = definition(id);
        if (!inst) {
            return false;
        }
        context.KillInst(inst);
    }
    context.RemoveCapability(spv::Capability::TensorsARM);
    context.RemoveCapability(spv::Capability::StorageTensorArrayDynamicIndexingARM);
    context.RemoveCapability(spv::Capability::StorageTensorArrayNonUniformIndexingARM);
    context.RemoveExtension(spvtools::Extension::kSPV_ARM_tensors);
    return true;
}

spvtools::opt::Pass::Status TensorLoweringPass::Process() {
    const auto *features = context()->get_feature_mgr();
    if (!features->HasCapability(spv::Capability::TensorsARM) &&
        !features->HasExtension(spvtools::Extension::kSPV_ARM_tensors)) {
        return Status::SuccessWithoutChange;
    }

    if (!context()->GetMemoryModel()) {
        reportError("Malformed SPIR-V: missing OpMemoryModel");
        return Status::Failure;
    }
    TensorModule tensors;
    if (!collectTensors(tensors)) {
        return Status::Failure;
    }
    if (!tensors.types.empty()) {
        AccessState state(*context());
        if (!transformInterfaces(state, tensors) || !transformFunctions(state, tensors) ||
            !lowerAccesses(state, tensors) || !markByteStoresVolatile()) {
            return Status::Failure;
        }
    }
    if (!removeTensorDeclarations(tensors)) {
        return Status::Failure;
    }
    loweredTensorCompute = true;
    return Status::SuccessWithChange;
}

} // namespace

bool lowerTensorSpirv(std::vector<uint32_t> &spirv, bool &loweredTensorCompute,
                      const spvtools::MessageConsumer &messageConsumer) {
    loweredTensorCompute = false;
    bool lowered = false;
    spvtools::Optimizer optimizer{SPV_ENV_VULKAN_1_3};
    optimizer.SetMessageConsumer(messageConsumer);
    optimizer.RegisterPass(spvtools::Optimizer::PassToken{std::make_unique<TensorLoweringPass>(lowered)});

    spvtools::OptimizerOptions options;
    // Debug builds validate input before optimizer analyses, which assume valid SPIR-V.
#ifdef NDEBUG
    options.set_run_validator(false);
#endif
    std::vector<uint32_t> output;
    if (!optimizer.Run(spirv.data(), spirv.size(), &output, options)) {
        spirv.clear();
        return false;
    }
    loweredTensorCompute = lowered;
    // Optimizer serialization can omit OpNop; preserve unchanged modules exactly.
    if (loweredTensorCompute) {
        spirv = std::move(output);
    }
    return true;
}

} // namespace mlsdk::el::layer
