/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

#include "source/opt/ir_builder.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

namespace mlsdk::el::layer::tensor_spirv {

using spvtools::opt::Instruction;
using spvtools::opt::InstructionBuilder;
using spvtools::opt::IRContext;
using spvtools::opt::Operand;

inline Operand idOperand(uint32_t id) { return {SPV_OPERAND_TYPE_ID, {id}}; }

inline std::unique_ptr<Instruction> makeInstruction(IRContext &context, spv::Op opcode, uint32_t type, uint32_t result,
                                                    const Instruction::OperandList &operands = {}) {
    return std::make_unique<Instruction>(&context, opcode, type, result, operands);
}

struct TensorType {
    uint32_t elementType;
    uint32_t rankId;
    std::optional<uint32_t> literalRank;
};

// Identifies generated helpers with the same operation and SPIR-V argument types.
// Rank IDs remain distinct even when their specialisation defaults match.
struct AccessFunctionKey {
    spv::Op operation;
    uint32_t valueType;
    uint32_t coordinatesType;
    uint32_t rankId;
    uint32_t elementCount;
    uint32_t element;
    spv::MemoryAccessMask memoryAccess;

    bool operator<(const AccessFunctionKey &other) const {
        return std::tie(operation, valueType, coordinatesType, rankId, elementCount, element, memoryAccess) <
               std::tie(other.operation, other.valueType, other.coordinatesType, other.rankId, other.elementCount,
                        other.element, other.memoryAccess);
    }
};

struct AccessState {
    explicit AccessState(IRContext &context);

    // Signature contains the exact return type ID followed by parameter type IDs.
    uint32_t getOrCreateFunctionType(const std::vector<uint32_t> &signature);

    IRContext &context;
    uint32_t uint64Type;
    uint32_t descriptorType;
    uint32_t descriptorPointerType;
    uint32_t interfacePointerType;
    std::map<AccessFunctionKey, uint32_t> helpers;
    std::map<std::vector<uint32_t>, uint32_t> functionTypes;
};

uint32_t getOrCreateReadHelper(AccessState &state, const TensorType &tensor, uint32_t coordinatesType,
                               uint32_t elementCount, uint32_t element, spv::MemoryAccessMask memoryAccess);
uint32_t getOrCreateWriteHelper(AccessState &state, const TensorType &tensor, uint32_t coordinatesType,
                                uint32_t elementCount, uint32_t element, spv::MemoryAccessMask memoryAccess);
uint32_t emitSizeQuery(AccessState &state, InstructionBuilder &builder, uint32_t descriptor, uint32_t dimension);

} // namespace mlsdk::el::layer::tensor_spirv
