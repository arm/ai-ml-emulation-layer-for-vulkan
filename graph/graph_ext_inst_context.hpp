/*
 * SPDX-FileCopyrightText: Copyright 2023-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

/*******************************************************************************
 * Includes
 *******************************************************************************/

#pragma once

#include "compute_graph_op.hpp"
#include "mlel/float.hpp"
#include "source/opt/ir_context.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <vector>

/*******************************************************************************
 * Graph extended instruction lowering context
 *******************************************************************************/

namespace spvtools::opt {

using mlsdk::el::compute::graph_op::GraphPipeline;

// Helper function to expand a splat pattern in-place, if the provided values represent a replicated constant pattern.
// Normally values contain one value that is replicated to the total element count of a composite constant, but in some
// cases it contains a pattern that needs to be replicated (for example a vector of 2 elements [x, y] that needs to be
// expanded to [x, y, x, y]).
template <typename T> bool tryExpandReplicatedPattern(std::vector<T> &values, const size_t elementCount) {
    if (values.size() == elementCount) {
        return true;
    }

    // Verify that expansion is possible: values must not be empty and elementCount must be divisible by values.size()
    if (values.empty() || elementCount % values.size() != 0) {
        return false;
    }

    // This also covers the case where values.size() == 1, which is the common splat pattern with a single value to
    // replicate.
    const auto pattern = values;
    values.reserve(elementCount);
    while (values.size() < elementCount) {
        values.insert(values.end(), pattern.begin(), pattern.end());
    }

    return true;
}

class GraphExtInstContext {
  public:
    GraphExtInstContext(IRContext &_irContext, GraphPipeline &_graphPipeline)
        : irContext{_irContext}, graphPipeline{_graphPipeline} {}

    std::shared_ptr<mlsdk::el::compute::TensorDescriptor> getTensor(const Instruction &instruction,
                                                                    uint32_t arrayIndex = 0);
    std::shared_ptr<mlsdk::el::compute::TensorDescriptor> getTensor(const Operand &operand, uint32_t arrayIndex = 0);

    std::shared_ptr<mlsdk::el::compute::TensorDescriptor> getOrMakeCompositeTensor(uint32_t id);

    bool getBoolConstant(const Operand &operand);

    int8_t getConstZeroPoint(const Operand &operand, const mlsdk::el::compute::TensorDescriptor &dataTensor) const;

    template <typename T> std::vector<T> getConstVector(const Operand &operand) const {
        return getConstVector<T>(operand.AsId());
    }

    template <typename T>
    std::vector<T> getIntegerConstVector(const Operand &operand, std::string_view operandName) const {
        return getIntegerConstVector<T>(operand.AsId(), operandName);
    }

    template <typename T> T getConstScalar(const Operand &operand) const {
        return getConstScalar<T>(irContext.get_constant_mgr()->FindDeclaredConstant(operand.AsId()));
    }

    template <typename T> T getIntegerConstScalar(const Operand &operand, std::string_view operandName) const {
        return getIntegerConstScalar<T>(irContext.get_constant_mgr()->FindDeclaredConstant(operand.AsId()),
                                        operandName);
    }

    template <typename T> T getConstScalar(const analysis::Constant *constant) const {
        if (constant == nullptr) {
            throw std::runtime_error("Missing SPIR-V constant");
        }
        if (constant->AsNullConstant()) {
            return T(0);
        }
        const auto *intConstant = constant->AsIntConstant();
        if (intConstant) {
            const auto *type = intConstant->type()->AsInteger();

            if (type->IsSigned()) {
                return static_cast<T>(constant->GetSignExtendedValue());
            }

            switch (type->width()) {
            case 8:
                return T(int8_t(constant->GetZeroExtendedValue()));
            case 16:
                return T(int16_t(constant->GetZeroExtendedValue()));
            case 32:
                return T(int32_t(constant->GetZeroExtendedValue()));
            case 64:
                return T(int64_t(constant->GetZeroExtendedValue()));
            default:
                throw std::runtime_error(std::string("Unsupported integer constant width: ") +
                                         std::to_string(type->width()));
            }
        }

        const auto *floatConstant = constant->AsFloatConstant();
        if (floatConstant) {
            const auto *type = floatConstant->type()->AsFloat();

            switch (type->width()) {
            case 8:
            case 16:
                return T(mlsdk::el::utils::decodeReducedFloat(floatConstant->words()[0], getVkFormat(type)));
            case 32:
                return T(floatConstant->GetFloatValue());
            case 64:
                return T(floatConstant->GetDoubleValue());
            default:
                throw std::runtime_error(std::string("Unsupported constant float width: ") +
                                         std::to_string(type->width()));
            }
        }

        const auto *boolConstant = constant->AsBoolConstant();
        if (boolConstant) {
            return T(boolConstant->value() ? 1 : 0);
        }

        throw std::runtime_error(std::string("Unsupported constant type: ") + std::to_string(constant->type()->kind()) +
                                 " for requested return type: " + typeid(T).name());
    }

    GraphPipeline &pipeline() const { return graphPipeline; }
    std::string debugName(const Instruction *, const std::string &defaultName) const { return defaultName; }
    const analysis::Constant *findConstant(uint32_t id) const {
        return irContext.get_constant_mgr()->FindDeclaredConstant(id);
    }

  private:
    friend class GraphPassExtInst;

    void handleGraphConstants();
    void handleInputsAndOutputs(const Instruction &opGraphEntryPoint);
    const Graph *getGraphById(const Operand &operand);

    const analysis::TensorARM *getTensorType(const Operand &operand) const;
    const analysis::TensorARM *getTensorType(uint32_t id) const;
    void checkTensorDescription(const mlsdk::el::compute::TensorDescriptor &description,
                                const analysis::TensorARM *type) const;
    std::tuple<uint64_t, uint64_t> getDescriptorSetAndBinding(const Operand &operand);
    std::tuple<uint64_t, uint64_t, std::shared_ptr<mlsdk::el::compute::TensorDescriptor>>
    getTensorByDecoration(const Operand &operand, uint32_t arrayIndex);

    std::shared_ptr<mlsdk::el::compute::TensorDescriptor> makeTensor(const analysis::TensorARM *tensor) const;
    std::shared_ptr<mlsdk::el::compute::TensorDescriptor> makeCompositeTensor(uint32_t id) const;
#ifdef VK_ARM_tensors2
    std::vector<uint32_t> getBlockShape(const analysis::TensorScaledBlockARM &scaled) const;
#endif
    VkFormat getVkFormat(const analysis::Type *type) const;

    template <typename T>
    static T getIntegerConstScalar(const analysis::Constant *constant, std::string_view operandName) {
        static_assert(std::is_integral_v<T>);
        const auto *type = constant ? constant->type()->AsInteger() : nullptr;
        const auto *integer = constant ? constant->AsIntConstant() : nullptr;
        if (type && (type->width() == 32 || type->width() == 64)) {
            if (constant->AsNullConstant()) {
                return 0;
            }
            if (integer && integer->words().size() == type->width() / 32) {
                const auto signedValue = constant->GetSignExtendedValue();
                if constexpr (std::is_unsigned_v<T>) {
                    const auto value = constant->GetZeroExtendedValue();
                    if ((!type->IsSigned() || signedValue >= 0) && value <= std::numeric_limits<T>::max()) {
                        return static_cast<T>(value);
                    }
                } else if (signedValue >= std::numeric_limits<T>::min() &&
                           signedValue <= std::numeric_limits<T>::max()) {
                    // Signed TOSA operands can use unsigned SPIR-V integer storage.
                    return static_cast<T>(signedValue);
                }
            }
        }
        throw std::invalid_argument(std::string(operandName) +
                                    " requires a representable 32- or 64-bit integer constant");
    }

    template <typename T, bool RequireInteger>
    void getFlattenedCompositeConstant(const analysis::Constant *constant, std::vector<T> &kernel,
                                       std::string_view operandName) const {
        if (const auto *composite = constant->AsCompositeConstant()) {
            const auto &components = composite->GetComponents();
            kernel.reserve(kernel.size() + components.size());
            for (const auto *component : components) {
                if (component->AsCompositeConstant() ||
                    (RequireInteger && component->AsNullConstant() && component->type()->AsTensorARM())) {
                    getFlattenedCompositeConstant<T, RequireInteger>(component, kernel, operandName);
                } else if constexpr (RequireInteger) {
                    kernel.push_back(getIntegerConstScalar<T>(component, operandName));
                } else {
                    kernel.push_back(getConstScalar<T>(component));
                }
            }
            return;
        }
        if (const auto *tensor = constant->type()->AsTensorARM(); tensor && constant->AsNullConstant()) {
            if constexpr (RequireInteger) {
                const auto *element = tensor->element_type()->AsInteger();
                if (!element || (element->width() != 32 && element->width() != 64)) {
                    throw std::invalid_argument(std::string(operandName) + " requires an integer composite constant");
                }
            }
            kernel.insert(kernel.end(), getElementCount(tensor->shape_id()), T(0));
            return;
        }
        if constexpr (RequireInteger) {
            throw std::invalid_argument(std::string(operandName) + " requires an integer composite constant");
        } else {
            throw std::runtime_error("Expected a composite tensor or array constant");
        }
    }

    template <typename T> std::vector<T> getConstVector(uint32_t id) const {
        return decodeConstVector<T, false>(id, {});
    }

    template <typename T> std::vector<T> getIntegerConstVector(uint32_t id, std::string_view operandName) const {
        return decodeConstVector<T, true>(id, operandName);
    }

    template <typename T, bool RequireInteger>
    std::vector<T> decodeConstVector(uint32_t id, std::string_view operandName) const {
        const auto *constant = irContext.get_constant_mgr()->FindDeclaredConstant(id);
        if (!constant) {
            if constexpr (RequireInteger) {
                throw std::invalid_argument(std::string(operandName) + " requires an integer composite constant");
            } else {
                throw std::runtime_error("Missing declared constant for id: " + std::to_string(id));
            }
        }
        std::vector<T> kernel;
        getFlattenedCompositeConstant<T, RequireInteger>(constant, kernel, operandName);
        const auto *instruction = irContext.get_def_use_mgr()->GetDef(id);
        if (isCompositeReplicateConstantOpcode(instruction->opcode())) {
            const auto *tensorType = getTensorType(id);
            const auto elemCount = getElementCount(tensorType->shape_id());
            if (!tryExpandReplicatedPattern(kernel, elemCount)) {
                throw std::runtime_error("Unexpected replicated constant element count for id: " + std::to_string(id) +
                                         ", expected " + std::to_string(elemCount) + ", found " +
                                         std::to_string(kernel.size()));
            }
        }
        return kernel;
    }

    IRContext &irContext;
    GraphPipeline &graphPipeline;
    // Local cache from SPIR-V result id to the tensor descriptors used while lowering a graph.
    // Slot 1 is for multi-result logical values (for example FFT-style ops), not descriptor array elements.
    std::map<uint32_t, std::array<std::shared_ptr<mlsdk::el::compute::TensorDescriptor>, 2>> tensorMap;

    size_t getElementCount(uint32_t id) const;

    static bool isCompositeReplicateConstantOpcode(spv::Op opcode);

    template <typename T, spv::FPEncoding fpEncoding>
    std::vector<T> getConstVector(const spvtools::opt::Instruction *instruction,
                                  const std::vector<int64_t> &dimensions) const;
};

} // namespace spvtools::opt
