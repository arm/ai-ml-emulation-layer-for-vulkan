/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

/*******************************************************************************
 * Includes
 *******************************************************************************/

#include "graph_pass_ext_inst.hpp"
#include "graph_ext_inst_registry.hpp"
#include "graph_log.hpp"
#include "graph_tosa_ext_inst.hpp"

#include <algorithm>
#include <array>
#include <spirv/unified1/TOSA.001000.1.h>

/*******************************************************************************
 * GraphPass extended instruction sets
 *******************************************************************************/
using namespace mlsdk::el::log;

namespace spvtools::opt {

Pass::Status GraphPassExtInst::Process() {
    failureResult = VK_ERROR_UNKNOWN;
    try {
        GraphExtInstContext loweringContext{*context(), graphPipeline};
        std::unordered_map<const GraphExtInstSetDescriptor *, std::unique_ptr<GraphExtInstDecoder>> decoderCache;
        Decoders decoders;
        for (const auto &[id, descriptor] : imports) {
            auto &decoder = decoderCache[descriptor];
            if (!decoder) {
                decoder = descriptor->createDecoder(loweringContext);
            }
            decoders.emplace(id, decoder.get());
        }
        handleGraphs(loweringContext, decoders);
        return Status::SuccessWithChange;
    } catch (const std::bad_alloc &) {
        failureResult = VK_ERROR_OUT_OF_HOST_MEMORY;
    } catch (const std::exception &error) {
        if (consumer()) {
            consumer()(SPV_MSG_ERROR, nullptr, {}, error.what());
        }
    } catch (...) {
        if (consumer()) {
            consumer()(SPV_MSG_ERROR, nullptr, {}, "Unknown graph lowering error");
        }
    }
    return Status::Failure;
}

void GraphPassExtInst::handleGraphs(GraphExtInstContext &loweringContext, const Decoders &decoders) {
    const auto &module = *get_module();

    for (const auto &graphEntry : module.graph_entry_points()) {
        graphLog(Severity::Info) << graphEntry << std::endl;

        const auto *graph = loweringContext.getGraphById(graphEntry.GetOperand(0));
        assert(graph != nullptr);

        loweringContext.handleGraphConstants();
        loweringContext.handleInputsAndOutputs(graphEntry);
        handleGraph(graph, decoders);
    }
}

void GraphPassExtInst::handleGraph(const Graph *graph, const Decoders &decoders) {
    // Iterate over instructions in the graph
    for (const auto &opExtInst : graph->instructions()) {

        // OpExtInst <OpExtInstImport id> <extended instruction opcode> [arguments]
        switch (opExtInst->opcode()) {
        case spv::Op::OpExtInst:
            break;
        case spv::Op::OpCompositeExtract:
            continue;
        default:
            throw std::runtime_error(std::string("Unsupported graph instruction ") +
                                     std::to_string(static_cast<unsigned>(opExtInst->opcode())));
        }

        const auto importId = opExtInst->GetInOperand(0).AsId();
        const auto decoder = decoders.find(importId);
        if (decoder == decoders.end()) {
            throw std::runtime_error("Unregistered extended instruction-set import id " + std::to_string(importId));
        }
        try {
#ifdef VK_ARM_tensors2
            const auto isScaled = [this](uint32_t typeId) {
                const auto *type = context()->get_type_mgr()->GetType(typeId);
                const auto *tensor = type ? type->AsTensorARM() : nullptr;
                return tensor && tensor->element_type() && tensor->element_type()->AsTensorScaledBlockARM();
            };
            bool scaled = isScaled(opExtInst->type_id());
            opExtInst->ForEachInId([&](const uint32_t *id) {
                const auto *operand = context()->get_def_use_mgr()->GetDef(*id);
                scaled |= operand && operand->type_id() && isScaled(operand->type_id());
            });
            if (scaled) {
                constexpr std::array<uint32_t, 5> blockScaledTosaOpcodes{TOSACONV2D, TOSACONCAT, TOSARESHAPE,
                                                                         TOSARESIZE, TOSACAST};
                const auto opcode = opExtInst->GetSingleWordInOperand(1);
                const auto supportedOpcode = std::find(blockScaledTosaOpcodes.begin(), blockScaledTosaOpcodes.end(),
                                                       opcode) != blockScaledTosaOpcodes.end();
                if (imports.at(importId)->importName != tosaSpv1x || !supportedOpcode) {
                    throw std::invalid_argument("Block-scaled graph operations require TOSA.1x.1 CONV2D, CONCAT, "
                                                "RESHAPE, CAST or nearest RESIZE");
                }
            }
#endif
            decoder->second->handleOp(opExtInst.get());
        } catch (const std::bad_alloc &) {
            throw;
        } catch (const std::exception &error) {
            throw std::runtime_error(imports.at(importId)->importName + " import %" + std::to_string(importId) +
                                     " opcode " + std::to_string(opExtInst->GetSingleWordInOperand(1)) + " result %" +
                                     std::to_string(opExtInst->result_id()) + ": " + error.what());
        }
    }
}

} // namespace spvtools::opt
