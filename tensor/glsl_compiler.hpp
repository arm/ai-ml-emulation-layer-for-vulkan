/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 */

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mlsdk::el::utils {

std::vector<uint32_t> glslToSpirv(const std::string &glsl);

} // namespace mlsdk::el::utils
