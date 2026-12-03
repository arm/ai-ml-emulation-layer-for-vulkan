# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

foreach(FORMAT float8_e4m3_t float8_e5m2_t mxint8_t)
    foreach(SCALED 0 1)
        if(FORMAT STREQUAL "mxint8_t" AND NOT SCALED)
            continue()
        endif()
        set(KEY "${FORMAT}")
        if(SCALED)
            set(KEY "mx32_e8m0_${FORMAT}")
        endif()
        set(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/access_mxfp_${KEY}.spv")
        mlel_generate_glsl(INPUT "${CMAKE_CURRENT_BINARY_DIR}/access_mxfp.comp" OUTPUT "${OUTPUT}"
            REPLACE "in_t=${FORMAT}" "scaled=${SCALED}" "warpX=${WARP1D}")
        list(APPEND SPV_FILES "${OUTPUT}")
    endforeach()
endforeach()
