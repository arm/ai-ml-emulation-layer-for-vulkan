/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#define IN_T %in_t_storage%
#define OUT_T %out_t_storage%
#define WEIGHT_T %weight_t_storage%
#define TYPE_IN %in_t_type%
#define TYPE_WEIGHT %weight_t_type%
#define TYPE_OUT %out_t_type%
#define TYPE_ACC %acc_t_type%
#define ACC_T %acc_t_comp%

#define CONV_TO_ACC_INPUT(value) DECODE_STORAGE_TO_COMP(value, TYPE_IN, ACC_T)
#define CONV_TO_ACC_WEIGHT(value) DECODE_STORAGE_TO_COMP(value, TYPE_WEIGHT, ACC_T)
#define CONV_TO_ACC_BIAS(value) DECODE_STORAGE_TO_COMP(value, TYPE_OUT, ACC_T)
#define CONV_ACC_TO_OUT(value) ENCODE_COMP_TO_STORAGE(value, OUT_T, TYPE_OUT)

OUT_T add_convolution_bias(ACC_T acc, OUT_T bias) {
#if (TYPE_ACC == TYPE_FLOAT || TYPE_ACC == TYPE_BFLOAT16) && (TYPE_OUT == TYPE_HALF || TYPE_OUT == TYPE_BFLOAT16)
    // TOSA converts the dot product to output precision before adding bias.
    precise float sum = round_to_precision(acc, OUT_T(0)) + decode_to_f32(bias);
    return encode_from_f32_rne(sum, OUT_T(0));
#else
    return CONV_ACC_TO_OUT(acc + CONV_TO_ACC_BIAS(bias));
#endif
}
