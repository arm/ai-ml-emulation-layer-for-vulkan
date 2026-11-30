#
# SPDX-FileCopyrightText: Copyright 2025-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#

set(GTEST_PATH "GTEST-NOTFOUND" CACHE PATH "Path to Google Test")

if(NOT TARGET GTest::gtest_main)
    if(EXISTS "${GTEST_PATH}/CMakeLists.txt")
        add_subdirectory("${GTEST_PATH}" googletest SYSTEM EXCLUDE_FROM_ALL)
    else()
        find_package(GTest REQUIRED)
    endif()
endif()

# A GoogleTest package may omit GoogleMock, even when GTest_FOUND is true.
foreach(required_target IN ITEMS GTest::gtest_main GTest::gmock)
    if(NOT TARGET ${required_target})
        message(FATAL_ERROR
            "Unit tests require GoogleTest and GoogleMock. Missing target: ${required_target}. "
            "Set GTEST_PATH to the googletest source tree with BUILD_GMOCK=ON, "
            "or install both libraries.")
    endif()
endforeach()

include(GoogleTest)
