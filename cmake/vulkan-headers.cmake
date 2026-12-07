#
# SPDX-FileCopyrightText: Copyright 2024-2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
#

include(version)

set(VULKAN_HEADERS_PATH "VULKAN_HEADERS-NOTFOUND" CACHE PATH "Path to Vulkan Headers")
set(VulkanHeaders_VERSION "unknown")

if(EXISTS ${VULKAN_HEADERS_PATH}/CMakeLists.txt)
    if(NOT TARGET Vulkan::Headers)
        add_subdirectory(${VULKAN_HEADERS_PATH} vulkan-headers SYSTEM EXCLUDE_FROM_ALL)
    endif()

    # AppleClang searches /usr/local/include before command-line system include
    # paths. Prefer the patched headers, including when another dependency has
    # already created the target, while retaining system-header diagnostics.
    if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        get_target_property(VULKAN_HEADERS_TARGET Vulkan::Headers ALIASED_TARGET)
        if(NOT VULKAN_HEADERS_TARGET)
            set(VULKAN_HEADERS_TARGET Vulkan::Headers)
        endif()
        set_property(TARGET ${VULKAN_HEADERS_TARGET} PROPERTY SYSTEM OFF)
        target_compile_options(${VULKAN_HEADERS_TARGET} INTERFACE
            "$<$<COMPILE_LANGUAGE:CXX>:--system-header-prefix=vulkan/>")
    endif()

    mlsdk_get_git_revision(${VULKAN_HEADERS_PATH} VulkanHeaders_VERSION)
else()
    find_package(VulkanHeaders CONFIG REQUIRED HINTS ${VULKAN_HEADERS_PATH})
endif()
