# Emulation Layer — Release Notes

---

## Unreleased

### Bug Fixes

- Fix a crash in the tensor layer when writing null tensor view descriptors
  with the robustness2 `nullDescriptor` feature enabled.

### Performance

- Reduced the graph layer binary size by storing identical precompiled shaders
  once across operator variants.

### Build, Packaging & Dependencies

- Enabled link-time optimization for Release builds on all platforms when the toolchain supports it.

### Bug Fixes

- Tensor-view creation returns `VK_ERROR_OUT_OF_DEVICE_MEMORY` when no compatible
  host-visible and host-coherent memory type is available for its descriptor.

## Version 0.12.0 – *Experimental MXFP & Direct Tensor Shader Lowering*

### Experimental Operator Support

- Added opt-in support for the `TOSA.1x.1` SPIR-V™ import through the existing
  TOSA decoder, including modules that also use the TOSA 1.0 import. This does
  not advertise full TOSA 1.x conformance and requires matching Headers and
  Tools snapshots.
- Reject optional operands on `CAST`, `GATHER` and `SCATTER` with Vulkan®
  pipeline-creation errors. Full module and operand validation remains the
  caller's responsibility; Tools validation remains disabled.
- Added experimental block-scaled `CONV2D` with FP4 E2M1, FP6 E2M3/E3M2,
  FP8 and MXINT8 inputs and weights, E8M0 scales, and 32-channel blocks.
  Supports FP16 and BF16 outputs with matching or FP32 accumulation, and FP32
  output and accumulation. Scaled operands use FP32 zero points; MXINT8 values
  are divided by 64 before scaling. FP16 accumulation avoids premature
  overflow when scaled operands exceed FP16 range but their product fits.
  Requires `VMEL_ENABLE_TOSA_1X` and matching draft Headers and Tools with
  the scaled-type optimizer fix.
- Added the 55 unscaled floating-point `CONV2D` configurations introduced in
  TOSA 1.1, including BF16 accumulation, behind `VMEL_ENABLE_TOSA_1X`.
- Added experimental block-scaled `CONCAT`, `RESHAPE` and nearest `RESIZE`
  for FP4, FP6, FP8 and MXINT8 values with E8M0 scales, plus `CAST` conversions
  to and from ordinary FP16, BF16, FP32 and FP8 tensors. Casts require matching
  shapes with complete innermost 32-value blocks and use TOSA 1.1 scale selection.
- Enabled experimental FP8/E8M0 `CONCAT`, `RESHAPE`, nearest `RESIZE`, and
  scaled graph passthrough on Darwin.

### Tensor Support

- Replaced the tensor layer's GLSL round trip through SPIRV-Cross with direct
  SPIR-V™ lowering using SPIRV-Tools for graph-generated and application shaders.
  Some previously accepted shader forms remain unsupported; see the
  [tensor shader lowering limitations](README.md#tensor-shader-lowering).
- Mark scalar 8-bit integer `StorageBuffer` stores as `Volatile` during direct
  SPIR-V™ tensor lowering to work around incorrect packing of adjacent byte
  stores during driver compilation.
- Added experimental `VK_ARM_tensors2` backing for FP4, FP6, FP8 and MXINT8
  values with E8M0 scales, including packed value storage, separate plane
  memory, strided copies, synchronization, and value-and-scale graph constants.
  Tensor descriptors include metadata for every plane; the graph layer checks
  scaled types against resource formats, block shapes and dimensions, and
  lowers accesses to formats supported by tensor shaders.
- Added per-plane device memory queries and copies using `VkTensorPlaneInfoARM`
  in the relevant `pNext` chains under draft API conventions pending registry
  support. Queries and tensor creation share layout and coupled-stride calculations.
- Added two-plane graph-session allocation and binding in the Linear, BestFit
  and Interval planners for FP4, FP6, FP8 and MXINT8 values with one E8M0 scale
  per 32 values. BestFit and Interval reuse both planes after the last consumer;
  per-plane queries avoid temporary tensors. Both planes request transfer usage only.
- Reported linear and optimal data-graph tensor support for FP4, FP6, MXINT8
  and E8M0 formats.

### Build, Packaging & Dependencies

- Reduced the Graph layer binary size by linking the runtime GLSL compiler only into the Tensor layer.
- Removed the SPIRV-Cross build dependency, `--spirv-cross-path` build option,
  and `SPIRV_CROSS_PATH` CMake option.
- Preferred dependency Vulkan® headers on Darwin so installed headers do not
  hide draft tensor support.
- **Breaking build change.** Source builds now require CMake 3.31 or later
  and Ninja 1.11 or later. Standalone documentation builds also require
  CMake 3.31 or later.
- Locked development tooling with `uv.lock` in place of the tooling
  requirements file.
- Added GCC code coverage reporting for native Linux unit-test builds.
- Added explicit source and staged wheel modes so release wheels reuse validated
  native install trees without rebuilding them or modifying package sources.
- Standardized the installed wheel payload directory as `binaries`, matching the
  other native SDK pip packages.
- Raised the minimum supported Python version from 3.10 to 3.11.

### Performance

- Optimized tensor read/write bounds checks, including unsigned 32-bit
  coordinate comparisons, while retaining out-of-bounds handling.

### Bug Fixes

- Remove TENSOR_ALIASING_BIT image usage from format property queries.
- Translate every tensor-aliasing layout in image descriptor arrays during
  descriptor set updates and push descriptor commands.
- Allow strided copies between tensors created with transfer-only usage.
- Standard `CONV2D` rounds products to nearest-even for FP16 accumulation.
- With FP32 accumulation and FP16 or BF16 output, `CONV2D`, `CONV3D`,
  `DEPTHWISE_CONV2D`, and `TRANSPOSE_CONV2D` round to output precision before
  adding bias. Transpose convolution now adds bias after the dot product.
- `CAST` uses round-to-nearest-even for conversions to FP16. `AVG_POOL2D`,
  `REDUCE_SUM`, `REDUCE_PRODUCT`, and bilinear `RESIZE` use round-to-nearest-even
  when storing BF16 results. Elementwise unary operators also round computed
  BF16 results to nearest-even and preserve NaN inputs.
- Fixed temporary inline shader module cleanup on pipeline-creation failures,
  propagated shader-creation errors, and initialized failed pipeline outputs to
  null handles.
- Grow backing buffers to cover image pitches for optimally tiled tensor/image
  aliases. All aliases must be bound before tensor initialization, descriptor
  writes, or command recording; see the README for aliasing limitations.
- Route device-level debug object naming through graph and tensor emulation,
  preventing invalid emulated handles from reaching the driver.
- Translate data graph timestamp stages to compute stages for core and KHR
  timestamp commands.
- Corrected tensor update-after-bind feature reporting and enabled the required
  native descriptor features when applications request tensor update-after-bind.
- Report tensor and graph shader-module support from native prerequisites.
- Fixed optical-flow descriptor handling to support dispatching a session multiple
  times with different descriptor sets before submission.
- Report graph decoder exceptions as logged Vulkan® pipeline-creation errors
  and leave failed pipeline handles null.
- Fixed dynamic and non-uniform tensor descriptor indexing feature reporting and
  device creation to check and enable the required uniform-buffer indexing support.
- Fixed recording multiple non-packed tensor copies into one command buffer.
- Fixed TOSA `SIN` and `COS` handling for positive and negative infinity by
  returning `NaN` before invoking driver-dependent trigonometric functions.
- Fixed optical-flow search range mapping to align with reference
  implementation.

## Version 0.11.0 – *Datatype Fixes & Shader Precompilation*

### Build, Packaging & Developer Experience

- Raised the minimum supported Python version for the pip package from 3.8 to
  3.10.
- Updated Emulation Layer `--version` output to report the package version and
  include git revision and dependency revision information
- Enabled building and installing the native Emulation Layer with
  `pip install .` from the repository root.
- Enabled KosmicKrisp compatibility automatically based on selected driver.
- Added support for Android™ devices using 16KiB pages.
- Made graph shader precompilation mandatory and removed
  `--disable-precompile-shaders` and `VMEL_DISABLE_PRECOMPILE_SHADERS`.
  Cross-compilation now requires a runnable host glslang compiler, found on
  `PATH` or selected with `GLSLANG_EXECUTABLE`.

### Tensor Shader Support

- Disabled advertising `VK_FORMAT_FEATURE_2_TENSOR_SHADER_BIT_ARM` for BF16,
  E4M3, and E5M2 float formats because the tensor shader translator does not
  yet fully lower BF16 and float8 values and conversions. Tensor copy/transfer
  and data-graph support remains advertised.

### Bug Fixes

- Fixed device creation when applications supply individual promoted Vulkan®
  feature structures.
- Fixed motion-engine `RAW_SAD` output storage to match 8-bit and 16-bit integer
  output formats.
- Fixed signed TOSA arithmetic and conversions with unsigned integer tensor
  storage across graph operations. Corrected FP8 rounding, overflow handling,
  and reduced-float constant decoding.
- Fixed convolution input and weight decoding to preserve signed TOSA values in
  `uint8_t` storage during integer accumulation, while retaining FP8 decoding
  and avoiding intermediate FP16 rounding of FP32 accumulators for FP8 outputs.
- Fixed linear tensor/image aliasing to honor padded image row and depth
  pitches.
- Fixed optical-flow image/buffer alias alignment and tensor descriptor binding
  flag substitution.
- Split oversized Conv2D workloads across multiple dispatches when any workgroup
  count exceeds the corresponding physical-device limit.
- Fixed interval memory planning to preserve tensor live ranges across multiple
  graph dispatches.
- Fixed ambiguous shader conversion overloads for `uint32_t` convolution
  outputs.
- Fixed MoltenVK shader compilation for TOSA `CLZ` by avoiding a helper-name
  collision with Metal's built-in `clz` overloads.
- Prevented Resize interpolation from producing `Inf` or `NaN` for extreme
  floating-point inputs on affected devices by preserving operation order.
- Fixed optical-flow session independence, moving internal resource ownership to
  the session level, enabling safe parallel execution and per-session memory.
- Fixed optical-flow pipelines failing on drivers without descriptor partial
  binding support.

## Version 0.10.0 – *Optical Flow, Graph Profiling & Runtime Refinement*

### Optical Flow Task API

- Added support for `VK_ARM_data_graph_optical_flow`.
- Added optical-flow compute pipeline and shader execution support.
- Added optical-flow session memory and cache handling.
- Added runtime validation for optical-flow configuration and dispatch.

### Tensor & Graph API coverage

- Exposed `VK_ARM_data_graph_instruction_set_tosa` in the Emulation Layer.
- Added sparse external descriptor set/binding mapping support.
- Added specialization constant handling in graph lowering.
- Reused composite constant tensors during graph lowering.
- Updated descriptor set handling and runtime diagnostics.
- Added per-op graph-layer GPU timestamp profiling for compute pipeline
  dispatches, including serialized per-layer timing reports.

### Shader & SPIR-V™ Handling

- Improved SPIR-V™ code handling and graph/tensor-layer runtime paths.
- Added handling for floating-point constants in SPIR-V™ passes.

### Build, Packaging & Developer Experience

- Added an APK packaging script.
- Split binary and documentation build flows.
- Added detailed Emulation Layer implementation documentation and refreshed
  README coverage for ML extensions and instruction sets.
- Updated packaging and build tooling.

### Bug Fixes

- Refactored runtime paths to improve execution performance.
- Reduced memory usage in `MemoryPlanner`.
- Fixed graph lowering traversal to iterate backwards with the correct index.
- Fixed `conv3d`, `transpose_conv2d`, `int32 pad`, and signed-integer
  attribute handling.
- Fixed Darwin/MoltenVK-specific runtime behavior.
- Gated update-after-bind on uniform buffer feature support.

## Version 0.9.0 – *Datatype Support & API Coverage*

### New Datatypes

- Added BF16 and FP8 (`fp8e4m3`, `fp8e5m2`) support across SPIR-V™ passes and
  kernel execution paths.

### Tensor & Graph API coverage

- Added interception coverage for additional Vulkan® instance and physical-device
  query paths, including `vkGetPhysicalDeviceProperties2KHR`.
- Added support for `VK_EXT_tooling_info` and completed missing instance
  intercept-initialization paths.
- Updated graph/tensor behavior with higher-rank constant support and queue
  family property fixes.
- Added `VK_KHR_SYNCHRONIZATION_2` requirement in the graph layer.

### Build, Packaging & Developer Experience

- Added `use-float-as-double` build option for shader compatibility testing.
- Fixed Android™ shader source path handling
- Fixed Darwin usage documentation details.
- Fixed shader/runtime issues, including Reduce and Pad ops.
- Fixed `vkSetDebugUtilsObjectNameEXT` dispatch to use the device loader.

### Bug Fixes

- Fixed `vkCreateDevice` extension filtering.
- Fixed Pad/Reduce shader issues and tensor out-of-bounds reads.
- Fixed `vkSetDebugUtilsObjectNameEXT` to dispatch through the device loader.

## Version 0.8.0 – *API Coverage & Platform Expansion*

### New API

- Added Arm® Motion Engine Extended Instruction Set for SPIR-V™.

### Tensor & Graph API coverage

- Implemented `vkGetPhysicalDeviceExternalTensorPropertiesARM`, introduced new
  function skeletons, and exposed `vkEnumerateInstanceExtensionProperties` plus
  `vkGetPhysicalDeviceFeatures2KHR` so tooling can query the layers without
  falling back to core Vulkan® entry points.

### Build, Packaging & Developer Experience

- Modernized the pip package: switched to `pyproject.toml`, added the missing
  metadata, and fixed package naming/installation ordering issues that affected
  `--install`.
- Defaulted the build system to Ninja, refined the CMake packaging flow.
- Introduced `clang-tidy` configuration and streamlined cppcheck
  invocation/CLI integration (including build-script driven execution).

### Platform & Compliance

- Added Darwin targets for AArch64 to the pip packaging matrix.
- Refreshed SBOM data and adopted usage of `REUSE.toml`.

### Bug Fixes

- Fixed build-script packaging issues, including `setup.py` relative paths, bad
  package names, and SDK-root `--install` failures.
- Fixed `vkNegotiateLoaderLayerInterfaceVersion` handling in the Vulkan loader
  integration.
- Fixed `VkMemoryAllocateFlagsInfo` handling.

### Supported Platforms

The following platform combinations are supported:

- Linux - AArch64 and x86-64
- Windows® - x86-64
- Darwin - AArch64 via MoltenVK (experimental)
- Android™ - AArch64 (experimental)

---

## Version 0.7.0 – *Initial Public Release*

## Purpose

Provides a **layered Vulkan® implementation** of ML APIs for environments lacking
native ML extension support.

## Features

### Vulkan® Loader Integration

- **Dual-Layer Architecture**: Two separate layers - graph (`VK_ARM_data_graph`)
  and tensor (`VK_ARM_tensors`) — providing modular ML extensions for Vulkan® support. The
  graph layer depends on the tensor layer.
- **Vulkan® Loader Integration**: Seamlessly injected by the Vulkan® Loader
  without requiring application modifications

### ML Extensions

- **Universal Compatibility**: Enables ML workloads to run on any Vulkan®
  compute-capable device, regardless of native ML extensions for Vulkan® support
- **Fallback Implementation**: Acts as a bridge solution while native driver
  support for ML extensions matures across the ecosystem

### Shader compilation

- **SPIR-V™ Processing**: Advanced shader compilation and optimization through
  SPIRV-Tools, and SPIRV-Cross integration
- **Runtime Shader Compilation**: Supports both pre-compiled and runtime shader
  compilation modes for flexible deployment scenarios

## Platform Support

The following platform combinations are supported:

- Linux - X86-64
- Windows® - X86-64

---
