# Emulation Layer — Release Notes

---

## Unreleased

### Experimental Operator Support

- Added opt-in support for the `TOSA.1x.1` SPIR-V™ import through the existing
  TOSA decoder, including modules that also use the TOSA 1.0 import. This does
  not advertise full TOSA 1.x conformance and requires matching Headers and
  Tools snapshots.
- Reject optional operands on `CAST`, `GATHER` and `SCATTER` with Vulkan®
  pipeline-creation errors. Full module and operand validation remains the
  caller's responsibility; Tools validation remains disabled.
- Execute TOSA 1.x MXFP8 `CONV2D` with FP32 output and accumulation. Input, weights,
  or both can use FP8/E8M0 `[32]` blocks.
  Enable `VMEL_ENABLE_TOSA_1X` and use matching draft Headers and Tools with
  the scaled-type optimizer fix.
- Add the 55 unscaled floating-point `CONV2D` configurations introduced in
  TOSA 1.1 when `VMEL_ENABLE_TOSA_1X` is enabled. These include BF16 accumulation.
- Support FP16 and BF16 outputs with matching or FP32 accumulation, and extend
  block-scaled `CONV2D` and intermediate storage to MXINT8/E8M0 tensors.
  Each block-scaled operand takes an FP32 zero point as specified by TOSA 1.1.
  MXINT8 values use signed-byte values divided by 64 before block scaling.
- Added experimental block-scaled `CONCAT`, `RESHAPE` and nearest `RESIZE` for
  FP4, FP6, FP8 and MXINT8 values with E8M0 scales.
- Added experimental `CAST` conversions in both directions between ordinary
  FP16, BF16, FP32 or FP8 tensors and FP4, FP6, FP8 or MXINT8 tensors with
  E8M0 scales. Shapes must match and contain complete innermost blocks of 32
  values. Output scales follow the TOSA 1.1 scale-selection rule.
- Extend block-scaled `CONV2D` to FP4 E2M1 and FP6 E2M3 and E3M2 inputs and
  weights, with one E8M0 scale per 32 input channels.
- Fix premature overflow in `CONV2D` with FP16 accumulation when a scaled
  input or weight exceeds the FP16 range but its product fits.
- Enable experimental FP8/E8M0 block-scaled `CONCAT`, `RESHAPE`, nearest
  `RESIZE`, and scaled graph passthrough on Darwin.

### Tensor Support

- Replaced the tensor layer's SPIRV-Cross/GLSL round trip with direct SPIR-V™
  lowering using SPIRV-Tools for graph-generated and application shaders.
  Some previously accepted shader forms remain unsupported; see the
  [tensor shader lowering limitations](README.md#tensor-shader-lowering).
- Mark scalar 8-bit integer `StorageBuffer` stores as `Volatile` during direct
  SPIR-V™ tensor lowering to work around incorrect packing of adjacent byte
  stores during driver compilation.
- Added gated FP8/E8M0 block-scaled tensor backing with separate plane memory, copies,
  and synchronization for the `VK_ARM_tensors2` API. Plane copies use
  `VkTensorPlaneInfoARM` in `VkCopyTensorInfoARM::pNext` as a prototype
  convention pending specification.
- Prepared tensor-view descriptor metadata to include every backing plane's
  address, dimensions, and strides. The graph layer is responsible for lowering
  block-scaled accesses to formats supported by the tensor shaders.
- Added initialization of FP8/E8M0 graph constants from a value-and-scale
  payload into both planes of one block-scaled tensor.
- Added graph-layer handling for block-scaled SPIR-V™ tensor types, checking
  value and scale formats, block shapes, and dimensions against graph tensor
  resources.
- Added packed FP4/FP6 and MXINT8 value-plane storage for block-scaled
  tensors, including packed byte sizes and derived strides.
- Report data-graph support for FP4, FP6 and MXINT8 value formats and the
  E8M0 scale format for both linear and optimal tensor tiling.
- Fixed copies of packed FP4/FP6 and MXINT8 tensor planes between different
  strides.
- Added per-plane device memory queries for block-scaled tensors using
  `VkTensorPlaneInfoARM` in `VkDeviceTensorMemoryRequirementsARM::pNext`, under
  the approved draft API assumption pending its addition to the registry.
  Queries share tensor creation's layout calculation, including coupled strides.
- Prepared graph-session allocation and binding for both block-scaled tensor
  planes in the Linear, BestFit, and Interval planners. BestFit and Interval reuse
  scaled storage after the last consumer, reserving both planes together. Session
  storage supports FP4, FP6, FP8 and MXINT8 values with one E8M0 scale per 32 values.
  Per-plane device memory queries avoid temporary tensor creation. Both storage
  planes currently request transfer usage only.

### Build, Packaging & Dependencies

- Reduced the Graph layer binary size by linking the runtime GLSL compiler only into the Tensor layer.
- Removed the SPIRV-Cross build dependency, `--spirv-cross-path` build option,
  and `SPIRV_CROSS_PATH` CMake option.
- Prefer dependency Vulkan® headers over installed headers on AppleClang so
  draft tensor support is compiled into Darwin builds. Follow the existing
  SPIR-V™ Tools pattern for include ordering while retaining system-header
  warning suppression, including when a dependency already created the target.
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

- Optimized tensor read/write bounds checks while retaining out-of-bounds
  handling.
- Avoided widening unsigned 32-bit tensor coordinates for bounds comparisons.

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
