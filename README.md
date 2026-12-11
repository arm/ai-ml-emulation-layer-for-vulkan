# ML Emulation Layer for Vulkan®

Arm® has approached the Khronos® group with a set of Machine Learning
extensions for the Vulkan® and SPIR-V™ APIs. On devices where these extensions
have not been implemented by the Vulkan® Installable Device Drivers (ICD), the
ML Emulation Layer is required.

The ML Emulation Layer for Vulkan® provides an implementation of the ML APIs
enabling ML workloads to be executed on any Vulkan® Compute capable device. The
ML Emulation Layer for Vulkan® is split into separate graph and tensor layers
that are inserted by the Vulkan® Loader.

The graph layer exposes:

- `VK_ARM_data_graph`
- `VK_ARM_data_graph_instruction_set_tosa`
- `VK_ARM_data_graph_optical_flow`

The tensor layer exposes:

- `VK_ARM_tensors`

The corresponding SPIR-V™ extensions and extended instruction sets currently
used by the ML Emulation Layer for Vulkan® are:

- `SPV_ARM_graph`
- `SPV_ARM_tensors`
- `TOSA.001000.1`
- `Arm.MotionEngine.100`

## Cloning the repository

To clone the ML Emulation Layer for Vulkan® as a stand-alone repository,
you can use regular git clone commands. However, for better management of
dependencies and to ensure everything is placed in the appropriate directories,
we recommend using the `git-repo` tool to clone the repository as part of the ML
SDK for Vulkan® suite. [Repo tool](https://gerrit.googlesource.com/git-repo).

For a minimal build and to initialize only the ML Emulation Layer for
Vulkan® and its dependencies, run:

```bash
repo init -u https://github.com/arm/ai-ml-sdk-manifest -g emulation-layer
```

Alternatively, to initialize the repo structure for the entire ML SDK for
Vulkan®, including the ML Emulation Layer for Vulkan®, run:

```bash
repo init -u https://github.com/arm/ai-ml-sdk-manifest -g all
```

After the repo is initialized, you can fetch the contents with:

```bash
repo sync --no-clone-bundle
```

### Cloning on Windows®

To ensure nested submodules do not exceed the maximum long path length, you must
enable long paths on Windows®, and you must clone close to the root directory
or use a symlink. Make sure to use Git for Windows®.

Using **PowerShell**:

```powershell
Set-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1
git config --global core.longpaths true
git --version # Ensure you are using Git for Windows, for example 2.50.1.windows.1
git clone <git-repo-tool-url>
python <path-to-git-repo>\git-repo\repo init -u <manifest-url> -g all
    python <path-to-git-repo>\git-repo\repo sync --no-clone-bundle
```

Using **Git Bash**:

```powershell
cmd.exe "/c reg.exe add \"HKLM\System\CurrentControlSet\Control\FileSystem"" /v LongPathsEnabled /t REG_DWORD /d 1 /f"
git config --global core.longpaths true
git --version # Ensure you are using the Git for Windows, for example 2.50.1.windows.1
git clone <git-repo-tool-url>
python <path-to-git-repo>/git-repo/repo init -u <manifest-url> -g all
python <path-to-git-repo>/git-repo/repo sync --no-clone-bundle
```

After the sync command completes successfully, you can find the ML SDK Emulation
Layer for Vulkan® in `<repo_root>/sw/emulation-layer/`. You can also find all
the dependencies required by the ML Emulation Layer for Vulkan® in
`<repo_root>/dependencies/`.

## Building the ML Emulation Layer for Vulkan® from source

The build system must have:

- C/C++ 17 compiler: GCC or Clang on Linux, Clang on Darwin, or MSVC on
  Windows®.
- CMake 3.31 or later.
- Ninja 1.11 or later.
- Python 3.11 or later and `uv` 0.13.4. Python tooling dependencies are
  declared in `pyproject.toml` and locked in `uv.lock`.
- Vulkan® SDK 1.4.328.1 or later.

The following dependencies are also needed:

- [glslang](https://github.com/KhronosGroup/glslang).
- [SPIRV-Headers](https://github.com/KhronosGroup/SPIRV-Headers).
- [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools).
- [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers).
- [GoogleTest and GoogleMock](https://github.com/google/googletest). Required when building unit tests.
  Set `GTEST_PATH` to the googletest source tree with `BUILD_GMOCK=ON`, or
  install both libraries for discovery through `find_package(GTest)`.

For the preferred dependency versions see the manifest file.

<a name="building-with-the-script"></a>

## Building with the script

To make the build configuration options easily discoverable, we provide a python
build script. When you run the script from a git-repo manifest checkout, the
script uses default paths and does not require any additional arguments. If you
do not use the script, you must specify paths to the dependencies.

To build on the current platform, for example on Linux or Windows®, run the
following command:

```bash
python3 $SDK_PATH/sw/emulation-layer/scripts/build.py -j $(nproc)
```

To cross compile for AArch64 architecture, add the following option:

```bash
python3 $SDK_PATH/sw/emulation-layer/scripts/build.py -j $(nproc) --target-platform aarch64
```

To enable and run tests, use the `--test` option. To lint the tests, use the
`--lint` option. To build the documentation, install the locked Sphinx tooling
dependencies, PlantUML, a compatible Java runtime, and Graphviz.

To build only the documentation without configuring or compiling the native
project, run these commands from the emulation-layer repository root:

```bash
uv sync --locked --no-install-project --no-default-groups --group tooling
uv run --no-sync cmake -S docs -B build-docs -G Ninja
cmake --build build-docs
```

The HTML entry page is
`build-docs/docs/out/index.html`. Use a separate build directory for the native
project; the two CMake entry points cannot share one cache.

You can install the build artifacts for this project into a specified location.
To install the build artifacts, pass the `--install` option with the required
path.

To create an archive with the build artifacts option, you must add the
`--package` option. The archive is stored in the provided location.

For more command line options, see the help output:

```bash
python3 $SDK_PATH/sw/emulation-layer/scripts/build.py --help
```

## Code coverage

Sync the locked tooling dependencies, then run the unit tests on Linux with GCC
coverage instrumentation:

```bash
uv sync --locked --no-install-project --no-default-groups --group test --group tooling
uv run --no-sync python scripts/build.py --coverage --build-dir build-coverage
```

The coverage command writes a detailed HTML report to
`build-coverage/coverage/index.html` and a machine-readable JSON summary to
`build-coverage/coverage/summary.json`. Coverage is collected for the common,
graph, tensor, and utility sources; tests and bundled dependencies are excluded.

## Usage

The ML Emulation Layer for Vulkan® is loaded as two explicit Vulkan® layers.
The platform-specific sections below show the exact commands for each
operating system, but the same setup sequence applies on all platforms:

1. Make the Vulkan® loader discover the layer manifest files.
2. Make the platform dynamic loader discover the graph and tensor layer
   libraries.
3. Enable the graph layer before the tensor layer, either during Vulkan®
   instance creation or with `VK_INSTANCE_LAYERS`.
4. Configure any optional logging or profiling environment variables before
   starting the application.

The layer names are:

- `VK_LAYER_ML_Graph_Emulation`
- `VK_LAYER_ML_Tensor_Emulation`

The manifest files are:

- `VkLayer_Graph.json`
- `VkLayer_Tensor.json`

For more information about using explicit Vulkan® layers, see the
[Vulkan® Layer Documentation](https://github.com/KhronosGroup/Vulkan-Loader/blob/main/docs/LoaderLayerInterface.md).

### Logging

You can enable logging using environment variables. Logging must be set before
the application is started. Logging severity can be one of `error`, `warning`,
`info`, or `debug`. Logging severity is set independently for the graph and
tensor layer.

Using **shell**:

```shell
export VMEL_GRAPH_SEVERITY=debug
export VMEL_TENSOR_SEVERITY=info
```

Using **PowerShell**:

```powershell
$env:VMEL_GRAPH_SEVERITY="debug"
$env:VMEL_TENSOR_SEVERITY="info"
```

Common severity for both layers can be set using the following variable:

```shell
export VMEL_COMMON_SEVERITY=debug
```

```powershell
$env:VMEL_COMMON_SEVERITY="debug"
```

### Graph Profiling

You can enable per-pipeline graph profiling with Vulkan® timestamp queries
using environment variables before starting the application. Profiling covers
TOSA graph operators, MotionEngine graph operators, and optical-flow compute
pipelines. Profiling is disabled by default. When enabled, graph command-buffer
submits remain asynchronous. Timestamp results are collected when the application
waits on fences, waits for a queue or device to become idle, or when the
profiling property is queried. Profiling results are saved only as a queryable
data graph pipeline property.

Using **shell**:

```shell
export VMEL_GRAPH_PROFILING=1
```

Using **PowerShell**:

```powershell
$env:VMEL_GRAPH_PROFILING="1"
```

The profiling property returns JSON with a `samples` array containing one entry
per profiled internal compute dispatch, including `pipeline_kind`,
`operator_name`, raw cycle counts, and `time_ms`, plus a `by_operator` summary
with total, average, minimum, and maximum time per profiled pipeline.

Graph profiling requires a queue family with non-zero `timestampValidBits`.
When the selected Vulkan® driver does not expose timestamp queries, graph
execution remains available but no timestamp samples can be collected.

## Usage on Linux

You can enable the graph and tensor layers using environment variables only,
without modifying the Vulkan® application. The following environment variables
are used:

- Use the `LD_LIBRARY_PATH` environment variable to point at the `VkLayer_Graph`
  and `VkLayer_Tensor` libraries.
- Use the `VK_ADD_LAYER_PATH` environment variable to point at the
  `VkLayer_Graph.json` and `VkLayer_Tensor.json` manifest file.
  - If your loader ignores `VK_ADD_LAYER_PATH` (older SDKs before 1.4.328.1), use `VK_LAYER_PATH`.
- You must enable the graph layer before the tensor layer. To do this, use the
  `VK_INSTANCE_LAYERS` environment variable.

If you have installed the ML Emulation Layer for Vulkan® into a deploy folder, use the
following environment variables to enable the layers:

```shell
export LD_LIBRARY_PATH=$PWD/deploy/lib64:$PWD/deploy/lib:$LD_LIBRARY_PATH
export VK_ADD_LAYER_PATH=$PWD/deploy/share/vulkan/explicit_layer.d
export VK_INSTANCE_LAYERS=VK_LAYER_ML_Graph_Emulation:VK_LAYER_ML_Tensor_Emulation
```

## Usage on Windows®

You can enable the graph and tensor layers using environment variables only,
without modifying the Vulkan® application. The following environment variables
are used:

- Use the `VK_ADD_LAYER_PATH` environment variable to point at the
  `VkLayer_Graph.json` and `VkLayer_Tensor.json` manifest files.
- You must enable the graph layer before the tensor layer. To do this, use the
  `VK_INSTANCE_LAYERS` environment variable.

If you have installed the ML Emulation Layer for Vulkan® into a deploy folder, use the
following environment variables to enable the layers:

```powershell
$env:VK_LAYER_PATH="$PWD\deploy\bin"
$env:VK_INSTANCE_LAYERS="VK_LAYER_ML_Graph_Emulation;VK_LAYER_ML_Tensor_Emulation"
```

Alternatively, you can use the Windows® registry keys to load the manifest
files. This can be done using the Windows® GUI. Or, if you have installed the
ML Emulation Layer for Vulkan® into a deploy folder, you set the path to the manifest files
using:

```powershell
reg add HKEY_LOCAL_MACHINE\SOFTWARE\Khronos\Vulkan\ExplicitLayers /v `
{ABSOLUTE_PATH}\deploy\bin /t REG_DWORD /d 0 /f

$env:VK_INSTANCE_LAYERS="VK_LAYER_ML_Graph_Emulation;VK_LAYER_ML_Tensor_Emulation"
```

```{note}
If running a Windows® terminal with elevated permissions, `VK_ADD_LAYER_PATH` is ignored
for security reasons. However, if `VK_ADD_LAYER_PATH` is set and not ignored, then Vulkan®
skips searching the registry keys for manifest files.
```

## Building for Android™ (Experimental)

The Android™ NDK toolset is required to build the ML Emulation Layer for Vulkan® for an Android™
device. The Android™ device must have Vulkan® API 1.3 support.

To build the ML Emulation Layer for Vulkan®, run:

```shell
cmake -B build \
   -DCMAKE_TOOLCHAIN_FILE=${NDK}/build/cmake/android.toolchain.cmake \
   -DANDROID_ABI=arm64-v8a                                           \
   -DGLSLANG_PATH=${REPO}/dependencies/glslang                       \
   -DSPIRV_HEADERS_PATH=${REPO}/dependencies/SPIRV-Headers           \
   -DSPIRV_TOOLS_PATH=${REPO}/dependencies/SPIRV-Tools               \
   -DVULKAN_HEADERS_PATH=${REPO}/dependencies/Vulkan-Headers

cmake --build build
```

## Usage on Android™ (Experimental)

You can pack the graph and tensor layer libraries into the Application Package
Kit (APK) or push to the `/data/local/debug/vulkan` directory for Android™ to
discover the ML Emulation Layer for Vulkan®. Applications can enable the layers during Vulkan®
instance creation or you can enable the layers without modifying the application
by using following commands:

```shell
adb shell settings put global enable_gpu_debug_layers 1
adb shell settings put global gpu_debug_app $TARGET_APP_PKG
adb shell settings put global gpu_debug_layers \
    VK_LAYER_ML_Graph_Emulation:VK_LAYER_ML_Tensor_Emulation
```

### APK Packaging

If you want to package the ML Emulation Layer for Vulkan® as an Android™ APK,
set the following variables first:

```shell
export EMULATION_LAYER_ROOT=/path/to/emulation-layer
export NDK=/path/to/android-ndk
export ANDROID_HOME=/path/to/android-sdk
export TARGET_APP_PKG=com.example.targetapp
```

The Android™ packaging flow in `scripts/build.py` requires the Android™ NDK
toolchain for the native build and Gradle 8.4 or later with `ANDROID_HOME` set
for APK generation. The Android™ SDK installation pointed to by
`ANDROID_HOME` should include `build-tools;34.0.0` and
`platforms;android-34`, or other compatible versions. A typical APK packaging
command looks like:

```shell
python3 $EMULATION_LAYER_ROOT/scripts/build.py \
    --build-type Android \
    --target-platform android \
    --cmake-toolchain-for-android $NDK/build/cmake/android.toolchain.cmake \
    --install $EMULATION_LAYER_ROOT/apk_install \
    --package-type apk \
    -j $(nproc)
```

This produces an Android™ project in `apk_package/` and Gradle builds the debug
APK from there. The layer APK package name is currently
`com.arm.ai_ml_emulation_layer_for_vulkan`.

To enable the packaged layers for a target application, use Android™ GPU debug
layer settings:

```shell
adb shell settings put global enable_gpu_debug_layers 1
adb shell settings put global gpu_debug_app $TARGET_APP_PKG
adb shell settings put global gpu_debug_layers \
    VK_LAYER_ML_Graph_Emulation:VK_LAYER_ML_Tensor_Emulation
adb shell settings put global gpu_debug_layer_app \
    com.arm.ai_ml_emulation_layer_for_vulkan
```

If you only want to enable a single layer, the command will likely look like:

```shell
adb shell settings put global gpu_debug_layers VK_LAYER_KHRONOS_validation
```

The layer package must also be visible to the debug app. On Android™ 11 and
later, if the target app does not already query the layer package, add a
package visibility entry such as:

```xml
<queries>
    <package android:name="com.arm.ai_ml_emulation_layer_for_vulkan" />
</queries>
```

Refer to the Android™ validation layer guide for background on APK packaging,
debug layer settings, and package visibility:
[Use Vulkan® validation layers on Android™](https://developer.android.com/ndk/guides/graphics/validation-layer).

## Building for Darwin (Experimental)

Install the [LunarG Vulkan® SDK](https://vulkan.lunarg.com/sdk/home#mac)
to obtain the Vulkan® Loader. Recent SDK releases can also install KosmicKrisp as an opt-in technical preview; check that SDK release's host requirements before
selecting it.

To build the ML Emulation Layer for Vulkan®, run:

```shell
python3 "$SDK_PATH/sw/emulation-layer/scripts/build.py" \
    --install "$SDK_PATH/deploy"
```

For Vulkan® SDK installation and driver requirements, see the
[LunarG getting-started guide](https://vulkan.lunarg.com/doc/view/1.4.350.1/mac/getting_started.html).

## Cross compilation for AArch64 on x86-64 (Experimental)

Shader pre-compilation is required and needs a glslang compiler that runs on
the build host. There are two ways to provide it when cross-compiling:

1. Provide a custom glslang executable. You can direct CMake to a custom
   glslang executable file using the `GLSLANG_EXECUTABLE` option. First, build
   glslang inside its repo. When the repository is initialized using the repo
   manifest, the glslang source is checked out in
   `<repo_root>/dependencies/glslang/` For building glslang, see
   [Building (CMake)](https://github.com/KhronosGroup/glslang?tab=readme-ov-file#building-cmake).

2. Install glslang to the system. Under cross compilation, when no custom
   glslang executable is provided, it will be searched from the system using
   CMake's `find_program`. On Ubuntu, you can install it with
   `sudo apt install glslang-tools` or from the source code following the
   previously mentioned documentation. Note that we require version > 15.4.0,
   which may not yet be available in Ubuntu’s official package repositories.

An example build flow using the option 1 would be:

First, build the glslang standalone under `<repo_root>/dependencies/glslang/`:

```shell
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DENABLE_GLSLANG_BINARIES=ON -DENABLE_OPT=OFF -DBUILD_SHARED_LIBS=OFF

cmake --build build --target glslang-standalone
```

After building, the binary will be at
`<repo_root>/dependencies/glslang/build/StandAlone/glslang`. Then run the
following under `<repo_root>/sw/emulation-layer/`:

```shell
cmake -B build \
   -DCMAKE_TOOLCHAIN_FILE=${REPO}/sw/emulation-layer/cmake/toolchain/linux-aarch64-gcc.cmake \
   -DGLSLANG_PATH=${REPO}/dependencies/glslang \
   -DSPIRV_HEADERS_PATH=${REPO}/dependencies/SPIRV-Headers \
   -DSPIRV_TOOLS_PATH=${REPO}/dependencies/SPIRV-Tools \
   -DVULKAN_HEADERS_PATH=${REPO}/dependencies/Vulkan-Headers \
   -DGLSLANG_EXECUTABLE=${REPO}/dependencies/glslang/build/StandAlone/glslang

cmake --build build
```

## Troubleshooting

### All zero output from AMD GPUs on Linux

Some workloads may cause silent GPU crashes due to timeout errors. You can check
for related kernel messages with the following command:

```shell
dmesg | grep -i amdgpu
```

To change the timeout, follow these steps (applies if your system uses GRUB as
the bootloader):

1. Edit the GRUB configuration file:

   ```shell
   sudo nano /etc/default/grub
   ```

2. Add or modify the `GRUB_CMDLINE_LINUX` line to include a longer timeout value
   in milliseconds:

   ```text
   GRUB_CMDLINE_LINUX="quiet splash amdgpu.lockup_timeout=20000"
   ```

3. Update the GRUB configuration:

   ```shell
   sudo update-grub
   ```

4. Reboot the system:

   ```shell
   sudo reboot
   ```

## PyPI

The ML Emulation Layer for Vulkan® is available on PyPI as the [ai-ml-emulation-layer-for-vulkan](https://pypi.org/project/ai-ml-emulation-layer-for-vulkan) package.

Install the published package:

```bash
pip install ai-ml-emulation-layer-for-vulkan
```

To build and install the host layers from an ML SDK checkout, run from this
repository root:

```bash
pip install .
```

After either installation, print the platform-specific commands that configure
the Vulkan® Loader and enable the graph layer before the tensor layer:

```shell
emulation_layer
```

Run the printed commands in the current shell before starting the Vulkan®
application. The command locates the native libraries and layer manifests
bundled in the installed package; their installation paths do not need to be
configured manually.

## Experimental TOSA 1.x support

The default build supports the established TOSA 1.0 import. To additionally
accept the selected `TOSA.1x.1` SPIR-V™ import, configure CMake with
`-DVMEL_ENABLE_TOSA_1X=ON`, or pass `--enable-tosa-1x` to `scripts/build.py`.

Both imports use the existing TOSA decoder, constructors and shaders. A module
may mix `TOSA.001000.1` and `TOSA.1x.1`; each instruction selects its decoder
using its import ID.

`CONV2D` supports MXFP4, MXFP6, MXFP8 and MXINT8 inputs, weights, or both.
Each block of 32 input channels shares one E8M0 scale across its FP4 (E2M1),
FP6 (E2M3 or E3M2), FP8 (E4M3FN or E5M2), or MXINT8
values. MXINT8 values are signed bytes divided by 64 before applying the
scale. Supply a constant `[1]` tensor containing FP32 zero for each
block-scaled operand. FP16 and BF16 outputs support accumulation in the
output precision or FP32. FP32 outputs use FP32 accumulation. The bias
type matches the output type. Build with matching draft Vulkan® Headers,
SPIR-V™ Headers and SPIR-V™ Tools, including the optimizer fix for
block-scaled types.

`CAST` converts in either direction between ordinary FP16, BF16, FP32 or FP8
(E4M3FN or E5M2) tensors and block-scaled FP4, FP6, FP8 or MXINT8 tensors
with E8M0 scales. Input and output shapes must match, with rank at least one
and an innermost dimension divisible by 32. When producing block-scaled
output, each block's maximum absolute value determines its shared scale
using the TOSA 1.1 scale-selection rule, and values are rounded to
nearest even after scaling. Converting back applies the stored scale to
each value. Conversion between different block-scaled formats is unsupported.

The experimental import also supports block-scaled
`CONCAT` and `RESHAPE` with FP4, FP6, FP8 or MXINT8 values and E8M0 scales.
Nearest `RESIZE` supports the same formats. Inputs and outputs must use the
same value format, with complete blocks of 32 values
along the innermost dimension and matching value/scale planes.
These operations preserve the raw values and their source scales.

- `CONCAT` appends complete value blocks and their scales along the last or an
  outer axis.
- `RESHAPE` preserves the number and order of value blocks and scales. For
  example, reshaping `[2,32]` to `[1,64]` preserves both source scales.
- Nearest `RESIZE` copies the selected source values and scales in NHWC layout,
  preserving the batch and channel dimensions.

Layout operations support block-scaled graph inputs, outputs and intermediates.
Scaled bilinear `RESIZE` is unsupported. Invalid formats or block groupings are
rejected during graph-pipeline creation.

Supplying optional operands to `CAST`, `GATHER` or `SCATTER` is unsupported,
including explicitly supplied defaults. These forms, unknown operation
opcodes and unknown TOSA imports (including `TOSA.001001.1`) are rejected
with a Vulkan® graph-pipeline creation error. EL does not advertise full
TOSA 1.x conformance.

Pipeline creation assumes valid SPIR-V™ modules, operation operands and
resource bindings. Validation remains the caller's responsibility; EL does
not enable the Tools validator. Decoder exceptions are logged and returned as
Vulkan® errors, but this does not guarantee rejection of arbitrary malformed
input.

## Known Limitations

- Optimal image/tensor aliasing is emulated using linear images. All images and
  tensors sharing an aliased memory range must be bound before initializing tensor
  contents, writing tensor descriptors, or recording commands that use the tensor.
  Binding additional aliases after this point is unsupported.
- Descriptor capture/replay is unsupported for image-aliased tensors.
- Data graph pipeline creation without a shader module is not supported.
- Accuracy of MATMUL computation might be incorrect for mixed reduce float types
  such as fp8e5m2xfp8e4m3 and fp8e4m3xfp8e5m2.
- Usage of the 'shaderFloat64' feature requires support from the underlying ICD.
  This relates to high-precision types. Support of it can be checked with:

  ```bash
  vulkaninfo 2>&1 | grep -e 'shaderFloat64\|deviceName'
  ```

  If this feature is not available, add the `--use-float-as-double` flag to
  the build script command to use 32-bit `float` instead of `double`.
  This behavior is automatically enabled on Darwin and Android™.

### Tensor shader lowering

The tensor layer translates TensorARM shader instructions into buffer accesses
that the underlying Vulkan® driver can execute. Previously, SPIRV-Cross generated
GLSL implementing those accesses, and glslang compiled that GLSL back to SPIR-V™.
The layer now uses a SPIRV-Tools pass to rewrite the SPIR-V™ directly, for both
graph-generated shaders and shaders supplied by applications.

The SPIRV-Cross/GLSL lowering implementation, its SPIRV-Cross build dependency,
and the experimental switch between the two methods have been removed. Direct
SPIR-V™ lowering is now the only tensor lowering path; unsupported shaders do
not fall back to the previous implementation.

Direct SPIR-V™ lowering does not yet support the following TensorARM constructs:

- Specialization constants or expressions selecting the dimension queried by
  `OpTensorQuerySizeARM`.
- Specialization constants or expressions controlling the number of elements
  read or written by one array-valued tensor access.
- Functions returning tensor values or pointers to tensors.
- `OpCopyObject` applied to tensor values or pointers to tensors.
- Tensor memory qualifiers such as `Coherent` and `Volatile` on variables or
  function parameters.
- The `MakeElementAvailableARM`, `MakeElementVisibleARM`, and
  `NonPrivateElementARM` tensor access operands.

Shaders using these constructs are rejected with a diagnostic and
`VK_ERROR_UNKNOWN` during shader-module creation or pipeline creation with an
inline shader module. Specialization-controlled tensor ranks and tensor
descriptor-array lengths are supported.

Some of these constructs were accepted by the previous SPIRV-Cross/GLSL
lowering, so this migration does not preserve every previously supported shader
form. Passing the reviewed Vulkan tensor CTS cases does not establish support
for these additional constructs.

### Darwin driver limitations

Optical-flow workloads are not currently supported on Darwin. MoltenVK and
KosmicKrisp also expose different optional Vulkan® features, so a workload can
be supported by one driver and rejected by the other. Check `vulkaninfo` and
the selected driver's release notes when a required extension is unavailable.

MoltenVK does not have full Vulkan® coverage. Some notable issues are:

- Several Vulkan® extensions are not available in MoltenVK, e.g. [custom border color](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_custom_border_color.html).
- High-precision types in buffers/push constants is currently not supported, which forces lower precision to be used instead.
- Passing Shader Storage Buffer Objects, SSBOs, to functions is currently not supported in MoltenVK.

KosmicKrisp is a technical preview with stricter requirements. Timestamp-based graph profiling is unavailable when its
selected queue reports `timestampValidBits` as zero.

## License

The ML Emulation Layer for Vulkan® is distributed under the software licenses in
LICENSES directory.

## Trademark notice

Arm® is a registered trademark of Arm Limited (or its subsidiaries) in the US
and/or elsewhere.

Khronos® and Vulkan® are registered trademarks, and SPIR-V™ is a trademark of
[The Khronos Group Inc.](https://www.khronos.org/legal/trademarks/).
