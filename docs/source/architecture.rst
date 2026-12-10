.. _emulation-layer-architecture:

Emulation Layer architecture
============================

The ML Emulation Layer for Vulkan® implements ML extensions using Vulkan®
compute. The graph layer turns graph operations into compute pipelines; the
tensor layer represents tensor data with buffers and translates tensor accesses
in compute shaders into buffer accesses. The underlying Vulkan® implementation
executes the resulting commands.

Graph pipeline creation prepares reusable compute state. A graph session
provides intermediate tensors and their memory bindings for execution. The
application supplies external resources, records graph dispatches, and submits
the command buffer through the usual Vulkan® APIs.

The :doc:`support` page lists supported extensions and instruction sets;
:doc:`data_graph` and :doc:`tensor` describe their API surfaces. See :doc:`usage`
for layer configuration and :doc:`limitations` for platform constraints.

Layer integration
-----------------

The tensor layer, ``VK_LAYER_ML_Tensor_Emulation``, implements
``VK_ARM_tensors``. It provides tensor objects, views, queries, memory binding,
and tensor-aware compute shader processing. Applications can use this layer
on its own for tensor compute workloads.

The graph layer, ``VK_LAYER_ML_Graph_Emulation``, implements
``VK_ARM_data_graph`` and its TOSA and optical-flow extensions. Graph SPIR-V™
processing handles the supported TOSA and Motion Engine instruction sets;
optical flow has a distinct internal implementation behind the same graph API.
The graph layer creates compute execution structures and records commands for
graph dispatches. It requires ``VK_LAYER_ML_Tensor_Emulation`` and the
underlying Vulkan® 1.3 device's ``synchronization2`` feature. Graph recording
uses the core ``vkCmdPipelineBarrier2`` command. When the application enables
``VK_ARM_data_graph_optical_flow``, the graph layer adds the underlying
``VK_KHR_push_descriptor`` extension to the device creation request if needed.

Neither layer converts framework models, such as PyTorch or TensorFlow models,
or reads VGF containers. Conversion and container decoding happen before the
application submits Vulkan® workloads. The layers implement the Vulkan® APIs
defined by their extensions and intercept supporting core Vulkan® calls; the
application does not call a separate emulation-specific execution API. Native
ML extension support is not required from the underlying implementation for
the functionality supplied by the enabled layers.

Loader integration
~~~~~~~~~~~~~~~~~~

Each layer is a shared library with a Vulkan® layer manifest. The loader uses
these manifests to discover the layer names and libraries. Enabling a layer
in the instance creation configuration, or through the loader's environment
configuration, asks the loader to insert it into the application's Vulkan®
call chain. Applications use the same Vulkan® commands and structures as they
would with native extension support; enabling emulation does not change how
they call those APIs.

.. figure:: assets/diagrams/emulation-layer-context.svg
   :name: emu-emulation-layer-context
   :align: center
   :alt: An application calls the Vulkan® loader. A stack shows graph emulation above tensor emulation and the underlying implementation. Additional paths connect the loader to tensor emulation and the underlying implementation directly, bypassing layer handling where appropriate.
   :width: 696px

   Graph emulation uses tensor emulation; other calls can bypass layer handling.

Enable the graph layer before the tensor layer when both are used. In this
order, tensor API calls made by graph emulation reach tensor emulation below
it. For direct tensor compute, enabling the tensor layer is sufficient; both
layers can also remain enabled. See :doc:`usage` for the configuration details.

Applications and the loader obtain Vulkan® command function pointers through
`vkGetInstanceProcAddr
<https://docs.vulkan.org/refpages/latest/refpages/source/vkGetInstanceProcAddr.html>`_
and `vkGetDeviceProcAddr
<https://docs.vulkan.org/refpages/latest/refpages/source/vkGetDeviceProcAddr.html>`_.
Each layer provides implementations of these lookup functions, returning its
own handlers for commands it intercepts. These include its extension commands
and supporting Vulkan® commands for object creation, descriptor updates, and
command recording. Commands that a layer does not intercept are resolved
through the next layer or the underlying implementation. The diagram shows
representative paths through this call chain.

Shared layer infrastructure maintains instance and device dispatch state and
tracks associated queues and command buffers. Graph and tensor implementations
add their own object state and interception behavior. Calls to lower layers
use the next dispatch functions, allowing emulated operations to be implemented
with underlying Vulkan® resources and compute commands.

Capabilities and device creation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Treat the Vulkan® implementation exposed through the enabled layers as the
target implementation: query its capabilities and follow the same API contracts
as for a device providing the extensions natively. Enable the layers before
querying support, then select the required extensions, features, formats, and
queues. Create the device, resources, pipelines, and graph sessions required by
that workload. Follow :doc:`usage` for layer configuration and :doc:`limitations`
when selecting a workload or investigating unsupported behavior.

The layers augment device-extension enumeration and intercept the relevant
feature, property, and format queries. Some reported capabilities are supplied
by emulation; others are derived from the underlying implementation. For
example, the graph layer adds the data-graph queue flag to queue families
that support compute. Tensor limits and optional descriptor-indexing features
are constrained by the underlying buffer and descriptor capabilities.

Applications must also query operation-specific support. Graph execution,
TOSA instruction sets, optical flow, and tensor shader access have different
constraints; advertising an extension name alone does not establish that a
particular combination of operations, data types, and resource formats will
work. The detailed query surfaces are listed in :doc:`data_graph` and
:doc:`tensor`.

At device creation, the layers adapt the requested extension and feature
structures for the next implementation. Shared infrastructure removes
layer-implemented extension names from the forwarded extension list and adds
required lower-level extensions. The layer implementations consume their ML
feature structures and translate applicable feature requests into underlying
requirements. This lets an application request emulated ML functionality
without asking the driver to implement those extension names itself.

The underlying implementation still executes the compute work and provides
memory, queues, and the other Vulkan® capabilities required by that work.
Enabling a layer does not supply every optional feature or make every workload
supported. The current device-creation path requires Vulkan® 1.3 when a
layer-provided ML extension is enabled.

Tensor emulation
----------------

Tensor emulation supplies the storage and shader-access model used by both
direct tensor compute and the graph layer's generated compute workloads.

Buffer-backed tensor data
~~~~~~~~~~~~~~~~~~~~~~~~~

For an ordinary tensor, ``TensorARM`` creates a ``VkBuffer`` for the tensor
elements. ``vkBindTensorMemoryARM`` binds that buffer to the supplied
``VkDeviceMemory`` and offset. A tensor view refers to this tensor and provides
the descriptor representation used when binding it to a shader.

.. figure:: assets/diagrams/tensor-buffer-mapping.svg
   :name: emu-tensor-buffer-mapping
   :align: center
   :alt: An ordinary tensor view supplies a uniform metadata buffer containing address, dimensions and strides. The compute shader uses this metadata to read and write a separate tensor data buffer bound to device memory.
   :width: 270px

   Ordinary tensors use separate descriptor metadata and element storage.

Tensor descriptors are backed by small uniform buffers containing the tensor
data address, dimensions, and strides. They describe the elements; the elements
themselves remain in the tensor's storage buffer. The translated shader uses
that metadata to calculate element offsets and perform buffer loads and stores.
The lowered accesses use buffer device addresses to reach the tensor data.

Creating a tensor creates a buffer object but does not allocate memory for its
elements. The caller supplies and binds the ``VkDeviceMemory`` allocation.
Tensor views have small metadata buffers allocated by the tensor layer; these
do not take ownership of the element allocations. Passing a tensor between
compute stages uses the bound data in place and does not imply a host copy per
dispatch. Graph constants and intermediate tensor storage are described in
:ref:`Pipeline and session state`.

Experimental block-scaled tensors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Builds using draft Vulkan® headers that define ``VK_ARM_tensors2`` expose
experimental planar block-scaled storage through that extension and its
``tensorBlockScaled`` feature. A scaled tensor has a values buffer and a
scales buffer. The caller queries memory requirements and binds memory for
each plane. A tensor view stores the address, dimensions, and strides of
each plane in its metadata buffer.

Tensor format queries for the E8M0 scale format advertise transfer source,
transfer destination, and data-graph support. For supported block-scaled graph
operators, the graph layer lowers scale accesses internally. That path also
requires the experimental TOSA import described under
:ref:`Experimental TOSA graph execution`.

Tensor shader processing
~~~~~~~~~~~~~~~~~~~~~~~~

Tensor-aware compute shaders can be supplied by an application or created by
the graph layer. In both cases, tensor emulation translates their tensor
instructions into buffer accesses before the underlying implementation creates
the compute pipeline.

The tensor layer uses a SPIRV-Tools pass to lower TensorARM instructions directly
in SPIR-V™. Tensor interfaces become metadata-buffer descriptors, and tensor
reads, writes, and size queries use that metadata.

Graph pipeline construction
---------------------------

The following flows describe graph SPIR-V™ using supported instruction sets.
Optical-flow single-node pipelines enter through the same creation API but
select a separate implementation; they do not run the SPIR-V™ graph-processing
pass shown here. See :doc:`data_graph` for the supported paths and API surface.

An application supplies a graph module, constant data, and resource metadata
through ``VkDataGraphPipelineCreateInfoARM``, its ``pResourceInfos`` array, and
associated ``pNext`` structures. Descriptor set layouts and a pipeline layout
describe the graph's external interface. Resource metadata supplies the tensor
format, dimensions, and strides for each descriptor set, binding, and array
element; the application binds the actual input and output resources later.

``vkCreateDataGraphPipelinesARM`` selects the graph or optical-flow path from
its creation structures. For a graph, the shader-module creation structure
provides constants identified by integer IDs and the module to process. The
implementation accepts a graph shader-module handle created through its
intercepted ``vkCreateShaderModule`` or inline SPIR-V™ in a
``VkShaderModuleCreateInfo`` on the creation chain. It copies resource
descriptions into internal tensor metadata and initializes pipeline-owned
constant tensors from the supplied data.

.. figure:: assets/diagrams/graph-pipeline-construction.svg
   :name: emu-graph-pipeline-construction
   :align: center
   :alt: The application supplies a graph module, resource metadata and constants. The graph layer runs specialization and graph processing, whose instruction-set decoders build compute state, then creates constant descriptors and returns a pipeline.
   :width: 705.5px

   Graph pipeline creation builds reusable compute state from graph SPIR-V™.

During ``vkCreateDataGraphPipelinesARM``, the graph layer checks the module's
extended instruction-set imports and creates a SPIRV-Tools ``Optimizer``. It
registers any required specialization-constant processing passes followed by
``GraphPassExtInst``, then calls ``Optimizer::Run`` on the supplied SPIR-V™.
A shared graph context resolves constants and input/output tensors. The
instruction-set registry selects the TOSA or Motion Engine decoder for each extended
instruction import, and the decoder builds the corresponding compute operations.

The resulting ``GraphPipeline`` retains ordered compute operations, their
internal layouts, tensor metadata, and constants. Compute implementations use
embedded shader variants and the supplied Vulkan® pipeline cache handle where
applicable. Graph processing constructs execution state as a side effect of
the pass; the optimizer's output module is not the graph's execution product.
The layer copies the metadata and constant data it needs into this internal
state. The application follows the Vulkan® lifetime rules for its original
objects and input structures.

Experimental TOSA graph execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``VMEL_ENABLE_TOSA_1X`` is a CMake option that defaults to ``OFF``. Enabling
it lets the graph layer accept experimental ``TOSA.1x.1`` imports alongside
``TOSA.001000.1``. Both imports use the existing TOSA decoder. A module can
use both imports, and each instruction selects its decoder by import ID.

Block-scaled graph execution requires this option and matching draft Vulkan®
Headers, SPIR-V™ Headers, and SPIRV-Tools with the block-scaled type support
used by the graph optimizer. The experimental import accepts block-scaled
``CONV2D``, ``CONCAT``, ``RESHAPE``, ``CAST``, and nearest ``RESIZE``. Supported value
formats and platform requirements depend on the operator.

``CAST`` converts in either direction between ordinary FP16, BF16, FP32 or
FP8 (E4M3FN or E5M2) tensors and block-scaled FP4, FP6, FP8 or MXINT8 tensors
with E8M0 scales. Input and output shapes must match, with rank at least one
and an innermost dimension divisible by 32. Exactly one operand must be
block-scaled; direct block-scaled-to-block-scaled casts are unsupported.

Shader generation and selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The graph layer implements supported TOSA and Motion Engine operations as
separate compute workloads. Instruction-set decoders resolve each operation's
input/output tensors and attributes, then call the corresponding
``GraphPipeline`` factory. The factory constructs compute implementation
objects with an internal descriptor layout, shader module, and compute pipeline.
Those objects become the graph's ordered execution stages.

The graph kernels are authored as GLSL templates under ``graph/shaders/graph_op``.
During the layer build, CMake combines each kernel with shared GLSL support,
substitutes arithmetic/storage types and other variant definitions, and invokes
glslang to produce tensor-aware SPIR-V™. Generated C++ arrays and a shader
registry embed those binaries in the layer. The installed library therefore
carries its graph kernel variants.

At graph pipeline creation, each compute implementation selects an embedded
variant through ``PipelineCache::lookup``, supplies applicable specialization
constants, and retains push-constant data for later command recording. The
lookup uses the embedded shader registry independently of the Vulkan® pipeline
cache. The graph layer warns that it does not support an external graph
pipeline cache. It forwards the supplied handle to the underlying compute
pipeline creation calls where applicable.

The selected binaries still contain tensor instructions. The tensor layer
translates these as described in :ref:`Tensor shader processing`; compiling
graph templates during the build and translating tensor instructions during
pipeline creation are distinct steps.

Operator emulation with compute shaders
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

TOSA ``CONV2D`` illustrates how an operator becomes a compute workload. Its
decoder resolves the input, weights, bias, and output tensors, then calls
``makeConv2D`` to construct a ``Conv2D`` implementation. The internal descriptor
map binds these four tensors to the kernel. Input, weight, output, and
accumulator arithmetic types select the embedded shader variant; padding,
stride, dilation, and input/weight zero points are retained as push-constant
data for command recording.

When the recorded workload executes, the convolution shader reads input and
weight values, accumulates their products, adds the bias, and writes the output
tensor. Its dispatch geometry comes from the output dimensions. If the work
exceeds the device's workgroup-count limits, ``Conv2D`` records several
dispatches with output-position offsets identifying each portion of the work.

Some other TOSA operations illustrate different compute patterns:

* ``REDUCE_SUM`` uses the shared ``Reduce`` implementation, selecting a shader
  variant for summation and the input tensor's arithmetic type. Tensor rank is a
  specialization constant, and the reduction axis is push-constant data. Each
  shader invocation computes an output element by reading and summing input
  elements along that axis.
* ``CONCAT`` creates a ``Concat`` compute stage for each input tensor. The stages
  share the output tensor, with the concatenation axis and a cumulative output
  offset supplied as push constants. Each stage copies its input elements into
  the corresponding region of the output tensor.

Motion Engine's sum-of-absolute-differences operations use the same compute
infrastructure through ``BlockMatch``. Its shader variants write best-match
vectors (``MIN_SAD``), vectors and costs (``MIN_SAD_COST``), or candidate costs
(``RAW_SAD``). Kernel and search geometry become specialization constants.

These examples show why stage and dispatch counts can differ from graph
operation counts. Structural graph instructions such as composite-result
extraction resolve tensor references without adding another compute kernel.
The resulting compute stages are retained by the graph pipeline; recording
them for execution requires a session and bound resources.

Graph execution
---------------

Executing a prepared graph connects its reusable compute state to session
memory and application resources before recording commands.

Pipeline and session state
~~~~~~~~~~~~~~~~~~~~~~~~~~

A graph pipeline contains reusable compute state and constant tensors. Each
``DataGraphPipelineSessionARM`` retains a shared reference to that pipeline and
creates its own intermediate tensor instances, descriptor sets, and memory
planner. The pipeline describes the intermediates; the session instantiates
their storage bindings.

On the experimental block-scaled graph path, the pipeline initializes both
planes of each scaled constant from the supplied values-first payload. The
session plans memory for both planes of each scaled intermediate and binds
them at their respective offsets within the transient allocation.

.. figure:: assets/diagrams/graph-state-ownership.svg
   :name: emu-graph-state-ownership
   :align: center
   :alt: A session retains a graph pipeline and owns intermediate tensors, descriptors and a memory planner. The pipeline owns compute state and constants. The application owns external resources and session memory, which it binds to the session.
   :width: 401px

   Session state retains compiled pipeline state and uses caller-owned backing.

Pipeline constant allocations are created and initialized by the library and
released with the internal graph pipeline. Session tensor objects and
descriptors are managed by the session, but the application allocates the
``VkDeviceMemory`` used for session intermediates. Binding that memory does
not transfer allocation ownership. External input/output tensors, their views,
and their memory likewise remain application resources.

The internal shared reference explains how sessions reach compiled state; it
does not relax public object-lifetime or synchronization requirements. The
application must keep resources and bound memory valid while recorded work
can use them, complete that work before releasing them, and destroy its public
objects according to the API contracts.

Session memory preparation
~~~~~~~~~~~~~~~~~~~~~~~~~~

Session creation constructs intermediate descriptors and a memory plan. The
default ``IntervalMemoryPlanner`` derives tensor live intervals from compute
execution order and tensor dependencies, then assigns aligned offsets. Tensors
whose live intervals do not overlap can reuse memory; the requirement is
therefore not simply the sum of all intermediate tensor sizes. Tensors for
which no live interval was inferred are handled conservatively by the planner.
Set ``VMEL_MEMORY_PLANNER`` to ``Linear`` or ``BestFit`` to select an
alternative planner. If the variable is unset or has any other value, the
interval planner is used.

This sequence covers graphs using SPIR-V™ extended instructions, rather than
the separate optical-flow preparation path.

.. figure:: assets/diagrams/graph-session-preparation.svg
   :name: emu-graph-session-preparation
   :align: center
   :alt: The application creates a session, enumerates bind-point requirements, and for each reported memory requirement allocates suitable memory and binds it. The layer applies planned tensor offsets and updates session descriptors.
   :width: 500.5px

   Session creation, requirement queries, allocation and binding for SPIR-V™ graphs.

The application first enumerates bind-point requirements with
``vkGetDataGraphPipelineSessionBindPointRequirementsARM``. The SPIR-V™
graph path reports a transient memory bind point when its planned size is
nonzero; a graph needing no intermediate memory can report no bind points.
For each reported requirement, the application queries
``vkGetDataGraphPipelineSessionMemoryRequirementsARM`` and chooses memory
satisfying its size, alignment, and memory-type constraints.

``vkBindDataGraphPipelineSessionMemoryARM`` supplies the allocation and base
offset. The planner binds each intermediate at its assigned offset relative
to that base, and the layer updates the session's compute descriptors. Constants
and external tensors are outside this transient allocation. Optical-flow
sessions can also report an optical-flow cache bind point when requested;
that lifecycle is separate from the SPIR-V™ graph flow described here.

Descriptor mapping and dispatch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Application descriptor sets express graph bindings. Tensor descriptor writes
use ``VkWriteDescriptorSetTensorARM`` to supply tensor views; the graph layer
tracks those views by descriptor binding and by index within that binding's
application descriptor array. ``VkWriteDescriptorSet.dstArrayElement`` selects
the first array entry being written, and ``VkWriteDescriptorSetTensorARM.pTensorViews``
supplies the views for consecutive entries. For example, a write with
``dstArrayElement = 2`` and one tensor view updates element 2 of that binding.
The layer's compute implementations have their own pipeline layouts and
descriptor coordinates. A single graph resource may therefore feed multiple internal compute bindings.

On first use for a graph pipeline and graph set, the layer creates the required
external compute descriptor sets and resolves the tracked tensor views into
them. The layer caches these mappings on the tracked application descriptor
set by graph pipeline and set. A tensor array write must refresh the cached
compute bindings for every entry in the written range, starting at
``dstArrayElement`` and spanning ``descriptorCount`` elements. The current graph
layer tracks the full range but refreshes only its first cached entry after
initial materialization. This implementation limitation can leave later entries
stale after a multi-element write.
Using update-after-bind descriptors with a graph pipeline requires the
``dataGraphUpdateAfterBind`` feature and the appropriate update-after-bind
descriptor flags. Vulkan® resource lifetime and synchronization rules still
apply.

Command recording and submission
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following sequence shows command recording, rather than GPU execution.
Submission takes place afterwards under application control.

.. figure:: assets/diagrams/graph-dispatch.svg
   :name: emu-graph-dispatch
   :align: center
   :alt: The application updates tensor descriptors, binds graph state and dispatches a session. The graph layer resolves external compute descriptors, combines constants and session descriptors, and records compute operations. The application later submits the command buffer.
   :width: 681px

   Graph dispatch records compute work; the application submits later.

At ``vkCmdDispatchDataGraphARM``, the session identifies the graph pipeline.
The layer combines three descriptor maps: pipeline constants, session
intermediates, and application external resources. Map entries are keyed by
internal compute pipeline layout and descriptor set, allowing each operation
to retrieve its own bindings.

The pipeline then walks its ordered compute operations. Their recording path
binds compute pipelines and descriptors, pushes applicable constants, inserts
tensor dependency barriers for inputs, and records compute dispatches. The
tensor layer translates the tensor operations and supporting calls to the
underlying implementation. This happens while recording the application's
command buffer; graph dispatch does not submit that buffer or wait for it.

The application controls submission, completion, and synchronization with
uploads, downloads, and other rendering or compute work. Internal graph
barriers handle the emulated operations' dependencies and do not establish
all dependencies with surrounding application work.

Set ``VMEL_GRAPH_PROFILING=1`` to record per-pipeline timestamps for internal
compute dispatches on a queue family with timestamp support. The graph layer
collects completed samples at fence or idle synchronization points and when
queried through the graph pipeline property, which returns timing data as JSON.

Queue submission normally remains asynchronous, but profiling can introduce
host waits. When a profiled command buffer is resubmitted and earlier timestamp
results are still unavailable, the layer calls ``vkQueueWaitIdle`` on the queues
of those earlier submissions before forwarding the new submission. It collects
those results before the recorded timestamp-query slots are reused.

Querying the layer-private graph-profiling property through
``vkGetDataGraphPipelinePropertiesARM`` calls ``vkDeviceWaitIdle`` before
collecting results. This device-wide wait can also block on unrelated work on
the same device. Profiling can therefore stall host progress even when the
application does not explicitly request a queue or device idle wait.
