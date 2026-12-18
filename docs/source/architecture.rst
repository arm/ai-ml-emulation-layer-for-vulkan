.. _emulation-layer-architecture:

Emulation Layer architecture
============================

The ML Emulation Layer for Vulkan® implements ML extensions using Vulkan®
compute. The graph layer turns graph operations into compute pipelines. The
tensor layer represents tensor data with buffers and translates tensor accesses
in compute shaders into buffer accesses. The underlying Vulkan® implementation
executes the resulting commands.

For a SPIR-V™ graph, pipeline creation prepares reusable compute state. The
session provides intermediate tensors and their memory bindings. For a
single-node optical-flow pipeline, the pipeline stores the configuration and
the session creates the compute pipelines and internal images. In both cases,
the application supplies external resources, records graph dispatches, and
submits the command buffer through the Vulkan® API.

You can find more information on the following pages:

* The :doc:`support` page lists the supported extensions and instruction sets.
* The :doc:`data_graph` and the :doc:`tensor` pages describe the available API
  surfaces.
* The :doc:`usage` page describes the layer configuration.
* The :doc:`limitations` page describes platform constraints.

Layer integration
-----------------

The ``VK_LAYER_ML_Tensor_Emulation`` tensor layer implements
``VK_ARM_tensors``. It provides tensor objects, views, queries, memory binding,
and tensor-aware compute shader processing. Applications can use this layer for
tensor compute workloads.

The ``VK_LAYER_ML_Graph_Emulation`` graph layer implements ``VK_ARM_data_graph``
and the related Tensor Operator Set Architecture (TOSA) and optical-flow
extensions. Graph SPIR-V™ processing handles the supported TOSA and Motion
Engine instruction sets. Optical flow has a distinct internal implementation
behind the same graph API. The graph layer creates the compute execution
structures and records commands for graph dispatches. It requires
``VK_LAYER_ML_Tensor_Emulation`` and the ``synchronization2`` feature of the
underlying Vulkan® 1.3 device. Graph recording uses the core
``vkCmdPipelineBarrier2`` command. When the application enables
``VK_ARM_data_graph_optical_flow``, the graph layer adds the underlying
``VK_KHR_push_descriptor`` extension to the device creation request if needed.

These layers do not convert framework models, such as PyTorch or TensorFlow
models, or read VGF containers. Framework conversion and container decoding
happen before the application submits Vulkan® workloads. The layers implement
the Vulkan® APIs defined by their extensions and intercept the supporting core
Vulkan® calls. The application does not call a separate emulation-specific
execution API. Native ML extension support is not required from the underlying
implementation to use the enabled layers.

Loader integration
~~~~~~~~~~~~~~~~~~

Each layer is a shared library with a Vulkan® layer manifest. The loader uses
these manifests to discover the layer names and libraries. You can enable a
layer in the instance creation configuration or through the loader's environment
configuration. The loader inserts the enabled layers into the Vulkan® call chain
of the application. Applications use the same Vulkan® commands and structures as
they would with native extension support.

Enable the graph layer before the tensor layer if you use both. In this order,
tensor API calls made by graph emulation reach tensor emulation. For direct
tensor compute, enabling the tensor layer is sufficient, but both layers can
also remain enabled. See the :doc:`usage` page for configuration details.

Applications and the loader obtain Vulkan® command function pointers through the
`vkGetInstanceProcAddr
<https://docs.vulkan.org/refpages/latest/refpages/source/vkGetInstanceProcAddr.html>`_
and the `vkGetDeviceProcAddr
<https://docs.vulkan.org/refpages/latest/refpages/source/vkGetDeviceProcAddr.html>`_
functions. Each layer provides implementations of these lookup functions,
returning its own handlers for commands it intercepts. The layers intercept
their extension commands and supporting Vulkan® commands for object creation,
descriptor updates, and command recording. Commands that a layer does not
intercept are resolved through the next layer or the underlying implementation.
The diagram below shows the possible paths through this call chain.

.. figure:: assets/diagrams/emulation-layer-context.svg
   :name: emu-emulation-layer-context
   :align: center
   :alt: An application calls the Vulkan® loader. A stack shows graph emulation
         above tensor emulation and the underlying implementation. Additional
         paths connect the loader to tensor emulation and the underlying
         implementation directly, bypassing layer handling where appropriate.
   :width: 696px

   Graph emulation uses tensor emulation; other calls can bypass layer handling.

The shared layer infrastructure maintains the instance and device dispatch state
and tracks associated queues and command buffers. Graph and tensor
implementations add their own object state and interception behavior. Calls to
lower layers use the dispatch functions provided by the next layer, allowing
emulated operations to be implemented using underlying Vulkan® resources and
compute commands.

Capabilities and device creation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Treat the Vulkan® implementation exposed through the enabled layers as the
target implementation:

1. Enable the layers before querying support. See the :doc:`usage` page for
   layer configuration.
2. Query capabilities and select the required extensions, features, formats,
   and queues. Follow the same API contracts as for a device providing the
   extensions natively. See the :doc:`limitations` page when selecting a
   workload or investigating unsupported behavior.
3. Create the device, resources, pipelines, and graph sessions required by
   the workload.

The layers augment device-extension enumeration and intercept the relevant
feature, property, and format queries. Some reported capabilities are supplied
by emulation, others are derived from the underlying implementation. For
example, the graph layer adds the data-graph queue flag to queue families
that support compute. Tensor limits and optional descriptor-indexing features
are constrained by the underlying buffer and descriptor capabilities.

Applications must also query operation-specific support. Advertising an
extension name alone does not ensure that any combination of operations, data
types, and resource formats is supported. Graph execution, TOSA instruction
sets, optical flow, and tensor shader access have different constraints. The
detailed query surfaces are listed in the :doc:`data_graph` and the
:doc:`tensor` pages.

At device creation the layers adapt the requested extension and feature
structures for the implementation of the next layer. The shared infrastructure
removes layer-implemented extension names from the forwarded extension list and
adds required lower-level extensions. The layer implementations consume their ML
feature structures and translate the applicable feature requests into a format
required by the underlying implementation. This lets an application request
emulated ML functionality without asking the driver to implement the required
extension names itself.

The underlying implementation still executes the compute work and provides
memory, queues, and the other Vulkan® capabilities required by that work.
Enabling a layer does not supply every optional feature or make every workload
supported. The current device-creation path requires Vulkan® 1.3 when a
layer-provided ML extension is enabled.

Tensor emulation
----------------

Tensor emulation supplies the storage and shader-access model used by both
direct tensor compute and the generated compute workloads of the graph layer.

Buffer-backed tensor data
~~~~~~~~~~~~~~~~~~~~~~~~~

For an ordinary tensor, ``TensorARM`` creates a ``VkBuffer`` for the tensor
elements. ``vkBindTensorMemoryARM`` binds that buffer to the supplied
``VkDeviceMemory`` and offset. A tensor view refers to the tensor and provides
the descriptor representation used when binding it to a shader.

.. figure:: assets/diagrams/tensor-buffer-mapping.svg
   :name: emu-tensor-buffer-mapping
   :align: center
   :alt: An ordinary tensor view supplies a uniform metadata buffer containing
         address, dimensions and strides. The compute shader uses this metadata
         to read and write a separate tensor data buffer bound to device memory.
   :width: 270px

   Ordinary tensors use separate descriptor metadata and element storage.

Tensor descriptors are backed by small, uniform buffers containing the tensor
data address, dimensions, and strides. They are only descriptors of the
elements, the elements themselves remain in the storage buffer of the tensor.
The translated shader uses that metadata to calculate element offsets and
perform buffer loads and stores. The lowered accesses use buffer device
addresses to reach the tensor data.

Creating a tensor creates a buffer object but does not allocate memory for its
elements. The caller supplies and binds the ``VkDeviceMemory`` allocation.
Tensor views have small metadata buffers allocated by the tensor layer, but the
buffers do not take ownership of the element allocations. Passing a tensor
between compute stages uses the bound data in place and does not imply a host
copy per dispatch. Graph constants and intermediate tensor storage are
described in the
:ref:`Pipeline and session resource ownership <pipeline-and-session-state>`
section.

Experimental block-scaled tensors
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Builds using draft Vulkan® headers that define ``VK_ARM_tensors2`` can expose
experimental planar block-scaled storage. The layer reports the
``tensorBlockScaled`` feature when the underlying device supports
``shaderInt64``, ``storageBuffer8BitAccess``, and ``bufferDeviceAddress``. A
scaled tensor has a values buffer and a scales buffer. The caller queries the
memory requirements and binds memory for each plane. A tensor view stores the
address, dimensions, and strides of each plane in its metadata buffer.

Tensor format queries for the E8M0 scale format advertise transfer source,
transfer destination, and data-graph support. For supported block-scaled graph
operators, the graph layer lowers scale accesses internally. That path also
requires the experimental TOSA import described in the
:ref:`Experimental TOSA graph execution` chapter.

Tensor shader processing
~~~~~~~~~~~~~~~~~~~~~~~~

Tensor-aware compute shaders can be supplied by an application or created by
the graph layer. In both cases, tensor emulation translates the tensor
instructions into buffer accesses before the underlying implementation creates
the compute pipeline.

The tensor layer uses a SPIRV-Tools pass to lower TensorARM instructions
directly in SPIR-V™. Tensor interfaces become metadata-buffer descriptors, and
tensor reads, writes, and size queries use that metadata.

Graph pipeline construction
---------------------------

The following flows describe graph SPIR-V™ using supported instruction sets.
Optical-flow single-node pipelines enter through the same creation API but
select a separate implementation, not the SPIR-V™ graph-processing pass shown
here. See the :doc:`data_graph` page for the supported paths and the API
surface.

For a SPIR-V™ graph, the application supplies external resource metadata through
``VkDataGraphPipelineCreateInfoARM::pResourceInfos`` and the ``pNext`` chains of
its entries. Descriptor set layouts and a pipeline layout describe the graph's
external interface. The metadata supplies the tensor format, dimensions, and any
explicit strides for each descriptor set, binding, and array element. The
application binds the input and output resources later.

The application supplies constants identified by integer IDs and the graph
shader-module handle in ``VkDataGraphPipelineShaderModuleCreateInfoARM`` on the
pipeline creation chain. The handle comes from the layer's intercepted
``vkCreateShaderModule`` call. To supply inline SPIR-V™, the application sets
``module`` to ``VK_NULL_HANDLE`` and adds ``VkShaderModuleCreateInfo`` to the
pipeline creation chain. The graph layer copies the resource descriptions into
internal tensor metadata and initializes pipeline-owned constant tensors from
the supplied data.

.. figure:: assets/diagrams/graph-pipeline-construction.svg
   :name: emu-graph-pipeline-construction
   :align: center
   :alt: The application supplies a graph module, resource metadata and
         constants. The graph layer runs specialization and graph processing,
         whose instruction-set decoders build compute state, then creates
         constant descriptors and returns a pipeline.
   :width: 705.5px

   Graph pipeline creation builds reusable compute state from graph SPIR-V™.

During ``vkCreateDataGraphPipelinesARM``, the graph layer performs the
following steps:

1. Checks the extended instruction-set imports of the module.
2. Creates a SPIRV-Tools ``Optimizer``.
3. Registers any required specialization-constant processing passes.
4. Registers ``GraphPassExtInst``.
5. Calls ``Optimizer::Run`` on the supplied SPIR-V™.

A shared graph context resolves constants and input and output tensors. The
instruction-set registry selects the TOSA or Motion Engine decoder for each
extended instruction import, and the decoder builds the corresponding compute
operations.

The resulting ``GraphPipeline`` retains the ordered compute operations, their
internal layouts, tensor metadata, and constants. Compute implementations use
embedded shader variants and the supplied Vulkan® pipeline cache handle where
applicable. Graph processing constructs the execution state as a side effect of
the optimizer pass. The output module of the optimizer is not the execution
product of the graph. The graph layer copies the metadata and the constant data
it needs into this internal state. The application follows the Vulkan® lifetime
rules for its original objects and input structures.

Experimental TOSA graph execution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The graph layer accepts ``TOSA.001000.1`` imports by default. Enable the
``VMEL_ENABLE_TOSA_1X`` CMake option to also accept experimental ``TOSA.1x.1``
imports.
Both imports use the existing TOSA decoder. A module can
use both imports, and each instruction selects its decoder by import ID.

Block-scaled graph execution requires this option and matching draft Vulkan®
Headers, SPIR-V™ Headers, and SPIRV-Tools with the block-scaled type support
used by the graph optimizer. The experimental import accepts block-scaled
``CONV2D``, ``CONCAT``, ``RESHAPE``, ``CAST``, and nearest ``RESIZE``
operations. Supported value formats and platform requirements depend on the
operator.

The ``CAST`` operation converts in either direction between ordinary FP16, BF16,
FP32 or FP8 (E4M3FN or E5M2) tensors and block-scaled FP4, FP6, FP8 or MXINT8
tensors with E8M0 scales. Input and output shapes must match, with a rank at
least one and an innermost dimension divisible by 32. Exactly one operand must
be block-scaled, direct block-scaled-to-block-scaled casts are unsupported.

Shader generation and selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The graph layer implements supported TOSA and Motion Engine operations as
separate compute workloads. Instruction-set decoders resolve the input tensors,
output tensors and attributes of each operation, then call the corresponding
``GraphPipeline`` factory. The factory constructs compute implementation objects
with an internal descriptor layout, shader module, and compute pipeline. Those
objects become the ordered execution stages of the graph.

The graph kernels are authored as OpenGL Shading Language (GLSL) templates under
``graph/shaders/graph_op``. During the layer build, CMake combines each kernel
with shared GLSL support, substitutes arithmetic types, storage types, and other
variant definitions, and invokes glslang to produce tensor-aware SPIR-V™.
Generated C++ arrays and a shader registry embed those binaries in the layer.
The installed library therefore carries its graph kernel variants.

At graph pipeline creation, each compute implementation selects an embedded
variant through ``PipelineCache::lookup``, supplies applicable specialization
constants, and retains push-constant data for later command recording. The
lookup uses the embedded shader registry independently of the Vulkan® pipeline
cache. The graph layer does not support an external graph
pipeline cache. It forwards the supplied handle to the underlying compute
pipeline creation calls where applicable.

The selected binaries still contain tensor instructions. The tensor layer
translates these as described in the :ref:`Tensor shader processing` chapter.
Compiling graph templates during the build and translating tensor instructions
during pipeline creation are distinct steps.

Operator emulation with compute shaders
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The TOSA ``CONV2D`` operation illustrates how an operator becomes a compute
workload. Its decoder resolves the input, weights, bias, and output tensors,
then calls ``makeConv2D`` to construct a ``Conv2D`` implementation. The internal
descriptor map binds these four tensors to the kernel. Input, weight, output,
and accumulator arithmetic types select the embedded shader variant. Padding,
stride, dilation, input zero points, and weight zero points are retained as
push-constant data for command recording.

When the recorded workload executes, the convolution shader reads input and
weight values, accumulates their products, adds the bias, and writes the output
tensor. Its dispatch geometry comes from the output dimensions. If the work
exceeds the workgroup-count limits of the device, ``Conv2D`` records several
dispatches with output-position offsets identifying each portion of the work.

Some other TOSA operations illustrate different compute patterns:

* The ``REDUCE_SUM`` operation uses the shared ``Reduce`` implementation,
  selecting a shader variant for summation and the arithmetic type of the input
  tensor. Tensor rank is a specialization constant, and the reduction axis is
  push-constant data. Each shader invocation computes an output element by
  reading and summing input elements along that axis.
* The ``CONCAT`` operation creates a ``Concat`` compute stage for each input
  tensor. The stages share the output tensor, the concatenation axis and a
  cumulative output offset are supplied as push constants. Each stage copies its
  input elements into the corresponding region of the output tensor.

The sum-of-absolute-differences operations of the Motion Engine use the same
compute infrastructure through ``BlockMatch``. Its shader variants write
best-match vectors (``MIN_SAD``), vectors, and costs (``MIN_SAD_COST``) or
candidate costs (``RAW_SAD``). Kernel and search geometry become specialization
constants.

The examples above show why stage and dispatch counts can differ from graph
operation counts. Structural graph instructions such as composite-result
extraction resolve tensor references without adding another compute kernel.
The resulting compute stages are retained by the graph pipeline. Recording
the compute stages for execution requires a session and bound resources.

Graph execution
---------------

Executing a prepared graph connects its reusable compute state to session
memory and application resources before recording commands.

.. _pipeline-and-session-state:

Pipeline and session resource ownership
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each ``DataGraphPipelineSessionARM`` retains a shared reference to its pipeline.
For a SPIR-V™ graph, the pipeline owns the reusable compute state and constant
tensors. The session creates its own intermediate tensor instances, descriptor
sets, and memory planner. The pipeline describes the intermediates and the
session instantiates their storage bindings.

On the experimental block-scaled graph path, the pipeline initializes both
planes of each scaled constant from the supplied values-first payload. The
session plans memory for both planes of each scaled intermediate and binds
the planes at their respective offsets within the transient allocation.

.. figure:: assets/diagrams/graph-state-ownership.svg
   :name: emu-graph-state-ownership
   :align: center
   :alt: A SPIR-V™ graph session retains its pipeline and owns intermediate
         tensors, descriptors, and a memory planner. The pipeline owns compute
         state and constants. The application owns external resources and the
         memory it binds to the session.
   :width: 401px

   Resource ownership for a SPIR-V™ graph pipeline and session.

Pipeline constant allocations are created and initialized by the library and
released with the internal graph pipeline. Session tensor objects and
descriptors are managed by the session, but the application allocates the
``VkDeviceMemory`` used for session intermediates. Binding that memory does not
transfer allocation ownership. External input and output tensors, tensor views,
and tensor memory likewise remain application resources.

On both execution paths, the application must keep resources and bound memory
valid while recorded work can use them, complete that work before releasing
them, and destroy public objects according to the API contracts.

Session memory preparation
~~~~~~~~~~~~~~~~~~~~~~~~~~

For a SPIR-V™ graph, session creation constructs intermediate descriptors and a
memory plan. The default ``IntervalMemoryPlanner`` derives tensor live intervals
from compute execution order and tensor dependencies, then assigns aligned
offsets. Tensors whose live intervals do not overlap can reuse memory. The
memory requirement is therefore not simply the sum of all intermediate tensor
sizes. Tensors for which no live interval was inferred are handled
conservatively by the planner. Set the ``VMEL_MEMORY_PLANNER`` variable to
``Linear`` or ``BestFit`` to select an alternative planner. If the variable is
unset or has any other value, the interval planner is used.

.. figure:: assets/diagrams/graph-session-preparation.svg
   :name: emu-graph-session-preparation
   :align: center
   :alt: The application creates a session, enumerates bind-point requirements,
         and for each reported memory requirement allocates suitable memory and
         binds it. The layer applies planned tensor offsets and updates session
         descriptors.
   :width: 500.5px

   Session creation, requirement queries, allocation and binding for SPIR-V™
   graphs.

The application first enumerates bind-point requirements using the
``vkGetDataGraphPipelineSessionBindPointRequirementsARM`` function. The SPIR-V™
graph path reports a transient memory bind point when its planned size is
nonzero. A graph that needs no intermediate memory can report zero bind points.
For each reported requirement, the application queries the
``vkGetDataGraphPipelineSessionMemoryRequirementsARM`` function and chooses
memory satisfying its size, alignment, and memory-type constraints.

The ``vkBindDataGraphPipelineSessionMemoryARM`` function supplies the allocation
and base offset. The planner binds each intermediate at its assigned offset
relative to that base, and the layer updates the compute descriptors of the
session. Constants and external tensors are outside this transient allocation.

For a single-node optical-flow pipeline, the layer creates an optical-flow
session. The application queries and binds memory for its transient storage.
Creating the session with
``VK_DATA_GRAPH_PIPELINE_SESSION_CREATE_OPTICAL_FLOW_CACHE_BIT_ARM`` adds a
separate cache bind point for which the application also supplies memory.

Descriptor mapping and dispatch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a SPIR-V™ graph, application descriptor sets express graph bindings. Tensor
descriptor writes use ``VkWriteDescriptorSetTensorARM`` to supply tensor views.
The graph layer tracks the tensor views by descriptor binding and by index
within that binding's descriptor array. ``VkWriteDescriptorSet.dstArrayElement``
selects the first array entry being written, and
``VkWriteDescriptorSetTensorARM.pTensorViews`` supplies the views for
consecutive entries. For example, a write with ``dstArrayElement = 2`` and one
tensor view updates element 2 of that binding. The compute implementations of
the layer have their own pipeline layouts and descriptor coordinates. A single
graph resource may therefore feed multiple internal compute bindings.

When an application descriptor set is first used with a graph pipeline at a
given set index, the layer creates the required external compute descriptor
sets and resolves the tracked tensor views into them. The layer caches the
mappings on the application descriptor set, keyed by graph pipeline and set
index. A tensor array write must refresh the cached
compute bindings for every entry in the written range, starting at
``dstArrayElement`` and spanning ``descriptorCount`` elements. The current graph
layer tracks the full range but refreshes only its first cached entry after
initial creation. This implementation limitation can leave later entries
stale after a multi-element write.
Using update-after-bind descriptors with a graph pipeline requires the
``dataGraphUpdateAfterBind`` feature and the appropriate update-after-bind
descriptor flags. Vulkan® resource lifetime and synchronization rules still
apply.

Command recording and submission
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following figure shows how the layer records commands for a SPIR-V™ graph.

.. figure:: assets/diagrams/graph-dispatch.svg
   :name: emu-graph-dispatch
   :align: center
   :alt: For a SPIR-V™ graph, the application updates tensor descriptors, binds
         graph state, and dispatches a session. The graph layer combines
         external descriptors with pipeline constant and session descriptors,
         then records compute operations. The application later submits the
         command buffer.
   :width: 681px

   Command recording and application submission for a SPIR-V™ graph.

For a SPIR-V™ graph, ``vkCmdDispatchDataGraphARM`` identifies the pipeline from
the session and combines three descriptor maps:

* Pipeline constants
* Session intermediates
* Application external resources

Map entries are keyed by internal compute pipeline layout
and descriptor set, allowing each operation to retrieve its own bindings.

The pipeline then walks its ordered compute operations. The operation recording
path binds compute pipelines and descriptors, pushes applicable constants,
inserts tensor dependency barriers for inputs, and records compute dispatches.
During command recording, the tensor layer translates tensor memory barriers
into buffer memory barriers for the underlying implementation.

For a single-node optical-flow pipeline, the same command builds a descriptor
map from image views in the bound application descriptor sets. The optical-flow
session uses that map to update its descriptors and records its compute work.

For both paths, the application submits the recorded command buffer and is
responsible for completion and synchronization with uploads, downloads, and
other rendering or compute work. Internal barriers handle dependencies between
the emulated operations.

Set the ``VMEL_GRAPH_PROFILING`` variable to ``1`` to record one timestamp pair
around each internal compute stage on a queue family with timestamp support.
A stage such as ``Conv2D`` can issue multiple compute dispatches within one
timestamp pair. The graph layer collects completed samples at fences or idle
synchronization points and when queried through the graph pipeline property.
The query returns timing data as JSON.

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
