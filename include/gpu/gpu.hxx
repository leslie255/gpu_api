#pragma once

#include <stddef.h>
#include <stdint.h>

#include "basics.hxx"

// All `#define`s will be `#undef`'d at the end.

#if defined(__GNUC__) && defined(__clang__)
#define ALWAYS_INLINE gnu::always_inline
#define FLAG_ENUM clang::flag_enum

#elif defined(__GNUC__)
#define ALWAYS_INLINE gnu::always_inline
#define FLAG_ENUM

#else
#define ALWAYS_INLINE
#define FLAG_ENUM

#endif

#define FLAGS_ENUM_OPERATORS(TypeName)                                                                                 \
    constexpr TypeName operator|(TypeName lhs, TypeName rhs) {                                                         \
        return (TypeName)((std::underlying_type_t<TypeName>)lhs | (std::underlying_type_t<TypeName>)rhs);              \
    }                                                                                                                  \
    constexpr TypeName operator&(TypeName lhs, TypeName rhs) {                                                         \
        return (TypeName)((std::underlying_type_t<TypeName>)lhs & (std::underlying_type_t<TypeName>)rhs);              \
    }                                                                                                                  \
    constexpr bool flags_has(TypeName lhs, TypeName rhs) {                                                             \
        return ((std::underlying_type_t<TypeName>)lhs & (std::underlying_type_t<TypeName>)rhs) != 0;                   \
    }

extern "C" {
struct VkSurfaceKHR_T;
#if defined(GPU_API_GLFW_SUPPORT)
struct GLFWwindow;
#endif
}

namespace gpu {

/**** Opaque Types ****/

struct Instance;
struct Device;
struct Queue;
struct Swapchain;
struct Fence;
struct Semaphore;
struct Buffer;
struct DescriptorPool;
struct Texture;
struct TextureView;
struct Sampler;
struct ComputePipeline;
struct GraphicsPipeline;
struct CommandBuffer;

/**** Transparent Types ****/

enum class BackendKind : uint8_t {
    Vulkan,
    Metal,
    Other,
};

enum class DeviceType : uint8_t {
    Discrete,
    Integrated,
    Other,
};

enum class MemoryKind : uint8_t {
    CpuWriteGpuRead,
    CpuReadGpuWrite,
    GpuOnly,
};

enum class Dimension : uint8_t {
    D1,
    D2,
    D3,
};

enum class [[FLAG_ENUM]] TextureUsageFlags : uint32_t {
    NONE = 0,
    SAMPLED = 1 << 0,
    STORAGE = 1 << 1,
    COLOR_ATTACHMENT = 1 << 2,
    DEPTH_STENCIL_ATTACHMENT = 1 << 3,
    TRANSFER_SRC = 1 << 4,
    TRANSFER_DST = 1 << 5,
};
FLAGS_ENUM_OPERATORS(TextureUsageFlags);

enum class TextureLayout : uint8_t {
    Null = 0,

    /// For everything except for presenting.
    General,
    PresentSrc,
};

enum class LoadOp : uint8_t {
    Load,
    Clear,
    DontCare,
};

enum class StoreOp : uint8_t {
    Store,
    DontCare,
};

enum class CompareOp : uint8_t {
    Never,
    Equal,
    NotEqual,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    Always,
};

enum class FrontFace : uint8_t {
    Clockwise,
    CounterClockwise,
};

enum class CullMode : uint8_t {
    NoCull,
    CullFront,
    CullBack,
    CullFrontAndBack,
};

enum class FilterMode : uint8_t {
    Nearest,
    Linear,
};

enum class AddressMode : uint8_t {
    Repeat,
    RepeatMirror,
    ClampToEdge,
};

enum class BlendOp : uint8_t {
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
};

enum class BlendFactor : uint8_t {
    Zero,
    One,
    SrcColor,
    OneMinusSrcColor,
    DstColor,
    OneMinusDstColor,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    ConstantColor,
    OneMinusConstantColor,
    ConstantAlpha,
    OneMinusConstantAlpha,
    SrcAlphaSaturate,
    Src1Color,
    OneMinusSrc1Color,
    Src1Alpha,
    OneMinusSrc1Alpha,
};

/// Designed largely after WebGPU's texture formats.
enum class TextureFormat : uint8_t {
    Null = 0,

    // 8-bit formats.
    R8Unorm,
    R8Snorm,
    R8Uint,
    R8Sint,

    // 16-bit formats.
    R16Unorm,
    R16Snorm,
    R16Uint,
    R16Sint,
    R16Float,
    Rg8Unorm,
    Rg8Snorm,
    Rg8Uint,
    Rg8Sint,

    // 32-bit formats.
    R32Uint,
    R32Sint,
    R32Float,
    Rg16Unorm,
    Rg16Snorm,
    Rg16Uint,
    Rg16Sint,
    Rg16Float,
    Rgba8Unorm,
    Rgba8UnormSrgb,
    Rgba8Snorm,
    Rgba8Uint,
    Rgba8Sint,
    Bgra8Unorm,
    Bgra8UnormSrgb,
    // Packed 32-bit formats.
    Rgb9E5Ufloat,
    Rgb10A2Uint,
    Rgb10A2Unorm,
    Rg11B10Ufloat,

    // 64-bit formats.
    Rg32Uint,
    Rg32Sint,
    Rg32Float,
    Rgba16Unorm,
    Rgba16Snorm,
    Rgba16Uint,
    Rgba16Sint,
    Rgba16Float,

    // 128-bit formats.
    Rgba32Uint,
    Rgba32Sint,
    Rgba32Float,

    // Depth/stencil formats.
    Stencil8,
    Depth16Unorm,
    Depth24PlusStencil8,
    Depth32Float,
    Depth32FloatStencil8,

    // TODO: compressed formats.
};

[[gnu::const]]
size_t format_pixel_depth(TextureFormat format);

static inline bool format_is_depth(TextureFormat format) {
    switch (format) {
    case TextureFormat::Depth16Unorm:
    case TextureFormat::Depth24PlusStencil8:
    case TextureFormat::Depth32Float:
    case TextureFormat::Depth32FloatStencil8: return true;
    default: return false;
    }
}

static inline bool format_is_stencil(TextureFormat format) {
    switch (format) {
    case TextureFormat::Stencil8:
    case TextureFormat::Depth24PlusStencil8:
    case TextureFormat::Depth32FloatStencil8: return true;
    default: return false;
    }
}

static inline bool format_is_color(TextureFormat format) {
    return !format_is_depth(format) && !format_is_stencil(format) && format != TextureFormat::Null;
}

static inline bool format_is_srgb(TextureFormat format) {
    switch (format) {
    case TextureFormat::Rgba8UnormSrgb:
    case TextureFormat::Bgra8UnormSrgb: return true;
    default: return false;
    }
}

struct DispatchIndirectArguments {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

struct DrawIndirectArguments {
    uint32_t vertex_count;
    uint32_t instance_count;
    uint32_t first_vertex;
    uint32_t first_instance;
};

struct DrawIndexedIndirectArguments {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    int32_t vertex_offset;
    uint32_t first_instance;
};

enum class [[FLAG_ENUM]] QueueFlags : uint32_t {
    None = 0,
    GRAPHICS = 1 << 0,
    COMPUTE = 1 << 1,
    TRANSFER = 1 << 2,

    /// Graphics, Compute, and transfer.
    DEFAULT = GRAPHICS | COMPUTE | TRANSFER,
};
FLAGS_ENUM_OPERATORS(QueueFlags);

enum class SwapchainStatus : uint8_t {
    Optimal = 0,
    /// Should preferably re-create swapchain.
    Suboptimal,
    /// Need to re-create the swapchain.
    OutOfDate,
    /// Something caused the swapchain to be no longer usable at all.
    Invalidated,
};

enum class IndexType : uint8_t {
    UInt16,
    UInt32,
};

// // TODO: Specifying src/dst stages barriers.
// enum class [[FLAG_ENUM]] StageFlags : uint32_t {
//     NONE = 0,
//     VERTEX_INPUT = 1 << 0,
//     VERTEX_SHADER = 1 << 1,
//     FRAGMENT_SHADER = 1 << 2,
//     EARLY_FRAGMENT_TESTS = 1 << 3,
//     LATE_FRAGMENT_TESTS = 1 << 4,
//     COLOR_ATTACHMENT_OUTPUT = 1 << 5,
//     COMPUTE_SHADER = 1 << 6,
//     TRANSFER = 1 << 7,
//     HOST = 1 << 9,
// };
// FLAGS_ENUM_OPERATORS(StageFlags);

using DeviceSize = uint64_t;
using DevicePtrDiff = int64_t;

struct DevicePtr {
    DeviceSize address;

    DevicePtr() = default;
    constexpr DevicePtr(nullptr_t)
        : address(0) {}
    explicit constexpr DevicePtr(DeviceSize address_)
        : address(address_) {}
    explicit constexpr operator DeviceSize() const { return address; }
    explicit constexpr operator DeviceSize&() { return address; }
    explicit constexpr operator const DeviceSize&() const { return address; }

    constexpr DevicePtr add(DeviceSize offset) const { return DevicePtr(address + offset); }

    constexpr DevicePtr offset(DevicePtrDiff offset) const {
        return DevicePtr((DeviceSize)((DevicePtrDiff)address + offset));
    }
};

static inline constexpr bool operator==(DevicePtr lhs, DevicePtr rhs) {
    return lhs.address == rhs.address;
}

struct TextureHandle {
    uint32_t value;

    TextureHandle() = default;
    explicit constexpr TextureHandle(uint32_t value_)
        : value(value_) {}
    explicit constexpr operator uint32_t() const { return value; }
    explicit constexpr operator uint32_t&() { return value; }
    explicit constexpr operator const uint32_t&() const { return value; }
};

static inline constexpr bool operator==(TextureHandle lhs, TextureHandle rhs) {
    return lhs.value == rhs.value;
}

struct SamplerHandle {
    uint32_t value;

    SamplerHandle() = default;
    explicit constexpr SamplerHandle(uint32_t value_)
        : value(value_) {}
    explicit constexpr operator uint32_t() const { return value; }
    explicit constexpr operator uint32_t&() { return value; }
    explicit constexpr operator const uint32_t&() const { return value; }
};

static inline constexpr bool operator==(SamplerHandle lhs, SamplerHandle rhs) {
    return lhs.value == rhs.value;
}

struct ShaderSource {
    Span<uint32_t const> spv_code;
    StringView entry;
};

struct SpecializationConstant {
    enum class Type : uint8_t {
        Null = 0,

        UInt8 = 1,
        UInt16,
        UInt32,
        Int8,
        Int16,
        Int32,
        Float32,
    };

    uint32_t id;
    Type type;
    union {
        uint32_t uint_value;
        int32_t int_value;
        float float32_value;
    } data;
};

struct Extent3d {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
};

struct Extent2d {
    uint32_t width;
    uint32_t height;
};

struct ColorAttachment {
    /// Must be non-null.
    /// Usage must contain `TextureUsageFlags::COLOR_ATTACHMENT`.
    /// Must be 2D.
    TextureView* texture;
    LoadOp load_op = LoadOp::Clear;
    StoreOp store_op = StoreOp::Store;
    Array<float, 4> clear_color;
};

struct DepthAttachment {
    /// Null for no depth attachment.
    /// Usage must contain `TextureUsageFlags::DEPTH_STENCIL_ATTACHMENT`.
    /// Must be 2D.
    TextureView* texture;
    LoadOp load_op = LoadOp::Clear;
    StoreOp store_op = StoreOp::Store;
    float clear_value;
};

using FormatSelectorFunc = size_t (*)(Span<TextureFormat const>, void*);

/**** Instance ****/

BackendKind get_backend_type();

struct InstanceCreateInfo {
    bool glfw_support = false;
    /// Required for some Vulkan drivers, namely MoltenVK.
    bool vulkan_portability = false;
    bool platform_surface_xlib = false;
    bool platform_surface_wayland = false;
    bool platform_surface_win32 = false;
    bool platform_surface_metal = false;
};

Instance* create_instance(const InstanceCreateInfo&);

void destroy_instance(Instance*);

/**** Device ****/

struct DeviceCreateInfo {
    DeviceType preferred_type = DeviceType::Discrete;
};
Device* create_device(Instance*, const DeviceCreateInfo&);

void destroy_device(Device*);

void device_wait_idle(Device*);

/**** Queue ****/

/// Currently there is just one queue that supports graphics, compute, and transfer. So `flags` doesn't matter.
/// In the future, the function should give dedicated compute/transfer queue when provided with only
/// `COMPUTE`/`TRANSFER` flag set.
Queue* get_queue(Device*, QueueFlags flags = QueueFlags::DEFAULT);

void queue_wait_idle(Queue*);

struct SemaphoreSubmitInfo {
    Semaphore* semaphore;
    uint32_t value;
};

struct SubmitInfo {
    Span<CommandBuffer* const> command_buffers;

    Fence* signal_fence = nullptr;
    Span<SemaphoreSubmitInfo const> signal_semaphores = {};
    Span<SemaphoreSubmitInfo const> wait_semaphores = {};
};

/// Convenience function for a very typical submission.
void submit(Queue*, CommandBuffer*, Fence* = nullptr);

void submit(Queue*, const SubmitInfo&);

/// All GPU commands that accesses an acquired swapchain texture must be recorded into one command buffer, and that
/// command buffer must be submitted via `gpu::submit_and_present`.
///
/// This is because of some Vulkan API shenanigans. Long story short, Vulkan's entire API now work with
/// timeline semaphores, except its swapchain operations only work with binary semaphores. But I don't want to expose
/// binary semaphores as a part of this GPU API abstraction.
[[nodiscard]]
SwapchainStatus submit_and_present(Queue*, Swapchain*, const SubmitInfo&);

/**** Swapchain ****/

struct SwapchainConfigurator {
    /// Null for default format selection logic.
    /// Return `SIZE_T_MAX` if no format is suitable, in which case, the creation function would return NULL.
    /// If returned index is not `SIZE_T_MAX`, it must be in range.
    FormatSelectorFunc format_selector_func = nullptr;
    void* format_selector_func_user_data = nullptr;

    /// Result swapchain size would be clamp(preferred_size, min_supported_size, max_supported_size).
    Extent2d preferred_size = {0, 0};
};

/// The surface is subsequently managed by the swapchain. It should not be accessed outside anymore.
Swapchain* create_swapchain_on_vk_surface(Device*, VkSurfaceKHR_T*, const SwapchainConfigurator&);

#if defined(GPU_API_GLFW_SUPPORT)
/// TODO: feature gate GLFW-specific stuff
Swapchain* create_swapchain_on_glfw_window(Instance*, Device*, GLFWwindow*, const SwapchainConfigurator&);
#endif

void recreate_swapchain(Device*, Swapchain*, const SwapchainConfigurator&);

void destroy_swapchain(Instance*, Device*, Swapchain*);

Extent2d get_swapchain_size(Swapchain*);

TextureFormat get_swapchain_format(Swapchain*);

size_t get_swapchain_frames_count(Swapchain*);

[[nodiscard]]
SwapchainStatus swapchain_acquire_next_frame(Device*, Swapchain*);

Texture* get_swapchain_current_texture(Swapchain*);

TextureView* get_swapchain_current_texture_view(Swapchain*);

/**** Fence ****/

struct FenceCreateInfo {
    /// `true` for signaled state.
    bool initial_state = false;
};

Fence* create_fence(Device*, const FenceCreateInfo&);

void destroy_fence(Device*, Fence*);

bool get_fence_status(Device*, Fence*);

void reset_fence(Device*, Fence*);

void reset_fences(Device*, Span<Fence* const>);

void wait_fence(Device*, Fence*);

void wait_fences(Device*, Span<Fence* const>);

/**** Semaphore ****/

struct SemaphoreCreateInfo {
    uint64_t initial_value = 0;
};

Semaphore* create_semaphore(Device*, const SemaphoreCreateInfo&);

void destroy_semaphore(Device*, Semaphore*);

uint64_t get_semaphore_value(Device*, Semaphore*);

void signal_semaphore(Device*, Semaphore*, uint64_t value);

void wait_semaphore(Device*, Semaphore*, uint64_t value);

void wait_semaphores(Device*, Semaphore* const* semaphores, uint64_t const* values, size_t count);

/**** Buffers ****/

Buffer* alloc_buffer(Device* device, DeviceSize size, MemoryKind memory_kind = MemoryKind::CpuWriteGpuRead);

/// `align = 0` is same effect as `malloc.`
Buffer* aligned_alloc_buffer(
    Device* device,
    DeviceSize align,
    DeviceSize size,
    MemoryKind kind = MemoryKind::CpuWriteGpuRead);

void destroy_buffer(Device*, Buffer*);

[[gnu::const]]
DevicePtr get_buffer_device_ptr(Buffer*);

[[gnu::const]]
void* get_buffer_host_ptr(Buffer*);

[[gnu::const]]
DeviceSize get_buffer_size(Buffer* buffer);

/**** Descriptor Pool ****/

struct DescriptorPoolCreateInfo {
    uint32_t texture_count;
    // uint32_t storage_texture_count; // TODO: storage textures
    uint32_t sampler_count;
};

DescriptorPool* create_descriptor_pool(Device*, const DescriptorPoolCreateInfo&);

void destroy_descriptor_pool(Device*, DescriptorPool*);

TextureHandle add_texture_to_pool(Device*, DescriptorPool*, TextureView*);
void remove_texture_from_pool(Device*, DescriptorPool*, TextureHandle);

// TODO: storage textures
// StorageTextureDescriptorHandle add_storage_texture_to_descriptor_pool(Device*, DescriptorPool*, TextureView*);

SamplerHandle add_sampler_to_pool(Device*, DescriptorPool*, Sampler*);
void remove_sampler_from_pool(Device*, DescriptorPool*, SamplerHandle);

/**** Texture ****/

// TODO: layers and mipmaps

struct TextureCreateInfo {
    Dimension dimension;
    /// Must be non-zero.
    Extent3d size;
    TextureFormat format;
    TextureUsageFlags usage;
    MemoryKind memory_kind = MemoryKind::CpuWriteGpuRead;
};

/// Requires all fields in create info struct to be non-zero.
Texture* create_texture(Device*, const TextureCreateInfo&);

void destroy_texture(Device*, Texture*);

[[gnu::const]]
TextureFormat get_texture_format(Texture*);

[[gnu::const]]
Extent3d get_texture_size(Texture*);

[[gnu::const]]
TextureUsageFlags get_texture_usage(Texture*);

[[gnu::const]]
Dimension get_texture_dimension(Texture*);

struct TextureViewCreateInfo {
    Texture* texture;
};

TextureView* create_texture_view(Device*, const TextureViewCreateInfo&);

void destroy_texture_view(Device*, TextureView*);

[[gnu::const]]
Texture* get_texture_view_texture(TextureView*);

[[gnu::const]]
TextureFormat get_texture_view_format(TextureView*);

[[gnu::const]]
Extent3d get_texture_view_size(TextureView*);

[[gnu::const]]
TextureUsageFlags get_texture_view_usage(TextureView*);

[[gnu::const]]
Dimension get_texture_view_dimension(TextureView*);

/**** Sampler ****/

struct SamplerCreateInfo {
    FilterMode mag_filter = FilterMode::Nearest;
    FilterMode min_filter = FilterMode::Nearest;
    AddressMode address_mode_u = AddressMode::Repeat;
    AddressMode address_mode_v = AddressMode::Repeat;
    AddressMode address_mode_w = AddressMode::Repeat;
    // TODO:
    // - mipmap
    // - anisotropic filtering
    // - comparison sampler
    // - border clamp mode
};

Sampler* create_sampler(Device*, const SamplerCreateInfo&);
void destroy_sampler(Device*, Sampler*);

/**** Pipeline ****/

struct ComputePipelineCreateInfo {
    ShaderSource shader;
    Span<SpecializationConstant const> specialization_constants;
    DescriptorPool* descriptor_pool;
    /// The number of shader argument pointers.
    /// Maximum is 16.
    uint32_t shader_arg_ptrs_count = 16;
};

ComputePipeline* create_compute_pipeline(Device*, const ComputePipelineCreateInfo&);

void destroy_compute_pipeline(Device*, ComputePipeline*);

struct DepthState {
    /// Null for no depth attachment.
    /// If non-null, must be a depth-stencil format.
    TextureFormat depth_format;
    CompareOp depth_compare_op;
};

struct BlendComponent {
    BlendFactor src_factor;
    BlendFactor dst_factor;
    BlendOp op;
};

/// Convenience def, useful for opaque stuff.
constexpr BlendComponent BLEND_COMPONENT_REPLACE = {
    .src_factor = BlendFactor::Zero,
    .dst_factor = BlendFactor::One,
    .op = BlendOp::Add,
};

/// Convenience def, useful for color blending of transparent stuff.
constexpr BlendComponent BLEND_COMPONENT_OVER = {
    .src_factor = BlendFactor::One,
    .dst_factor = BlendFactor::OneMinusSrcAlpha,
    .op = BlendOp::Add,
};

/// Convenience def, useful for alpha blending of transparent stuff.
constexpr BlendComponent BLEND_COMPONENT_SUM = {
    .src_factor = BlendFactor::One,
    .dst_factor = BlendFactor::One,
    .op = BlendOp::Add,
};

struct ColorState {
    /// Must be non-null and a color format.
    TextureFormat format;
    bool blend_enabled = false;
    BlendComponent color_blending = BLEND_COMPONENT_OVER;
    BlendComponent alpha_blending = BLEND_COMPONENT_SUM;
};

struct GraphicsPipelineCreateInfo {
    ShaderSource vertex_shader;
    ShaderSource fragment_shader;
    Span<SpecializationConstant const> specialization_constants = {};
    DescriptorPool* descriptor_pool = nullptr;
    ColorState color_state;
    DepthState depth_state = {
        .depth_format = TextureFormat::Null,
        .depth_compare_op = CompareOp::Never,
    };
    FrontFace front_face = FrontFace::Clockwise;
    CullMode cull_mode = CullMode::NoCull;
    /// The number of shader argument pointers.
    /// Maximum is 16.
    uint32_t shader_arg_ptrs_count = 0;
    // TODO:
    // - input topology
    // - multiple color attachments
    // - stencil attachment
};

GraphicsPipeline* create_graphics_pipeline(Device*, const GraphicsPipelineCreateInfo&);

void destroy_graphics_pipeline(Device*, GraphicsPipeline*);

/**** Command Buffer ****/

CommandBuffer* create_command_buffer(Device*, Queue*);

void destroy_command_buffer(Device*, CommandBuffer*);

}; // namespace gpu

/**** Commands ****/

// Command buffer recording is not thread safe.
// So all calls between `gpu::cmd::begin` to `gpu::cmd::end` on one command buffer has to happen in the same thread.

namespace gpu::cmd {

struct BeginRenderingCall {
    ColorAttachment color_attachment;
    DepthAttachment depth_attachment = {
        .texture = nullptr,
        .load_op = LoadOp::DontCare,
        .store_op = StoreOp::DontCare,
        .clear_value = 0.0f,
    };
    // TODO:
    // - multiple color attachments
    // - stencil attachments
    // - rendering area
};

struct DispatchCall {
    ComputePipeline* pipeline;
    Extent3d workgroup_size;
    Span<DevicePtr const> shader_arg_ptrs = nullptr;
};

struct DrawCall {
    GraphicsPipeline* pipeline;
    uint32_t vertex_count;
    uint32_t first_vertex = 0;
    uint32_t instance_count = 1;
    uint32_t first_instance = 0;
    Span<DevicePtr const> shader_arg_ptrs = nullptr;
};

struct DrawIndexedCall {
    GraphicsPipeline* pipeline;
    Buffer* index_buffer;
    DeviceSize index_buffer_offset = 0;
    IndexType index_type = IndexType::UInt32;
    uint32_t index_count;
    uint32_t first_index = 0;
    uint32_t instance_count = 1;
    uint32_t first_instance = 0;
    Span<DevicePtr const> shader_arg_ptrs = nullptr;
};

struct DrawIndirectCall {
    GraphicsPipeline* pipeline;
    Buffer* indirect_buffer;
    DeviceSize indirect_buffer_offset;
    uint32_t draw_count;
    uint32_t stride;
    IndexType index_type = IndexType::UInt32;
    Span<DevicePtr const> shader_arg_ptrs = nullptr;
};

void begin(CommandBuffer*);

void end(CommandBuffer*);

void barrier(CommandBuffer*);

void dispatch(CommandBuffer*, DispatchCall);

void copy_buffer(
    CommandBuffer*,
    Buffer* src_buffer,
    DeviceSize src_offset,
    Buffer* dst_buffer,
    DeviceSize dst_offset,
    DeviceSize size);

/// Image must have layout `General`.
void copy_texture_to_buffer(CommandBuffer*, Texture* src_texture, Buffer* dst_buffer, DeviceSize dst_offset = 0);

/// Image must have layout `General`.
void copy_buffer_to_texture(CommandBuffer* cb, Buffer* src_buffer, Texture* dst_texture, DeviceSize src_offset = 0);

/// Only meant for small amounts of data, this data will be embedded inside the command buffer.
/// Maximum size is 65536 bytes.
/// Size and offset must be multiples of 4.
void update_buffer(CommandBuffer* cb, void const* data, size_t size, Buffer* dst_buffer, size_t dst_offset = 0);

/// The first texture layout transition in a command buffer results in the content of the texture being cleared to
/// implementation-defined content.
/// Subsequent transitions preserves texture content.
void transition_texture_layout(CommandBuffer*, Texture*, TextureLayout);

void begin_rendering(CommandBuffer*, const BeginRenderingCall&);

void end_rendering(CommandBuffer*);

void draw(CommandBuffer*, DrawCall);

void draw_indexed(CommandBuffer*, DrawIndexedCall);

void draw_indirect(CommandBuffer*, DrawIndirectCall);

}; // namespace gpu::cmd

#undef FLAGS_ENUM_OPERATORS
#undef FLAG_ENUM
#undef ALWAYS_INLINE
