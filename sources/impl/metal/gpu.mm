#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <spirv_msl.hpp>

#include <gpu/basics.hxx>
#include <gpu/gpu.hxx>
#include "../common.hxx"

#if defined(GPU_API_GLFW_SUPPORT)
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#endif

#if !__has_feature(objc_arc)
#error "The Metal backend requires Objective-C ARC (-fobjc-arc)."
#endif

namespace gpu {

BackendKind get_backend_type() {
    return BackendKind::Metal;
}

[[noreturn]]
static void panic(char const* message) {
    eprintln("[ERROR] GPU Metal backend: %s\n", message);
    std::abort();
}

[[noreturn]]
static void panic_ns_string(NSString* message) {
    eprintln("[ERROR] GPU Metal backend: %s\n", message.UTF8String ?: "unknown Metal error");
    std::abort();
}

static void ensure(bool predicate, char const* message) {
    if (!predicate)
        panic(message);
}

/// Aborts if `value == nullptr`.
static std::string to_string(StringView value) {
    ensure(value.chars != nullptr, "null string cannot be converted to str::string");
    return std::string(value.chars, value.size);
}

/// Returns Objective-C `nil` if `value == nullptr`.
/// Aborts if not UTF-8 encoding.
static NSString* to_ns_string(StringView value) {
    if (value == nullptr)
        return nil;
    auto bytes = to_string(value);
    NSString* result = [[NSString alloc] initWithBytes:bytes.data() length:bytes.size() encoding:NSUTF8StringEncoding];
    ensure(result != nullptr, "cannot convert non UTF-8 string view into NSString");
    return result;
}

static MTLPixelFormat convert(TextureFormat format) {
    switch (format) {
    case TextureFormat::Null: return MTLPixelFormatInvalid;
    case TextureFormat::R8Unorm: return MTLPixelFormatR8Unorm;
    case TextureFormat::R8Snorm: return MTLPixelFormatR8Snorm;
    case TextureFormat::R8Uint: return MTLPixelFormatR8Uint;
    case TextureFormat::R8Sint: return MTLPixelFormatR8Sint;
    case TextureFormat::R16Unorm: return MTLPixelFormatR16Unorm;
    case TextureFormat::R16Snorm: return MTLPixelFormatR16Snorm;
    case TextureFormat::R16Uint: return MTLPixelFormatR16Uint;
    case TextureFormat::R16Sint: return MTLPixelFormatR16Sint;
    case TextureFormat::R16Float: return MTLPixelFormatR16Float;
    case TextureFormat::Rg8Unorm: return MTLPixelFormatRG8Unorm;
    case TextureFormat::Rg8Snorm: return MTLPixelFormatRG8Snorm;
    case TextureFormat::Rg8Uint: return MTLPixelFormatRG8Uint;
    case TextureFormat::Rg8Sint: return MTLPixelFormatRG8Sint;
    case TextureFormat::R32Uint: return MTLPixelFormatR32Uint;
    case TextureFormat::R32Sint: return MTLPixelFormatR32Sint;
    case TextureFormat::R32Float: return MTLPixelFormatR32Float;
    case TextureFormat::Rg16Unorm: return MTLPixelFormatRG16Unorm;
    case TextureFormat::Rg16Snorm: return MTLPixelFormatRG16Snorm;
    case TextureFormat::Rg16Uint: return MTLPixelFormatRG16Uint;
    case TextureFormat::Rg16Sint: return MTLPixelFormatRG16Sint;
    case TextureFormat::Rg16Float: return MTLPixelFormatRG16Float;
    case TextureFormat::Rgba8Unorm: return MTLPixelFormatRGBA8Unorm;
    case TextureFormat::Rgba8UnormSrgb: return MTLPixelFormatRGBA8Unorm_sRGB;
    case TextureFormat::Rgba8Snorm: return MTLPixelFormatRGBA8Snorm;
    case TextureFormat::Rgba8Uint: return MTLPixelFormatRGBA8Uint;
    case TextureFormat::Rgba8Sint: return MTLPixelFormatRGBA8Sint;
    case TextureFormat::Bgra8Unorm: return MTLPixelFormatBGRA8Unorm;
    case TextureFormat::Bgra8UnormSrgb: return MTLPixelFormatBGRA8Unorm_sRGB;
    case TextureFormat::Rgb9E5Ufloat: return MTLPixelFormatRGB9E5Float;
    case TextureFormat::Rgb10A2Uint: return MTLPixelFormatRGB10A2Uint;
    case TextureFormat::Rgb10A2Unorm: return MTLPixelFormatRGB10A2Unorm;
    case TextureFormat::Rg11B10Ufloat: return MTLPixelFormatRG11B10Float;
    case TextureFormat::Rg32Uint: return MTLPixelFormatRG32Uint;
    case TextureFormat::Rg32Sint: return MTLPixelFormatRG32Sint;
    case TextureFormat::Rg32Float: return MTLPixelFormatRG32Float;
    case TextureFormat::Rgba16Unorm: return MTLPixelFormatRGBA16Unorm;
    case TextureFormat::Rgba16Snorm: return MTLPixelFormatRGBA16Snorm;
    case TextureFormat::Rgba16Uint: return MTLPixelFormatRGBA16Uint;
    case TextureFormat::Rgba16Sint: return MTLPixelFormatRGBA16Sint;
    case TextureFormat::Rgba16Float: return MTLPixelFormatRGBA16Float;
    case TextureFormat::Rgba32Uint: return MTLPixelFormatRGBA32Uint;
    case TextureFormat::Rgba32Sint: return MTLPixelFormatRGBA32Sint;
    case TextureFormat::Rgba32Float: return MTLPixelFormatRGBA32Float;
    case TextureFormat::Stencil8: return MTLPixelFormatStencil8;
    case TextureFormat::Depth16Unorm: return MTLPixelFormatDepth16Unorm;
    case TextureFormat::Depth24PlusStencil8: return MTLPixelFormatDepth24Unorm_Stencil8;
    case TextureFormat::Depth32Float: return MTLPixelFormatDepth32Float;
    case TextureFormat::Depth32FloatStencil8: return MTLPixelFormatDepth32Float_Stencil8;
    }
}

static TextureFormat convert(MTLPixelFormat format) {
    switch (format) {
    case MTLPixelFormatR8Unorm: return TextureFormat::R8Unorm;
    case MTLPixelFormatR8Snorm: return TextureFormat::R8Snorm;
    case MTLPixelFormatR8Uint: return TextureFormat::R8Uint;
    case MTLPixelFormatR8Sint: return TextureFormat::R8Sint;
    case MTLPixelFormatR16Unorm: return TextureFormat::R16Unorm;
    case MTLPixelFormatR16Snorm: return TextureFormat::R16Snorm;
    case MTLPixelFormatR16Uint: return TextureFormat::R16Uint;
    case MTLPixelFormatR16Sint: return TextureFormat::R16Sint;
    case MTLPixelFormatR16Float: return TextureFormat::R16Float;
    case MTLPixelFormatRG8Unorm: return TextureFormat::Rg8Unorm;
    case MTLPixelFormatRG8Snorm: return TextureFormat::Rg8Snorm;
    case MTLPixelFormatRG8Uint: return TextureFormat::Rg8Uint;
    case MTLPixelFormatRG8Sint: return TextureFormat::Rg8Sint;
    case MTLPixelFormatR32Uint: return TextureFormat::R32Uint;
    case MTLPixelFormatR32Sint: return TextureFormat::R32Sint;
    case MTLPixelFormatR32Float: return TextureFormat::R32Float;
    case MTLPixelFormatRG16Unorm: return TextureFormat::Rg16Unorm;
    case MTLPixelFormatRG16Snorm: return TextureFormat::Rg16Snorm;
    case MTLPixelFormatRG16Uint: return TextureFormat::Rg16Uint;
    case MTLPixelFormatRG16Sint: return TextureFormat::Rg16Sint;
    case MTLPixelFormatRG16Float: return TextureFormat::Rg16Float;
    case MTLPixelFormatRGBA8Unorm: return TextureFormat::Rgba8Unorm;
    case MTLPixelFormatRGBA8Unorm_sRGB: return TextureFormat::Rgba8UnormSrgb;
    case MTLPixelFormatRGBA8Snorm: return TextureFormat::Rgba8Snorm;
    case MTLPixelFormatRGBA8Uint: return TextureFormat::Rgba8Uint;
    case MTLPixelFormatRGBA8Sint: return TextureFormat::Rgba8Sint;
    case MTLPixelFormatBGRA8Unorm: return TextureFormat::Bgra8Unorm;
    case MTLPixelFormatBGRA8Unorm_sRGB: return TextureFormat::Bgra8UnormSrgb;
    case MTLPixelFormatRGB9E5Float: return TextureFormat::Rgb9E5Ufloat;
    case MTLPixelFormatRGB10A2Uint: return TextureFormat::Rgb10A2Uint;
    case MTLPixelFormatRGB10A2Unorm: return TextureFormat::Rgb10A2Unorm;
    case MTLPixelFormatRG11B10Float: return TextureFormat::Rg11B10Ufloat;
    case MTLPixelFormatRG32Uint: return TextureFormat::Rg32Uint;
    case MTLPixelFormatRG32Sint: return TextureFormat::Rg32Sint;
    case MTLPixelFormatRG32Float: return TextureFormat::Rg32Float;
    case MTLPixelFormatRGBA16Unorm: return TextureFormat::Rgba16Unorm;
    case MTLPixelFormatRGBA16Snorm: return TextureFormat::Rgba16Snorm;
    case MTLPixelFormatRGBA16Uint: return TextureFormat::Rgba16Uint;
    case MTLPixelFormatRGBA16Sint: return TextureFormat::Rgba16Sint;
    case MTLPixelFormatRGBA16Float: return TextureFormat::Rgba16Float;
    case MTLPixelFormatRGBA32Uint: return TextureFormat::Rgba32Uint;
    case MTLPixelFormatRGBA32Sint: return TextureFormat::Rgba32Sint;
    case MTLPixelFormatRGBA32Float: return TextureFormat::Rgba32Float;
    case MTLPixelFormatStencil8: return TextureFormat::Stencil8;
    case MTLPixelFormatDepth16Unorm: return TextureFormat::Depth16Unorm;
    case MTLPixelFormatDepth24Unorm_Stencil8: return TextureFormat::Depth24PlusStencil8;
    case MTLPixelFormatDepth32Float: return TextureFormat::Depth32Float;
    case MTLPixelFormatDepth32Float_Stencil8: return TextureFormat::Depth32FloatStencil8;
    default: return TextureFormat::Null;
    }
}

static MTLTextureType convert(Dimension dimension) {
    switch (dimension) {
    case Dimension::D1: return MTLTextureType1D;
    case Dimension::D2: return MTLTextureType2D;
    case Dimension::D3: return MTLTextureType3D;
    }
}

static MTLLoadAction convert(LoadOp op) {
    switch (op) {
    case LoadOp::Load: return MTLLoadActionLoad;
    case LoadOp::Clear: return MTLLoadActionClear;
    case LoadOp::DontCare: return MTLLoadActionDontCare;
    }
}

static MTLStoreAction convert(StoreOp op) {
    switch (op) {
    case StoreOp::Store: return MTLStoreActionStore;
    case StoreOp::DontCare: return MTLStoreActionDontCare;
    }
}

static MTLCompareFunction convert(CompareOp op) {
    switch (op) {
    case CompareOp::Never: return MTLCompareFunctionNever;
    case CompareOp::Equal: return MTLCompareFunctionEqual;
    case CompareOp::NotEqual: return MTLCompareFunctionNotEqual;
    case CompareOp::Less: return MTLCompareFunctionLess;
    case CompareOp::LessOrEqual: return MTLCompareFunctionLessEqual;
    case CompareOp::Greater: return MTLCompareFunctionGreater;
    case CompareOp::GreaterOrEqual: return MTLCompareFunctionGreaterEqual;
    case CompareOp::Always: return MTLCompareFunctionAlways;
    }
}

static MTLSamplerMinMagFilter convert(FilterMode mode) {
    switch (mode) {
    case FilterMode::Nearest: return MTLSamplerMinMagFilterNearest;
    case FilterMode::Linear: return MTLSamplerMinMagFilterLinear;
    }
}

static MTLSamplerAddressMode convert(AddressMode mode) {
    switch (mode) {
    case AddressMode::Repeat: return MTLSamplerAddressModeRepeat;
    case AddressMode::RepeatMirror: return MTLSamplerAddressModeMirrorRepeat;
    case AddressMode::ClampToEdge: return MTLSamplerAddressModeClampToEdge;
    }
}

static MTLBlendOperation convert(BlendOp op) {
    switch (op) {
    case BlendOp::Add: return MTLBlendOperationAdd;
    case BlendOp::Subtract: return MTLBlendOperationSubtract;
    case BlendOp::ReverseSubtract: return MTLBlendOperationReverseSubtract;
    case BlendOp::Min: return MTLBlendOperationMin;
    case BlendOp::Max: return MTLBlendOperationMax;
    }
}

static MTLBlendFactor convert(BlendFactor factor) {
    switch (factor) {
    case BlendFactor::Zero: return MTLBlendFactorZero;
    case BlendFactor::One: return MTLBlendFactorOne;
    case BlendFactor::SrcColor: return MTLBlendFactorSourceColor;
    case BlendFactor::OneMinusSrcColor: return MTLBlendFactorOneMinusSourceColor;
    case BlendFactor::DstColor: return MTLBlendFactorDestinationColor;
    case BlendFactor::OneMinusDstColor: return MTLBlendFactorOneMinusDestinationColor;
    case BlendFactor::SrcAlpha: return MTLBlendFactorSourceAlpha;
    case BlendFactor::OneMinusSrcAlpha: return MTLBlendFactorOneMinusSourceAlpha;
    case BlendFactor::DstAlpha: return MTLBlendFactorDestinationAlpha;
    case BlendFactor::OneMinusDstAlpha: return MTLBlendFactorOneMinusDestinationAlpha;
    case BlendFactor::ConstantColor: return MTLBlendFactorBlendColor;
    case BlendFactor::OneMinusConstantColor: return MTLBlendFactorOneMinusBlendColor;
    case BlendFactor::ConstantAlpha: return MTLBlendFactorBlendAlpha;
    case BlendFactor::OneMinusConstantAlpha: return MTLBlendFactorOneMinusBlendAlpha;
    case BlendFactor::SrcAlphaSaturate: return MTLBlendFactorSourceAlphaSaturated;
    case BlendFactor::Src1Color: return MTLBlendFactorSource1Color;
    case BlendFactor::OneMinusSrc1Color: return MTLBlendFactorOneMinusSource1Color;
    case BlendFactor::Src1Alpha: return MTLBlendFactorSource1Alpha;
    case BlendFactor::OneMinusSrc1Alpha: return MTLBlendFactorOneMinusSource1Alpha;
    }
}

static MTLIndexType convert(IndexType type) {
    switch (type) {
    case IndexType::UInt16: return MTLIndexTypeUInt16;
    case IndexType::UInt32: return MTLIndexTypeUInt32;
    }
}

struct Instance {};

Instance* create_instance(const InstanceCreateInfo&) {
    return alloc::alloc_new<Instance>();
}

void destroy_instance(Instance* instance) {
    alloc::dealloc_delete(instance);
}

struct Device {
    __strong id<MTLDevice> mtl;
    Queue* default_queue;
    __strong id<MTLResidencySet> residency;
    std::mutex residency_mutex;
    bool residency_dirty = false;
};

// Raw shader addresses and argument-buffer texture IDs refer to these allocations.
static void add_resident(Device* device, id<MTLAllocation> allocation) {
    std::lock_guard lock(device->residency_mutex);
    [device->residency addAllocation:allocation];
    device->residency_dirty = true;
}

static void remove_resident(Device* device, id<MTLAllocation> allocation) {
    std::lock_guard lock(device->residency_mutex);
    [device->residency removeAllocation:allocation];
    device->residency_dirty = true;
}

struct Queue {
    Device* device;
    __strong id<MTLCommandQueue> mtl;
};

struct Fence {
    __strong id<MTLSharedEvent> event;
    std::mutex mutex;
    uint64_t target_value;
    bool signal_pending;
};

struct Semaphore {
    __strong id<MTLSharedEvent> event;
    std::mutex mutex;
    uint64_t scheduled_value;
};

static id<MTLDevice> select_device(DeviceType preferred_type) {
    NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
    if (devices.count == 0)
        return MTLCreateSystemDefaultDevice();

    id<MTLDevice> selected = devices[0];
    for (id<MTLDevice> candidate in devices) {
        if (preferred_type == DeviceType::Integrated && candidate.isLowPower) {
            selected = candidate;
            break;
        }
        if (preferred_type == DeviceType::Discrete && !candidate.isLowPower) {
            selected = candidate;
            break;
        }
    }
    return selected;
}

Device* create_device(Instance*, const DeviceCreateInfo& ci) {
    id<MTLDevice> mtl_device = select_device(ci.preferred_type);
    ensure(mtl_device != nil, "no Metal device is available");
    ensure(mtl_device.argumentBuffersSupport >= MTLArgumentBuffersTier2, "requires Metal argument-buffer tier 2");
    id<MTLCommandQueue> command_queue = [mtl_device newCommandQueue];
    ensure(command_queue != nil, "cannot create command queue during device creation");

    id<MTLResidencySet> residency = nil;
    if (@available(macOS 15.0, *)) {
        MTLResidencySetDescriptor* descriptor = [MTLResidencySetDescriptor new];
        descriptor.label = @"GPU API indirect resources";
        NSError* error = nil;
        residency = [mtl_device newResidencySetWithDescriptor:descriptor error:&error];
        if (residency == nil)
            panic_ns_string(error.localizedDescription ?: @"Cannot create Metal residency set");
        [command_queue addResidencySet:residency];
    } else {
        panic("Metal residency sets require macOS 15 or later");
    }

    auto* device = alloc::alloc_new<Device>();
    device->residency = residency;
    auto* queue = alloc::alloc_new<Queue>();
    device->mtl = mtl_device;
    device->default_queue = queue;
    queue->device = device;
    queue->mtl = command_queue;
    return device;
}

void destroy_device(Device* device) {
    [device->default_queue->mtl removeResidencySet:device->residency];
    alloc::dealloc_delete(device->default_queue);
    alloc::dealloc_delete(device);
}

void device_wait_idle(Device* device) {
    id<MTLCommandBuffer> command_buffer = [device->default_queue->mtl commandBuffer];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
}

Queue* get_queue(Device* device, QueueFlags) {
    return device->default_queue;
}

void queue_wait_idle(Queue* queue) {
    id<MTLCommandBuffer> command_buffer = [queue->mtl commandBuffer];
    [command_buffer commit];
    [command_buffer waitUntilCompleted];
}

static id<MTLSharedEvent> make_mtl_shared_event(Device* device, uint64_t initial_value) {
    id<MTLSharedEvent> event = [device->mtl newSharedEvent];
    ensure(event != nil, "error creating a Metal shared event");
    event.signaledValue = initial_value;
    return event;
}

static void wait_mtl_shared_event(id<MTLSharedEvent> event, uint64_t value) {
    if (event.signaledValue >= value)
        return;
    dispatch_semaphore_t semaphore = dispatch_semaphore_create(0);
    MTLSharedEventListener* listener =
        [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0)];
    [event notifyListener:listener
                  atValue:value
                    block:^(id<MTLSharedEvent>, uint64_t) {
                      dispatch_semaphore_signal(semaphore);
                    }];
    dispatch_semaphore_wait(semaphore, DISPATCH_TIME_FOREVER);
}

Fence* create_fence(Device* device, const FenceCreateInfo& ci) {
    auto* fence = alloc::alloc_new<Fence>();
    fence->event = make_mtl_shared_event(device, ci.initial_state ? 1 : 0);
    fence->target_value = 1;
    fence->signal_pending = false;
    return fence;
}

void destroy_fence(Device*, Fence* fence) {
    alloc::dealloc_delete(fence);
}

bool get_fence_status(Device*, Fence* fence) {
    std::lock_guard lock(fence->mutex);
    return fence->event.signaledValue >= fence->target_value;
}

void reset_fence(Device*, Fence* fence) {
    std::lock_guard lock(fence->mutex);
    fence->target_value = std::max(fence->target_value, fence->event.signaledValue) + 1;
    fence->signal_pending = false;
}

void reset_fences(Device* device, Span<Fence* const> fences) {
    for (auto const& fence : fences)
        reset_fence(device, fence);
}

void wait_fence(Device*, Fence* fence) {
    uint64_t value;
    {
        std::lock_guard lock(fence->mutex);
        value = fence->target_value;
    }
    wait_mtl_shared_event(fence->event, value);
}

void wait_fences(Device* device, Span<Fence* const> fences) {
    for (auto const& fence : fences)
        wait_fence(device, fence);
}

Semaphore* create_semaphore(Device* device, const SemaphoreCreateInfo& ci) {
    auto* semaphore = alloc::alloc_new<Semaphore>();
    semaphore->event = make_mtl_shared_event(device, ci.initial_value);
    semaphore->scheduled_value = ci.initial_value;
    return semaphore;
}

void destroy_semaphore(Device*, Semaphore* semaphore) {
    alloc::dealloc_delete(semaphore);
}

uint64_t get_semaphore_value(Device*, Semaphore* semaphore) {
    return semaphore->event.signaledValue;
}

void signal_semaphore(Device*, Semaphore* semaphore, uint64_t value) {
    std::lock_guard lock(semaphore->mutex);
    ensure(value > semaphore->scheduled_value, "timeline semaphore values must increase");
    semaphore->scheduled_value = value;
    semaphore->event.signaledValue = value;
}

void wait_semaphore(Device*, Semaphore* semaphore, uint64_t value) {
    wait_mtl_shared_event(semaphore->event, value);
}

void wait_semaphores(Device* device, Semaphore* const* semaphores, uint64_t const* values, size_t count) {
    for (size_t i = 0; i < count; ++i)
        wait_semaphore(device, semaphores[i], values[i]);
}

struct Buffer {
    __strong id<MTLBuffer> mtl;
    DeviceSize logical_size;
    DeviceSize resource_offset;
    MemoryKind memory_kind;
};

Buffer* alloc_buffer(Device* device, DeviceSize size, MemoryKind memory_kind) {
    return aligned_alloc_buffer(device, 64, size, memory_kind);
}

Buffer* aligned_alloc_buffer(Device* device, DeviceSize align, DeviceSize size, MemoryKind memory_kind) {
    ensure(size != 0, "buffer size must be non-zero");
    if (align == 0)
        align = 1;
    ensure((align & (align - 1)) == 0, "buffer alignment must be a power of two");
    ensure(size <= NSUIntegerMax - align, "buffer size overflows Metal length");

    MTLResourceOptions options =
        (memory_kind == MemoryKind::GpuOnly) ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
    NSUInteger allocation_length = (NSUInteger)(size + align - 1);
    id<MTLBuffer> metal_buffer = [device->mtl newBufferWithLength:allocation_length options:options];
    ensure(metal_buffer != nil, "Metal failed to allocate a buffer");
    uint64_t base_address = metal_buffer.gpuAddress;
    ensure(base_address != 0, "the selected Metal device does not expose GPU virtual addresses");
    DeviceSize offset = (align - (base_address & (align - 1))) & (align - 1);

    auto* buffer = alloc::alloc_new<Buffer>();
    buffer->mtl = metal_buffer;
    buffer->logical_size = size;
    buffer->resource_offset = offset;
    buffer->memory_kind = memory_kind;
    add_resident(device, metal_buffer);
    return buffer;
}

void destroy_buffer(Device* device, Buffer* buffer) {
    remove_resident(device, buffer->mtl);
    alloc::dealloc_delete(buffer);
}

DevicePtr get_buffer_device_ptr(Buffer* buffer) {
    return DevicePtr((DeviceSize)buffer->mtl.gpuAddress + buffer->resource_offset);
}

void* get_buffer_host_ptr(Buffer* buffer) {
    if (buffer->memory_kind == MemoryKind::GpuOnly)
        return nullptr;
    return (uint8_t*)buffer->mtl.contents + buffer->resource_offset;
}

DeviceSize get_buffer_size(Buffer* buffer) {
    return buffer->logical_size;
}

struct Texture {
    __strong id<MTLTexture> mtl;
    Extent3d size;
    TextureFormat format;
    TextureUsageFlags usage;
    Dimension dimension;
    bool drawable;
};

Texture* create_texture(Device* device, const TextureCreateInfo& ci) {
    ensure(ci.size.width && ci.size.height && ci.size.depth, "texture dimensions must be non-zero");
    MTLPixelFormat pixel_format = convert(ci.format);
    ensure(pixel_format != MTLPixelFormatInvalid, "unsupported Metal texture format");

    MTLTextureDescriptor* descriptor = [MTLTextureDescriptor new];
    descriptor.textureType = convert(ci.dimension);
    descriptor.pixelFormat = pixel_format;
    descriptor.width = ci.size.width;
    descriptor.height = ci.size.height;
    descriptor.depth = ci.size.depth;
    descriptor.mipmapLevelCount = 1;
    descriptor.sampleCount = 1;
    descriptor.storageMode = ci.memory_kind == MemoryKind::GpuOnly ? MTLStorageModePrivate : MTLStorageModeShared;
    MTLTextureUsage usage = MTLTextureUsageUnknown;
    if (flags_has(ci.usage, TextureUsageFlags::SAMPLED))
        usage |= MTLTextureUsageShaderRead;
    if (flags_has(ci.usage, TextureUsageFlags::STORAGE))
        usage |= MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (flags_has(ci.usage, TextureUsageFlags::COLOR_ATTACHMENT) ||
        flags_has(ci.usage, TextureUsageFlags::DEPTH_STENCIL_ATTACHMENT))
        usage |= MTLTextureUsageRenderTarget;
    descriptor.usage = usage;

    id<MTLTexture> metal_texture = [device->mtl newTextureWithDescriptor:descriptor];
    ensure(metal_texture != nil, "Metal failed to allocate a texture");
    auto* texture = alloc::alloc_new<Texture>();
    texture->mtl = metal_texture;
    texture->size = ci.size;
    texture->format = ci.format;
    texture->usage = ci.usage;
    texture->dimension = ci.dimension;
    texture->drawable = false;
    add_resident(device, metal_texture);
    return texture;
}

void destroy_texture(Device* device, Texture* texture) {
    remove_resident(device, texture->mtl);
    alloc::dealloc_delete(texture);
}

TextureFormat get_texture_format(Texture* texture) {
    return texture->format;
}

Extent3d get_texture_size(Texture* texture) {
    return texture->size;
}

TextureUsageFlags get_texture_usage(Texture* texture) {
    return texture->usage;
}

Dimension get_texture_dimension(Texture* texture) {
    return texture->dimension;
}

struct TextureView {
    Texture* texture;
    __strong id<MTLTexture> mtl;
};

TextureView* create_texture_view(Device*, const TextureViewCreateInfo& ci) {
    ensure(ci.texture != nullptr, "texture view requires a texture");
    auto* view = alloc::alloc_new<TextureView>();
    view->texture = ci.texture;
    view->mtl = ci.texture->mtl;
    return view;
}

void destroy_texture_view(Device*, TextureView* view) {
    alloc::dealloc_delete(view);
}

Texture* get_texture_view_texture(TextureView* view) {
    return view->texture;
}

TextureFormat get_texture_view_format(TextureView* view) {
    return view->texture->format;
}

Extent3d get_texture_view_size(TextureView* view) {
    return view->texture->size;
}

TextureUsageFlags get_texture_view_usage(TextureView* view) {
    return view->texture->usage;
}

Dimension get_texture_view_dimension(TextureView* view) {
    return view->texture->dimension;
}

struct Sampler {
    __strong id<MTLSamplerState> mtl;
};

Sampler* create_sampler(Device* device, const SamplerCreateInfo& ci) {
    MTLSamplerDescriptor* descriptor = [MTLSamplerDescriptor new];
    descriptor.supportArgumentBuffers = YES;
    descriptor.minFilter = convert(ci.min_filter);
    descriptor.magFilter = convert(ci.mag_filter);
    descriptor.mipFilter = MTLSamplerMipFilterNotMipmapped;
    descriptor.sAddressMode = convert(ci.address_mode_u);
    descriptor.tAddressMode = convert(ci.address_mode_v);
    descriptor.rAddressMode = convert(ci.address_mode_w);
    id<MTLSamplerState> sampler = [device->mtl newSamplerStateWithDescriptor:descriptor];
    ensure(sampler != nil, "Metal failed to create a sampler");
    auto* result = alloc::alloc_new<Sampler>();
    result->mtl = sampler;
    return result;
}

void destroy_sampler(Device*, Sampler* sampler) {
    alloc::dealloc_delete(sampler);
}

struct DescriptorPool {
    uint32_t texture_capacity;
    uint32_t sampler_capacity;
    uint64_t revision = 1;
    std::atomic<uint32_t> next_texture = 0;
    std::atomic<uint32_t> next_sampler = 0;
    std::mutex mutex;
    std::vector<TextureView*> textures;
    std::vector<Sampler*> samplers;
};

DescriptorPool* create_descriptor_pool(Device*, const DescriptorPoolCreateInfo& ci) {
    auto* pool = alloc::alloc_new<DescriptorPool>();
    pool->texture_capacity = std::max<uint32_t>(ci.texture_count, 1);
    pool->sampler_capacity = std::max<uint32_t>(ci.sampler_count, 1);
    pool->textures.resize(pool->texture_capacity, nullptr);
    pool->samplers.resize(pool->sampler_capacity, nullptr);
    return pool;
}

void destroy_descriptor_pool(Device*, DescriptorPool* descriptor_pool) {
    alloc::dealloc_delete(descriptor_pool);
}

TextureHandle add_texture_to_pool(Device*, DescriptorPool* pool, TextureView* view) {
    ensure(view != nullptr, "cannot add a null texture view to a descriptor pool");
    ensure(flags_has(view->texture->usage, TextureUsageFlags::SAMPLED), "descriptor texture must be sampleable");
    uint32_t index = pool->next_texture.fetch_add(1, std::memory_order_relaxed);
    ensure(index < pool->texture_capacity, "descriptor pool texture capacity exceeded");
    std::lock_guard lock(pool->mutex);
    pool->textures[index] = view;
    ++pool->revision;
    return TextureHandle(index);
}

void remove_texture_from_pool(Device*, DescriptorPool*, TextureHandle) {
    // TODO
}

SamplerHandle add_sampler_to_pool(Device*, DescriptorPool* pool, Sampler* sampler) {
    ensure(sampler != nullptr, "cannot add a null sampler to a descriptor pool");
    uint32_t index = pool->next_sampler.fetch_add(1, std::memory_order_relaxed);
    ensure(index < pool->sampler_capacity, "descriptor pool sampler capacity exceeded");
    std::lock_guard lock(pool->mutex);
    pool->samplers[index] = sampler;
    ++pool->revision;
    return SamplerHandle(index);
}

void remove_sampler_from_pool(Device*, DescriptorPool*, SamplerHandle) {
    // TODO
}

namespace {

using MSLCompiler = spirv_cross::CompilerMSL;

struct CompiledShader {
    std::string source;
    std::string function_name;
    bool uses_descriptor_pool = false;
    MTLSize threads_per_threadgroup = MTLSizeMake(1, 1, 1);
};

static void validate_shader_resources(MSLCompiler& compiler, DescriptorPool* pool) {
    auto resources = compiler.get_shader_resources();
    ensure(
        resources.sampled_images.empty(),
        "combined image-sampler descriptors are not supported; use separate images and samplers");
    ensure(resources.storage_images.empty(), "storage-texture descriptors are not exposed by the GPU API yet");
    ensure(
        resources.uniform_buffers.empty() && resources.storage_buffers.empty() && resources.subpass_inputs.empty() &&
            resources.atomic_counters.empty(),
        "this GPU API only exposes sampled-image and sampler descriptors");

    auto validate_binding = [&](const auto& descriptors, uint32_t expected_binding) {
        for (const auto& descriptor : descriptors) {
            ensure(pool != nullptr, "shader declares descriptors but the pipeline has no descriptor pool");
            ensure(
                compiler.get_decoration(descriptor.id, spv::DecorationDescriptorSet) == 0 &&
                    compiler.get_decoration(descriptor.id, spv::DecorationBinding) == expected_binding,
                "shader descriptor does not match the GPU descriptor-pool layout");
        }
    };
    validate_binding(resources.separate_images, 0);
    validate_binding(resources.separate_samplers, 2);
}

static void apply_specialization_constants(
    MSLCompiler& compiler,
    Span<SpecializationConstant const> specialization_constants) {
    if (specialization_constants == nullptr)
        return;

    const auto reflected = compiler.get_specialization_constants();
    for (const auto& specialization : specialization_constants) {
        auto found = std::find_if(reflected.begin(), reflected.end(), [&](const auto& item) {
            return item.constant_id == specialization.id;
        });
        ensure(found != reflected.end(), "specialization constant id is absent from the SPIR-V shader");
        auto& scalar = compiler.get_constant(found->id).m.c[0].r[0];
        switch (specialization.type) {
        case SpecializationConstant::Type::Null: panic("null specialization constant type");
        case SpecializationConstant::Type::UInt8:
            scalar.u32 = static_cast<uint8_t>(specialization.data.uint_value);
            break;
        case SpecializationConstant::Type::UInt16:
            scalar.u32 = static_cast<uint16_t>(specialization.data.uint_value);
            break;
        case SpecializationConstant::Type::UInt32: scalar.u32 = specialization.data.uint_value; break;
        case SpecializationConstant::Type::Int8:
            scalar.u32 =
                static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(specialization.data.int_value)));
            break;
        case SpecializationConstant::Type::Int16:
            scalar.u32 =
                static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(specialization.data.int_value)));
            break;
        case SpecializationConstant::Type::Int32: scalar.i32 = specialization.data.int_value; break;
        case SpecializationConstant::Type::Float32: scalar.f32 = specialization.data.float32_value; break;
        }
    }
}

static void add_argument_buffer_mapping(MSLCompiler& compiler, spv::ExecutionModel stage, DescriptorPool* pool) {
    using Binding = spirv_cross::MSLResourceBinding;
    Binding argument_buffer {};
    argument_buffer.stage = stage;
    // This special binding maps the argument buffer itself to a Metal buffer slot.
    // SPIRV-Cross also classifies it when padding argument-buffer resource indices.
    argument_buffer.basetype = spirv_cross::SPIRType::UInt;
    argument_buffer.desc_set = 0;
    argument_buffer.binding = spirv_cross::kArgumentBufferBinding;
    argument_buffer.count = 1;
    argument_buffer.msl_buffer = 0;
    compiler.add_msl_resource_binding(argument_buffer);

    Binding textures {};
    textures.stage = stage;
    textures.basetype = spirv_cross::SPIRType::Image;
    textures.desc_set = 0;
    textures.binding = 0;
    textures.count = pool->texture_capacity;
    textures.msl_texture = 0;
    compiler.add_msl_resource_binding(textures);

    Binding storage_textures {};
    storage_textures.stage = stage;
    storage_textures.basetype = spirv_cross::SPIRType::Image;
    storage_textures.desc_set = 0;
    storage_textures.binding = 1;
    storage_textures.count = 1;
    storage_textures.msl_texture = pool->texture_capacity;
    compiler.add_msl_resource_binding(storage_textures);

    Binding samplers {};
    samplers.stage = stage;
    samplers.basetype = spirv_cross::SPIRType::Sampler;
    samplers.desc_set = 0;
    samplers.binding = 2;
    samplers.count = pool->sampler_capacity;
    samplers.msl_sampler = pool->texture_capacity + 1;
    compiler.add_msl_resource_binding(samplers);
}

static CompiledShader compile_shader(
    Device* device,
    ShaderSource shader,
    spv::ExecutionModel stage,
    DescriptorPool* pool,
    Span<SpecializationConstant const> specialization_constants) {
    ensure(shader.spv_code != nullptr && shader.spv_code.count() > 0, "shader SPIR-V must not be empty");
    MSLCompiler compiler(shader.spv_code.items(), shader.spv_code.count());
    auto entry_name = to_string(shader.entry);
    compiler.set_entry_point(entry_name, stage);
    validate_shader_resources(compiler, pool);

    MSLCompiler::Options options = compiler.get_msl_options();
    options.set_msl_version(3, 0);
    options.argument_buffers = pool != nullptr;
    options.argument_buffers_tier = MSLCompiler::Options::ArgumentBuffersTier::Tier2;
    options.force_active_argument_buffer_resources = true;
    options.pad_argument_buffer_resources = true;
    compiler.set_msl_options(options);

    if (pool != nullptr)
        add_argument_buffer_mapping(compiler, stage, pool);

    spirv_cross::MSLResourceBinding push_constants {};
    push_constants.stage = stage;
    push_constants.basetype = spirv_cross::SPIRType::UInt;
    push_constants.desc_set = spirv_cross::kPushConstDescSet;
    push_constants.binding = spirv_cross::kPushConstBinding;
    push_constants.count = 1;
    push_constants.msl_buffer = 1;
    compiler.add_msl_resource_binding(push_constants);

    apply_specialization_constants(compiler, specialization_constants);
    CompiledShader result;
    if (stage == spv::ExecutionModelGLCompute) {
        spirv_cross::SpecializationConstant local_x {};
        spirv_cross::SpecializationConstant local_y {};
        spirv_cross::SpecializationConstant local_z {};
        compiler.get_work_group_size_specialization_constants(local_x, local_y, local_z);
        auto local_size = [&](uint32_t axis, const spirv_cross::SpecializationConstant& specialization) {
            uint32_t size = compiler.get_execution_mode_argument(spv::ExecutionModeLocalSize, axis);
            uint32_t local_size_id = compiler.get_execution_mode_argument(spv::ExecutionModeLocalSizeId, axis);
            if (local_size_id != 0)
                size = compiler.get_constant(local_size_id).scalar();
            else if (specialization.id != 0)
                size = compiler.get_constant(specialization.id).scalar();
            return size;
        };
        result.threads_per_threadgroup =
            MTLSizeMake(local_size(0, local_x), local_size(1, local_y), local_size(2, local_z));
        ensure(
            result.threads_per_threadgroup.width != 0 && result.threads_per_threadgroup.height != 0 &&
                result.threads_per_threadgroup.depth != 0,
            "compute shader has an invalid local workgroup size");
    }
    result.source = compiler.compile();
    result.function_name = compiler.get_cleansed_entry_point_name(entry_name, stage);
    result.uses_descriptor_pool = pool != nullptr && (compiler.is_msl_resource_binding_used(stage, 0, 0) ||
                                                      compiler.is_msl_resource_binding_used(stage, 0, 2));
    ensure(!result.source.empty() && !result.function_name.empty(), "SPIR-V to MSL conversion failed");
    (void)device;
    // println("compiled MSL shader:\n{}", result.source);
    return result;
}

static id<MTLLibrary> create_library(Device* device, const std::string& source) {
    NSString* source_string = to_ns_string(StringView(source.data(), source.size()));
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    options.languageVersion = MTLLanguageVersion3_0;
    NSError* error = nil;
    id<MTLLibrary> library = [device->mtl newLibraryWithSource:source_string options:options error:&error];
    if (library == nil)
        panic_ns_string(error.localizedDescription ?: @"Metal failed to compile generated MSL");
    return library;
}

struct ArgumentBinding {
    uint64_t revision = 0;
    __strong id<MTLArgumentEncoder> encoder;
    __strong id<MTLBuffer> buffer;
};

static ArgumentBinding make_argument_binding(
    Device* device,
    id<MTLFunction> function,
    DescriptorPool* pool,
    bool shader_uses_pool) {
    ArgumentBinding binding {};
    if (pool == nullptr || !shader_uses_pool)
        return binding;
    binding.encoder = [function newArgumentEncoderWithBufferIndex:0];
    ensure(binding.encoder != nil, "shader has a descriptor pool but no MSL argument buffer at index 0");
    (void)device;
    return binding;
}

static id<MTLBuffer> argument_snapshot(Device* device, ArgumentBinding& binding, DescriptorPool* pool) {
    if (pool == nullptr || binding.encoder == nil)
        return nil;
    std::lock_guard lock(pool->mutex);
    if (binding.revision == pool->revision)
        return binding.buffer;
    // Submitted draws may still read the previous snapshot. Publish a fresh
    // buffer when descriptors change; ordinary Metal command buffers retain
    // the particular buffer bound by each draw or dispatch.
    id<MTLBuffer> buffer = [device->mtl newBufferWithLength:binding.encoder.encodedLength
                                                    options:MTLResourceStorageModeShared];
    ensure(buffer != nil, "Metal failed to allocate an argument buffer");
    [binding.encoder setArgumentBuffer:buffer offset:0];
    for (uint32_t i = 0; i < pool->texture_capacity; ++i) {
        id<MTLTexture> texture = pool->textures[i] != nullptr ? pool->textures[i]->mtl : nil;
        [binding.encoder setTexture:texture atIndex:i];
    }
    // Binding 1 is reserved for storage textures in the public API. Storage texture descriptors are not exposed yet.
    [binding.encoder setTexture:nil atIndex:pool->texture_capacity];
    for (uint32_t i = 0; i < pool->sampler_capacity; ++i) {
        id<MTLSamplerState> sampler = pool->samplers[i] != nullptr ? pool->samplers[i]->mtl : nil;
        [binding.encoder setSamplerState:sampler atIndex:i + pool->texture_capacity + 1];
    }
    binding.buffer = buffer;
    binding.revision = pool->revision;
    return buffer;
}

static id<MTLDepthStencilState> create_depth_state(Device* device, const DepthState& depth_state) {
    if (depth_state.depth_format == TextureFormat::Null)
        return nil;
    MTLDepthStencilDescriptor* descriptor = [[MTLDepthStencilDescriptor alloc] init];
    descriptor.depthCompareFunction = convert(depth_state.depth_compare_op);
    descriptor.depthWriteEnabled = YES;
    id<MTLDepthStencilState> state = [device->mtl newDepthStencilStateWithDescriptor:descriptor];
    ensure(state != nil, "Metal failed to create a depth-stencil state");
    return state;
}

} // namespace

struct PipelineBase {
    DescriptorPool* descriptor_pool;
    uint32_t shader_arg_ptrs_count;
};

struct ComputePipeline {
    PipelineBase base;
    __strong id<MTLComputePipelineState> mtl;
    ArgumentBinding arguments;
    MTLSize threads_per_threadgroup;
};

struct GraphicsPipeline {
    PipelineBase base;
    __strong id<MTLRenderPipelineState> mtl;
    __strong id<MTLDepthStencilState> depth_state;
    ArgumentBinding vertex_arguments;
    ArgumentBinding fragment_arguments;
    FrontFace front_face;
    CullMode cull_mode;
};

ComputePipeline* create_compute_pipeline(Device* device, const ComputePipelineCreateInfo& ci) {
    ensure(ci.shader_arg_ptrs_count <= 16, "at most 16 shader argument pointers are supported");
    CompiledShader shader = compile_shader(
        device,
        ci.shader,
        spv::ExecutionModelGLCompute,
        ci.descriptor_pool,
        ci.specialization_constants);
    id<MTLLibrary> library = create_library(device, shader.source);
    NSString* function_name = [[NSString alloc] initWithBytes:shader.function_name.data()
                                                       length:shader.function_name.size()
                                                     encoding:NSUTF8StringEncoding];
    id<MTLFunction> function = [library newFunctionWithName:function_name];
    ensure(function != nil, "Metal could not find the compiled compute entry point");

    NSError* error = nil;
    id<MTLComputePipelineState> state = [device->mtl newComputePipelineStateWithFunction:function error:&error];
    if (state == nil)
        panic_ns_string(error.localizedDescription ?: @"Metal failed to create a compute pipeline");

    auto* pipeline = alloc::alloc_new<ComputePipeline>();
    pipeline->base = {ci.descriptor_pool, ci.shader_arg_ptrs_count};
    pipeline->mtl = state;
    pipeline->threads_per_threadgroup = shader.threads_per_threadgroup;
    pipeline->arguments = make_argument_binding(device, function, ci.descriptor_pool, shader.uses_descriptor_pool);
    ensure(
        (NSUInteger)(pipeline->threads_per_threadgroup.width * pipeline->threads_per_threadgroup.height *
                     pipeline->threads_per_threadgroup.depth) <= state.maxTotalThreadsPerThreadgroup,
        "compute shader local size exceeds the Metal pipeline limit");
    return pipeline;
}

void destroy_compute_pipeline(Device*, ComputePipeline* pipeline) {
    alloc::dealloc_delete(pipeline);
}

GraphicsPipeline* create_graphics_pipeline(Device* device, const GraphicsPipelineCreateInfo& ci) {
    ensure(ci.shader_arg_ptrs_count <= 16, "at most 16 shader argument pointers are supported");
    ensure(format_is_color(ci.color_state.format), "graphics pipeline requires a color format");
    ensure(
        ci.depth_state.depth_format == TextureFormat::Null || format_is_depth(ci.depth_state.depth_format),
        "graphics pipeline depth format must be a depth format");

    CompiledShader vertex_shader = compile_shader(
        device,
        ci.vertex_shader,
        spv::ExecutionModelVertex,
        ci.descriptor_pool,
        ci.specialization_constants);
    CompiledShader fragment_shader = compile_shader(
        device,
        ci.fragment_shader,
        spv::ExecutionModelFragment,
        ci.descriptor_pool,
        ci.specialization_constants);
    id<MTLLibrary> vertex_library = create_library(device, vertex_shader.source);
    id<MTLLibrary> fragment_library = create_library(device, fragment_shader.source);
    NSString* vertex_name = [[NSString alloc] initWithBytes:vertex_shader.function_name.data()
                                                     length:vertex_shader.function_name.size()
                                                   encoding:NSUTF8StringEncoding];
    NSString* fragment_name = [[NSString alloc] initWithBytes:fragment_shader.function_name.data()
                                                       length:fragment_shader.function_name.size()
                                                     encoding:NSUTF8StringEncoding];
    id<MTLFunction> vertex_function = [vertex_library newFunctionWithName:vertex_name];
    id<MTLFunction> fragment_function = [fragment_library newFunctionWithName:fragment_name];
    ensure(vertex_function != nil && fragment_function != nil, "Metal could not find a compiled graphics entry point");

    MTLRenderPipelineDescriptor* descriptor = [[MTLRenderPipelineDescriptor alloc] init];
    descriptor.vertexFunction = vertex_function;
    descriptor.fragmentFunction = fragment_function;
    descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    descriptor.colorAttachments[0].pixelFormat = convert(ci.color_state.format);
    if (format_is_depth(ci.depth_state.depth_format))
        descriptor.depthAttachmentPixelFormat = convert(ci.depth_state.depth_format);
    if (format_is_stencil(ci.depth_state.depth_format))
        descriptor.stencilAttachmentPixelFormat = convert(ci.depth_state.depth_format);

    MTLRenderPipelineColorAttachmentDescriptor* color = descriptor.colorAttachments[0];
    color.blendingEnabled = ci.color_state.blend_enabled;
    color.sourceRGBBlendFactor = convert(ci.color_state.color_blending.src_factor);
    color.destinationRGBBlendFactor = convert(ci.color_state.color_blending.dst_factor);
    color.rgbBlendOperation = convert(ci.color_state.color_blending.op);
    color.sourceAlphaBlendFactor = convert(ci.color_state.alpha_blending.src_factor);
    color.destinationAlphaBlendFactor = convert(ci.color_state.alpha_blending.dst_factor);
    color.alphaBlendOperation = convert(ci.color_state.alpha_blending.op);

    NSError* error = nil;
    id<MTLRenderPipelineState> state = [device->mtl newRenderPipelineStateWithDescriptor:descriptor error:&error];
    if (state == nil)
        panic_ns_string(error.localizedDescription ?: @"Metal failed to create a render pipeline");

    auto* pipeline = alloc::alloc_new<GraphicsPipeline>();
    pipeline->base = {ci.descriptor_pool, ci.shader_arg_ptrs_count};
    pipeline->mtl = state;
    pipeline->depth_state = create_depth_state(device, ci.depth_state);
    pipeline->vertex_arguments =
        make_argument_binding(device, vertex_function, ci.descriptor_pool, vertex_shader.uses_descriptor_pool);
    pipeline->fragment_arguments =
        make_argument_binding(device, fragment_function, ci.descriptor_pool, fragment_shader.uses_descriptor_pool);
    pipeline->front_face = ci.front_face;
    pipeline->cull_mode = ci.cull_mode;
    return pipeline;
}

void destroy_graphics_pipeline(Device*, GraphicsPipeline* pipeline) {
    alloc::dealloc_delete(pipeline);
}

struct StrongBuffer {
    __strong id<MTLBuffer> value;
};

struct CommandBuffer {
    Queue* owner_queue;
    __strong id<MTLCommandBuffer> mtl;
    __strong id<MTLRenderCommandEncoder> render_encoder;
    __strong id<MTLComputeCommandEncoder> compute_encoder;
    __strong id<MTLBlitCommandEncoder> blit_encoder;
    std::vector<StrongBuffer> temporary_buffers;
    bool recording;
    bool ended;
    bool submitted;
    bool is_in_rendering;
};

CommandBuffer* create_command_buffer(Device*, Queue* queue) {
    auto* command_buffer = alloc::alloc_new<CommandBuffer>();
    command_buffer->owner_queue = queue;
    return command_buffer;
}

static void end_active_encoders(CommandBuffer* cb) {
    if (cb->render_encoder != nil) {
        [cb->render_encoder endEncoding];
        cb->render_encoder = nil;
    }
    if (cb->compute_encoder != nil) {
        [cb->compute_encoder endEncoding];
        cb->compute_encoder = nil;
    }
    if (cb->blit_encoder != nil) {
        [cb->blit_encoder endEncoding];
        cb->blit_encoder = nil;
    }
}

void destroy_command_buffer(Device*, CommandBuffer* cb) {
    if (cb->recording)
        end_active_encoders(cb);
    alloc::dealloc_delete(cb);
}

struct Swapchain {
    Device* device;
    __strong CAMetalLayer* layer;
    __strong id<CAMetalDrawable> drawable;
    Texture* current_texture;
    TextureView* current_view;
    Extent2d size;
    TextureFormat format;
};

static void release_swapchain_frame(Swapchain* swapchain) {
    if (swapchain->current_texture != nullptr)
        remove_resident(swapchain->device, swapchain->current_texture->mtl);
    alloc::dealloc_delete(swapchain->current_view);
    alloc::dealloc_delete(swapchain->current_texture);
    swapchain->current_view = nullptr;
    swapchain->current_texture = nullptr;
    swapchain->drawable = nil;
}

static TextureFormat select_layer_format(const SwapchainConfigurator& config) {
    const TextureFormat supported[] = {TextureFormat::Bgra8UnormSrgb, TextureFormat::Bgra8Unorm};
    Span<TextureFormat const> formats(supported, 2);
    size_t selected = 0;
    if (config.format_selector_func != nullptr) {
        selected = config.format_selector_func(formats, config.format_selector_func_user_data);
        if (selected == std::numeric_limits<size_t>::max())
            return TextureFormat::Null;
        ensure(selected < formats.count(), "swapchain format selector returned an out-of-range index");
    } else {
        for (size_t i = 0; i < formats.count(); ++i) {
            if (format_is_srgb(formats[i])) {
                selected = i;
                break;
            }
        }
    }
    return formats[selected];
}

static void configure_swapchain(Swapchain* swapchain, const SwapchainConfigurator& config) {
    TextureFormat format = select_layer_format(config);
    if (format == TextureFormat::Null) {
        swapchain->format = TextureFormat::Null;
        return;
    }
    swapchain->format = format;
    swapchain->layer.device = swapchain->device->mtl;
    swapchain->layer.pixelFormat = convert(format);
    swapchain->layer.framebufferOnly = NO;
    if (config.preferred_size.width != 0 && config.preferred_size.height != 0) {
        swapchain->layer.drawableSize = CGSizeMake(config.preferred_size.width, config.preferred_size.height);
    } else {
        CGSize point_size = swapchain->layer.bounds.size;
        CGFloat scale = swapchain->layer.contentsScale > 0 ? swapchain->layer.contentsScale : 1.0;
        swapchain->layer.drawableSize = CGSizeMake(point_size.width * scale, point_size.height * scale);
    }
    swapchain->size = Extent2d {
        .width = (uint32_t)swapchain->layer.drawableSize.width,
        .height = (uint32_t)swapchain->layer.drawableSize.height,
    };
}

Swapchain* create_swapchain_on_metal_layer(Device* device, void* metal_layer, const SwapchainConfigurator& config) {
    ensure(metal_layer != nullptr, "a CAMetalLayer is required to create a swapchain");
    auto* swapchain = alloc::alloc_new<Swapchain>();
    swapchain->device = device;
    swapchain->layer = (__bridge CAMetalLayer*)metal_layer;
    configure_swapchain(swapchain, config);
    if (swapchain->format == TextureFormat::Null) {
        alloc::dealloc_delete(swapchain);
        return nullptr;
    }
    return swapchain;
}

Swapchain* create_swapchain_on_vk_surface(Device*, VkSurfaceKHR_T*, const SwapchainConfigurator&) {
    eprintln("[ERROR] GPU Metal backend: Vulkan surfaces cannot be used by the Metal backend\n");
    return nullptr;
}

#if defined(GPU_API_GLFW_SUPPORT)
Swapchain* create_swapchain_on_glfw_window(
    Instance*,
    Device* device,
    GLFWwindow* window,
    const SwapchainConfigurator& config) {
    ensure(window != nullptr, "a GLFW window is required to create a swapchain");
    NSWindow* native_window = glfwGetCocoaWindow(window);
    NSView* content_view = native_window.contentView;
    content_view.wantsLayer = YES;
    CAMetalLayer* layer = nil;
    if ([content_view.layer isKindOfClass:[CAMetalLayer class]]) {
        layer = (CAMetalLayer*)content_view.layer;
    } else {
        layer = [CAMetalLayer layer];
        layer.contentsScale = native_window.backingScaleFactor;
        content_view.layer = layer;
    }
    return create_swapchain_on_metal_layer(device, (__bridge void*)layer, config);
}
#endif

void recreate_swapchain(Device* device, Swapchain* swapchain, const SwapchainConfigurator& config) {
    release_swapchain_frame(swapchain);
    swapchain->device = device;
    configure_swapchain(swapchain, config);
}

void destroy_swapchain(Instance*, Device*, Swapchain* swapchain) {
    release_swapchain_frame(swapchain);
    alloc::dealloc_delete(swapchain);
}

Extent2d get_swapchain_size(Swapchain* swapchain) {
    return swapchain->size;
}

TextureFormat get_swapchain_format(Swapchain* swapchain) {
    return swapchain->format;
}

size_t get_swapchain_frames_count(Swapchain* swapchain) {
    return swapchain->layer.maximumDrawableCount;
}

SwapchainStatus swapchain_acquire_next_frame(Device*, Swapchain* swapchain) {
    release_swapchain_frame(swapchain);
    swapchain->drawable = [swapchain->layer nextDrawable];
    if (swapchain->drawable == nil)
        return SwapchainStatus::Invalidated;

    id<MTLTexture> drawable_texture = swapchain->drawable.texture;
    Extent3d texture_size {
        .width = (uint32_t)drawable_texture.width,
        .height = (uint32_t)drawable_texture.height,
        .depth = 1,
    };
    swapchain->size = Extent2d {.width = texture_size.width, .height = texture_size.height};

    auto* texture = alloc::alloc_new<Texture>();
    texture->mtl = drawable_texture;
    texture->size = texture_size;
    texture->format = swapchain->format;
    texture->usage = TextureUsageFlags::SAMPLED | TextureUsageFlags::COLOR_ATTACHMENT |
                     TextureUsageFlags::TRANSFER_SRC | TextureUsageFlags::TRANSFER_DST;
    texture->dimension = Dimension::D2;
    texture->drawable = true;
    add_resident(swapchain->device, drawable_texture);
    auto* view = alloc::alloc_new<TextureView>();
    view->texture = texture;
    view->mtl = drawable_texture;
    swapchain->current_texture = texture;
    swapchain->current_view = view;
    return SwapchainStatus::Optimal;
}

Texture* get_swapchain_current_texture(Swapchain* swapchain) {
    return swapchain->current_texture;
}

TextureView* get_swapchain_current_texture_view(Swapchain* swapchain) {
    return swapchain->current_view;
}

namespace cmd {

static void require_recording(CommandBuffer* cb) {
    ensure(cb->recording && !cb->ended && cb->mtl != nil, "command buffer is not recording");
}

static id<MTLBlitCommandEncoder> get_blit_encoder(CommandBuffer* cb) {
    require_recording(cb);
    if (cb->render_encoder != nil || cb->compute_encoder != nil)
        end_active_encoders(cb);
    if (cb->blit_encoder == nil) {
        cb->blit_encoder = [cb->mtl blitCommandEncoder];
        ensure(cb->blit_encoder != nil, "Metal failed to create a blit encoder");
    }
    return cb->blit_encoder;
}

static id<MTLComputeCommandEncoder> get_compute_encoder(CommandBuffer* cb) {
    require_recording(cb);
    ensure(!cb->is_in_rendering, "compute commands cannot be recorded inside rendering");
    if (cb->render_encoder != nil || cb->blit_encoder != nil)
        end_active_encoders(cb);
    if (cb->compute_encoder == nil) {
        cb->compute_encoder = [cb->mtl computeCommandEncoder];
        ensure(cb->compute_encoder != nil, "Metal failed to create a compute encoder");
    }
    return cb->compute_encoder;
}

static id<MTLRenderCommandEncoder> get_render_encoder(CommandBuffer* cb) {
    require_recording(cb);
    ensure(cb->is_in_rendering, "draw commands must be recorded inside rendering");
    if (cb->compute_encoder != nil || cb->blit_encoder != nil)
        end_active_encoders(cb);
    ensure(cb->render_encoder != nil, "render encoder was not started");
    return cb->render_encoder;
}

void begin(CommandBuffer* cb) {
    ensure(!cb->recording, "command buffer is already recording");
    cb->temporary_buffers.clear();
    cb->mtl = [cb->owner_queue->mtl commandBuffer];
    ensure(cb->mtl != nil, "Metal failed to create a command buffer");
    cb->recording = true;
    cb->ended = false;
    cb->submitted = false;
    cb->is_in_rendering = false;
}

void end(CommandBuffer* cb) {
    require_recording(cb);
    ensure(!cb->is_in_rendering, "end rendering before ending the command buffer");
    end_active_encoders(cb);
    cb->recording = false;
    cb->ended = true;
}

void barrier(CommandBuffer* cb) {
    require_recording(cb);
    if (cb->render_encoder != nil) {
        MTLBarrierScope scope = MTLBarrierScopeBuffers | MTLBarrierScopeTextures;
        MTLRenderStages stages = MTLRenderStageVertex | MTLRenderStageFragment;
        [cb->render_encoder memoryBarrierWithScope:scope afterStages:stages beforeStages:stages];
        return;
    }
    // Metal's tracked-resource hazard system orders accesses across encoder boundaries.
    // Closing the current encoder gives later commands an explicit boundary.
    end_active_encoders(cb);
}

static void validate_shader_args(uint32_t required_count, Span<DevicePtr const> args) {
    if (args.count() != required_count)
        panic("draw or dispatch supplied the wrong number of shader argument pointers");
}

static void bind_compute_arguments(Device* device, id<MTLComputeCommandEncoder> encoder, ComputePipeline* pipeline) {
    id<MTLBuffer> compute_buffer = argument_snapshot(device, pipeline->arguments, pipeline->base.descriptor_pool);
    if (compute_buffer != nil)
        [encoder setBuffer:compute_buffer offset:0 atIndex:0];
}

static void bind_graphics_arguments(
    Device* device,
    id<MTLRenderCommandEncoder> encoder,
    GraphicsPipeline* pipeline,
    Span<DevicePtr const> args) {
    id<MTLBuffer> vertex_buffer = argument_snapshot(device, pipeline->vertex_arguments, pipeline->base.descriptor_pool);
    id<MTLBuffer> fragment_buffer =
        argument_snapshot(device, pipeline->fragment_arguments, pipeline->base.descriptor_pool);
    if (vertex_buffer != nil) {
        [encoder setVertexBuffer:vertex_buffer offset:0 atIndex:0];
    }
    if (fragment_buffer != nil) {
        [encoder setFragmentBuffer:fragment_buffer offset:0 atIndex:0];
    }
    if (args.count() != 0) {
        NSUInteger length = args.count() * sizeof(DevicePtr);
        [encoder setVertexBytes:args.items() length:length atIndex:1];
        [encoder setFragmentBytes:args.items() length:length atIndex:1];
    }
}

void dispatch(CommandBuffer* cb, DispatchCall info) {
    ensure(info.pipeline != nullptr, "dispatch requires a compute pipeline");
    validate_shader_args(info.pipeline->base.shader_arg_ptrs_count, info.shader_arg_ptrs);
    id<MTLComputeCommandEncoder> encoder = get_compute_encoder(cb);
    [encoder setComputePipelineState:info.pipeline->mtl];
    bind_compute_arguments(cb->owner_queue->device, encoder, info.pipeline);
    if (info.shader_arg_ptrs.count() != 0) {
        [encoder setBytes:info.shader_arg_ptrs.items()
                   length:info.shader_arg_ptrs.count() * sizeof(DevicePtr)
                  atIndex:1];
    }
    [encoder dispatchThreadgroups:MTLSizeMake(
                                      info.workgroup_size.width,
                                      info.workgroup_size.height,
                                      info.workgroup_size.depth)
            threadsPerThreadgroup:info.pipeline->threads_per_threadgroup];
}

void copy_buffer(
    CommandBuffer* cb,
    Buffer* src_buffer,
    DeviceSize src_offset,
    Buffer* dst_buffer,
    DeviceSize dst_offset,
    DeviceSize size) {
    ensure(src_buffer != nullptr && dst_buffer != nullptr, "buffer copy requires valid buffers");
    ensure(
        src_offset + size <= src_buffer->logical_size && dst_offset + size <= dst_buffer->logical_size,
        "buffer copy range is out of bounds");
    id<MTLBlitCommandEncoder> encoder = get_blit_encoder(cb);
    [encoder copyFromBuffer:src_buffer->mtl
               sourceOffset:src_buffer->resource_offset + src_offset
                   toBuffer:dst_buffer->mtl
          destinationOffset:dst_buffer->resource_offset + dst_offset
                       size:size];
}

static id<MTLBuffer> make_temporary_buffer(CommandBuffer* cb, size_t size) {
    id<MTLBuffer> buffer = [cb->owner_queue->device->mtl newBufferWithLength:size
                                                                     options:MTLResourceStorageModePrivate];
    ensure(buffer != nil, "Metal failed to allocate a texture-copy staging buffer");
    cb->temporary_buffers.push_back(StrongBuffer {.value = buffer});
    return buffer;
}

static MTLSize texture_copy_size(Texture* texture) {
    return MTLSizeMake(texture->size.width, texture->size.height, texture->size.depth);
}

static size_t tight_texture_row_bytes(Texture* texture) {
    return (size_t)texture->size.width * format_pixel_depth(texture->format);
}

void copy_texture_to_buffer(CommandBuffer* cb, Texture* src_texture, Buffer* dst_buffer, DeviceSize dst_offset) {
    ensure(src_texture != nullptr && dst_buffer != nullptr, "texture copy requires valid resources");
    ensure(flags_has(src_texture->usage, TextureUsageFlags::TRANSFER_SRC), "texture needs transfer-source usage");
    size_t tight_row = tight_texture_row_bytes(src_texture);
    size_t padded_row = (tight_row + 255) & ~size_t(255);
    size_t bytes_per_image = padded_row * src_texture->size.height;
    size_t packed_size = tight_row * src_texture->size.height * src_texture->size.depth;
    ensure(dst_offset + packed_size <= dst_buffer->logical_size, "texture copy destination range is out of bounds");
    id<MTLBuffer> staging = make_temporary_buffer(cb, bytes_per_image * src_texture->size.depth);
    id<MTLBlitCommandEncoder> encoder = get_blit_encoder(cb);
    [encoder copyFromTexture:src_texture->mtl
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:MTLOriginMake(0, 0, 0)
                      sourceSize:texture_copy_size(src_texture)
                        toBuffer:staging
               destinationOffset:0
          destinationBytesPerRow:padded_row
        destinationBytesPerImage:bytes_per_image];
    for (size_t z = 0; z < src_texture->size.depth; ++z) {
        for (size_t y = 0; y < src_texture->size.height; ++y) {
            size_t source_offset = z * bytes_per_image + y * padded_row;
            size_t destination_offset =
                dst_buffer->resource_offset + dst_offset + (z * src_texture->size.height + y) * tight_row;
            [encoder copyFromBuffer:staging
                       sourceOffset:source_offset
                           toBuffer:dst_buffer->mtl
                  destinationOffset:destination_offset
                               size:tight_row];
        }
    }
}

void copy_buffer_to_texture(CommandBuffer* cb, Buffer* src_buffer, Texture* dst_texture, DeviceSize src_offset) {
    ensure(src_buffer != nullptr && dst_texture != nullptr, "texture upload requires valid resources");
    ensure(flags_has(dst_texture->usage, TextureUsageFlags::TRANSFER_DST), "texture needs transfer-destination usage");
    size_t tight_row = tight_texture_row_bytes(dst_texture);
    size_t padded_row = (tight_row + 255) & ~size_t(255);
    size_t bytes_per_image = padded_row * dst_texture->size.height;
    size_t packed_size = tight_row * dst_texture->size.height * dst_texture->size.depth;
    ensure(src_offset + packed_size <= src_buffer->logical_size, "texture upload source range is out of bounds");
    id<MTLBuffer> staging = make_temporary_buffer(cb, bytes_per_image * dst_texture->size.depth);
    id<MTLBlitCommandEncoder> encoder = get_blit_encoder(cb);
    for (size_t z = 0; z < dst_texture->size.depth; ++z) {
        for (size_t y = 0; y < dst_texture->size.height; ++y) {
            size_t source_offset =
                src_buffer->resource_offset + src_offset + (z * dst_texture->size.height + y) * tight_row;
            size_t destination_offset = z * bytes_per_image + y * padded_row;
            [encoder copyFromBuffer:src_buffer->mtl
                       sourceOffset:source_offset
                           toBuffer:staging
                  destinationOffset:destination_offset
                               size:tight_row];
        }
    }
    [encoder copyFromBuffer:staging
               sourceOffset:0
          sourceBytesPerRow:padded_row
        sourceBytesPerImage:bytes_per_image
                 sourceSize:texture_copy_size(dst_texture)
                  toTexture:dst_texture->mtl
           destinationSlice:0
           destinationLevel:0
          destinationOrigin:MTLOriginMake(0, 0, 0)];
}

void update_buffer(CommandBuffer* cb, void const* data, size_t size, Buffer* dst_buffer, size_t dst_offset) {
    ensure(data != nullptr && size != 0, "buffer update requires non-empty data");
    ensure(
        size <= 65536 && size % 4 == 0 && dst_offset % 4 == 0,
        "buffer update size and offset must meet API alignment limits");
    ensure(dst_offset + size <= dst_buffer->logical_size, "buffer update range is out of bounds");
    id<MTLBuffer> staging = [cb->owner_queue->device->mtl newBufferWithBytes:data
                                                                      length:size
                                                                     options:MTLResourceStorageModeShared];
    ensure(staging != nil, "Metal failed to allocate a buffer-update staging resource");
    cb->temporary_buffers.push_back(StrongBuffer {.value = staging});
    id<MTLBlitCommandEncoder> encoder = get_blit_encoder(cb);
    [encoder copyFromBuffer:staging
               sourceOffset:0
                   toBuffer:dst_buffer->mtl
          destinationOffset:dst_buffer->resource_offset + dst_offset
                       size:size];
}

void transition_texture_layout(CommandBuffer* cb, Texture* texture, TextureLayout) {
    require_recording(cb);
    ensure(texture != nullptr, "texture layout transition requires a texture");
    // Metal tracks texture usage and access hazards itself; Vulkan's explicit layout transitions have no Metal peer.
}

void begin_rendering(CommandBuffer* cb, const BeginRenderingCall& info) {
    require_recording(cb);
    ensure(!cb->is_in_rendering, "cannot begin rendering while a render pass is active");
    ensure(info.color_attachment.texture != nullptr, "rendering requires a color attachment");
    ensure(
        flags_has(info.color_attachment.texture->texture->usage, TextureUsageFlags::COLOR_ATTACHMENT),
        "color attachment texture needs color-attachment usage");
    if (cb->compute_encoder != nil || cb->blit_encoder != nil)
        end_active_encoders(cb);

    MTLRenderPassDescriptor* descriptor = [MTLRenderPassDescriptor renderPassDescriptor];
    MTLRenderPassColorAttachmentDescriptor* color = descriptor.colorAttachments[0];
    color.texture = info.color_attachment.texture->mtl;
    color.loadAction = convert(info.color_attachment.load_op);
    color.storeAction = convert(info.color_attachment.store_op);
    color.clearColor = MTLClearColorMake(
        info.color_attachment.clear_color[0],
        info.color_attachment.clear_color[1],
        info.color_attachment.clear_color[2],
        info.color_attachment.clear_color[3]);

    if (info.depth_attachment.texture != nullptr) {
        TextureView* depth_view = info.depth_attachment.texture;
        ensure(
            flags_has(depth_view->texture->usage, TextureUsageFlags::DEPTH_STENCIL_ATTACHMENT),
            "depth attachment texture needs depth-stencil usage");
        if (format_is_depth(depth_view->texture->format)) {
            descriptor.depthAttachment.texture = depth_view->mtl;
            descriptor.depthAttachment.loadAction = convert(info.depth_attachment.load_op);
            descriptor.depthAttachment.storeAction = convert(info.depth_attachment.store_op);
            descriptor.depthAttachment.clearDepth = info.depth_attachment.clear_value;
        }
        if (format_is_stencil(depth_view->texture->format)) {
            descriptor.stencilAttachment.texture = depth_view->mtl;
            descriptor.stencilAttachment.loadAction = convert(info.depth_attachment.load_op);
            descriptor.stencilAttachment.storeAction = convert(info.depth_attachment.store_op);
            descriptor.stencilAttachment.clearStencil = 0;
        }
    }

    cb->render_encoder = [cb->mtl renderCommandEncoderWithDescriptor:descriptor];
    ensure(cb->render_encoder != nil, "Metal failed to create a render encoder");
    cb->is_in_rendering = true;
    MTLViewport viewport = {
        .originX = 0,
        .originY = (double)info.color_attachment.texture->texture->size.height,
        .width = (double)info.color_attachment.texture->texture->size.width,
        .height = -(double)info.color_attachment.texture->texture->size.height,
        .znear = 0,
        .zfar = 1,
    };
    [cb->render_encoder setViewport:viewport];
    MTLScissorRect scissor = {
        .x = 0,
        .y = 0,
        .width = info.color_attachment.texture->texture->size.width,
        .height = info.color_attachment.texture->texture->size.height,
    };
    [cb->render_encoder setScissorRect:scissor];
}

void end_rendering(CommandBuffer* cb) {
    require_recording(cb);
    ensure(cb->is_in_rendering && cb->render_encoder != nil, "no render pass is active");
    [cb->render_encoder endEncoding];
    cb->render_encoder = nil;
    cb->is_in_rendering = false;
}

static void set_graphics_state(id<MTLRenderCommandEncoder> encoder, GraphicsPipeline* pipeline) {
    [encoder setRenderPipelineState:pipeline->mtl];
    [encoder setDepthStencilState:pipeline->depth_state];
    [encoder setFrontFacingWinding:pipeline->front_face == FrontFace::Clockwise ? MTLWindingClockwise
                                                                                : MTLWindingCounterClockwise];
    MTLCullMode cull_mode = MTLCullModeNone;
    switch (pipeline->cull_mode) {
    case CullMode::NoCull: cull_mode = MTLCullModeNone; break;
    case CullMode::CullFront: cull_mode = MTLCullModeFront; break;
    case CullMode::CullBack: cull_mode = MTLCullModeBack; break;
    case CullMode::CullFrontAndBack: cull_mode = MTLCullModeNone; break;
    }
    [encoder setCullMode:cull_mode];
}

void draw(CommandBuffer* cb, DrawCall info) {
    ensure(info.pipeline != nullptr, "draw requires a graphics pipeline");
    validate_shader_args(info.pipeline->base.shader_arg_ptrs_count, info.shader_arg_ptrs);
    if (info.pipeline->cull_mode == CullMode::CullFrontAndBack)
        return;
    id<MTLRenderCommandEncoder> encoder = get_render_encoder(cb);
    set_graphics_state(encoder, info.pipeline);
    bind_graphics_arguments(cb->owner_queue->device, encoder, info.pipeline, info.shader_arg_ptrs);
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                vertexStart:info.first_vertex
                vertexCount:info.vertex_count
              instanceCount:info.instance_count
               baseInstance:info.first_instance];
}

void draw_indexed(CommandBuffer* cb, DrawIndexedCall info) {
    ensure(
        info.pipeline != nullptr && info.index_buffer != nullptr,
        "indexed draw requires a pipeline and index buffer");
    validate_shader_args(info.pipeline->base.shader_arg_ptrs_count, info.shader_arg_ptrs);
    if (info.pipeline->cull_mode == CullMode::CullFrontAndBack)
        return;
    NSUInteger index_size = info.index_type == IndexType::UInt16 ? 2 : 4;
    NSUInteger index_offset =
        info.index_buffer->resource_offset + info.index_buffer_offset + (NSUInteger)info.first_index * index_size;
    ensure(
        index_offset + (NSUInteger)info.index_count * index_size <=
            info.index_buffer->resource_offset + info.index_buffer->logical_size,
        "index buffer range is out of bounds");
    id<MTLRenderCommandEncoder> encoder = get_render_encoder(cb);
    set_graphics_state(encoder, info.pipeline);
    bind_graphics_arguments(cb->owner_queue->device, encoder, info.pipeline, info.shader_arg_ptrs);
    [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:info.index_count
                         indexType:convert(info.index_type)
                       indexBuffer:info.index_buffer->mtl
                 indexBufferOffset:index_offset
                     instanceCount:info.instance_count
                        baseVertex:0
                      baseInstance:info.first_instance];
}

void draw_indirect(CommandBuffer* cb, DrawIndirectCall info) {
    ensure(
        info.pipeline != nullptr && info.indirect_buffer != nullptr,
        "indirect draw requires a pipeline and argument buffer");
    validate_shader_args(info.pipeline->base.shader_arg_ptrs_count, info.shader_arg_ptrs);
    if (info.pipeline->cull_mode == CullMode::CullFrontAndBack)
        return;
    ensure(info.stride >= sizeof(DrawIndirectArguments), "indirect draw stride is too small");
    id<MTLRenderCommandEncoder> encoder = get_render_encoder(cb);
    set_graphics_state(encoder, info.pipeline);
    bind_graphics_arguments(cb->owner_queue->device, encoder, info.pipeline, info.shader_arg_ptrs);
    for (uint32_t i = 0; i < info.draw_count; ++i) {
        NSUInteger offset =
            info.indirect_buffer->resource_offset + info.indirect_buffer_offset + (NSUInteger)i * info.stride;
        ensure(
            offset + sizeof(DrawIndirectArguments) <=
                info.indirect_buffer->resource_offset + info.indirect_buffer->logical_size,
            "indirect draw argument range is out of bounds");
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                  indirectBuffer:info.indirect_buffer->mtl
            indirectBufferOffset:offset];
    }
}

} // namespace cmd

static void attach_signal_operations(Queue* queue, id<MTLCommandBuffer> command_buffer, const SubmitInfo& info) {
    for (const SemaphoreSubmitInfo& signal : info.signal_semaphores) {
        ensure(signal.semaphore != nullptr, "submit signal semaphore is null");
        std::lock_guard lock(signal.semaphore->mutex);
        ensure(signal.value > signal.semaphore->scheduled_value, "timeline semaphore values must increase");
        signal.semaphore->scheduled_value = signal.value;
        [command_buffer encodeSignalEvent:signal.semaphore->event value:signal.value];
    }

    if (info.signal_fence != nullptr) {
        std::lock_guard lock(info.signal_fence->mutex);
        uint64_t value = info.signal_fence->target_value;
        if (!info.signal_fence->signal_pending && value > info.signal_fence->event.signaledValue) {
            info.signal_fence->signal_pending = true;
            [command_buffer encodeSignalEvent:info.signal_fence->event value:value];
        }
    }
    (void)queue;
}

static void commit_checked(id<MTLCommandBuffer> command_buffer) {
    [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> completed) {
      if (completed.status == MTLCommandBufferStatusError) {
          NSString* description = completed.error.localizedDescription ?: @"unknown command buffer error";
          eprintln("[ERROR] GPU Metal command buffer: %s\n", description.UTF8String);
      }
    }];
    [command_buffer commit];
}

static void submit_impl(Queue* queue, const SubmitInfo& info, id<CAMetalDrawable> drawable = nil) {
    id<MTLCommandBuffer> wait_buffer = nil;
    if (info.wait_semaphores.count() != 0) {
        wait_buffer = [queue->mtl commandBuffer];
        ensure(wait_buffer != nil, "Metal failed to create a semaphore wait command buffer");
        for (const SemaphoreSubmitInfo& wait : info.wait_semaphores) {
            ensure(wait.semaphore != nullptr, "submit wait semaphore is null");
            [wait_buffer encodeWaitForEvent:wait.semaphore->event value:wait.value];
        }
    }

    CommandBuffer* last_command_buffer = nullptr;
    if (info.command_buffers.count() != 0) {
        for (CommandBuffer* command_buffer : info.command_buffers) {
            ensure(
                command_buffer != nullptr && command_buffer->ended && !command_buffer->submitted,
                "only ended command buffers can be submitted");
            ensure(command_buffer->owner_queue == queue, "command buffer belongs to another queue");
            last_command_buffer = command_buffer;
        }
    }

    id<MTLCommandBuffer> tail = nil;
    if (last_command_buffer != nullptr) {
        tail = last_command_buffer->mtl;
    } else if (wait_buffer != nil) {
        tail = wait_buffer;
    } else if (info.signal_fence != nullptr || info.signal_semaphores.count() != 0 || drawable != nil) {
        tail = [queue->mtl commandBuffer];
        ensure(tail != nil, "Metal failed to create a synchronization command buffer");
    }

    if (tail != nil) {
        attach_signal_operations(queue, tail, info);
        if (drawable != nil)
            [tail presentDrawable:drawable];
    }

    // Publish allocation changes once for the whole submission, including presentation.
    std::lock_guard residency_lock(queue->device->residency_mutex);
    if (queue->device->residency_dirty) {
        [queue->device->residency commit];
        queue->device->residency_dirty = false;
    }
    if (wait_buffer != nil && last_command_buffer != nullptr)
        commit_checked(wait_buffer);
    for (CommandBuffer* command_buffer : info.command_buffers) {
        command_buffer->submitted = true;
        commit_checked(command_buffer->mtl);
    }
    if (last_command_buffer == nullptr && wait_buffer == nil && tail != nil)
        commit_checked(tail);
    if (last_command_buffer == nullptr && wait_buffer != nil)
        commit_checked(wait_buffer);
}

void submit(Queue* queue, CommandBuffer* command_buffer, Fence* fence) {
    SubmitInfo info = {
        .command_buffers = Span<CommandBuffer* const>(&command_buffer, 1),
        .signal_fence = fence,
    };
    submit_impl(queue, info);
}

void submit(Queue* queue, const SubmitInfo& info) {
    submit_impl(queue, info);
}

SwapchainStatus submit_and_present(Queue* queue, Swapchain* swapchain, const SubmitInfo& info) {
    if (swapchain == nullptr || swapchain->drawable == nil || info.command_buffers.count() != 1)
        return SwapchainStatus::Invalidated;
    submit_impl(queue, info, swapchain->drawable);
    return SwapchainStatus::Optimal;
}

} // namespace gpu
