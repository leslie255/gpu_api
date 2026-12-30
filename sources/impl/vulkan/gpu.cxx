#include <gpu/gpu.hxx>
#include <gpu/basics.hxx>

#include "../common.hxx"
#include "vk_fmt.hxx"

#include <algorithm>
#include <atomic>
#include <span>
#include <unordered_map>
#include <vector>

#include <vk_mem_alloc.h>
#include <volk.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_beta.h>

#if defined(GPU_API_GLFW_SUPPORT)
#include <GLFW/glfw3.h>
constexpr bool GLFW_SUPPORT = true;
#else
constexpr bool GLFW_SUPPORT = false;
#endif

namespace gpu {

BackendKind get_backend_type() {
    return BackendKind::Vulkan;
}

static void assert_vk_success(VkResult result, std::source_location location = std::source_location::current()) {
    if (result != VK_SUCCESS) {
        eprintln(
            "[ERROR] at {}:{}:{}, `assert_vk_success` found non-success result {}",
            std::string_view(location.file_name()),
            location.line(),
            location.column(),
            fmt_vk(result));
        abort();
    }
}

static VkImageType convert(gpu::Dimension dimension) {
    switch (dimension) {
    case gpu::Dimension::D1: return VK_IMAGE_TYPE_1D;
    case gpu::Dimension::D2: return VK_IMAGE_TYPE_2D;
    case gpu::Dimension::D3: return VK_IMAGE_TYPE_3D;
    }
}

static VkFormat convert(gpu::TextureFormat format) {
    switch (format) {
    case gpu::TextureFormat::Null: return VK_FORMAT_UNDEFINED;

    case gpu::TextureFormat::R8Unorm: return VK_FORMAT_R8_UNORM;
    case gpu::TextureFormat::R8Snorm: return VK_FORMAT_R8_SNORM;
    case gpu::TextureFormat::R8Uint: return VK_FORMAT_R8_UINT;
    case gpu::TextureFormat::R8Sint: return VK_FORMAT_R8_SINT;

    case gpu::TextureFormat::R16Unorm: return VK_FORMAT_R16_UNORM;
    case gpu::TextureFormat::R16Snorm: return VK_FORMAT_R16_SNORM;
    case gpu::TextureFormat::R16Uint: return VK_FORMAT_R16_UINT;
    case gpu::TextureFormat::R16Sint: return VK_FORMAT_R16_SINT;
    case gpu::TextureFormat::R16Float: return VK_FORMAT_R16_SFLOAT;

    case gpu::TextureFormat::Rg8Unorm: return VK_FORMAT_R8G8_UNORM;
    case gpu::TextureFormat::Rg8Snorm: return VK_FORMAT_R8G8_SNORM;
    case gpu::TextureFormat::Rg8Uint: return VK_FORMAT_R8G8_UINT;
    case gpu::TextureFormat::Rg8Sint: return VK_FORMAT_R8G8_SINT;

    case gpu::TextureFormat::R32Uint: return VK_FORMAT_R32_UINT;
    case gpu::TextureFormat::R32Sint: return VK_FORMAT_R32_SINT;
    case gpu::TextureFormat::R32Float: return VK_FORMAT_R32_SFLOAT;

    case gpu::TextureFormat::Rg16Unorm: return VK_FORMAT_R16G16_UNORM;
    case gpu::TextureFormat::Rg16Snorm: return VK_FORMAT_R16G16_SNORM;
    case gpu::TextureFormat::Rg16Uint: return VK_FORMAT_R16G16_UINT;
    case gpu::TextureFormat::Rg16Sint: return VK_FORMAT_R16G16_SINT;
    case gpu::TextureFormat::Rg16Float: return VK_FORMAT_R16G16_SFLOAT;

    case gpu::TextureFormat::Rgba8Unorm: return VK_FORMAT_R8G8B8A8_UNORM;
    case gpu::TextureFormat::Rgba8UnormSrgb: return VK_FORMAT_R8G8B8A8_SRGB;
    case gpu::TextureFormat::Rgba8Snorm: return VK_FORMAT_R8G8B8A8_SNORM;
    case gpu::TextureFormat::Rgba8Uint: return VK_FORMAT_R8G8B8A8_UINT;
    case gpu::TextureFormat::Rgba8Sint: return VK_FORMAT_R8G8B8A8_SINT;

    case gpu::TextureFormat::Bgra8Unorm: return VK_FORMAT_B8G8R8A8_UNORM;
    case gpu::TextureFormat::Bgra8UnormSrgb: return VK_FORMAT_B8G8R8A8_SRGB;

    case gpu::TextureFormat::Rgb9E5Ufloat: return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    case gpu::TextureFormat::Rgb10A2Uint: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
    case gpu::TextureFormat::Rgb10A2Unorm: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case gpu::TextureFormat::Rg11B10Ufloat: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;

    case gpu::TextureFormat::Rg32Uint: return VK_FORMAT_R32G32_UINT;
    case gpu::TextureFormat::Rg32Sint: return VK_FORMAT_R32G32_SINT;
    case gpu::TextureFormat::Rg32Float: return VK_FORMAT_R32G32_SFLOAT;

    case gpu::TextureFormat::Rgba16Unorm: return VK_FORMAT_R16G16B16A16_UNORM;
    case gpu::TextureFormat::Rgba16Snorm: return VK_FORMAT_R16G16B16A16_SNORM;
    case gpu::TextureFormat::Rgba16Uint: return VK_FORMAT_R16G16B16A16_UINT;
    case gpu::TextureFormat::Rgba16Sint: return VK_FORMAT_R16G16B16A16_SINT;
    case gpu::TextureFormat::Rgba16Float: return VK_FORMAT_R16G16B16A16_SFLOAT;

    case gpu::TextureFormat::Rgba32Uint: return VK_FORMAT_R32G32B32A32_UINT;
    case gpu::TextureFormat::Rgba32Sint: return VK_FORMAT_R32G32B32A32_SINT;
    case gpu::TextureFormat::Rgba32Float: return VK_FORMAT_R32G32B32A32_SFLOAT;

    case gpu::TextureFormat::Stencil8: return VK_FORMAT_S8_UINT;

    case gpu::TextureFormat::Depth16Unorm: return VK_FORMAT_D16_UNORM;
    case gpu::TextureFormat::Depth24PlusStencil8: return VK_FORMAT_D24_UNORM_S8_UINT;
    case gpu::TextureFormat::Depth32Float: return VK_FORMAT_D32_SFLOAT;
    case gpu::TextureFormat::Depth32FloatStencil8: return VK_FORMAT_D32_SFLOAT_S8_UINT;
    }
}

static gpu::TextureFormat convert(VkFormat format) {
    switch (format) {
    case VK_FORMAT_UNDEFINED: return gpu::TextureFormat::Null;

    case VK_FORMAT_R8_UNORM: return gpu::TextureFormat::R8Unorm;
    case VK_FORMAT_R8_SNORM: return gpu::TextureFormat::R8Snorm;
    case VK_FORMAT_R8_UINT: return gpu::TextureFormat::R8Uint;
    case VK_FORMAT_R8_SINT: return gpu::TextureFormat::R8Sint;

    case VK_FORMAT_R16_UNORM: return gpu::TextureFormat::R16Unorm;
    case VK_FORMAT_R16_SNORM: return gpu::TextureFormat::R16Snorm;
    case VK_FORMAT_R16_UINT: return gpu::TextureFormat::R16Uint;
    case VK_FORMAT_R16_SINT: return gpu::TextureFormat::R16Sint;
    case VK_FORMAT_R16_SFLOAT: return gpu::TextureFormat::R16Float;

    case VK_FORMAT_R8G8_UNORM: return gpu::TextureFormat::Rg8Unorm;
    case VK_FORMAT_R8G8_SNORM: return gpu::TextureFormat::Rg8Snorm;
    case VK_FORMAT_R8G8_UINT: return gpu::TextureFormat::Rg8Uint;
    case VK_FORMAT_R8G8_SINT: return gpu::TextureFormat::Rg8Sint;

    case VK_FORMAT_R32_UINT: return gpu::TextureFormat::R32Uint;
    case VK_FORMAT_R32_SINT: return gpu::TextureFormat::R32Sint;
    case VK_FORMAT_R32_SFLOAT: return gpu::TextureFormat::R32Float;

    case VK_FORMAT_R16G16_UNORM: return gpu::TextureFormat::Rg16Unorm;
    case VK_FORMAT_R16G16_SNORM: return gpu::TextureFormat::Rg16Snorm;
    case VK_FORMAT_R16G16_UINT: return gpu::TextureFormat::Rg16Uint;
    case VK_FORMAT_R16G16_SINT: return gpu::TextureFormat::Rg16Sint;
    case VK_FORMAT_R16G16_SFLOAT: return gpu::TextureFormat::Rg16Float;

    case VK_FORMAT_R8G8B8A8_UNORM: return gpu::TextureFormat::Rgba8Unorm;
    case VK_FORMAT_R8G8B8A8_SRGB: return gpu::TextureFormat::Rgba8UnormSrgb;
    case VK_FORMAT_R8G8B8A8_SNORM: return gpu::TextureFormat::Rgba8Snorm;
    case VK_FORMAT_R8G8B8A8_UINT: return gpu::TextureFormat::Rgba8Uint;
    case VK_FORMAT_R8G8B8A8_SINT: return gpu::TextureFormat::Rgba8Sint;

    case VK_FORMAT_B8G8R8A8_UNORM: return gpu::TextureFormat::Bgra8Unorm;
    case VK_FORMAT_B8G8R8A8_SRGB: return gpu::TextureFormat::Bgra8UnormSrgb;

    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return gpu::TextureFormat::Rgb9E5Ufloat;
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: return gpu::TextureFormat::Rgb10A2Uint;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return gpu::TextureFormat::Rgb10A2Unorm;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return gpu::TextureFormat::Rg11B10Ufloat;

    case VK_FORMAT_R32G32_UINT: return gpu::TextureFormat::Rg32Uint;
    case VK_FORMAT_R32G32_SINT: return gpu::TextureFormat::Rg32Sint;
    case VK_FORMAT_R32G32_SFLOAT: return gpu::TextureFormat::Rg32Float;

    case VK_FORMAT_R16G16B16A16_UNORM: return gpu::TextureFormat::Rgba16Unorm;
    case VK_FORMAT_R16G16B16A16_SNORM: return gpu::TextureFormat::Rgba16Snorm;
    case VK_FORMAT_R16G16B16A16_UINT: return gpu::TextureFormat::Rgba16Uint;
    case VK_FORMAT_R16G16B16A16_SINT: return gpu::TextureFormat::Rgba16Sint;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return gpu::TextureFormat::Rgba16Float;

    case VK_FORMAT_R32G32B32A32_UINT: return gpu::TextureFormat::Rgba32Uint;
    case VK_FORMAT_R32G32B32A32_SINT: return gpu::TextureFormat::Rgba32Sint;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return gpu::TextureFormat::Rgba32Float;

    case VK_FORMAT_S8_UINT: return gpu::TextureFormat::Stencil8;

    case VK_FORMAT_D16_UNORM: return gpu::TextureFormat::Depth16Unorm;
    case VK_FORMAT_D24_UNORM_S8_UINT: return gpu::TextureFormat::Depth24PlusStencil8;
    case VK_FORMAT_D32_SFLOAT: return gpu::TextureFormat::Depth32Float;
    case VK_FORMAT_D32_SFLOAT_S8_UINT: return gpu::TextureFormat::Depth32FloatStencil8;

    default: return gpu::TextureFormat::Null;
    }
}

static VkImageUsageFlags convert(gpu::TextureUsageFlags flags) {
    VkImageUsageFlags result = 0;
    if (gpu::flags_has(flags, gpu::TextureUsageFlags::SAMPLED))
        result |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (gpu::flags_has(flags, gpu::TextureUsageFlags::STORAGE))
        result |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (gpu::flags_has(flags, gpu::TextureUsageFlags::COLOR_ATTACHMENT))
        result |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (gpu::flags_has(flags, gpu::TextureUsageFlags::DEPTH_STENCIL_ATTACHMENT))
        result |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (gpu::flags_has(flags, gpu::TextureUsageFlags::TRANSFER_SRC))
        result |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (gpu::flags_has(flags, gpu::TextureUsageFlags::TRANSFER_DST))
        result |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    return result;
}

static VkImageLayout convert(gpu::TextureLayout layout) {
    switch (layout) {
    case gpu::TextureLayout::Null: return VK_IMAGE_LAYOUT_UNDEFINED;
    case gpu::TextureLayout::General: return VK_IMAGE_LAYOUT_GENERAL;
    case gpu::TextureLayout::PresentSrc: return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    }
}

static VkCompareOp convert(gpu::CompareOp op) {
    switch (op) {
    case gpu::CompareOp::Never: return VK_COMPARE_OP_NEVER;
    case gpu::CompareOp::Equal: return VK_COMPARE_OP_EQUAL;
    case gpu::CompareOp::NotEqual: return VK_COMPARE_OP_NOT_EQUAL;
    case gpu::CompareOp::Less: return VK_COMPARE_OP_LESS;
    case gpu::CompareOp::LessOrEqual: return VK_COMPARE_OP_LESS_OR_EQUAL;
    case gpu::CompareOp::Greater: return VK_COMPARE_OP_GREATER;
    case gpu::CompareOp::GreaterOrEqual: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case gpu::CompareOp::Always: return VK_COMPARE_OP_ALWAYS;
    }
}

static VkAttachmentLoadOp convert(gpu::LoadOp op) {
    switch (op) {
    case gpu::LoadOp::Load: return VK_ATTACHMENT_LOAD_OP_LOAD;
    case gpu::LoadOp::Clear: return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case gpu::LoadOp::DontCare: return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }
}

static VkAttachmentStoreOp convert(gpu::StoreOp op) {
    switch (op) {
    case gpu::StoreOp::Store: return VK_ATTACHMENT_STORE_OP_STORE;
    case gpu::StoreOp::DontCare: return VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
}

static VkFrontFace convert(gpu::FrontFace op) {
    switch (op) {
    case gpu::FrontFace::Clockwise: return VK_FRONT_FACE_CLOCKWISE;
    case gpu::FrontFace::CounterClockwise: return VK_FRONT_FACE_COUNTER_CLOCKWISE;
    }
}

static VkCullModeFlags convert(gpu::CullMode mode) {
    switch (mode) {
    case gpu::CullMode::NoCull: return VK_CULL_MODE_NONE;
    case gpu::CullMode::CullFront: return VK_CULL_MODE_FRONT_BIT;
    case gpu::CullMode::CullBack: return VK_CULL_MODE_BACK_BIT;
    case gpu::CullMode::CullFrontAndBack: return VK_CULL_MODE_FRONT_AND_BACK;
    }
}

static VkFilter convert(gpu::FilterMode mode) {
    switch (mode) {
    case gpu::FilterMode::Nearest: return VK_FILTER_NEAREST;
    case gpu::FilterMode::Linear: return VK_FILTER_LINEAR;
    }
}

static VkSamplerAddressMode convert(gpu::AddressMode mode) {
    switch (mode) {
    case gpu::AddressMode::Repeat: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case gpu::AddressMode::RepeatMirror: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case gpu::AddressMode::ClampToEdge: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

static VkIndexType convert(gpu::IndexType type) {
    switch (type) {
    case gpu::IndexType::UInt16: return VK_INDEX_TYPE_UINT16;
    case gpu::IndexType::UInt32: return VK_INDEX_TYPE_UINT32;
    }
}

static VkBlendOp convert(gpu::BlendOp op) {
    switch (op) {
    case gpu::BlendOp::Add: return VK_BLEND_OP_ADD;
    case gpu::BlendOp::Subtract: return VK_BLEND_OP_SUBTRACT;
    case gpu::BlendOp::ReverseSubtract: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case gpu::BlendOp::Min: return VK_BLEND_OP_MIN;
    case gpu::BlendOp::Max: return VK_BLEND_OP_MAX;
    }
}

static VkBlendFactor convert(gpu::BlendFactor factor) {
    switch (factor) {
    case gpu::BlendFactor::Zero: return VK_BLEND_FACTOR_ZERO;
    case gpu::BlendFactor::One: return VK_BLEND_FACTOR_ONE;
    case gpu::BlendFactor::SrcColor: return VK_BLEND_FACTOR_SRC_COLOR;
    case gpu::BlendFactor::OneMinusSrcColor: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case gpu::BlendFactor::DstColor: return VK_BLEND_FACTOR_DST_COLOR;
    case gpu::BlendFactor::OneMinusDstColor: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case gpu::BlendFactor::SrcAlpha: return VK_BLEND_FACTOR_SRC_ALPHA;
    case gpu::BlendFactor::OneMinusSrcAlpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case gpu::BlendFactor::DstAlpha: return VK_BLEND_FACTOR_DST_ALPHA;
    case gpu::BlendFactor::OneMinusDstAlpha: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case gpu::BlendFactor::ConstantColor: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case gpu::BlendFactor::OneMinusConstantColor: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case gpu::BlendFactor::ConstantAlpha: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case gpu::BlendFactor::OneMinusConstantAlpha: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case gpu::BlendFactor::SrcAlphaSaturate: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case gpu::BlendFactor::Src1Color: return VK_BLEND_FACTOR_SRC1_COLOR;
    case gpu::BlendFactor::OneMinusSrc1Color: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case gpu::BlendFactor::Src1Alpha: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case gpu::BlendFactor::OneMinusSrc1Alpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    }
}

static VkImageAspectFlags default_aspects(gpu::TextureFormat format) {
    VkImageAspectFlags aspect = 0;

    auto is_depth_format = format_is_depth(format);
    auto is_stencil_format = format_is_stencil(format);
    if (!is_depth_format && !is_stencil_format)
        aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    if (is_depth_format)
        aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (is_stencil_format)
        aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;

    return aspect;
}

template <std::integral T>
T clamp(T x, T min, T max) {
    if (x < min)
        return min;
    if (x > max)
        return max;
    return x;
}

template <typename T, typename F>
[[gnu::always_inline]]
constexpr auto map(Span<T> xs, F f) -> Span<decltype(f(xs[0]))> {
    auto ys = alloc::alloc_span<decltype(f(xs[0]))>(xs.count());
    for (size_t i = 0; i < xs.count(); ++i) {
        auto const& x = xs[i];
        ys[i] = f(x);
    }
    return ys;
}

constexpr VkBufferUsageFlags DEFAULT_BUFFER_USAGE_FLAGS =
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

struct Instance {
    VkInstance vk;
    bool glfw_support;
    bool allows_vulkan_portability;
};

Instance* create_instance(const InstanceCreateInfo& ci) {
    assert_vk_success(volkInitialize());
    VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pNext = nullptr,
        .pApplicationName = nullptr,
        .applicationVersion = 0,
        .pEngineName = "loon",
        .engineVersion = 0,
        .apiVersion = VK_API_VERSION_1_3,
    };

    uint32_t glfw_extensions_count = 0;
    char const** glfw_extensions = nullptr;

    if (GLFW_SUPPORT && ci.glfw_support)
        glfw_extensions = glfwGetRequiredInstanceExtensions(&glfw_extensions_count);

    auto instance_extensions = std::vector<char const*>({
        VK_KHR_SURFACE_EXTENSION_NAME,
    });
    if (ci.vulkan_portability)
        instance_extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
    if (ci.platform_surface_xlib)
        instance_extensions.push_back("VK_KHR_xlib_surface");
    if (ci.platform_surface_wayland)
        instance_extensions.push_back("VK_KHR_wayland_surface");
    if (ci.platform_surface_win32)
        instance_extensions.push_back("VK_KHR_win32_surface");
    if (ci.platform_surface_metal)
        instance_extensions.push_back("VK_EXT_metal_surface");
    if (ci.glfw_support || GLFW_SUPPORT)
        instance_extensions.insert(instance_extensions.end(), glfw_extensions, glfw_extensions + glfw_extensions_count);

    println("[INFO] instance extensions:");
    for (auto const& extension : instance_extensions) {
        println("[INFO]\t{}", extension);
    }

    VkInstanceCreateInfo instance_info = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .pApplicationInfo = &app_info,
        .enabledLayerCount = 0,
        .ppEnabledLayerNames = nullptr,
        .enabledExtensionCount = uint32_t(instance_extensions.size()),
        .ppEnabledExtensionNames = instance_extensions.data(),
    };

    if (ci.vulkan_portability)
        instance_info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;

    VkInstance instance;
    assert_vk_success(vkCreateInstance(&instance_info, nullptr, &instance));

    volkLoadInstanceOnly(instance);

    auto result = alloc::alloc<Instance>();
    result->vk = instance;
    result->glfw_support = ci.glfw_support;
    result->allows_vulkan_portability = ci.vulkan_portability;
    return result;
}

void destroy_instance(Instance* instance) {
    vkDestroyInstance(instance->vk, nullptr);

    alloc::dealloc<Instance>(instance);

    volkFinalize();
}

struct Device {
    VkPhysicalDevice vk_physical;
    VkDevice vk;
    uint32_t queue_family;
    Queue* default_queue;
    VmaAllocator vma;
};

struct Queue {
    uint32_t family_index;
    VkQueue vk;
};

struct PhysicalDeviceSelectResult {
    VkPhysicalDevice device;
    uint32_t queue_family;
    bool is_portability;
};

static inline std::optional<uint32_t> select_qf(VkPhysicalDevice device, VkSurfaceKHR surface) {
    std::optional<uint32_t> result = std::nullopt;

    uint32_t qf_count;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &qf_count, nullptr);
    auto qf_properties_list = alloc::alloc_span<VkQueueFamilyProperties>(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &qf_count, qf_properties_list.items());

    for (uint32_t qf_index = 0; qf_index < qf_properties_list.count(); ++qf_index) {
        const auto& qf_properties = qf_properties_list[qf_index];

        bool supports_graphics = qf_properties.queueFlags & VK_QUEUE_GRAPHICS_BIT;
        bool supports_compute = qf_properties.queueFlags & VK_QUEUE_COMPUTE_BIT;
        bool supports_transfer = qf_properties.queueFlags & VK_QUEUE_TRANSFER_BIT;

        println("queue family {}", qf_index);
        println("\tgraphics : {}", supports_graphics);
        println("\tcompute  : {}", supports_compute);
        println("\ttransfer : {}", supports_transfer);

        bool supports_surface = true;
        if (surface != nullptr) {
            VkBool32 surface_supported = false;
            vkGetPhysicalDeviceSurfaceSupportKHR(device, qf_index, surface, &surface_supported);
            supports_surface = false;
        }

        bool is_valid = supports_graphics && supports_compute && supports_transfer && supports_surface;
        if (is_valid && !result.has_value()) {
            result = qf_index;
        }
    }

    alloc::dealloc(qf_properties_list.items());

    return result;
}

/// `surface` is nullable. If is null, skips checking for surface present support.
static inline std::optional<PhysicalDeviceSelectResult> select_physical_device(
    Instance* instance,
    DeviceType preferred_type,
    VkSurfaceKHR surface,
    std::span<char const* const> required_extensions) {

    VkPhysicalDevice* physical_devices = nullptr;
    VkExtensionProperties* extension_properties = nullptr;

    uint32_t device_count = 0;
    assert_vk_success(vkEnumeratePhysicalDevices(instance->vk, &device_count, nullptr));
    physical_devices = alloc::alloc<VkPhysicalDevice>(device_count);
    assert_vk_success(vkEnumeratePhysicalDevices(instance->vk, &device_count, physical_devices));

    std::optional<PhysicalDeviceSelectResult> result = std::nullopt;

    for (uint32_t device_idx = 0; device_idx < device_count; ++device_idx) {
        VkPhysicalDevice device = physical_devices[device_idx];
        VkPhysicalDeviceDriverProperties driver_properties = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
            .pNext = nullptr,
        };
        VkPhysicalDeviceProperties2 device_properties2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &driver_properties,
        };
        vkGetPhysicalDeviceProperties2(device, &device_properties2);
        println("device name    : {}", device_properties2.properties.deviceName);
        println("device type    : {}", fmt_vk(device_properties2.properties.deviceType));
        println("API version    : {}", fmt_vk_api_version(device_properties2.properties.apiVersion));
        println("driver name    : {}", driver_properties.driverName);
        println("driver version : {}", fmt_vk_version(device_properties2.properties.driverVersion));
        println("driver info    : {}", driver_properties.driverInfo);

        uint32_t ext_count;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &ext_count, nullptr);
        extension_properties = alloc::realloc(extension_properties, ext_count);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &ext_count, extension_properties);
        bool support_all_exts = true;
        bool is_portability = false;
        for (size_t i_ext = 0; i_ext < ext_count; ++i_ext) {
            if (strcmp(extension_properties[i_ext].extensionName, VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME) == 0)
                is_portability = true;
        }
        for (auto const& extension : required_extensions) {
            bool extension_found = false;
            for (size_t i_ext = 0; i_ext < ext_count; ++i_ext) {
                if (strcmp(extension_properties[i_ext].extensionName, extension) == 0) {
                    extension_found = true;
                    break;
                }
            }
            if (!extension_found) {
                support_all_exts = false;
                println("bad device (reason: missing extension {})", extension);
            }
        }
        // Doesn't support all required extensions. Bad device.
        if (!support_all_exts)
            continue;

        if (is_portability && !instance->allows_vulkan_portability) {
            println("bad device (reason: requires vulkan portability)");
            continue;
        }

        // Select the best queue family in this physical device.
        auto selected_qf = select_qf(device, surface);
        if (!selected_qf.has_value()) {
            println("bad device (reason: no usable queue family)");
            continue;
        }

        PhysicalDeviceSelectResult this_device = {
            .device = device,
            .queue_family = selected_qf.value(),
            .is_portability = is_portability,
        };

        if (!result.has_value())
            result = this_device;

        bool is_integrated = device_properties2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        bool prefers_integrated = preferred_type == DeviceType::Integrated;
        if (is_integrated && prefers_integrated)
            result = this_device;

        bool is_dedicated = device_properties2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
        bool prefer_dedicated = preferred_type == DeviceType::Discrete;
        if (is_dedicated && prefer_dedicated)
            result = this_device;
    }

    alloc::dealloc(extension_properties);
    alloc::dealloc(physical_devices);

    return result;
}

Device* create_device(Instance* instance, const DeviceCreateInfo& ci) {
    auto device_extensions = std::vector<char const*>({
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME,
    });

    auto device_select_result = select_physical_device(instance, ci.preferred_type, nullptr, device_extensions);
    if (!device_select_result.has_value()) {
        eprintln("[ERROR] no suitable Vulkan physical device");
        abort();
    }
    if (device_select_result->is_portability)
        device_extensions.push_back(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);

    VkPhysicalDevice physical_device = device_select_result->device;
    uint32_t queue_family = device_select_result->queue_family;

    VkPhysicalDeviceVulkan13Features vulkan_13_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
        .pNext = nullptr,
        .synchronization2 = true,
        .dynamicRendering = true,
    };
    VkPhysicalDeviceVulkan12Features vulkan_12_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &vulkan_13_features,
        .storagePushConstant8 = true,
        .shaderFloat16 = true,
        .shaderInt8 = true,
        .descriptorIndexing = true,
        .descriptorBindingSampledImageUpdateAfterBind = true,
        .descriptorBindingStorageImageUpdateAfterBind = true,
        .descriptorBindingUpdateUnusedWhilePending = true,
        .descriptorBindingPartiallyBound = true,
        .descriptorBindingVariableDescriptorCount = true,
        .runtimeDescriptorArray = true,
        .scalarBlockLayout = true,
        .timelineSemaphore = true,
        .bufferDeviceAddress = true,
    };
    VkPhysicalDeviceVulkan11Features vulkan_11_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
        .pNext = &vulkan_12_features,
        .shaderDrawParameters = true,
    };
    VkPhysicalDeviceFeatures2 device_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = &vulkan_11_features,
        .features = {
            .samplerAnisotropy = true,
            .shaderInt64 = true,
            .shaderInt16 = true,
        }};
    float queue_priority = 1.0;
    VkDeviceQueueCreateInfo queue_ci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queueFamilyIndex = queue_family,
        .queueCount = 1,
        .pQueuePriorities = &queue_priority,
    };
    VkDeviceCreateInfo device_ci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &device_features,
        .flags = 0,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &queue_ci,
        .enabledLayerCount = 0,
        .ppEnabledLayerNames = nullptr,
        .enabledExtensionCount = uint32_t(device_extensions.size()),
        .ppEnabledExtensionNames = device_extensions.data(),
        .pEnabledFeatures = nullptr,
    };
    VkDevice vk_device;
    assert_vk_success(vkCreateDevice(physical_device, &device_ci, nullptr, &vk_device));
    volkLoadDevice(vk_device);

    VmaVulkanFunctions vma_funcs_table = {
        .vkGetInstanceProcAddr = vkGetInstanceProcAddr,
        .vkGetDeviceProcAddr = vkGetDeviceProcAddr,
        .vkCreateImage = vkCreateImage,
    };
    VmaAllocatorCreateInfo vma_ci = {
        .flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice = physical_device,
        .device = vk_device,
        .pVulkanFunctions = &vma_funcs_table,
        .instance = instance->vk,
        .vulkanApiVersion = VK_MAKE_API_VERSION(0, 1, 3, 0),
    };
    VmaAllocator vma;
    vmaCreateAllocator(&vma_ci, &vma);

    VkQueue vk_queue;
    vkGetDeviceQueue(vk_device, queue_family, 0, &vk_queue);
    auto* default_queue = alloc::alloc<Queue>();
    default_queue->vk = vk_queue;
    default_queue->family_index = queue_family;

    auto* result = alloc::alloc<Device>();
    result->vk_physical = physical_device;
    result->vk = vk_device;
    result->queue_family = queue_family;
    result->default_queue = default_queue;
    result->vma = vma;
    return result;
}

void destroy_device(Device* device) {
    vmaDestroyAllocator(device->vma);
    vkDestroyDevice(device->vk, nullptr);

    alloc::dealloc(device->default_queue);
    alloc::dealloc(device);
}

void device_wait_idle(Device* device) {
    assert_vk_success(vkDeviceWaitIdle(device->vk));
}

void queue_wait_idle(Queue* queue) {
    assert_vk_success(vkQueueWaitIdle(queue->vk));
}

Queue* get_queue(Device* device, QueueFlags flags) {
    (void)flags; // TODO: dedicated compute & transfer queues.
    return device->default_queue;
}

struct Fence {
    VkFence vk;
};

Fence* create_fence(Device* device, const FenceCreateInfo& ci) {
    VkFenceCreateInfo ci_vk = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .pNext = nullptr,
        .flags = (VkFlags)0,
    };
    if (ci.initial_state == true)
        ci_vk.flags |= VK_FENCE_CREATE_SIGNALED_BIT;

    VkFence fence_vk;
    assert_vk_success(vkCreateFence(device->vk, &ci_vk, nullptr, &fence_vk));

    auto* result = alloc::alloc<Fence>();
    result->vk = fence_vk;
    return result;
}

void destroy_fence(Device* device, Fence* fence) {
    vkDestroyFence(device->vk, fence->vk, nullptr);
    alloc::dealloc(fence);
}

bool get_fence_status(Device* device, Fence* fence) {
    VkResult result = vkGetFenceStatus(device->vk, fence->vk);
    switch (result) {
    case VK_SUCCESS: return true;
    case VK_NOT_READY: return false;
    default: {
        assert_vk_success(result);
        abort(); // unreachable
    };
    }
}

void reset_fence(Device* device, Fence* fence) {
    vkResetFences(device->vk, 1, &fence->vk);
}

void reset_fences(Device* device, Span<Fence* const> fences) {
    ASSERT(fences.count() <= UINT32_MAX);

    if (fences.count() == 1)
        return reset_fence(device, fences[0]);

    auto* fences_vk = alloc::alloc<VkFence>(fences.count());
    for (size_t i = 0; i < fences.count(); ++i)
        fences_vk[i] = fences[i]->vk;

    vkResetFences(device->vk, (uint32_t)fences.count(), fences_vk);
}

void wait_fence(Device* device, Fence* fence) {
    vkWaitForFences(device->vk, 1, &fence->vk, true, UINT64_MAX);
}

void wait_fences(Device* device, Span<Fence* const> fences) {
    ASSERT(fences.count() <= UINT32_MAX);

    if (fences.count() == 1)
        return wait_fence(device, fences[0]);

    auto* fences_vk = alloc::alloc<VkFence>(fences.count());
    for (size_t i = 0; i < fences.count(); ++i)
        fences_vk[i] = fences[i]->vk;

    vkWaitForFences(device->vk, (uint32_t)fences.count(), fences_vk, true, UINT64_MAX);
}

struct Semaphore {
    VkSemaphore vk;
};

Semaphore* create_semaphore(Device* device, const SemaphoreCreateInfo& ci) {
    VkSemaphoreTypeCreateInfo timeline_ci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .pNext = nullptr,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = ci.initial_value,
    };
    VkSemaphoreCreateInfo ci_vk = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &timeline_ci,
        .flags = 0,
    };
    VkSemaphore semaphore_vk;
    vkCreateSemaphore(device->vk, &ci_vk, nullptr, &semaphore_vk);

    auto* result = alloc::alloc<Semaphore>();
    result->vk = semaphore_vk;
    return result;
}

void destroy_semaphore(Device* device, Semaphore* semaphore) {
    vkDestroySemaphore(device->vk, semaphore->vk, nullptr);
    alloc::dealloc(semaphore);
}

uint64_t get_semaphore_value(Device* device, Semaphore* semaphore) {
    uint64_t result;
    assert_vk_success(vkGetSemaphoreCounterValue(device->vk, semaphore->vk, &result));
    return result;
}

void signal_semaphore(Device* device, Semaphore* semaphore, uint64_t value) {
    VkSemaphoreSignalInfo signal_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .pNext = nullptr,
        .semaphore = semaphore->vk,
        .value = value,
    };
    assert_vk_success(vkSignalSemaphore(device->vk, &signal_info));
}

void wait_semaphore(Device* device, Semaphore* semaphore, uint64_t value) {
    VkSemaphoreWaitInfo wait_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .pNext = nullptr,
        .flags = VkSemaphoreWaitFlags(0),
        .semaphoreCount = 1,
        .pSemaphores = &semaphore->vk,
        .pValues = &value,
    };
    assert_vk_success(vkWaitSemaphores(device->vk, &wait_info, UINT64_MAX));
}

void wait_semaphores(Device* device, Semaphore* const* semaphores, uint64_t const* values, size_t count) {
    ASSERT(count <= UINT32_MAX);
    auto* semaphores_vk = alloc::alloc<VkSemaphore>(count);
    for (size_t i = 0; i < count; ++i) {
        semaphores_vk[i] = semaphores[i]->vk;
    }
    VkSemaphoreWaitInfo wait_info = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .pNext = nullptr,
        .flags = VkSemaphoreWaitFlags(0),
        .semaphoreCount = uint32_t(count),
        .pSemaphores = semaphores_vk,
        .pValues = values,
    };
    assert_vk_success(vkWaitSemaphores(device->vk, &wait_info, UINT64_MAX));
    alloc::dealloc(semaphores_vk);
}

struct DescriptorPool {
    VkDescriptorPool vk;
    VkDescriptorSetLayout set_layout;
    VkDescriptorSet set_vk;
    // TODO: track all resources in this pool
    std::atomic<uint32_t> texture_counter {0};
    std::atomic<uint32_t> sampler_counter {0};
};

/// Fields shared by compute and graphics pipelines.
/// This is so that a lot of logic in command buffer state can be shared between different kinds of pipelines.
/// This field should be the first field in any of its "child types" because some error messages may refer to pipelines
/// with their its pointer values.
struct PipelineBase {
    VkPipeline vk;
    // In exchange for API simplicity, we're taking a bit of performance hit (maybe?) by lumping pipeline layouts and
    // pipelines together into the same concept.
    // TODO: perhaps putting layouts in a hashtable to reuse them?
    VkPipelineLayout layout_vk;
    DescriptorPool* descriptor_pool;
    uint32_t shader_arg_ptrs_count;
    VkPipelineBindPoint bind_point;

    void destroy(Device* device) const {
        vkDestroyPipeline(device->vk, this->vk, nullptr);
        vkDestroyPipelineLayout(device->vk, this->layout_vk, nullptr);
    }
};

struct ComputePipeline {
    PipelineBase base;
};

static inline VkSpecializationInfo construct_specialization_info(
    std::vector<VkSpecializationMapEntry>& entries,
    std::vector<uint32_t>& data,
    Span<SpecializationConstant const> specs) {
    if (specs == nullptr) {
        return VkSpecializationInfo {
            .mapEntryCount = 0,
            .pMapEntries = nullptr,
            .dataSize = 0,
            .pData = nullptr,
        };
    }

    entries.clear();
    entries.reserve(specs.count());
    data.clear();

    uint32_t offset_counter = 0;
    for (const auto& spec : specs) {
        // TODO: this assume little-endian host arch.
        // in practice all archs are little-endian anyways but still.
        size_t size;
        switch (spec.type) {
        case SpecializationConstant::Type::Null: abort();
        case SpecializationConstant::Type::UInt8:
        case SpecializationConstant::Type::Int8: size = 1; break;
        case SpecializationConstant::Type::UInt16:
        case SpecializationConstant::Type::Int16: size = 2; break;
        case SpecializationConstant::Type::UInt32:
        case SpecializationConstant::Type::Int32: size = 4; break;
        case SpecializationConstant::Type::Float32: size = 4; break;
        }
        entries.push_back({
            .constantID = spec.id,
            .offset = offset_counter,
            .size = size,
        });
        offset_counter += 4;
        // Ig re-interpret with union is technically UB in C++. But in practice compilers don't exploit this if you're
        // using it with ints and floats.
        // Also, *technically*, C++ float type doesn't have to be IEEE 754 floats. But if that's the case we've already
        // UB'd all over the place.
        data.push_back(spec.data.uint_value);
    }

    return VkSpecializationInfo {
        .mapEntryCount = (uint32_t)entries.size(),
        .pMapEntries = entries.data(),
        .dataSize = sizeof(uint32_t) * data.size(),
        .pData = data.data(),
    };
}

/// Shader modules are actually free to create/destroy on most drivers, the actual compilation happens at pipeline
/// creation. (Vulkan 1.4 is actually deprecating it in favor of `VkPipelineShaderStageCreateInfo`)
/// For this reason, we just create/destroy shader modules every time on pipeline creation, no need to worry about
/// making VShaderModule objects persistent.
static VkShaderModule construct_shader_module(Device* device, ShaderSource shader) {
    VkShaderModuleCreateInfo shader_ci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .pNext = nullptr,
        .flags = (VkShaderModuleCreateFlags)0,
        .codeSize = shader.spv_code.size_bytes(),
        .pCode = shader.spv_code.items(),
    };
    if (shader_ci.codeSize == 0)
        abort();
    VkShaderModule result;
    assert_vk_success(vkCreateShaderModule(device->vk, &shader_ci, nullptr, &result));
    return result;
}

ComputePipeline* create_compute_pipeline(Device* device, const ComputePipelineCreateInfo& ci) {
    ASSERT(ci.shader.spv_code != nullptr);
    ASSERT(ci.shader.entry != nullptr);
    ASSERT(ci.shader_arg_ptrs_count <= 16);

    VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = uint32_t(ci.shader_arg_ptrs_count * sizeof(gpu::DevicePtr)),
    };
    VkPipelineLayoutCreateInfo layout_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = (VkPipelineLayoutCreateFlags)0,
        .setLayoutCount = 0,
        .pSetLayouts = nullptr,
        .pushConstantRangeCount = pc_range.size ? 1u : 0u,
        .pPushConstantRanges = pc_range.size ? &pc_range : nullptr,
    };
    if (ci.descriptor_pool != nullptr) {
        layout_ci.setLayoutCount = 1;
        layout_ci.pSetLayouts = &ci.descriptor_pool->set_layout;
    }
    VkPipelineLayout layout_vk;
    assert_vk_success(vkCreatePipelineLayout(device->vk, &layout_ci, nullptr, &layout_vk));

    auto shader_module_vk = construct_shader_module(device, ci.shader);

    std::vector<VkSpecializationMapEntry> spec_entries_buffer = {};
    std::vector<uint32_t> spec_data_buffer = {};
    VkSpecializationInfo spec_info =
        construct_specialization_info(spec_entries_buffer, spec_data_buffer, ci.specialization_constants);

    // Fuck c strings.
    // Why tf would anyone decide to use C strings when designing a modern clean-sheet API.
    std::string cstr_buffer = std::string(ci.shader.entry.chars, ci.shader.entry.size);
    VkComputePipelineCreateInfo ci_vk = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = (VkPipelineCreateFlagBits)0,
        .stage {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = (VkShaderStageFlagBits)0,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader_module_vk,
            .pName = cstr_buffer.c_str(),
            .pSpecializationInfo = &spec_info,
        },
        .layout = layout_vk,
        .basePipelineHandle = nullptr,
        .basePipelineIndex = 0,
    };
    VkPipeline pipeline_vk;
    assert_vk_success(vkCreateComputePipelines(device->vk, nullptr, 1, &ci_vk, nullptr, &pipeline_vk));

    vkDestroyShaderModule(device->vk, shader_module_vk, nullptr);

    auto* result = alloc::alloc<ComputePipeline>();
    result->base.vk = pipeline_vk;
    result->base.layout_vk = layout_vk;
    result->base.descriptor_pool = ci.descriptor_pool;
    result->base.shader_arg_ptrs_count = ci.shader_arg_ptrs_count;
    result->base.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
    return result;
}

void destroy_compute_pipeline(Device* device, ComputePipeline* pipeline) {
    pipeline->base.destroy(device);
    alloc::dealloc(pipeline);
}

struct GraphicsPipeline {
    PipelineBase base;
};

GraphicsPipeline* create_graphics_pipeline(Device* device, const GraphicsPipelineCreateInfo& ci) {
    ASSERT(ci.vertex_shader.spv_code != nullptr);
    ASSERT(ci.vertex_shader.entry != nullptr);
    ASSERT(ci.fragment_shader.spv_code != nullptr);
    ASSERT(ci.fragment_shader.entry != nullptr);
    ASSERT(format_is_color(ci.color_state.format));
    ASSERT(
        format_is_depth(ci.depth_state.depth_format) || format_is_stencil(ci.depth_state.depth_format) ||
        ci.depth_state.depth_format == gpu::TextureFormat::Null);
    ASSERT(ci.shader_arg_ptrs_count <= 16);

    VkPushConstantRange pc_range = {
        .stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS,
        .offset = 0,
        .size = uint32_t(ci.shader_arg_ptrs_count * sizeof(gpu::DevicePtr)),
    };
    VkPipelineLayoutCreateInfo layout_ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = (VkPipelineLayoutCreateFlags)0,
        .setLayoutCount = 0,
        .pSetLayouts = nullptr,
        .pushConstantRangeCount = pc_range.size ? 1u : 0u,
        .pPushConstantRanges = pc_range.size ? &pc_range : nullptr,
    };
    if (ci.descriptor_pool != nullptr) {
        layout_ci.setLayoutCount = 1;
        layout_ci.pSetLayouts = &ci.descriptor_pool->set_layout;
    }
    VkPipelineLayout layout_vk;
    assert_vk_success(vkCreatePipelineLayout(device->vk, &layout_ci, nullptr, &layout_vk));

    auto shader_module_vertex = construct_shader_module(device, ci.vertex_shader);
    auto shader_module_fragment = construct_shader_module(device, ci.fragment_shader);

    std::vector<VkSpecializationMapEntry> spec_entries_buffer = {};
    std::vector<uint32_t> spec_data_buffer = {};
    VkSpecializationInfo spec_info =
        construct_specialization_info(spec_entries_buffer, spec_data_buffer, ci.specialization_constants);

    // Fuck c strings.
    // Why tf would anyone decide to use C strings when designing a modern clean-sheet API.
    std::string entry_vertex = std::string(ci.vertex_shader.entry.chars, ci.vertex_shader.entry.size);
    std::string entry_fragment = std::string(ci.fragment_shader.entry.chars, ci.fragment_shader.entry.size);

    Array<VkPipelineShaderStageCreateInfo, 2> shader_stages = {
        VkPipelineShaderStageCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = shader_module_vertex,
            .pName = entry_vertex.c_str(),
            .pSpecializationInfo = &spec_info,
        },
        VkPipelineShaderStageCreateInfo {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = shader_module_fragment,
            .pName = entry_fragment.c_str(),
            .pSpecializationInfo = &spec_info,
        },
    };
    VkPipelineVertexInputStateCreateInfo vertex_input_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 0,
        .pVertexBindingDescriptions = nullptr,
        .vertexAttributeDescriptionCount = 0,
        .pVertexAttributeDescriptions = nullptr,
    };
    VkPipelineInputAssemblyStateCreateInfo input_assembly_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, // TODO
        .primitiveRestartEnable = false,
    };
    VkPipelineViewportStateCreateInfo viewport_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };
    VkPipelineDepthStencilStateCreateInfo depth_stencil_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = ci.depth_state.depth_format != TextureFormat::Null,
        .depthWriteEnable = ci.depth_state.depth_format != TextureFormat::Null,
        .depthCompareOp = convert(ci.depth_state.depth_compare_op),
    };
    VkFormat color_attachment_format = convert(ci.color_state.format);
    VkPipelineRenderingCreateInfo rendering = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &color_attachment_format,
        .depthAttachmentFormat = convert(ci.depth_state.depth_format),
    };
    VkPipelineRasterizationStateCreateInfo rasterization_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = convert(ci.cull_mode),
        .frontFace = convert(ci.front_face),
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo multisample_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState blend_state = {
        .blendEnable = ci.color_state.blend_enabled,
        .srcColorBlendFactor = convert(ci.color_state.color_blending.src_factor),
        .dstColorBlendFactor = convert(ci.color_state.color_blending.dst_factor),
        .colorBlendOp = convert(ci.color_state.color_blending.op),
        .srcAlphaBlendFactor = convert(ci.color_state.alpha_blending.src_factor),
        .dstAlphaBlendFactor = convert(ci.color_state.alpha_blending.dst_factor),
        .alphaBlendOp = convert(ci.color_state.alpha_blending.op),
        .colorWriteMask = 0xF,
    };
    VkPipelineColorBlendStateCreateInfo color_blend_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &blend_state,
    };
    Array<VkDynamicState, 2> dynamic_states = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
    };
    VkPipelineDynamicStateCreateInfo dynamic_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = dynamic_states.count(),
        .pDynamicStates = dynamic_states.begin(),
    };
    auto ci_vk = VkGraphicsPipelineCreateInfo {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &rendering,
        .stageCount = shader_stages.count(),
        .pStages = shader_stages.begin(),
        .pVertexInputState = &vertex_input_state,
        .pInputAssemblyState = &input_assembly_state,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization_state,
        .pMultisampleState = &multisample_state,
        .pDepthStencilState = &depth_stencil_state,
        .pColorBlendState = &color_blend_state,
        .pDynamicState = &dynamic_state,
        .layout = layout_vk,
    };

    VkPipeline pipeline_vk;
    assert_vk_success(vkCreateGraphicsPipelines(device->vk, nullptr, 1, &ci_vk, nullptr, &pipeline_vk));

    vkDestroyShaderModule(device->vk, shader_module_vertex, nullptr);
    vkDestroyShaderModule(device->vk, shader_module_fragment, nullptr);

    auto* result = alloc::alloc<GraphicsPipeline>();
    result->base.vk = pipeline_vk;
    result->base.layout_vk = layout_vk;
    result->base.descriptor_pool = ci.descriptor_pool;
    result->base.shader_arg_ptrs_count = ci.shader_arg_ptrs_count;
    result->base.bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;
    return result;
}

void destroy_graphics_pipeline(Device* device, GraphicsPipeline* pipeline) {
    pipeline->base.destroy(device);
    alloc::dealloc(pipeline);
}

constexpr size_t PIPELINE_BIND_POINT_MAX = std::max(VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_BIND_POINT_GRAPHICS);

template <typename T>
    requires(std::is_standard_layout_v<T> && std::is_trivially_destructible_v<T>)
constexpr void fill_zeros(Span<T> xs) {
    memset(xs.items(), 0, xs.size_bytes());
}

/// Used for tracking the state of a pipeline bind point in a command buffer.
struct PipelineBindPointState {
    VkPipeline pipeline_vk;
    VkPipelineLayout pipeline_layout_vk;
    DescriptorPool* descriptor_pool;
};

struct CommandBufferState {
    std::unordered_map<Texture*, VkImageLayout> texture_layouts = {};

    Array<PipelineBindPointState, PIPELINE_BIND_POINT_MAX> pipeline_bind_points;
    Buffer* index_buffer = nullptr;
    DeviceSize index_buffer_offset = 0;

    bool is_in_rendering = false;

    CommandBufferState() { fill_zeros(Span(&this->pipeline_bind_points)); }

    void clear() {
        this->~CommandBufferState();
        new (this) CommandBufferState();
    }
};

struct CommandBuffer {
    // We're lumping command pools and buffers into one object.
    // This potentially has a bigger impact than merging pipeline and pipeline layout, so maybe consider separating the
    // two.

    VkCommandPool pool_vk;
    VkCommandBuffer vk;
    Queue* owner_queue;

    CommandBufferState state;
};

CommandBuffer* create_command_buffer(Device* device, Queue* queue) {
    VkCommandPoolCreateInfo pool_ci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queue->family_index,
    };
    VkCommandPool pool_vk;
    assert_vk_success(vkCreateCommandPool(device->vk, &pool_ci, nullptr, &pool_vk));

    VkCommandBufferAllocateInfo buffer_ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .pNext = nullptr,
        .commandPool = pool_vk,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer buffer_vk;
    assert_vk_success(vkAllocateCommandBuffers(device->vk, &buffer_ai, &buffer_vk));

    auto result = alloc::alloc<CommandBuffer>();
    result->pool_vk = pool_vk;
    result->vk = buffer_vk;
    result->owner_queue = queue;
    new (&result->state) CommandBufferState();
    return result;
}

void destroy_command_buffer(Device* device, CommandBuffer* cb) {
    cb->state.~CommandBufferState();
    vkDestroyCommandPool(device->vk, cb->pool_vk, nullptr);
    alloc::dealloc(cb);
}

static void submit_impl(
    Queue* queue,
    Span<VkSemaphore const> wait_binary_semaphores,
    Span<VkSemaphore const> signal_binary_semaphores,
    const SubmitInfo& info) {
    ASSERT(info.command_buffers.count() <= UINT32_MAX);

    auto wait_semaphores_vk =
        alloc::alloc_span<VkSemaphoreSubmitInfo>(info.wait_semaphores.count() + wait_binary_semaphores.count());
    {
        for (size_t i = 0; i < info.wait_semaphores.count(); ++i) {
            wait_semaphores_vk[i] = VkSemaphoreSubmitInfo {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .pNext = nullptr,
                .semaphore = info.wait_semaphores[i].semaphore->vk,
                .value = info.wait_semaphores[i].value,
                .stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .deviceIndex = 0,
            };
        }
        for (size_t i = 0; i < wait_binary_semaphores.count(); ++i) {
            wait_semaphores_vk[i + info.wait_semaphores.count()] = VkSemaphoreSubmitInfo {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .pNext = nullptr,
                .semaphore = wait_binary_semaphores[i],
                .value = 0,
                .stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                .deviceIndex = 0,
            };
        }
    }
    auto signal_semaphores_vk =
        alloc::alloc_span<VkSemaphoreSubmitInfo>(info.signal_semaphores.count() + signal_binary_semaphores.count());
    {
        for (size_t i = 0; i < info.signal_semaphores.count(); ++i) {
            signal_semaphores_vk[i] = VkSemaphoreSubmitInfo {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .pNext = nullptr,
                .semaphore = info.signal_semaphores[i].semaphore->vk,
                .value = info.signal_semaphores[i].value,
                .stageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                .deviceIndex = 0,
            };
        }
        for (size_t i = 0; i < signal_binary_semaphores.count(); ++i) {
            signal_semaphores_vk[i + info.signal_semaphores.count()] = VkSemaphoreSubmitInfo {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                .pNext = nullptr,
                .semaphore = signal_binary_semaphores[i],
                .value = 0,
                .stageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                .deviceIndex = 0,
            };
        }
    }
    Span<VkCommandBufferSubmitInfo> command_buffer_infos = map(info.command_buffers, [&](auto const& cb) {
        return VkCommandBufferSubmitInfo {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .pNext = nullptr,
            .commandBuffer = cb->vk,
            .deviceMask = 0,
        };
    });
    VkSubmitInfo2 info_vk = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .pNext = nullptr,
        .flags = 0,
        .waitSemaphoreInfoCount = uint32_t(wait_semaphores_vk.count()),
        .pWaitSemaphoreInfos = wait_semaphores_vk.items(),
        .commandBufferInfoCount = uint32_t(command_buffer_infos.count()),
        .pCommandBufferInfos = command_buffer_infos.items(),
        .signalSemaphoreInfoCount = uint32_t(signal_semaphores_vk.count()),
        .pSignalSemaphoreInfos = signal_semaphores_vk.items(),
    };

    VkFence fence_vk = (info.signal_fence != nullptr) ? info.signal_fence->vk : nullptr;
    assert_vk_success(vkQueueSubmit2(queue->vk, 1, &info_vk, fence_vk));

    alloc::dealloc(command_buffer_infos.items());
    alloc::dealloc(wait_semaphores_vk.items());
    alloc::dealloc(signal_semaphores_vk.items());
}

void submit(Queue* queue, CommandBuffer* cb, Fence* fence) {
    submit_impl(queue, nullptr, nullptr, {&cb, fence});
}

void submit(Queue* queue, const SubmitInfo& info) {
    submit_impl(queue, nullptr, nullptr, info);
}

struct Buffer {
    VkBuffer vk;
    VmaAllocation vma_alloc;
    VmaAllocationInfo vma_alloc_info;
    DeviceSize device_address;
    DeviceSize size;
};

Buffer* alloc_buffer(Device* device, DeviceSize size, MemoryKind memory_kind) {
    return aligned_alloc_buffer(device, 64, size, memory_kind);
}

Buffer* aligned_alloc_buffer(Device* device, DeviceSize align, DeviceSize size, MemoryKind memory_kind) {
    ASSERT(size != 0);
    ASSERT(is_power_of_two(align));

    VkMemoryPropertyFlags vk_flags = 0;
    VmaAllocationCreateFlags vma_flags = 0;
    switch (memory_kind) {
    case MemoryKind::CpuWriteGpuRead: {
        vk_flags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        vma_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    } break;
    case MemoryKind::CpuReadGpuWrite: {
        vk_flags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        vma_flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    } break;
    case MemoryKind::GpuOnly: {
        vk_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        vma_flags = 0;
    } break;
    default: abort();
    }

    VkBufferCreateInfo buffer_ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = size,
        .usage = DEFAULT_BUFFER_USAGE_FLAGS,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    VmaAllocationCreateInfo alloc_ci = {
        .flags = vma_flags,
        .usage = VMA_MEMORY_USAGE_UNKNOWN,
        .requiredFlags = vk_flags,
        .preferredFlags = 0,
        .memoryTypeBits = 0,
        .pool = nullptr,
        .pUserData = 0,
        .priority = 0.,
    };
    VkBuffer buffer = nullptr;
    VmaAllocation vma_alloc = nullptr;
    VmaAllocationInfo alloc_info;
    assert_vk_success(
        vmaCreateBufferWithAlignment(device->vma, &buffer_ci, &alloc_ci, align, &buffer, &vma_alloc, &alloc_info));

    VkBufferDeviceAddressInfo device_address_info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .pNext = nullptr,
        .buffer = buffer,
    };
    DeviceSize device_address = vkGetBufferDeviceAddress(device->vk, &device_address_info);

    auto* result = alloc::alloc<Buffer>();
    result->vk = buffer;
    result->vma_alloc = vma_alloc;
    result->vma_alloc_info = alloc_info;
    result->size = size;
    result->device_address = device_address;
    return result;
}

void destroy_buffer(Device* device, Buffer* buffer) {
    vmaDestroyBuffer(device->vma, buffer->vk, buffer->vma_alloc);
    alloc::dealloc(buffer);
}

DevicePtr get_buffer_device_ptr(Buffer* buffer) {
    return (DevicePtr)buffer->device_address;
}

void* get_buffer_host_ptr(Buffer* buffer) {
    return buffer->vma_alloc_info.pMappedData;
}

DeviceSize get_buffer_size(Buffer* buffer) {
    return buffer->size;
}

struct Texture {
    VkImage image_vk;
    /// Null if externally managed texture (e.g. swapchain texture).
    VmaAllocation vma_alloc;
    TextureFormat format;
    Extent3d size;
    TextureUsageFlags usage;
    Dimension dimension;
};

Texture* texture_from_raw_parts(
    VkImage image_vk,
    TextureFormat format,
    Extent3d size,
    TextureUsageFlags usage,
    Dimension dimension) {
    auto* result = alloc::alloc<Texture>();
    result->image_vk = image_vk;
    result->vma_alloc = nullptr;
    result->format = format;
    result->size = size;
    result->usage = usage;
    result->dimension = dimension;
    return result;
}

Texture* create_texture(Device* device, const TextureCreateInfo& ci) {
    ASSERT(ci.format != TextureFormat::Null);
    ASSERT(ci.size.width != 0);
    ASSERT(ci.size.height != 0);
    ASSERT(ci.size.depth != 0);

    VkMemoryPropertyFlags vk_flags = 0;
    VmaAllocationCreateFlags vma_flags = 0;
    switch (ci.memory_kind) {
    case MemoryKind::CpuWriteGpuRead: {
        vk_flags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        vma_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    } break;
    case MemoryKind::CpuReadGpuWrite: {
        vk_flags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        vma_flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
    } break;
    case MemoryKind::GpuOnly: {
        vk_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        vma_flags = 0;
    } break;
    default: abort();
    }

    VkExtent3D extent = {ci.size.width, ci.size.height, ci.size.depth};
    VkImageCreateInfo image_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = (VkImageCreateFlags)0,
        .imageType = convert(ci.dimension),
        .format = convert(ci.format),
        .extent = extent,
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = convert(ci.usage),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, // TODO: multiple queues
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VmaAllocationCreateInfo alloc_ci = {
        .flags = vma_flags,
        .usage = VMA_MEMORY_USAGE_AUTO,
        .requiredFlags = vk_flags,
        .preferredFlags = 0,
        .memoryTypeBits = 0,
        .pool = nullptr,
        .pUserData = 0,
        .priority = 0.,
    };

    VkImage vk_image;
    VmaAllocation vma_alloc;
    assert_vk_success(vmaCreateImage(device->vma, &image_ci, &alloc_ci, &vk_image, &vma_alloc, nullptr));

    auto* result = alloc::alloc<Texture>();
    result->image_vk = vk_image;
    result->vma_alloc = vma_alloc;
    result->format = ci.format;
    result->size = ci.size;
    result->usage = ci.usage;
    result->dimension = ci.dimension;
    return result;
}

void destroy_texture(Device* device, Texture* texture) {
    if (texture->vma_alloc != nullptr)
        vmaDestroyImage(device->vma, texture->image_vk, texture->vma_alloc);
    alloc::dealloc(texture);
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
    VkImageView image_view_vk;
    Texture* texture;
};

TextureView* create_texture_view(Device* device, const TextureViewCreateInfo& ci) {
    VkImageViewType view_type; // TODO: custom view type
    switch (ci.texture->dimension) {
    case Dimension::D1: view_type = VK_IMAGE_VIEW_TYPE_1D; break;
    case Dimension::D2: view_type = VK_IMAGE_VIEW_TYPE_2D; break;
    case Dimension::D3: view_type = VK_IMAGE_VIEW_TYPE_3D; break;
    default: abort();
    }

    VkImageViewCreateInfo ci_vk = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = ci.texture->image_vk,
        .viewType = view_type,
        .format = convert(ci.texture->format),
        .components {
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY},
        .subresourceRange {
            .aspectMask = default_aspects(ci.texture->format),
            .levelCount = 1,
            .layerCount = 1,
        },
    };

    VkImageView vk;
    vkCreateImageView(device->vk, &ci_vk, nullptr, &vk);

    auto* result = alloc::alloc<TextureView>();
    result->image_view_vk = vk;
    result->texture = ci.texture;

    return result;
}

void destroy_texture_view(Device* device, TextureView* texture) {
    vkDestroyImageView(device->vk, texture->image_view_vk, nullptr);
    alloc::dealloc(texture);
}

/// Get the texture that the view is created from.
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
    VkSampler vk;
};

Sampler* create_sampler(Device* device, const SamplerCreateInfo& ci) {
    VkSamplerCreateInfo ci_vk = {
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .magFilter = convert(ci.mag_filter),
        .minFilter = convert(ci.min_filter),
        .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = convert(ci.address_mode_u),
        .addressModeV = convert(ci.address_mode_v),
        .addressModeW = convert(ci.address_mode_w),
        .mipLodBias = 0.0f,
        .anisotropyEnable = false,
        .maxAnisotropy = 0.0f,
        .compareEnable = false,
        .compareOp = VkCompareOp(0),
        .minLod = 0.0f,
        .maxLod = 0.0f,
        .borderColor = VkBorderColor(0),
        .unnormalizedCoordinates = false,
    };
    VkSampler sampler_vk;
    vkCreateSampler(device->vk, &ci_vk, nullptr, &sampler_vk);

    auto* result = alloc::alloc<Sampler>();
    result->vk = sampler_vk;
    return result;
}

void destroy_sampler(Device* device, Sampler* sampler) {
    vkDestroySampler(device->vk, sampler->vk, nullptr);
    alloc::dealloc(sampler);
}

DescriptorPool* create_descriptor_pool(Device* device, const DescriptorPoolCreateInfo& ci) {
    VkDescriptorPoolSize pool_sizes[3] = {
        VkDescriptorPoolSize {.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = ci.texture_count},
        VkDescriptorPoolSize {.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1}, // TODO: storage textures
        VkDescriptorPoolSize {.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = ci.sampler_count},
    };
    VkDescriptorPoolCreateInfo ci_vk = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = 1,
        .poolSizeCount = 3,
        .pPoolSizes = pool_sizes,
    };
    VkDescriptorPool pool_vk;
    assert_vk_success(vkCreateDescriptorPool(device->vk, &ci_vk, nullptr, &pool_vk));

    VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                                     VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                                     VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;

    VkDescriptorBindingFlags binding_flags_array[3] = {flags, flags, flags};

    VkDescriptorSetLayoutBindingFlagsCreateInfo layout_flags = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 3,
        .pBindingFlags = binding_flags_array,
    };

    VkDescriptorSetLayoutBinding bindings[] = {
        {.binding = 0,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         .descriptorCount = std::max<uint32_t>(ci.texture_count, 1),
         .stageFlags = VK_SHADER_STAGE_ALL,
         .pImmutableSamplers = nullptr},
        {.binding = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         .descriptorCount = 1, // TODO: storage textures
         .stageFlags = VK_SHADER_STAGE_ALL,
         .pImmutableSamplers = nullptr},
        {.binding = 2,
         .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
         .descriptorCount = std::max<uint32_t>(ci.sampler_count, 1),
         .stageFlags = VK_SHADER_STAGE_ALL,
         .pImmutableSamplers = nullptr},
    };

    VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &layout_flags,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
        .bindingCount = 3,
        .pBindings = bindings,
    };

    VkDescriptorSetLayout set_layout;
    assert_vk_success(
        vkCreateDescriptorSetLayout(device->vk, &descriptor_set_layout_create_info, nullptr, &set_layout));

    VkDescriptorSetAllocateInfo set_alloc_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = nullptr,
        .descriptorPool = pool_vk,
        .descriptorSetCount = 1,
        .pSetLayouts = &set_layout,
    };
    VkDescriptorSet set_vk;
    assert_vk_success(vkAllocateDescriptorSets(device->vk, &set_alloc_info, &set_vk));

    auto* result = alloc::alloc<DescriptorPool>();
    result->vk = pool_vk;
    result->set_vk = set_vk;
    result->set_layout = set_layout;
    return result;
}

void destroy_descriptor_pool(Device* device, DescriptorPool* descriptor_pool) {
    vkFreeDescriptorSets(device->vk, descriptor_pool->vk, 1, &descriptor_pool->set_vk);
    vkDestroyDescriptorPool(device->vk, descriptor_pool->vk, nullptr);
    vkDestroyDescriptorSetLayout(device->vk, descriptor_pool->set_layout, nullptr);
    alloc::dealloc(descriptor_pool);
}

TextureHandle add_texture_to_pool(Device* device, DescriptorPool* descriptor_pool, TextureView* texture_view) {
    ASSERT(flags_has(texture_view->texture->usage, TextureUsageFlags::SAMPLED));
    VkDescriptorImageInfo image_info = {
        .sampler = nullptr,
        .imageView = texture_view->image_view_vk,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    };

    uint32_t index = descriptor_pool->texture_counter.fetch_add(1, std::memory_order_acquire);
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = descriptor_pool->set_vk,
        .dstBinding = 0,
        .dstArrayElement = index,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &image_info,
        .pBufferInfo = nullptr,
        .pTexelBufferView = nullptr,
    };
    vkUpdateDescriptorSets(device->vk, 1, &write, 0, nullptr);

    return TextureHandle(index);
}

void remove_texture_from_pool(Device*, DescriptorPool*, TextureHandle) {
    // TODO
}

SamplerHandle add_sampler_to_pool(Device* device, DescriptorPool* descriptor_pool, Sampler* sampler) {
    VkDescriptorImageInfo image_info = {
        .sampler = sampler->vk,
        .imageView = nullptr,
        .imageLayout = VkImageLayout(0),
    };

    uint32_t index = descriptor_pool->sampler_counter.fetch_add(1, std::memory_order_acquire);
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = nullptr,
        .dstSet = descriptor_pool->set_vk,
        .dstBinding = 2,
        .dstArrayElement = index,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = &image_info,
        .pBufferInfo = nullptr,
        .pTexelBufferView = nullptr,
    };
    vkUpdateDescriptorSets(device->vk, 1, &write, 0, nullptr);

    return SamplerHandle(index);
}

void remove_sampler_from_pool(Device*, DescriptorPool*, SamplerHandle) {
    // TODO
}

static size_t default_format_selector(Span<TextureFormat const> availible_formats) {
    for (size_t i = 0; i < availible_formats.count(); ++i) {
        TextureFormat format = availible_formats[i];
        if (format_is_srgb(format))
            return i;
    }
    return 0;
}

static Span<VkSurfaceFormatKHR> get_supported_surface_formats(Device* device, VkSurfaceKHR surface) {
    uint32_t count;
    assert_vk_success(vkGetPhysicalDeviceSurfaceFormatsKHR(device->vk_physical, surface, &count, nullptr));
    auto formats = alloc::alloc<VkSurfaceFormatKHR>(count);
    assert_vk_success(vkGetPhysicalDeviceSurfaceFormatsKHR(device->vk_physical, surface, &count, formats));
    return Span(formats, count);
}

struct SwapchainTexture {
    Texture* texture;
    TextureView* texture_view;
};

struct SwapchainSemaphores {
    VkSemaphore acquire_complete;
    VkSemaphore render_complete;
};

struct Swapchain {
    VkSurfaceKHR surface_vk;
    VkSurfaceCapabilitiesKHR surface_capabilities_vk;
    VkSurfaceFormatKHR surface_format_vk;
    VkSwapchainKHR vk;
    TextureFormat format;
    Extent2d size;
    Span<SwapchainTexture> frame_textures;
    Span<SwapchainSemaphores> frame_semaphores;
    uint32_t frame_index;
    uint32_t semaphores_index;
};

static void setup_swapchain_frames(Device* device, Swapchain* swapchain) {
    uint32_t frames_count;
    assert_vk_success(vkGetSwapchainImagesKHR(device->vk, swapchain->vk, &frames_count, nullptr));
    auto swapchain_images_vk = alloc::alloc_span<VkImage>(frames_count);
    assert_vk_success(vkGetSwapchainImagesKHR(device->vk, swapchain->vk, &frames_count, swapchain_images_vk.items()));

    // This function is called in both first-time creation and re-creation of swapchain.
    // On re-creation, destroy old texture views and semaphores.
    for (auto const& frame : swapchain->frame_textures) {
        destroy_texture_view(device, frame.texture_view);
    }
    for (auto const& frame_semaphores : swapchain->frame_semaphores) {
        vkDestroySemaphore(device->vk, frame_semaphores.render_complete, nullptr);
        vkDestroySemaphore(device->vk, frame_semaphores.acquire_complete, nullptr);
    }

    swapchain->frame_textures =
        alloc::realloc_span<SwapchainTexture>(swapchain->frame_textures, swapchain_images_vk.count());
    for (size_t i = 0; i < swapchain->frame_textures.count(); ++i) {
        Texture* texture = texture_from_raw_parts(
            swapchain_images_vk[i],
            swapchain->format,
            Extent3d {swapchain->size.width, swapchain->size.height, 1},
            TextureUsageFlags::COLOR_ATTACHMENT,
            Dimension::D2);
        auto& frame = swapchain->frame_textures[i];
        frame.texture = texture;
        frame.texture_view = create_texture_view(device, {.texture = texture});
    }

    swapchain->frame_semaphores =
        alloc::realloc_span<SwapchainSemaphores>(swapchain->frame_semaphores, swapchain_images_vk.count());
    for (auto& frame_semaphores : swapchain->frame_semaphores) {
        VkSemaphoreCreateInfo semaphore_ci = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
        };
        assert_vk_success(vkCreateSemaphore(device->vk, &semaphore_ci, nullptr, &frame_semaphores.acquire_complete));
        assert_vk_success(vkCreateSemaphore(device->vk, &semaphore_ci, nullptr, &frame_semaphores.render_complete));
    }

    alloc::dealloc(swapchain_images_vk.items());
}

Swapchain* create_swapchain_on_vk_surface(
    Device* device,
    VkSurfaceKHR_T* surface_vk,
    const SwapchainConfigurator& config) {
    VkSurfaceCapabilitiesKHR surface_capabilities;

    assert_vk_success(
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device->vk_physical, surface_vk, &surface_capabilities));

    Span<VkSurfaceFormatKHR> availible_formats_vk = get_supported_surface_formats(device, surface_vk);
    Span<TextureFormat> availible_formats = alloc::alloc_span<TextureFormat>(availible_formats_vk.count());

    for (size_t i = 0; i < availible_formats.count(); ++i)
        availible_formats[i] = convert(availible_formats_vk[i].format);

    size_t selected_format_index;
    if (config.format_selector_func != nullptr)
        selected_format_index = config.format_selector_func(availible_formats, config.format_selector_func_user_data);
    else
        selected_format_index = default_format_selector(availible_formats);

    if (selected_format_index == SIZE_MAX) {
        alloc::dealloc(availible_formats_vk.items());
        alloc::dealloc(availible_formats.items());
        return nullptr;
    } else {
        ASSERT(selected_format_index < availible_formats.count());
    }

    VkSurfaceFormatKHR surface_format = availible_formats_vk[selected_format_index];

    alloc::dealloc(availible_formats_vk.items());
    alloc::dealloc(availible_formats.items());

    VkSwapchainCreateInfoKHR swapchain_ci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = nullptr,
        .surface = surface_vk,
        .minImageCount = surface_capabilities.minImageCount,
        .imageFormat = surface_format.format,
        .imageColorSpace = surface_format.colorSpace,
        .imageExtent {
            .width = clamp<uint32_t>(
                config.preferred_size.width,
                surface_capabilities.minImageExtent.width,
                surface_capabilities.maxImageExtent.width),
            .height = clamp<uint32_t>(
                config.preferred_size.height,
                surface_capabilities.minImageExtent.height,
                surface_capabilities.maxImageExtent.height),
        },
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR, // FIXME: make configurable
        .clipped = false,
        .oldSwapchain = nullptr,
    };
    VkSwapchainKHR swapchain_vk;
    assert_vk_success(vkCreateSwapchainKHR(device->vk, &swapchain_ci, nullptr, &swapchain_vk));

    TextureFormat swapchain_format = convert(swapchain_ci.imageFormat);

    auto* result = alloc::alloc<Swapchain>();
    result->vk = swapchain_vk;
    result->surface_vk = surface_vk;
    result->surface_capabilities_vk = surface_capabilities;
    result->surface_format_vk = surface_format;
    result->format = swapchain_format;
    result->size = Extent2d {
        .width = swapchain_ci.imageExtent.width,
        .height = swapchain_ci.imageExtent.height,
    };
    result->frame_textures = nullptr;
    result->frame_index = 0;
    result->semaphores_index = 0;

    setup_swapchain_frames(device, result);

    return result;
}

#if defined(GPU_API_GLFW_SUPPORT)
Swapchain* create_swapchain_on_glfw_window(
    Instance* instance,
    Device* device,
    GLFWwindow* window,
    const SwapchainConfigurator& config) {
    if (!instance->glfw_support) {
        eprintln(
            "`create_swapchain_on_vk_surface` called on gpu::Instance({}), but this instance was created with "
            "`glfw_support = false`",
            (void*)instance);
        abort();
    }

    VkSurfaceKHR surface_vk;
    assert_vk_success(glfwCreateWindowSurface(instance->vk, window, nullptr, &surface_vk));

    uint32_t width;
    uint32_t height;
    glfwGetFramebufferSize(window, (int32_t*)&width, (int32_t*)&height);
    auto config_ = config;
    config_.preferred_size.width = width;
    config_.preferred_size.height = height;

    return create_swapchain_on_vk_surface(device, surface_vk, config_);
}
#endif

void destroy_swapchain(Instance* instance, Device* device, Swapchain* swapchain) {
    for (auto const& frame_texture : swapchain->frame_textures) {
        destroy_texture_view(device, frame_texture.texture_view);
    }
    for (auto const& semaphores : swapchain->frame_semaphores) {
        vkDestroySemaphore(device->vk, semaphores.acquire_complete, nullptr);
        vkDestroySemaphore(device->vk, semaphores.render_complete, nullptr);
    }

    vkDestroySwapchainKHR(device->vk, swapchain->vk, nullptr);
    vkDestroySurfaceKHR(instance->vk, swapchain->surface_vk, nullptr);

    alloc::dealloc(swapchain);
}

void recreate_swapchain(Device* device, Swapchain* swapchain, const SwapchainConfigurator& config) {
    if (config.format_selector_func != nullptr)
        todo(); // should re-select format

    VkSwapchainCreateInfoKHR swapchain_ci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = nullptr,
        .surface = swapchain->surface_vk,
        .minImageCount = uint32_t(swapchain->frame_textures.count()),
        .imageFormat = swapchain->surface_format_vk.format,
        .imageColorSpace = swapchain->surface_format_vk.colorSpace,
        .imageExtent {
            .width = clamp<uint32_t>(
                config.preferred_size.width,
                swapchain->surface_capabilities_vk.minImageExtent.width,
                swapchain->surface_capabilities_vk.maxImageExtent.width),
            .height = clamp<uint32_t>(
                config.preferred_size.height,
                swapchain->surface_capabilities_vk.minImageExtent.height,
                swapchain->surface_capabilities_vk.maxImageExtent.height),
        },
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR, // FIXME: make configurable
        .clipped = false,
        .oldSwapchain = swapchain->vk,
    };

    VkSwapchainKHR new_swapchain_vk;
    vkCreateSwapchainKHR(device->vk, &swapchain_ci, nullptr, &new_swapchain_vk);
    vkDestroySwapchainKHR(device->vk, swapchain->vk, nullptr);
    swapchain->vk = new_swapchain_vk;

    swapchain->format = convert(swapchain_ci.imageFormat);
    swapchain->size.width = swapchain_ci.imageExtent.width;
    swapchain->size.height = swapchain_ci.imageExtent.height;
    swapchain->semaphores_index = 0;

    setup_swapchain_frames(device, swapchain);
}

Extent2d get_swapchain_size(Swapchain* swapchain) {
    return swapchain->size;
}

TextureFormat get_swapchain_format(Swapchain* swapchain) {
    return swapchain->format;
}

size_t get_swapchain_frames_count(Swapchain* swapchain) {
    return swapchain->frame_textures.count();
}

SwapchainStatus swapchain_acquire_next_frame(Device* device, Swapchain* swapchain) {
    swapchain->semaphores_index += 1;
    swapchain->semaphores_index %= swapchain->frame_semaphores.count();
    auto const& frame_semaphores = swapchain->frame_semaphores[swapchain->semaphores_index];

    VkResult acquire_result = vkAcquireNextImageKHR(
        device->vk,
        swapchain->vk,
        0,
        frame_semaphores.acquire_complete,
        nullptr,
        &swapchain->frame_index);

    switch (acquire_result) {
    case VK_SUCCESS: return SwapchainStatus::Optimal;
    case VK_SUBOPTIMAL_KHR: return SwapchainStatus::Suboptimal;
    case VK_ERROR_OUT_OF_DATE_KHR: return SwapchainStatus::OutOfDate;
    default: return SwapchainStatus::Invalidated;
    }
}

Texture* get_swapchain_current_texture(Swapchain* swapchain) {
    return swapchain->frame_textures[swapchain->frame_index].texture;
}

TextureView* get_swapchain_current_texture_view(Swapchain* swapchain) {
    return swapchain->frame_textures[swapchain->frame_index].texture_view;
}

SwapchainStatus submit_and_present(Queue* queue, Swapchain* swapchain, const SubmitInfo& info) {
    SwapchainSemaphores const& frame_semaphores = swapchain->frame_semaphores[swapchain->semaphores_index];
    submit_impl(
        queue,
        {frame_semaphores.acquire_complete}, // wait
        {frame_semaphores.render_complete},  // signal
        info);
    VkPresentInfoKHR present_info = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .pNext = nullptr,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &frame_semaphores.render_complete,
        .swapchainCount = 1,
        .pSwapchains = &swapchain->vk,
        .pImageIndices = &swapchain->frame_index,
        .pResults = nullptr,
    };
    VkResult present_result = vkQueuePresentKHR(queue->vk, &present_info);

    switch (present_result) {
    case VK_SUCCESS: return SwapchainStatus::Optimal;
    case VK_SUBOPTIMAL_KHR: return SwapchainStatus::Suboptimal;
    case VK_ERROR_OUT_OF_DATE_KHR: return SwapchainStatus::OutOfDate;
    default: return SwapchainStatus::Invalidated;
    }
}

} // namespace gpu

namespace gpu::cmd {

void begin(CommandBuffer* cb) {
    cb->state.clear();

    assert_vk_success(vkResetCommandBuffer(cb->vk, (VkCommandBufferResetFlags)0));
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .pNext = nullptr,
        .flags = (VkCommandBufferUsageFlags)0,
        .pInheritanceInfo = nullptr,
    };
    assert_vk_success(vkBeginCommandBuffer(cb->vk, &bi));
}

void end(CommandBuffer* cb) {
    assert_vk_success(vkEndCommandBuffer(cb->vk));
}

// The public barrier API does not specify the next use. Cover all queue
// accesses, including attachment loads/stores performed without a draw.
static constexpr VkAccessFlags2 all_memory = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

void barrier(CommandBuffer* cb) {
    VkMemoryBarrier2 memory_barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .pNext = nullptr,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = all_memory,
    };
    VkDependencyInfo dependency = {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .pNext = nullptr,
        .dependencyFlags = VkDependencyFlags(0),
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &memory_barrier,
        .bufferMemoryBarrierCount = 0,
        .pBufferMemoryBarriers = nullptr,
        .imageMemoryBarrierCount = 0,
        .pImageMemoryBarriers = nullptr,
    };
    vkCmdPipelineBarrier2(cb->vk, &dependency);
}

static void bind_pipeline_and_descriptor_pool_if_needed(CommandBuffer* cb, PipelineBase* pipeline) {
    auto& bind_point_state = cb->state.pipeline_bind_points[pipeline->bind_point];

    bool pipeline_changed = bind_point_state.pipeline_vk != pipeline->vk;
    bool pipeline_layout_changed = bind_point_state.pipeline_vk != pipeline->vk;
    bool descriptor_pool_changed = bind_point_state.descriptor_pool != pipeline->descriptor_pool;

    bind_point_state.pipeline_vk = pipeline->vk;
    bind_point_state.pipeline_layout_vk = pipeline->layout_vk;
    bind_point_state.descriptor_pool = pipeline->descriptor_pool;

    if (pipeline_changed)
        vkCmdBindPipeline(cb->vk, pipeline->bind_point, pipeline->vk);

    // In Vulkan, descriptor pool needs to be rebound if pipeline layout changes.
    if (descriptor_pool_changed || pipeline_layout_changed)
        vkCmdBindDescriptorSets(
            cb->vk,
            pipeline->bind_point,
            pipeline->layout_vk,
            0, // first set
            1, // count
            &pipeline->descriptor_pool->set_vk,
            0,        // dynamic offsets count
            nullptr); // dynamic offsets
}

static void set_push_constants(
    CommandBuffer* cb,
    PipelineBase* pipeline,
    Span<DevicePtr const> arg_ptrs,
    VkShaderStageFlags shader_stages) {
    if (arg_ptrs.count() != pipeline->shader_arg_ptrs_count) {
        eprintln(
            "Mismatched number of argument pointers (pipeline {} requires {} arguments but "
            "draw call provided only {})",
            (void*)pipeline,
            pipeline->shader_arg_ptrs_count,
            arg_ptrs.count());
        abort();
    }
    if (arg_ptrs.count() == 0)
        return;
    vkCmdPushConstants(
        cb->vk,
        pipeline->layout_vk,
        shader_stages,
        0,
        uint32_t(arg_ptrs.count()) * sizeof(DevicePtr),
        arg_ptrs.items());
}

void dispatch(CommandBuffer* cb, DispatchCall info) {
    bind_pipeline_and_descriptor_pool_if_needed(cb, &info.pipeline->base);
    set_push_constants(cb, &info.pipeline->base, info.shader_arg_ptrs, VK_SHADER_STAGE_COMPUTE_BIT);
    vkCmdDispatch(cb->vk, info.workgroup_size.width, info.workgroup_size.height, info.workgroup_size.depth);
}

void copy_buffer(
    CommandBuffer* cb,
    Buffer* src_buffer,
    DeviceSize src_offset,
    Buffer* dst_buffer,
    DeviceSize dst_offset,
    DeviceSize size) {
    VkBufferCopy region = {
        .srcOffset = src_offset,
        .dstOffset = dst_offset,
        .size = size,
    };
    vkCmdCopyBuffer(cb->vk, src_buffer->vk, dst_buffer->vk, 1, &region);
}

void copy_texture_to_buffer(CommandBuffer* cb, Texture* src_texture, Buffer* dst_buffer, DeviceSize dst_offset) {
    ASSERT(flags_has(src_texture->usage, TextureUsageFlags::TRANSFER_SRC));
    VkBufferImageCopy region = {
        .bufferOffset = dst_offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource {
            .aspectMask = default_aspects(src_texture->format),
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
        .imageOffset {0, 0, 0},
        .imageExtent {src_texture->size.width, src_texture->size.height, src_texture->size.depth},
    };
    vkCmdCopyImageToBuffer(cb->vk, src_texture->image_vk, VK_IMAGE_LAYOUT_GENERAL, dst_buffer->vk, 1, &region);
}

void copy_buffer_to_texture(CommandBuffer* cb, Buffer* src_buffer, Texture* dst_texture, DeviceSize src_offset) {
    ASSERT(flags_has(dst_texture->usage, TextureUsageFlags::TRANSFER_DST));
    VkBufferImageCopy region = {
        .bufferOffset = src_offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource {
            .aspectMask = default_aspects(dst_texture->format),
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
        },
        .imageOffset {0, 0, 0},
        .imageExtent {dst_texture->size.width, dst_texture->size.height, dst_texture->size.depth},
    };
    vkCmdCopyBufferToImage(cb->vk, src_buffer->vk, dst_texture->image_vk, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
}

void update_buffer(CommandBuffer* cb, void const* data, size_t size, Buffer* dst_buffer, size_t dst_offset) {
    ASSERT(size % 4 == 0);
    ASSERT(dst_offset % 4 == 0);
    vkCmdUpdateBuffer(cb->vk, dst_buffer->vk, dst_offset, size, data);
}

void transition_texture_layout(CommandBuffer* cb, Texture* texture, TextureLayout layout) {
    VkImageLayout old_layout;
    if (cb->state.texture_layouts.contains(texture))
        old_layout = cb->state.texture_layouts[texture];
    else
        old_layout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageLayout new_layout = convert(layout);
    cb->state.texture_layouts[texture] = new_layout;

    VkImageMemoryBarrier2 barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, // TODO: customize src/dst stage
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = (layout == TextureLayout::PresentSrc) ? VkAccessFlags2(0) : all_memory,
        .oldLayout = old_layout,
        .newLayout = new_layout,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = texture->image_vk,
        .subresourceRange {
            .aspectMask = default_aspects(texture->format),
            .levelCount = 1,
            .layerCount = 1,
        },
    };
    auto dependency = VkDependencyInfo {
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = 1,
        .pImageMemoryBarriers = &barrier,
    };
    vkCmdPipelineBarrier2(cb->vk, &dependency);
}

void begin_rendering(CommandBuffer* cb, const BeginRenderingCall& info) {
    if (cb->state.is_in_rendering) {
        eprintln("[ERROR] GPU API: cannot begin rendering while in a rendering");
        abort();
    }
    ASSERT(info.color_attachment.texture != nullptr);
    ASSERT(flags_has(info.color_attachment.texture->texture->usage, TextureUsageFlags::COLOR_ATTACHMENT));

    if (info.depth_attachment.texture != nullptr)
        ASSERT(flags_has(info.depth_attachment.texture->texture->usage, TextureUsageFlags::DEPTH_STENCIL_ATTACHMENT));
    ASSERT(info.color_attachment.texture->texture->dimension == Dimension::D2);

    cb->state.is_in_rendering = true;

    VkRenderingAttachmentInfo color_attachment_info = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = info.color_attachment.texture->image_view_vk,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .loadOp = convert(info.color_attachment.load_op),
        .storeOp = convert(info.color_attachment.store_op),
        .clearValue {
            .color {.float32 {
                info.color_attachment.clear_color[0],
                info.color_attachment.clear_color[1],
                info.color_attachment.clear_color[2],
                info.color_attachment.clear_color[3]}},
        },
    };
    VkRenderingAttachmentInfo depth_attachment_info;
    if (info.depth_attachment.texture != nullptr) {
        depth_attachment_info = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = info.depth_attachment.texture->image_view_vk,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = convert(info.depth_attachment.load_op),
            .storeOp = convert(info.depth_attachment.store_op),
            .clearValue {.depthStencil {.depth = info.depth_attachment.clear_value}},
        };
    }
    VkRenderingInfo rendering_info = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea {
            .offset {0, 0},
            .extent {
                info.color_attachment.texture->texture->size.width,
                info.color_attachment.texture->texture->size.height,
            },
        },
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &color_attachment_info,
        .pDepthAttachment = (info.depth_attachment.texture == nullptr) ? nullptr : &depth_attachment_info,
    };
    vkCmdBeginRendering(cb->vk, &rendering_info);
    auto viewport = VkViewport {
        .width = (float)info.color_attachment.texture->texture->size.width,
        .height = (float)info.color_attachment.texture->texture->size.height,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    vkCmdSetViewport(cb->vk, 0, 1, &viewport);
    auto scissor = VkRect2D {
        .extent {
            .width = info.color_attachment.texture->texture->size.width,
            .height = info.color_attachment.texture->texture->size.height,
        },
    };
    vkCmdSetScissor(cb->vk, 0, 1, &scissor);
}

void end_rendering(CommandBuffer* cb) {
    if (!cb->state.is_in_rendering) {
        eprintln("[ERROR] GPU API: cannot end a rendering while not in a rendering");
        abort();
    }

    cb->state.is_in_rendering = false;
    vkCmdEndRendering(cb->vk);
}

void draw(CommandBuffer* cb, DrawCall info) {
    if (!cb->state.is_in_rendering) {
        eprintln("[ERROR] GPU API: gpu::cmd::draw can only be called inside a rendering");
        abort();
    }

    bind_pipeline_and_descriptor_pool_if_needed(cb, &info.pipeline->base);
    set_push_constants(cb, &info.pipeline->base, info.shader_arg_ptrs, VK_SHADER_STAGE_ALL_GRAPHICS);

    vkCmdDraw(cb->vk, info.vertex_count, info.instance_count, info.first_vertex, info.first_instance);
}

void draw_indexed(CommandBuffer* cb, DrawIndexedCall info) {
    if (!cb->state.is_in_rendering) {
        eprintln("[ERROR] GPU API: gpu::cmd::draw_indexed can only be called inside a rendering");
        abort();
    }

    ASSERT(info.index_buffer != nullptr);
    ASSERT(info.index_buffer_offset <= info.index_buffer->size);

    bind_pipeline_and_descriptor_pool_if_needed(cb, &info.pipeline->base);
    set_push_constants(cb, &info.pipeline->base, info.shader_arg_ptrs, VK_SHADER_STAGE_ALL_GRAPHICS);

    bool index_buffer_changed = cb->state.index_buffer != info.index_buffer;
    bool index_offset_changed = cb->state.index_buffer_offset != info.index_buffer_offset;
    cb->state.index_buffer = info.index_buffer;
    cb->state.index_buffer_offset = info.index_buffer_offset;
    if (index_buffer_changed || index_offset_changed)
        vkCmdBindIndexBuffer(cb->vk, info.index_buffer->vk, info.index_buffer_offset, convert(info.index_type));

    vkCmdDrawIndexed(cb->vk, info.index_count, info.instance_count, info.first_index, 0, info.first_instance);
}

void draw_indirect(CommandBuffer* cb, DrawIndirectCall info) {
    if (!cb->state.is_in_rendering) {
        eprintln("[ERROR] GPU API: gpu::cmd::draw can only be called inside a rendering");
        abort();
    }

    bind_pipeline_and_descriptor_pool_if_needed(cb, &info.pipeline->base);
    set_push_constants(cb, &info.pipeline->base, info.shader_arg_ptrs, VK_SHADER_STAGE_ALL_GRAPHICS);

    vkCmdDrawIndirect(cb->vk, info.indirect_buffer->vk, info.indirect_buffer_offset, info.draw_count, info.stride);
}

} // namespace gpu::cmd
