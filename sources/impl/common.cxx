#include "common.hxx"
#include <gpu/gpu.hxx>

namespace gpu {

void assert_impl_(bool predicate, gpu::StringView predicate_stringified, std::source_location srcloc) {
    if (!predicate) {
        eprintln(
            "[ERROR] assertion failed at {}:{}:{}, in function {}, value is false: {}",
            std::string_view(srcloc.file_name()),
            srcloc.line(),
            srcloc.column(),
            std::string_view(srcloc.function_name()),
            predicate_stringified);
    }
}

void todo(std::source_location location) {
    eprintln(
        "[ERROR] TODO: {}:{}:{}, in function {}",
        std::string_view(location.file_name()),
        location.line(),
        location.column(),
        std::string_view(location.function_name()));
    abort();
}

void todo_function(std::source_location location) {
    eprintln("[ERROR] TODO: {}", std::string_view(location.function_name()));
    abort();
}

[[gnu::const]]
size_t format_pixel_depth(TextureFormat format) {
    switch (format) {
    case TextureFormat::Null: return 0;

    // 8-bit formats.
    case TextureFormat::R8Unorm:
    case TextureFormat::R8Snorm:
    case TextureFormat::R8Uint:
    case TextureFormat::R8Sint: return 1;

    // 16-bit formats.
    case TextureFormat::R16Unorm:
    case TextureFormat::R16Snorm:
    case TextureFormat::R16Uint:
    case TextureFormat::R16Sint:
    case TextureFormat::R16Float:
    case TextureFormat::Rg8Unorm:
    case TextureFormat::Rg8Snorm:
    case TextureFormat::Rg8Uint:
    case TextureFormat::Rg8Sint: return 2;

    // 32-bit formats.
    case TextureFormat::R32Uint:
    case TextureFormat::R32Sint:
    case TextureFormat::R32Float:
    case TextureFormat::Rg16Unorm:
    case TextureFormat::Rg16Snorm:
    case TextureFormat::Rg16Uint:
    case TextureFormat::Rg16Sint:
    case TextureFormat::Rg16Float:
    case TextureFormat::Rgba8Unorm:
    case TextureFormat::Rgba8UnormSrgb:
    case TextureFormat::Rgba8Snorm:
    case TextureFormat::Rgba8Uint:
    case TextureFormat::Rgba8Sint:
    case TextureFormat::Bgra8Unorm:
    case TextureFormat::Bgra8UnormSrgb:
    case TextureFormat::Rgb9E5Ufloat:
    case TextureFormat::Rgb10A2Uint:
    case TextureFormat::Rgb10A2Unorm:
    case TextureFormat::Rg11B10Ufloat: return 4;

    // 64-bit formats.
    case TextureFormat::Rg32Uint:
    case TextureFormat::Rg32Sint:
    case TextureFormat::Rg32Float:
    case TextureFormat::Rgba16Unorm:
    case TextureFormat::Rgba16Snorm:
    case TextureFormat::Rgba16Uint:
    case TextureFormat::Rgba16Sint:
    case TextureFormat::Rgba16Float: return 8;

    // 128-bit formats.
    case TextureFormat::Rgba32Uint:
    case TextureFormat::Rgba32Sint:
    case TextureFormat::Rgba32Float: return 16;

    // Depth/stencil formats.
    case TextureFormat::Stencil8: return 1;
    case TextureFormat::Depth16Unorm: return 2;
    case TextureFormat::Depth24PlusStencil8: return 4;
    case TextureFormat::Depth32Float: return 4;
    case TextureFormat::Depth32FloatStencil8: return 5;
    }
}

} // namespace gpu
