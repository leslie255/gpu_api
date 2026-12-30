#include <cstdio>
#include <filesystem>
#include <fstream>
#include <print>
#include <vector>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <gpu/gpu.hxx>

namespace {

std::vector<uint32_t> read_shader(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file.tellg();
    if (bytes < 20 || bytes % 4 != 0)
        return {};

    std::vector<uint32_t> words(static_cast<size_t>(bytes) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), bytes) || words[0] != 0x07230203u)
        return {};
    return words;
}

struct Application {
    gpu::Instance* $instance = nullptr;
    gpu::Device* $device = nullptr;
    gpu::Queue* $queue = nullptr;
    gpu::Swapchain* $chain = nullptr;
    gpu::GraphicsPipeline* $pipeline = nullptr;
    gpu::CommandBuffer* $commands = nullptr;
    gpu::TextureFormat $format = gpu::TextureFormat::Null;

    ~Application() {
        if ($device) {
            gpu::device_wait_idle($device);
            if ($commands)
                gpu::destroy_command_buffer($device, $commands);
            if ($pipeline)
                gpu::destroy_graphics_pipeline($device, $pipeline);
            if ($chain)
                gpu::destroy_swapchain($instance, $device, $chain);
            gpu::destroy_device($device);
        }
        if ($instance)
            gpu::destroy_instance($instance);
    }

    bool configure(GLFWwindow* window, gpu::Extent2d size, gpu::Span<const uint32_t> code) {
        gpu::SwapchainConfigurator config {.preferred_size = size};
        if ($chain) {
            gpu::device_wait_idle($device);
            gpu::recreate_swapchain($device, $chain, config);
        } else {
            $chain = gpu::create_swapchain_on_glfw_window($instance, $device, window, config);
            if (!$chain)
                return false;
        }

        const auto next_format = gpu::get_swapchain_format($chain);
        if ($pipeline && $format == next_format)
            return true;

        if ($pipeline)
            gpu::destroy_graphics_pipeline($device, $pipeline);
        $format = next_format;
        $pipeline = gpu::create_graphics_pipeline(
            $device,
            {
                .vertex_shader = {.spv_code = code, .entry = "vertexMain"},
                .fragment_shader = {.spv_code = code, .entry = "fragmentMain"},
                .color_state = {.format = $format},
            });
        return $pipeline != nullptr;
    }

    gpu::SwapchainStatus draw_frame() {
        const auto acquired = gpu::swapchain_acquire_next_frame($device, $chain);
        if (acquired == gpu::SwapchainStatus::OutOfDate || acquired == gpu::SwapchainStatus::Invalidated)
            return acquired;

        auto* image = gpu::get_swapchain_current_texture($chain);
        gpu::cmd::begin($commands);
        gpu::cmd::transition_texture_layout($commands, image, gpu::TextureLayout::General);
        gpu::cmd::begin_rendering(
            $commands,
            {
                .color_attachment =
                    {
                        .texture = gpu::get_swapchain_current_texture_view($chain),
                        .clear_color = {{0.012f, 0.018f, 0.036f, 1.0f}},
                    },
            });
        gpu::cmd::draw($commands, {.pipeline = $pipeline, .vertex_count = 3});
        gpu::cmd::end_rendering($commands);
        gpu::cmd::transition_texture_layout($commands, image, gpu::TextureLayout::PresentSrc);
        gpu::cmd::end($commands);

        const auto status = gpu::submit_and_present($queue, $chain, {.command_buffers = {&$commands, 1}});
        // One frame in flight. Finish it before reusing the command buffer.
        gpu::queue_wait_idle($queue);
        return status == gpu::SwapchainStatus::Optimal ? acquired : status;
    }

    bool run(GLFWwindow* window, gpu::Span<const uint32_t> code) {
        gpu::InstanceCreateInfo info {.glfw_support = true};
        $instance = gpu::create_instance(info);
        if (!$instance)
            return false;
        $device = gpu::create_device($instance, {});
        if (!$device)
            return false;
        $queue = gpu::get_queue($device);
        if (!$queue)
            return false;
        $commands = gpu::create_command_buffer($device, $queue);
        if (!$commands)
            return false;

        int previous_width = 0, previous_height = 0;
        bool rebuild = true;
        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS)
                break;

            int width, height;
            glfwGetFramebufferSize(window, &width, &height);
            if (width == 0 || height == 0) {
                glfwWaitEvents();
                continue;
            }
            if (rebuild || width != previous_width || height != previous_height) {
                gpu::Extent2d size {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
                if (!configure(window, size, code))
                    return false;
                previous_width = width;
                previous_height = height;
            }
            const auto status = draw_frame();
            if (status == gpu::SwapchainStatus::Invalidated)
                return false;
            rebuild = status != gpu::SwapchainStatus::Optimal;
        }
        return true;
    }
};
} // namespace

int main(int argc, char** argv) {
    namespace fs = std::filesystem;
    const auto path = argc > 1 ? fs::path(argv[1]) : fs::path(argv[0]).parent_path() / "triangle.spv";
    const auto code = read_shader(path);
    if (code.empty()) {
        std::println(stderr, "Cannot read SPIR-V module: {}", path.string());
        return 1;
    }

    glfwSetErrorCallback(
        [](int code, const char* message) { std::println(stderr, "GLFW error, code: {}, message: {}", code, message); });
    if (!glfwInit())
        return 1;
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API); // no OpenGL
    auto* window = glfwCreateWindow(720, 720, "Triangle", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return 1;
    }
    glfwSetWindowAspectRatio(window, 1, 1);
    // Destroy the GPU resources before releasing the native window.
    const bool ok = Application {}.run(window, {code.data(), code.size()});
    glfwDestroyWindow(window);
    glfwTerminate();
    if (!ok)
        std::println(stderr, "GPU initialization or presentation failed");
    return ok ? 0 : 1;
}
