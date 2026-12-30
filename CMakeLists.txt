cmake_minimum_required(VERSION 3.21)

option(GPU_API_BACKEND_METAL "Use Metal instead of Vulkan" OFF)
if(GPU_API_BACKEND_METAL AND "${CMAKE_OSX_DEPLOYMENT_TARGET}" STREQUAL "")
    set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0")
endif()

project(gpu LANGUAGES C CXX)
include(FetchContent)

if(GPU_API_BACKEND_METAL)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
        message(FATAL_ERROR "The Metal backend requires macOS.")
    elseif(CMAKE_OSX_DEPLOYMENT_TARGET VERSION_LESS 15)
        message(FATAL_ERROR "Metal with std::format requires macOS 15 or newer.")
    endif()
    # GLFW uses Objective-C (.m), while the Metal backend uses Objective-C++ (.mm).
    enable_language(OBJC OBJCXX)
else()
    find_package(Vulkan REQUIRED)
endif()

add_library(gpu STATIC
    include/gpu/basics.hxx
    include/gpu/gpu.hxx
    sources/impl/common.hxx
    sources/impl/common.cxx
)
add_library(gpu::gpu ALIAS gpu)

target_compile_features(gpu PUBLIC cxx_std_23)
set_target_properties(gpu PROPERTIES CXX_EXTENSIONS OFF)
target_include_directories(gpu
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/sources"
        "${CMAKE_CURRENT_SOURCE_DIR}/sources/impl"
)
target_compile_options(gpu PRIVATE
    "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-fno-exceptions>"
    "$<$<COMPILE_LANG_AND_ID:OBJCXX,AppleClang,Clang>:-fno-exceptions;-fobjc-arc>"
)

# Reuse dependencies already provided by a parent project.
function(gpu_fetch name repo revision)
    FetchContent_Declare(${name}
        GIT_REPOSITORY "https://github.com/${repo}.git"
        GIT_TAG "${revision}"
    )
    FetchContent_MakeAvailable(${name})
endfunction()

if(NOT TARGET glfw)
    set(GLFW_BUILD_EXAMPLES OFF)
    set(GLFW_BUILD_TESTS OFF)
    set(GLFW_BUILD_DOCS OFF)
    set(GLFW_INSTALL OFF)
    gpu_fetch(glfw glfw/glfw 3.4)
endif()
target_compile_definitions(gpu PUBLIC GPU_API_GLFW_SUPPORT)
target_link_libraries(gpu PUBLIC glfw)

if(NOT TARGET glm::glm AND NOT TARGET glm)
    set(GLM_ENABLE_CXX_20 ON)
    set(GLM_ENABLE_LANG_EXTENSIONS ON)
    gpu_fetch(glm g-truc/glm 1.0.3)
endif()
if(TARGET glm::glm)
    target_link_libraries(gpu PUBLIC glm::glm)
else()
    target_link_libraries(gpu PUBLIC glm)
endif()

if(GPU_API_BACKEND_METAL)
    target_sources(gpu PRIVATE sources/impl/metal/gpu.mm)
    set_target_properties(gpu PROPERTIES
        OBJCXX_STANDARD 23
        OBJCXX_STANDARD_REQUIRED YES
        OBJCXX_EXTENSIONS OFF
    )
    target_compile_definitions(gpu
        PUBLIC GPU_API_BACKEND_METAL GPU_API_METAL_SUPPORT
        PRIVATE SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS
    )

    if(NOT TARGET spirv-cross-msl)
        set(SPIRV_CROSS_STATIC ON)
        set(SPIRV_CROSS_SHARED OFF)
        set(SPIRV_CROSS_CLI OFF)
        set(SPIRV_CROSS_EXCEPTIONS_TO_ASSERTIONS ON)
        set(SPIRV_CROSS_ENABLE_GLSL ON)
        set(SPIRV_CROSS_ENABLE_MSL ON)
        foreach(component TESTS HLSL CPP REFLECT C_API UTIL)
            set(SPIRV_CROSS_ENABLE_${component} OFF)
        endforeach()
        set(SPIRV_CROSS_SKIP_INSTALL ON)
        gpu_fetch(spirv-cross KhronosGroup/SPIRV-Cross vulkan-sdk-1.4.341.0)
    endif()

    FetchContent_Declare(metal-cpp
        GIT_REPOSITORY https://github.com/bkaradzic/metal-cpp.git
        GIT_TAG c9727bc
    )
    FetchContent_MakeAvailable(metal-cpp)
    target_include_directories(gpu PRIVATE "${metal-cpp_SOURCE_DIR}")
    target_link_libraries(gpu PRIVATE spirv-cross-msl
        "-framework Metal" "-framework QuartzCore"
        "-framework Foundation" "-framework Cocoa"
    )
else()
    target_sources(gpu PRIVATE
        sources/impl/vulkan/gpu.cxx
        sources/impl/vulkan/vk_fmt.hxx
        sources/impl/vulkan/vma_impl.cxx
    )
    if(NOT TARGET VulkanMemoryAllocator AND NOT TARGET GPUOpen::VulkanMemoryAllocator)
        gpu_fetch(VulkanMemoryAllocator GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator 1d8f600)
    endif()
    if(TARGET GPUOpen::VulkanMemoryAllocator)
        target_link_libraries(gpu PRIVATE GPUOpen::VulkanMemoryAllocator)
    else()
        target_link_libraries(gpu PRIVATE VulkanMemoryAllocator)
    endif()
    if(NOT TARGET volk::volk AND NOT TARGET volk)
        gpu_fetch(volk zeux/volk 1.4.350)
    endif()
    if(TARGET volk::volk)
        target_link_libraries(gpu PRIVATE volk::volk)
    else()
        target_link_libraries(gpu PRIVATE volk)
    endif()
    target_compile_definitions(gpu PRIVATE VK_NO_PROTOTYPES GLFW_INCLUDE_VULKAN)
    target_link_libraries(gpu PRIVATE Vulkan::Vulkan)
endif()

# Build examples/<name>.cxx with: cmake --build build --target <name>
option(GPU_BUILD_EXAMPLES "Make individual GPU example targets available" ${PROJECT_IS_TOP_LEVEL})
if(GPU_BUILD_EXAMPLES)
    file(GLOB gpu_examples CONFIGURE_DEPENDS LIST_DIRECTORIES false
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.cxx"
    )
    file(GLOB gpu_example_shaders CONFIGURE_DEPENDS LIST_DIRECTORIES false
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/*.slang"
    )
    if(gpu_example_shaders)
        find_program(GPU_SLANGC NAMES slangc HINTS "$ENV{VULKAN_SDK}/bin")
        if(NOT GPU_SLANGC)
            # Only examples with shaders need slangc on the build-time PATH.
            set(GPU_SLANGC slangc)
        endif()
    endif()

    foreach(source IN LISTS gpu_examples)
        get_filename_component(example "${source}" NAME_WLE)
        add_executable("${example}" EXCLUDE_FROM_ALL "${source}")
        target_link_libraries("${example}" PRIVATE gpu::gpu)

        set(shader "${CMAKE_CURRENT_SOURCE_DIR}/examples/${example}.slang")
        if(shader IN_LIST gpu_example_shaders)
            set(spirv "${CMAKE_BINARY_DIR}/${example}.spv")
            add_custom_command(
                OUTPUT "${spirv}"
                COMMAND "${GPU_SLANGC}" "${shader}" -target spirv -o "${spirv}"
                DEPENDS "${shader}"
                COMMENT "Compiling ${example}.slang to ${example}.spv"
                VERBATIM
            )
            add_custom_target("${example}_shader" DEPENDS "${spirv}")
            add_dependencies("${example}" "${example}_shader")
        endif()
    endforeach()
endif()
