# GPU API

A GPU API that dispatches between Vulkan 1.4 or Metal 4.

## CMake Options

- `GPU_API_BACKEND_METAL`: set `ON` to use Metal as backend, `OFF` to use Vulkan

## Run example

An example named `foo` can be run by:

```
$ cmake --build build --target foo
```

This will build `examples/foo.cxx` and `examples/foo.slang`, the result SPIR-V from the Slang file will be located at `build/foo.spv`.

