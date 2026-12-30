#pragma once

#include <assert.h>
#include <concepts>
#include <cstdlib>
#include <format>
#include <iostream>
#include <source_location>

#include <gpu/basics.hxx>

namespace gpu {

#define ASSERT(PREDICATE) assert_impl_(PREDICATE, StringView(#PREDICATE, sizeof(#PREDICATE)))

void assert_impl_(
    bool predicate,
    gpu::StringView predicate_stringified,
    std::source_location srcloc = std::source_location::current());

[[gnu::noreturn]]
void todo(std::source_location = std::source_location::current());

[[gnu::noreturn]]
void todo_function(std::source_location = std::source_location::current());

/// `multiple == 0`, returns `x` back.
template <std::unsigned_integral T>
static inline constexpr T round_up(T x, T multiple) {
    if (multiple == 0)
        return x;
    T remainder = x % multiple;
    if (remainder == 0)
        return x;
    return x + multiple - remainder;
}

/// Includes zero.
/// Excludes negative.
template <std::integral T>
static inline constexpr bool is_power_of_two(T x) {
    if (x < 0)
        return false;
    return (x & (x - 1)) == 0;
}

template <std::totally_ordered T>
static inline constexpr T max(T x, T y) {
    return (x > y) ? x : y;
}

template <std::totally_ordered T>
static inline constexpr T min(T x, T y) {
    return (x < y) ? x : y;
}

namespace alloc {

template <typename T>
static inline T* alloc(size_t count = 1) {
    if (alignof(T) <= alignof(void*)) {
        void* result = ::std::malloc(count * sizeof(T));
        assert(result != nullptr);
        return (T*)result;
    } else {
        void* result = ::std::aligned_alloc(alignof(T), count * sizeof(T));
        assert(result != nullptr);
        return (T*)result;
    }
}

template <typename T>
static inline T* alloc_new() {
    auto* object = alloc<T>();
    new (object) T {};
    return object;
}

/// Because libc doesn't have `aligned_calloc`, this function requires align <= 8 types.
template <typename T>
    requires(alignof(T) <= alignof(void*))
static inline T* alloc_zeroed(size_t count = 1) {
    void* result = ::std::calloc(count, sizeof(T));
    assert(result != nullptr);
    return (T*)result;
}

/// Because libc doesn't have `aligned_realloc`, this function requires align <= 8 types.
template <typename T>
    requires(alignof(T) <= alignof(void*))
static inline T* realloc(T* buffer, size_t count = 1) {
    size_t align = alignof(T);
    size_t item_size = sizeof(T);
    size_t total_size = count * round_up<size_t>(item_size, align);
    void* result = ::std::realloc(buffer, total_size);
    assert(result != nullptr);
    return (T*)result;
}

template <typename T>
static inline void dealloc(T* buffer) {
    return ::std::free((void*)buffer);
}

template <typename T>
static inline void dealloc_delete(T* object) {
    if (object != nullptr)
        object->~T();
    dealloc(object);
}

template <typename T>
static inline gpu::Span<T> alloc_span(size_t count) {
    T* ptr = alloc<T>(count);
    return gpu::Span(ptr, count);
}

/// Because libc doesn't have `aligned_calloc`, this function requires align <= 8 types.
template <typename T>
    requires(alignof(T) <= alignof(void*))
static inline gpu::Span<T> alloc_zeroed_span(size_t count) {
    T* ptr = alloc_zeroed<T>(count);
    return gpu::Span(ptr, count);
}

/// Because libc doesn't have `aligned_realloc`, this function requires align <= 8 types.
template <typename T>
    requires(alignof(T) <= alignof(void*))
static inline gpu::Span<T> realloc_span(gpu::Span<T> buffer, size_t count) {
    T* ptr = realloc<T>(buffer.items(), count);
    return gpu::Span(ptr, count);
}

} // namespace alloc

template <typename T>
concept FormattableType = requires { typename std::formatter<std::remove_cvref_t<T>, char>; };

template <FormattableType... Args>
void print_to(std::ostream& out, std::format_string<Args...> fmt, Args&&... xs) {
    out << std::format(fmt, std::forward<Args>(xs)...);
}

template <FormattableType... Args>
void println_to(std::ostream& out, std::format_string<Args...> fmt, Args&&... xs) {
    out << std::format(fmt, std::forward<Args>(xs)...) << '\n';
}

template <FormattableType... Args>
void print_to(std::fstream& out, std::format_string<Args...> fmt, Args&&... xs) {
    out << std::format(fmt, std::forward<Args>(xs)...);
}

template <FormattableType... Args>
void println_to(std::fstream& out, std::format_string<Args...> fmt, Args&&... xs) {
    out << std::format(fmt, std::forward<Args>(xs)...) << '\n';
}

template <FormattableType... Args>
void print(std::format_string<Args...> fmt, Args&&... xs) {
    print_to(std::cout, fmt, std::forward<Args>(xs)...);
}

template <FormattableType... Args>
void println(std::format_string<Args...> fmt, Args&&... xs) {
    println_to(std::cout, fmt, std::forward<Args>(xs)...);
}

template <FormattableType... Args>
void eprint(std::format_string<Args...> fmt, Args&&... xs) {
    print_to(std::cerr, fmt, std::forward<Args>(xs)...);
}

template <FormattableType... Args>
void eprintln(std::format_string<Args...> fmt, Args&&... xs) {
    println_to(std::cerr, fmt, std::forward<Args>(xs)...);
}

}; // namespace gpu
