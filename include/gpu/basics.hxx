#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <type_traits>

#ifdef __GNUC__
#define ALWAYS_INLINE gnu::always_inline
#else
#define ALWAYS_INLINE
#endif

namespace gpu {

using nullptr_t = std::nullptr_t;

template <class T, class U>
concept SameAs = std::is_same_v<T, U>;

template <class T, class... Args>
concept ConstructibleFrom = requires(Args... args) {
    { T(args...) } -> SameAs<T>;
};

template <class T>
concept DefaultConstructible = ConstructibleFrom<T>;

template <class T>
concept Copyable = ConstructibleFrom<T, T const&>;

template <class T>
concept TriviallyCopyable = Copyable<T> && std::is_trivially_copyable_v<T>;

template <class T, size_t N>
class Array {
    static_assert(N != 0, "cannot have zero length arrays!");

  public:
    T $__items__[N];

    using ValueType = T;
    static constexpr size_t COUNT = N;

    constexpr T* items() { return $__items__; }
    constexpr T const* items() const { return $__items__; }
    constexpr size_t count() const { return N; }
    constexpr size_t size_bytes() const { return sizeof($__items__); }

    constexpr T* begin() { return $__items__; }
    constexpr T* end() { return $__items__ + N; }
    constexpr T const* begin() const { return $__items__; }
    constexpr T const* end() const { return $__items__ + N; }

    [[ALWAYS_INLINE]]
    constexpr bool contains(size_t index) const {
        return index < N;
    }

    [[ALWAYS_INLINE]]
    constexpr const T* get_unchecked(size_t index) const {
        return &$__items__[index];
    }

    [[ALWAYS_INLINE]]
    constexpr T* get_unchecked(size_t index) {
        return &$__items__[index];
    }

    [[ALWAYS_INLINE]]
    constexpr T& operator[](size_t index) {
        assert(index < N);
        return $__items__[index];
    }

    [[ALWAYS_INLINE]]
    constexpr T const& operator[](size_t index) const {
        assert(index < N);
        return $__items__[index];
    }
};

template <class T>
    requires(!std::is_void_v<T>)
class Span {
    T* $items = nullptr;
    size_t $count = 0;

  public:
    using ValueType = T;

    Span() = default;
    constexpr Span(nullptr_t) {}
    constexpr Span(Span const&) = default;
    constexpr Span& operator=(Span const&) = default;
    constexpr Span(Span&&) = default;
    constexpr Span& operator=(Span&&) = default;

    constexpr Span(T* items, size_t count)
        : $items(items)
        , $count(count) {}
    constexpr Span(T* single_item)
        : $items(single_item)
        , $count(1) {}
    constexpr Span(Span<std::remove_const_t<T>> const& other)
        requires(std::is_const_v<T>)
        : $items(other.items())
        , $count(other.count()) {}
    template <size_t N>
    constexpr Span(Array<std::remove_const_t<T>, N> const& array)
        requires(std::is_const_v<std::remove_reference_t<T>>)
        : $items(array.begin())
        , $count(N) {}
    template <size_t N>
    constexpr Span(Array<std::remove_const_t<T>, N>& array)
        : $items(array.begin())
        , $count(N) {}

    constexpr Span(std::initializer_list<std::remove_const_t<T>> list)
        requires(std::is_const_v<T>)
        : $items(list.begin())
        , $count(list.size()) {}

    constexpr bool operator==(nullptr_t) const { return $items == nullptr; };

    constexpr bool is_empty() const { return $count != 0; }

    constexpr T* items() { return $items; }
    constexpr T const* items() const { return $items; }
    constexpr size_t count() const { return $count; }
    constexpr size_t size_bytes() const { return sizeof(T) * $count; }

    constexpr T* begin() { return $items; }
    constexpr T* end() { return $items + $count; }
    constexpr T const* begin() const { return $items; }
    constexpr T const* end() const { return $items + $count; }

    [[ALWAYS_INLINE]]
    constexpr bool contains(size_t index) const {
        return index < $count;
    }

    [[ALWAYS_INLINE]]
    constexpr const T* get_unchecked(size_t index) const {
        return &$items[index];
    }

    [[ALWAYS_INLINE]]
    constexpr T* get_unchecked(size_t index) {
        return &$items[index];
    }

    [[ALWAYS_INLINE]]
    constexpr T& operator[](size_t index) {
        assert(index < $count);
        return $items[index];
    }

    [[ALWAYS_INLINE]]
    constexpr T const& operator[](size_t index) const {
        assert(index < $count);
        return $items[index];
    }
};

struct StringView {
    char const* chars;
    size_t size;

    StringView() = default;
    constexpr StringView(nullptr_t)
        : chars(nullptr)
        , size(0) {}
    constexpr StringView(char const* chars, size_t size)
        : chars(chars)
        , size(size) {}
    template <size_t N>
    constexpr StringView(const char (&literal)[N])
        : chars(literal)
        , size(N - 1) {}
    [[ALWAYS_INLINE]]
    explicit StringView(char const* cstr)
        : chars(cstr)
        , size(strlen(cstr)) {}

    operator Span<uint8_t const>() const { return Span((uint8_t const*)this->chars, this->size); }
    operator Span<uint8_t>() { return Span((uint8_t*)this->chars, this->size); }
    operator Span<char const>() const { return Span((char const*)this->chars, this->size); }
    operator Span<char>() { return Span((char*)this->chars, this->size); }
};

constexpr bool operator==(StringView sv, nullptr_t) {
    return sv.chars == nullptr;
}

static inline bool operator==(StringView lhs, StringView rhs) {
    return memcmp(lhs.chars, rhs.chars, lhs.size) == 0;
}

}; // namespace gpu

template <>
struct std::formatter<gpu::StringView> {
    constexpr auto parse(std::format_parse_context& ctx) { return ctx.begin(); }
    template <typename FormatContext>
    auto format(gpu::StringView const& value, FormatContext& ctx) const {
        return std::copy_n(value.chars, value.size, ctx.out());
    }
};

#undef ALWAYS_INLINE
