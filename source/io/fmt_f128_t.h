#pragma once
#include "math/float.h"
#include <fmt/core.h>

#if defined(DMRG_HAS_FLOAT128)
template<typename Char>
struct fmt::formatter<f128_t, Char> : fmt::formatter<f128_t::format_type, Char> {
    protected:
    typedef fmt::formatter<f128_t::format_type, Char> base;
    fmt::detail::dynamic_format_specs<Char>           specs_;

    public:
    // Parses format specifiers stopping either at the end of the range or at the
    // terminating '}'.
    template<typename ParseContext>
    FMT_CONSTEXPR auto parse(ParseContext &ctx) -> const Char * {
        // std::printf("parse\n");
        auto type = detail::type_constant<double, Char>::value;
        auto end  = detail::parse_format_specs(ctx.begin(), ctx.end(), specs_, ctx, type);
        return end;
    }
    auto format(f128_t num, format_context &ctx) const -> decltype(ctx.out()) {
        // Precision is the number of digits, and width is the total number of chars in the string.
        // std::printf("format\n");
        char prsnt = 'g';

        if(specs_.type() == fmt::presentation_type::exp) { prsnt = 'e'; }
        if(specs_.type() == fmt::presentation_type::fixed) { prsnt = 'f'; }
        if(specs_.type() == fmt::presentation_type::general) { prsnt = 'g'; }
        size_t width = specs_.width < 0 ? size_t{0} : static_cast<size_t>(specs_.width);
        return fmt::format_to(
            ctx.out(), "{}",
            num.string(specs_.precision, width, prsnt, specs_.align() == fmt::align::left ? "<" : ">", specs_.sign() == fmt::sign::plus ? "+" : ""));
    }
};

#else
template<typename Char>
struct fmt::formatter<f128_t, Char> : fmt::formatter<long double, Char> {
    template<typename FormatContext>
    auto format(const f128_t &num, FormatContext &ctx) const {
        return fmt::formatter<long double, Char>::format(num.value(), ctx);
    }
};
#endif
