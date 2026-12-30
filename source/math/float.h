#pragma once

#include "general/sfinae.h"
#include "math/precision.h"
#include <cassert>
#include <charconv>
#include <complex>
#include <concepts>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>

// This header defines the floating point types used throughout this program

using fp32 = float;
using fp64 = double;
using cx32 = std::complex<fp32>;
using cx64 = std::complex<fp64>;
using fp80 = long double;
using cx80 = std::complex<fp80>;
#if defined(DMRG_HAS_FLOAT128)
    #include <stdfloat>
using fp128 = std::float128_t;
using cx128 = std::complex<fp128>;
#endif

using Real   = DMRG_NOMINAL_REAL;
using Cplx   = DMRG_NOMINAL_CPLX;
using RealHi = DMRG_HIGHEST_REAL;
using CplxHi = DMRG_HIGHEST_CPLX;

template<typename Scalar>
using HigherPrecision = std::conditional_t<sfinae::is_std_complex_v<Scalar>, CplxHi, RealHi>;

static_assert(std::same_as<HigherPrecision<fp32>, RealHi> && std::same_as<HigherPrecision<cx32>, CplxHi>);
static_assert(std::same_as<HigherPrecision<fp64>, RealHi> && std::same_as<HigherPrecision<cx64>, CplxHi>);
static_assert(std::same_as<HigherPrecision<fp80>, RealHi> && std::same_as<HigherPrecision<cx80>, CplxHi>);
#if defined(DMRG_HAS_FLOAT128)
static_assert(std::same_as<HigherPrecision<fp128>, RealHi> && std::same_as<HigherPrecision<cx128>, CplxHi>);
#endif
static_assert(std::same_as<HigherPrecision<Real>, RealHi>);
static_assert(std::same_as<HigherPrecision<Cplx>, CplxHi>);
static_assert(std::same_as<HigherPrecision<RealHi>, RealHi>);
static_assert(std::same_as<HigherPrecision<CplxHi>, CplxHi>);

namespace sfinae {
    template<typename T>
    using Real = decltype(std::real(std::declval<std::remove_cvref_t<T>>()));

    template<typename T>
    concept is_native_float = std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, long double>;

    template<typename T>
    concept is_extended_float = std::is_floating_point_v<T> && !is_native_float<T>;

    template<typename T>
    concept is_single_prec_v = std::same_as<Real<T>, fp32>;

    template<typename T>
    concept is_double_prec_v = std::same_as<Real<T>, fp64>;

    template<typename T>
    concept is_long_double_prec_v = std::same_as<Real<T>, long double>;

#if defined(DMRG_HAS_FLOAT128)
    template<typename T>
    concept is_fp128_v = std::same_as<std::remove_cvref_t<T>, fp128>;
    template<typename T>
    concept is_cx128_v = std::same_as<std::remove_cvref_t<T>, cx128>;
#else
    template<typename T>
    concept is_fp128_v = false;
    template<typename T>
    concept is_cx128_v = false;
#endif

    template<typename T>
    concept is_quadruple_prec_v = is_fp128_v<T> || is_cx128_v<T>;
}

template<typename Lhs, typename Rhs>
bool cmp_t(Lhs lhs, Rhs rhs) {
    using Common = std::common_type_t<sfinae::Real<Lhs>, sfinae::Real<Rhs>>;
    return static_cast<Common>(std::real(lhs)) == static_cast<Common>(std::real(rhs)) &&
           static_cast<Common>(std::imag(lhs)) == static_cast<Common>(std::imag(rhs));
}

// Wrapper around the float128 type

template<typename Scalar>
struct f128_base {
    protected:
    Scalar val = static_cast<Scalar>(0.0);

    public:
    virtual ~f128_base() = default;
    using format_type    = double;
    using value_type     = Scalar;
    f128_base()          = default;
    template<typename T>
    requires std::constructible_from<Scalar, T>
    f128_base(const T &v) : val(static_cast<Scalar>(v)) {}
    operator Scalar() const { return val; }
    // operator double() const { return static_cast<double>(val); }
    [[nodiscard]] Scalar value() const { return val; }
    template<typename T>
    bool operator==(const T &v) const {
        static_assert(std::is_arithmetic_v<T> or std::is_same_v<T, Scalar>);
        if constexpr(std::is_same_v<T, f128_base>)
            return val == v.val;
        else
            return val == v;
    }
    template<typename T>
    f128_base<T> operator=(T v) {
        val = v;
        return val;
    }

    template<typename T>
    f128_base<T> operator*(const T &v) const {
        return val * v;
    }
    template<typename T>
    f128_base<T> operator/(const T &v) const {
        return val / v;
    }
    template<typename T>
    f128_base<T> operator+(const T &v) const {
        return val + v;
    }
    template<typename T>
    f128_base<T> operator-(const T &v) const {
        return val - v;
    }
    [[nodiscard]] virtual std::string string(int prec = 36, size_t width = 0, char pres = 'f', std::string_view align = "",
                                             std::string_view sign = "") const = 0;
};

#if defined(DMRG_HAS_FLOAT128)
struct f128_t : f128_base<fp128> {
    using f128_base::f128_base;
    f128_t(const char *c) : f128_t(std::string_view(c)) {}
    template<size_t N>
    f128_t(const char (&c)[N]) : f128_t(std::string_view(c, N - 1)) {}
    f128_t(std::string_view s) {
        auto [ptr, ec] = std::from_chars(s.data(), s.data() + s.size(), val);
        if(ec == std::errc::invalid_argument) throw std::runtime_error("f128_t(std::string_view s): invalid_argument");
        if(ec == std::errc::result_out_of_range) throw std::runtime_error("f128_t(std::string_view s): result_out_of_range");
    }
    [[nodiscard]] std::string string(int prec = 36, size_t width = 0, char pres = 'f', std::string_view align = "", std::string_view sign = "") const final {
        auto chfmt = std::chars_format::fixed;
        if(pres == 'f')
            chfmt = std::chars_format::fixed;
        else if(pres == 'e')
            chfmt = std::chars_format::scientific;
        else if(pres == 'g')
            chfmt = std::chars_format::general;
        else if(pres == 'h')
            chfmt = std::chars_format::hex;

        constexpr auto bufsize      = std::numeric_limits<fp128>::max_digits10 + 10;
        char           buf[bufsize] = {0};

        auto result = std::to_chars(buf, buf + bufsize, val, chfmt, prec);
        if(result.ec != std::errc()) throw std::runtime_error(std::make_error_code(result.ec).message());

        auto        length = strnlen(buf, bufsize);
        std::string sgn    = (buf[0] != '-' and sign == "+") ? "+" : "";
        if(sgn == "+") { length++; }
        width = std::max(length, width);
        std::string str;
        str.resize(width);
        assert(std::cmp_less(width - length, std::numeric_limits<int>::max()));
        assert(std::cmp_less(length, std::numeric_limits<int>::max()));
        int padLen = static_cast<int>(width - length); // Calc Padding length
        if(padLen < 0) padLen = 0;                     // Avoid negative length
        size_t padLen_ul = static_cast<size_t>(padLen);
        if(padLen == 0) {
            std::snprintf(str.data(), str.size() + 1, "%s%s", sgn.c_str(), buf); // No Padding
        } else if(align.find('<') != std::string_view::npos or align.find('-') != std::string_view::npos) {
            // Pad on right side
            std::string padding(padLen_ul, ' ');
            std::snprintf(str.data(), str.size() + 1, "%s%s%*.*s", sgn.c_str(), buf, padLen, padLen, padding.c_str()); // RIGHT Padding

        } else {
            // pad on the left side
            std::string padding(padLen_ul, ' ');
            std::snprintf(str.data(), str.size() + 1, "%*.*s%s%s", padLen, padLen, padding.c_str(), sgn.c_str(), buf); // LEFT Padding
        }
        return str;
    }
};

struct c128_t : std::complex<f128_t> {
    using complex<f128_t>::complex;
    template<typename T>
    c128_t(const T &v) {
        this->real() = std::real(v);
        this->imag() = std::imag(v);
    }
};

#else
// Preserve the existing long double serialization when binary128 is disabled.
struct f128_t : f128_base<long double> {
    using f128_base::f128_base;
    f128_t(std::string_view s) { val = strtold(s.data(), nullptr); }
    f128_t(const char *c) : f128_t(std::string_view(c)) {}
    [[nodiscard]] std::string string(int prec = 36, size_t width = 0, char pres = 'f', std::string_view align = "", std::string_view sign = "") const final {
        char fstr[16];
        std::snprintf(fstr, sizeof fstr, "%%%s%s%d.%dL%c", align == "<" ? "-" : align.data(), sign.data(), static_cast<int>(width), prec, pres);
        auto size = std::snprintf(nullptr, 0ul, fstr, val);
        if(size < 0) throw std::runtime_error("f128_t.string(): snprintf() returned size < 0");
        std::string buf;
        buf.resize(static_cast<size_t>(size));
        std::snprintf(buf.data(), buf.size() + 1ul, fstr, val);
        return buf;
    }
};
struct c128_t : std::complex<f128_t> {
    using complex<f128_t>::complex;
    template<typename T>
    c128_t(const T &v) {
        this->real() = std::real(v);
        this->imag() = std::imag(v);
    }
};
#endif
