function(check_std_float128_t)
    include(CheckCXXSourceCompiles)
    set(CMAKE_CXX_STANDARD 23)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE EXECUTABLE)
    check_cxx_source_compiles([=[
        #include <stdfloat>
        #include <cmath>
        #include <complex>
        int main(int argc, char **) {
            using Real = std::float128_t;
            static_assert(sizeof(Real) == 16);
            volatile Real x = static_cast<Real>(argc);
            auto y = std::sin(x);
            auto z = std::exp(std::complex<Real>{x, y});
            return z.real() == y;
        }
    ]=] DMRG_STDFLOAT128_WORKS)
    if(DMRG_HIGHEST_PRECISION EQUAL 128 AND NOT DMRG_STDFLOAT128_WORKS)
        message(FATAL_ERROR "Precision 128 requires C++23 std::float128_t and linkable std::sin and complex std::exp")
    endif()
endfunction()
