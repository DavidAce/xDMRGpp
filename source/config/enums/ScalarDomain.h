#pragma once

#include "config/enum_utils.h"

/*! Scalar kind for algorithm tensors and local calculations at the build's nominal precision */
enum class ScalarDomain {
    REAL, /*!< Real scalars */
    CPLX  /*!< Complex scalars */
};

template<> std::string_view enum2sv(ScalarDomain item) noexcept;
template<> ScalarDomain       sv2enum<ScalarDomain>(std::string_view item);
