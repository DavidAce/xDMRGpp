#pragma once

#include "debug/exceptions.h"
#include "general/sfinae.h"
#include "math/float.h"
#include "math/tenx.h"
#include "qm/gate.h"
#include <unsupported/Eigen/MatrixFunctions>

template<typename scalar_t, typename alpha_t>
requires tenx::sfinae::is_std_complex_v<scalar_t>
Eigen::Tensor<scalar_t, 2> qm::Gate::exp_internal(const Eigen::Tensor<scalar_t, 2> &op_, alpha_t alpha) const {
    const auto op_map = tenx::MatrixMap(op_);
    // Even a small off-diagonal coupling can matter at long evolution times.
    if(tenx::isDiagonal(op_, 0)) {
        const auto diag = op_map.diagonal().unaryExpr([alpha](const scalar_t &h) -> scalar_t {
            const auto exponent = static_cast<CplxHi>(alpha) * static_cast<CplxHi>(h);
            return static_cast<scalar_t>(qm::exp_diagonal_entry(exponent));
        });
        return tenx::TensorMap(diag.asDiagonal().toDenseMatrix());
    }

    if constexpr(sfinae::is_quadruple_prec_v<scalar_t>) {
        throw except::runtime_error("Non-diagonal matrix exponential is unavailable for type {}", sfinae::type_name<scalar_t>());
    } else {
        return tenx::TensorMap((static_cast<scalar_t>(alpha) * op_map).exp().eval());
    }
}
