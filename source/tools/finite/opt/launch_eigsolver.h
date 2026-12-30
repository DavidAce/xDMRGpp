#pragma once

#include "math/eig/enums.h"
#include "report.h"
#include "tensors/TensorsFinite.h"
#include "tools/finite/opt_meta.h"
#include "tools/finite/opt_mps.h"
#include <algorithm>
#include <vector>

namespace tools::finite::opt::internal {

    inline Eigen::Index get_grit_valid_ncv(Eigen::Index size, Eigen::Index nev, Eigen::Index ncv, Eigen::Index &block_size) {
        if(size < 1) throw except::runtime_error("GRIT eigensolver got empty operator");
        nev        = std::clamp<Eigen::Index>(nev, 1, size);
        block_size = std::clamp<Eigen::Index>(block_size, 1, size);
        if(ncv <= 0) ncv = std::max<Eigen::Index>(8, 2 * nev);
        ncv        = std::clamp<Eigen::Index>(std::max({ncv, nev, block_size}), 1, size);

        if(ncv % block_size == 0) return ncv;

        auto ncv_floor = ncv - ncv % block_size;
        if(ncv_floor >= nev and ncv_floor >= block_size) return ncv_floor;

        auto ncv_ceil = ((std::max(nev, block_size) + block_size - 1) / block_size) * block_size;
        if(ncv_ceil <= size) return ncv_ceil;

        block_size = 1;
        return std::clamp<Eigen::Index>(std::max(ncv, nev), 1, size);
    }

    template<typename CalcType, typename Scalar>
    void launch_grit_energy(const TensorsFinite<Scalar> &tensors, const opt_mps<Scalar> &initial_mps, const OptMeta &meta,
                            std::vector<opt_mps<Scalar>> &results);

    template<typename CalcType, typename Scalar>
    bool launch_eigsolver_folded_spectrum(eig::Lib lib, const TensorsFinite<Scalar> &tensors, const opt_mps<Scalar> &initial_mps,
                                           const OptMeta &meta, reports::eigs_log<Scalar> &elog, std::vector<opt_mps<Scalar>> &results);

    template<typename CalcType, typename Scalar>
    bool launch_eigsolver_generalized_shift_invert(eig::Lib lib, const TensorsFinite<Scalar> &tensors, const opt_mps<Scalar> &initial_mps,
                                                   const OptMeta &meta, reports::eigs_log<Scalar> &elog, std::vector<opt_mps<Scalar>> &results);

}
