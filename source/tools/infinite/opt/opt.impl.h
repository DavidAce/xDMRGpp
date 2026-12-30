#pragma once
#include "../opt.h"
#include "debug/exceptions.h"
#include "config/settings.h"
#include "math/eig.h"
#include "math/eig/matvec/matvec_mpo.h"
#include "math/tenx.h"
#include "tensors/edges/EdgesInfinite.h"
#include "tensors/model/ModelInfinite.h"
#include "tensors/site/mpo/MpoSite.h"
#include "tensors/site/mps/MpsSite.h"
#include "tensors/state/StateInfinite.h"
#include "tensors/TensorsInfinite.h"
#include "tid/tid.h"
#include "tools/common/log.h"
#include <algorithm>
#include <grit/grit.h>
#include <limits>

using namespace tools::infinite::opt;

template<typename Scalar>
Eigen::Tensor<Scalar, 3> tools::infinite::opt::find_ground_state(const TensorsInfinite<Scalar> &tensors, std::string_view ritzstring) {
    tools::log->trace("Starting ground state optimization");
    auto t_opt = tid::tic_scope("opt");
    auto        shape_mps = tensors.state->dimensions();
    const auto &mpo       = tensors.model->get_2site_mpo_AB();
    const auto &env       = tensors.edges->get_env_ene_block();

    if(settings::solvers::eig::eigslib == EigsLibrary::GRIT) {
        using R = sfinae::Real<Scalar>;
        using GritSolver = grit::standard::gdplusk<Scalar>;
        MatVecMPO<Scalar> matrix(env.L, env.R, mpo);
        auto op = grit::matvec<Scalar>(
            matrix.get_size(), [&matrix](const Eigen::Ref<const typename grit::Matvec<Scalar>::MatrixType> &X) { return matrix.MultAX(X); });

        GritSolver solver(op);
        const auto &initial = tensors.state->get_2site_mps();
        solver.set_initial_guess(Eigen::Map<const typename grit::Matvec<Scalar>::MatrixType>(initial.data(), initial.size(), 1));
        solver.config.nev        = 1;
        solver.config.block_size = 1;
        solver.config.ncv        = std::min<Eigen::Index>(matrix.get_size(), std::max(8, settings::solvers::eig::ncv_min));
        solver.config.abstol     = std::max(static_cast<R>(settings::solvers::eig::abstol_min), std::numeric_limits<R>::epsilon());
        solver.config.max_iters  = settings::solvers::eig::iter_max;
        if(ritzstring == "SR" or ritzstring == "SA") solver.config.ritz = grit::Ritz::SR;
        else if(ritzstring == "LR" or ritzstring == "LA") solver.config.ritz = grit::Ritz::LR;
        else if(ritzstring == "SM") solver.config.ritz = grit::Ritz::SM;
        else if(ritzstring == "LM") solver.config.ritz = grit::Ritz::LM;
        else throw except::logic_error("iDMRG with GRIT does not support Ritz {}", ritzstring);

        solver.run();
        auto result = solver.get_result();
        if(result.eigVecs().cols() == 0) throw except::runtime_error("iDMRG with GRIT returned no eigenvectors");
        return Eigen::TensorMap<const Eigen::Tensor<Scalar, 3>>(result.eigVecs().data(), shape_mps);
    }

    if constexpr(sfinae::is_single_prec_v<Scalar> or sfinae::is_double_prec_v<Scalar>) {
        eig::Ritz ritz = eig::stringToRitz(ritzstring);
        MatVecMPO<Cplx> matrix(tenx::asScalarType<Cplx>(env.L), tenx::asScalarType<Cplx>(env.R), tenx::asScalarType<Cplx>(mpo));
        eig::solver     solver;
        solver.config.maxNev  = 1;
        solver.config.maxNcv  = settings::solvers::eig::ncv_min;
        solver.config.tol     = settings::solvers::eig::abstol_min;
        solver.config.maxIter = 10000;
        solver.eigs(matrix, -1, -1, ritz, eig::Form::SYMM, eig::Side::R, cx64{1.0, 0.0}, eig::Shinv::OFF, eig::Vecs::ON);
        return tenx::asScalarType<Scalar>(eig::view::get_eigvec<Cplx>(solver.result, shape_mps));
    } else {
        throw except::runtime_error("iDMRG requires GRIT at extended precision");
    }
}

//============================================================================//
// Do unitary evolution on an MPS
//============================================================================//
template<typename Scalar>
Eigen::Tensor<Scalar, 3> tools::infinite::opt::time_evolve_state(const StateInfinite<Scalar> &state, const Eigen::Tensor<Scalar, 2> &U)
/*!
@verbatim
  1--[ mps ]--2
        |
        0
                         1--[ mps ]--2
        0         --->         |
        |                      0
      [ U ]
        |
        1
@endverbatim
*/
{
    return U.contract(state.get_2site_mps(), tenx::idx({0}, {0}));
}
