#pragma once
#include "math/tenx.h"
// -- (textra first)

#include "config/enums/OptAlgo.h"
#include "config/enums/OptRitz.h"
#include "config/settings.h"
#include "general/iter.h"
#include "math/cast.h"
#include "math/eig.h"
#include "math/eig/enums.h"
#include "math/eig/matvec/matvec_dense.h"
#include "math/eig/matvec/matvec_mpo.h"
#include "math/eig/matvec/matvec_mpos.h"
#include "math/linalg.h"
#include "math/num.h"
#include "tensors/edges/EdgesFinite.h"
#include "tensors/model/ModelFinite.h"
#include "tensors/state/StateFinite.h"
#include "tensors/TensorsFinite.h"
#include "tid/tid.h"
#include "tools/common/contraction/matrix_vector_product.h"
#include "tools/common/log.h"
#include "tools/finite/measure/hamiltonian.h"
#include "tools/finite/opt/launch_eigsolver.h"
#include "tools/finite/opt/opt-internal.h"
#include "tools/finite/opt/report.h"
#include "tools/finite/opt_meta.h"
#include "tools/finite/opt_mps.h"
//
#include <Eigen/QR>
#include <general/sfinae.h>
#include <grit/grit.h>
#include <limits>
#include <primme/primme.h>

namespace tools::finite::opt::internal::subspace {
    template<typename Scalar>
    void preconditioner_jacobi(void *x, int *ldx, void *y, int *ldy, int *blockSize, primme_params *primme, int *ierr) {
        if(x == nullptr) return;
        if(y == nullptr) return;
        if(primme == nullptr) return;
        const auto H_ptr      = static_cast<MatVecMPOS<Scalar> *>(primme->matrix);
        H_ptr->preconditioner = eig::Preconditioner::JACOBI;
        H_ptr->MultPc(x, ldx, y, ldy, blockSize, primme, ierr);
    }
}

using namespace tools::finite::opt;
using namespace tools::finite::opt::internal;

inline std::vector<int> subspace::generate_nev_list(int rows) {
    std::vector<int> nev_list = {4, 8};
    if(32 < rows and rows <= 64) nev_list = {16, 32};
    if(64 < rows and rows <= 128) nev_list = {32, 64};
    if(128 < rows and rows <= 512) nev_list = {64, 256};
    if(512 < rows and rows <= 1024) nev_list = {64, 256, 512};
    if(1024 < rows and rows <= 2048) nev_list = {16, 256, 512};
    if(2048 < rows and rows <= 3072) nev_list = {16, 256};
    if(3072 < rows and rows <= 4096) nev_list = {16};
    if(4096 < rows) nev_list = {4};

    while(nev_list.size() > 1 and (nev_list.back() * 2 > rows or safe_cast<size_t>(nev_list.back()) > settings::solvers::eig::max_subspace_size))
        nev_list.pop_back();
    if(nev_list.empty()) throw except::logic_error("nev_list is empty");
    return nev_list;
}

template<typename T, typename Scalar>
std::pair<MatrixType<T>, VectorReal<T>> subspace::find_subspace_grit(const TensorsFinite<Scalar> &tensors, const Eigen::Tensor<T, 3> &initial_mps,
                                                                     RealScalar<Scalar> eigval_shift,
                                                                    const OptMeta &meta, reports::subs_log<Scalar> &slog) {
    using R = RealScalar<T>;
    auto t_iter = tid::tic_scope("grit-subspace");
    const auto  initial_vec = Eigen::Map<const VectorType<T>>(initial_mps.data(), initial_mps.size());
    const auto &mpos        = tensors.get_model().get_mpo_active();
    const auto &enve        = tensors.get_edges().get_ene_active();
    auto        hamiltonian = MatVecMPOS<T>(mpos, enve);

    // GRIT targets the smallest magnitude of H - shift I.
    auto op = grit::matvec<T>(hamiltonian.get_size(), [&](const Eigen::Ref<const MatrixType<T>> &X) {
        auto Y = hamiltonian.MultAX(X);
        Y -= eigval_shift * X;
        return Y;
    });

    grit::standard::gdplusk<T> solver(op);
    auto size       = safe_cast<Eigen::Index>(initial_vec.size());
    auto nev        = std::min(size, safe_cast<Eigen::Index>(settings::solvers::eig::max_subspace_size));
    auto block_size = meta.eigs_blk.value_or(settings::solvers::eig::blk_min);
    auto ncv        = std::max<Eigen::Index>(meta.eigs_ncv.value_or(0), 2 * nev);
    solver.set_initial_guess(initial_vec);
    solver.config.nev                       = nev;
    solver.config.ncv                       = get_grit_valid_ncv(size, nev, ncv, block_size);
    solver.config.block_size                = block_size;
    solver.config.ritz                      = grit::Ritz::SM;
    solver.config.abstol                    = std::max(static_cast<R>(meta.eigs_abstol.value_or(settings::solvers::eig::abstol_min)),
                                                       std::numeric_limits<R>::epsilon());
    solver.config.max_iters                 = nev * settings::solvers::eig::iter_max;
    solver.config.use_refined_rayleigh_ritz = true;
    solver.run();

    auto result = solver.get_result();
    if(result.eigVecs().cols() == 0) throw except::runtime_error("GRIT returned no subspace eigenvectors");
    auto eigvecs = result.eigVecs().colwise().normalized().eval();
    auto eigvals = (result.eigVal().array() + eigval_shift).matrix().eval();
    VectorReal<T> overlaps = (initial_vec.adjoint() * eigvecs).cwiseAbs().real();
    slog.subs_add_entry(nev, overlaps.maxCoeff(), overlaps.minCoeff(), R{1} - overlaps.squaredNorm(), static_cast<double>(result.time()), 0, 0,
                        result.outer_iter(), result.num_matvecs_total(), result.num_precond_total());
    return {std::move(eigvecs), std::move(eigvals)};
}

template<typename T, typename Scalar>
std::vector<opt_mps<Scalar>> subspace::find_subspace(const TensorsFinite<Scalar> &tensors, const OptMeta &meta, reports::subs_log<Scalar> &slog) {
    const auto &state = tensors.get_state();
    const auto &model = tensors.get_model();
    const auto &multisite_mps = state.template get_multisite_mps<Scalar>();
    if constexpr(sfinae::is_std_complex_v<T>) {
        if(tensors.is_real() && tenx::isApproxReal(multisite_mps, settings::numeric::imag_tolerance<RealScalar<Scalar>>()))
            return find_subspace<RealScalar<T>>(tensors, meta, slog);
    }
    tools::log->trace("find_subspace ...");
    auto t_find = tid::tic_scope("find");

    using tools::finite::opt::MatrixType;
    using tools::finite::opt::RealScalar;
    using tools::finite::opt::VectorReal;

    using R       = RealScalar<T>;
    using VectorR = VectorReal<T>;
    using VectorT = VectorType<T>;
    using MatrixT = MatrixType<T>;
    static_assert(std::is_same_v<R, RealScalar<Scalar>>);

    const auto &initial = tenx::asScalarType<T>(multisite_mps);
    MatrixT eigvecs;
    VectorR eigvals;
    // Determine the eigval target (shift)
    RealScalar<Scalar> eigval_target = 0;
    if(meta.eigv_target.has_value()) {
        eigval_target = static_cast<RealScalar<Scalar>>(meta.eigv_target.value());
    } else {
        switch(meta.optAlgo) {
            case OptAlgo::DMRG_X_HYBRID: {
                // We are trying to find a subspace close to the current energy, on which to optimize the variance.
                switch(meta.optRitz) {
                    case OptRitz::NONE: throw std::logic_error("find_subspace: invalid OptRitz::NONE");
                    case OptRitz::SR: [[fallthrough]];
                    case OptRitz::LM: [[fallthrough]];
                    case OptRitz::LR: {
                        if(model.has_energy_shifted_mpo()) {
                            eigval_target = tools::finite::measure::energy_minus_energy_shift(tensors); // E-Eshf Should be close to 0
                        } else {
                            eigval_target = tools::finite::measure::energy(tensors);
                        }
                        break;
                    }

                    // Subspace of energy eigenpairs close to eigval == 0.
                    // Note that mpos may have an in-built energy shift already.
                    case OptRitz::IS: [[fallthrough]];
                    case OptRitz::TE: {
                        if(model.has_energy_shifted_mpo()) {
                            eigval_target = R{0}; // E-Eshf Should be close to 0
                        } else {
                            eigval_target = tools::finite::measure::energy(tensors);
                        }
                        break;
                    }
                    case OptRitz::SM: {
                        eigval_target = R{0};
                        break;
                    }
                }
                break;
            }
            // case OptAlgo::DMRG:
            // case OptAlgo::DMRG_X: {
            //     // We are trying
            //     break;
            // }
            default: break;
        }
    }

    // For small effective Hamiltonians, diagonalize the full matrix.
    if(tensors.state->active_problem_size() <= settings::solvers::eig::max_size) {
        std::tie(eigvecs, eigvals) = find_subspace_dense<T>(tensors, initial, slog);
    } else if(meta.eigs_lib.empty() or eig::StringToLib(meta.eigs_lib) == eig::Lib::GRIT) {
        std::tie(eigvecs, eigvals) = find_subspace_grit<T>(tensors, initial, eigval_target, meta, slog);
    } else if constexpr(sfinae::is_single_prec_v<T> or sfinae::is_double_prec_v<T>) {
        std::tie(eigvecs, eigvals) = find_subspace_primme<T>(tensors, initial, eigval_target, meta, slog);
    } else {
        throw except::runtime_error("Subspace optimization requires GRIT at extended precision");
    }
    slog.print_subs_report();
    const auto multisite_vec = Eigen::Map<const VectorT>(initial.data(), initial.size());
    R           energy_shift  = static_cast<R>(std::real(model.get_energy_shift_mpo()));
    VectorR     overlaps      = (multisite_vec.adjoint() * eigvecs).cwiseAbs().real();

    double eigvec_time = 0;
    for(const auto &item : slog.entries) { eigvec_time += item.ham_time + item.lu_time + item.eig_time; }

    std::vector<opt_mps<Scalar>> subspace;
    subspace.reserve(safe_cast<size_t>(eigvals.size()));
    for(long idx = 0; idx < eigvals.size(); idx++) {
        // Important to normalize the eigenvectors that we get from the solver: they are not always well normalized when we get them!
        auto                  eigvec_i = tenx::TensorCast(eigvecs.col(idx).normalized(), multisite_mps.dimensions());
        static constexpr auto nan      = std::numeric_limits<RealScalar<Scalar>>::quiet_NaN();
        subspace.emplace_back(opt_mps<Scalar>(fmt::format("eigenvector {}", idx), tenx::asScalarType<Scalar>(eigvec_i), tensors.active_sites,
                                              static_cast<RealScalar<Scalar>>(energy_shift), static_cast<RealScalar<Scalar>>(eigvals(idx)), nan,
                                              static_cast<RealScalar<Scalar>>(overlaps(idx)), tensors.get_length()));
        subspace.back().is_basis_vector = true;
        subspace.back().set_time(eigvec_time);
        subspace.back().set_mv(slog.size());
        subspace.back().set_iter(slog.size());
        subspace.back().set_eigs_idx(idx);
        subspace.back().set_eigs_eigval(eigvals(idx));
        subspace.back().set_eigs_ritz(enum2sv(meta.optRitz));
        subspace.back().set_eigs_type(eig::TypeToString(eig::ScalarToType<T>()));
        subspace.back().set_optsolver(meta.optSolver);
        subspace.back().set_optalgo(meta.optAlgo);
        subspace.back().set_opttype(meta.optType);
        subspace.back().validate_basis_vector();
    }
    return subspace;
}

template<typename T, typename Scalar>
std::pair<MatrixType<T>, VectorReal<T>> subspace::find_subspace_part(const TensorsFinite<Scalar> &tensors, RealScalar<Scalar> energy_target,
                                                                     const OptMeta &meta, reports::subs_log<Scalar> &slog) {
    tools::log->trace("Finding subspace -- partial");
    auto  t_iter = tid::tic_scope("part");
    auto &t_lu   = tid::get("lu_decomp");

    using tools::finite::opt::MatrixType;
    using tools::finite::opt::RealScalar;
    using tools::finite::opt::VectorReal;

    using R       = RealScalar<T>;
    using VectorR = VectorReal<T>;
    using VectorT = VectorType<T>;
    using MatrixT = MatrixType<T>;

    // Initial mps and a vector map
    const auto               &multisite_mps = tensors.state->template get_multisite_mps<T>();
    Eigen::Map<const VectorT> multisite_vector(multisite_mps.data(), multisite_mps.size());
    const auto                problem_size = multisite_mps.size();

    // The solver can overwrite its initial guess. Keep the original MPS for the overlap calculation.
    Eigen::Tensor<T, 3> init = multisite_mps;

    // Get the local effective Hamiltonian as a matrix
    const auto &effective_hamiltonian = tensors.template get_effective_hamiltonian<T>();
    double      time_ham              = tid::get("ham").get_last_interval();

    // Create the dense matrix object for the eigenvalue solver
    MatVecDense<T> hamiltonian(effective_hamiltonian.data(), effective_hamiltonian.dimension(0), false, eig::Form::SYMM, eig::Side::R);

    // Create a reusable config for multiple nev trials
    eig::settings config;
    config.tol             = settings::solvers::eig::abstol_min;
    config.sigma           = cx64(static_cast<fp64>(energy_target), 0.0);
    config.shift_invert    = eig::Shinv::ON;
    config.compute_eigvecs = eig::Vecs::ON;
    config.ritz            = eig::Ritz::LM;
    config.initial_guess.push_back({init.data(), 0});
    std::string reason = "exhausted";

    // Initialize eigvals/eigvecs containers that store the results
    VectorR eigvals;
    MatrixT eigvecs;
    for(auto nev : generate_nev_list(safe_cast<int>(problem_size))) {
        eig::solver solver;
        solver.config        = config;
        solver.config.maxNev = nev;
        // Set the new initial guess if we are doing one more round
        if(eigvecs.cols() != 0) {
            solver.config.initial_guess.clear();
            for(long n = 0; n < eigvecs.cols(); n++) { solver.config.initial_guess.push_back({eigvecs.col(n).data(), n}); }
        }

        solver.eigs(hamiltonian);
        t_lu += *hamiltonian.t_factorOP;

        eigvals = eig::view::get_eigvals<R>(solver.result);
        eigvecs = eig::view::get_eigvecs<T>(solver.result, eig::Side::R);

        // Check the quality of the subspace
        VectorR overlaps       = (multisite_vector.adjoint() * eigvecs).cwiseAbs().real();
        R       max_overlap    = overlaps.maxCoeff();
        R       min_overlap    = overlaps.minCoeff();
        R       sq_sum_overlap = overlaps.cwiseAbs2().sum();
        R       subspace_error = R{1} - sq_sum_overlap;
        slog.subs_add_entry(nev, max_overlap, min_overlap, subspace_error, solver.result.meta.time_total, time_ham, t_lu.get_last_interval(),
                            solver.result.meta.iter, solver.result.meta.num_mv, solver.result.meta.num_pc);
        time_ham = 0;
        if(num::gt(max_overlap, 1.0 + 1e-6)) throw except::runtime_error("max_overlap larger than one: {:.16f}", fp(max_overlap));
        if(num::gt(sq_sum_overlap, 1.0 + 1e-6)) throw except::runtime_error("eps larger than one: {:.16f}", fp(sq_sum_overlap));
        if(num::lt(min_overlap, 0.0)) throw except::runtime_error("min_overlap smaller than zero: {:.16f}", fp(min_overlap));
        if(num::lt(subspace_error, meta.subspace_tol.value_or(1e-10f))) {
            reason = fmt::format("subspace error is low enough: {:.3e} < tolerance {:.3e}", fp(subspace_error), meta.subspace_tol.value_or(1e-10));
            break;
        }
        if(meta.optAlgo == OptAlgo::DMRG_X and sq_sum_overlap >= R{1} / std::sqrt(R{2})) {
            reason = fmt::format("Overlap is sufficient:  {:.16f} >= threshold {:.16f}", fp(max_overlap), 1.0 / std::sqrt(2.0));
            break;
        }
    }
    tools::log->debug("Finished iterative eigensolver -- reason: {}", reason);
    return {eigvecs, eigvals};
}

// template<typename Scalar>
// void preconditioner(void *x, int *ldx, void *y, int *ldy, int *blockSize, primme_params *primme, int *ierr) {
//     if(x == nullptr) return;
//     if(y == nullptr) return;
//     if(primme == nullptr) return;
//     const auto H_ptr = static_cast<MatVecMPO<Scalar> *>(primme->matrix);
//     H_ptr->FactorOP();
//     H_ptr->MultOPv(x, ldx, y, ldy, blockSize, primme, ierr);
// }

template<typename Scalar>
void convTestFun([[maybe_unused]] double *eval, [[maybe_unused]] void *evec, double *rNorm, int *isconv, struct primme_params *primme, int *ierr) {
    if(rNorm == nullptr) return;
    if(primme == nullptr) return;

    double problemNorm;
    if(not primme->massMatrixMatvec) {
        problemNorm = primme->aNorm > 0.0 ? primme->aNorm : primme->stats.estimateLargestSVal;
    } else {
        problemNorm = primme->aNorm > 0.0 && primme->invBNorm > 0.0 ? primme->aNorm * primme->invBNorm : primme->stats.estimateLargestSVal;
    }
    double problemTol = problemNorm * primme->eps;
    if(primme->monitor != nullptr and *rNorm != 0) {
        auto &solver                 = *static_cast<eig::solver *>(primme->monitor);
        auto &config                 = solver.config;
        auto &result                 = solver.result;
        result.meta.problemNorm      = problemNorm;
        result.meta.last_eval        = *eval;
        result.meta.last_rnorm       = *rNorm;
        long   iter_since_last_check = std::abs(result.meta.last_conv_iter - primme->stats.numOuterIterations);
        long   mvec_since_last_check = std::abs(result.meta.last_conv_mvec - primme->stats.numMatvecs);
        double time_since_last_check = std::abs(result.meta.last_conv_time - primme->stats.elapsedTime);
        bool   check_subspace        = config.subspace_tol.has_value() and !std::isnan(config.subspace_tol.value()) and result.meta.subspace_ok == false and
                              (iter_since_last_check > 1000 or mvec_since_last_check > 10000) and time_since_last_check > 30;
        if(check_subspace) {
            using VectorType       = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
            using MatrixType       = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
            auto      &eigvecs_vec = result.get_eigvecs<Scalar, eig::Form::SYMM>();
            auto       rows        = static_cast<long>(primme->n);
            auto       cols        = static_cast<long>(primme->numEvals);
            MatrixType eigvecs     = Eigen::Map<MatrixType>(eigvecs_vec.data(), rows, cols);
            auto       mgs         = linalg::matrix::modified_gram_schmidt(eigvecs); // Orthogonalize
            eigvecs                = std::move(mgs.Q);
            std::vector<long> valid_cols;
            for(long col = 0; col < eigvecs.cols(); ++col) {
                if(result.meta.residual_norms.at(static_cast<size_t>(col)) > problemTol) continue;
                if(eigvecs.col(col).isZero()) continue;
                valid_cols.emplace_back(col);
            }

            if(valid_cols.size() >= 2) {
                eigvecs = eigvecs(Eigen::placeholders::all, valid_cols).colwise().normalized().eval();

                // Check the quality of the subspace
                const auto initial_vec = Eigen::Map<const VectorType>(static_cast<Scalar *>(config.initial_guess.front().ptr), eigvecs.rows());
                // const auto      initial_vec = Eigen::Map<const Eigen::VectorXcd>(static_cast<cx64 *>(config.initial_guess.front().ptr), eigvecs.rows());
                VectorReal<Scalar> overlaps = (initial_vec.adjoint() * eigvecs).cwiseAbs().real();
                using R                     = RealScalar<Scalar>;
                R max_overlap               = overlaps.maxCoeff();
                R min_overlap               = overlaps.minCoeff();
                R sq_sum_overlap            = overlaps.cwiseAbs2().sum();
                R subspace_error            = R{1} - sq_sum_overlap;
                if(num::gt(max_overlap, 1.0 + 1e-6)) tools::log->debug("max_overlap larger than one: {:.16f}", max_overlap);
                if(num::gt(sq_sum_overlap, 1.0 + 1e-6)) tools::log->debug("eps larger than one: {:.16f}", sq_sum_overlap);
                if(num::lt(min_overlap, 0.0)) tools::log->debug("min_overlap smaller than zero: {:.16f}", min_overlap);
                tools::log->debug("subspace_error: {:.16f} | eigvecs: {} x {} (of {})", subspace_error, eigvecs.rows(), eigvecs.cols(), cols);
                result.meta.subspace_ok = num::lt(subspace_error, config.subspace_tol.value());
            }
            result.meta.last_conv_iter = primme->stats.numOuterIterations;
            result.meta.last_conv_mvec = primme->stats.numMatvecs;
            result.meta.last_conv_time = primme->stats.elapsedTime;
        }

        *isconv = *rNorm < problemTol;

    } else {
        *isconv = 0;
    }

    *ierr = 0;
}

template<typename T, typename Scalar>
std::pair<MatrixType<T>, VectorReal<T>> subspace::find_subspace_primme(const TensorsFinite<Scalar> &tensors, const Eigen::Tensor<T, 3> &initial_mps,
                                                                       RealScalar<Scalar> eigval_shift,
                                                                       const OptMeta &meta, reports::subs_log<Scalar> &slog) {
    tools::log->trace("find_subspace_primme: ritz {} | target eigval {:.16f} | subspace tolerance {:.3e} | type {}", enum2sv(meta.optRitz), eigval_shift,
                      meta.subspace_tol.value_or(1e-10), sfinae::type_name<T>());
    auto t_iter = tid::tic_scope("part");
    using tools::finite::opt::MatrixType;
    using tools::finite::opt::RealScalar;
    using tools::finite::opt::VectorReal;

    using R       = RealScalar<T>;
    using VectorR = VectorReal<T>;
    using VectorT = VectorType<T>;
    using MatrixT = MatrixType<T>;
    // Initial mps and a vector map
    const auto  initial_vec = Eigen::Map<const VectorT>(initial_mps.data(), initial_mps.size());

    // PRIMME requires a mutable initial guess.
    Eigen::Tensor<T, 3> init = initial_mps;

    // Get the local effective Hamiltonian in mps/mpo form
    const auto &mpos          = tensors.get_model().get_mpo_active();
    const auto &enve          = tensors.get_edges().get_ene_active();
    auto        hamiltonian   = MatVecMPOS<T>(mpos, enve);
    hamiltonian.factorization = eig::Factorization::LU;

    // Create a reusable config for multiple nev trials
    // https://www.cs.wm.edu/~andreas/software/doc/appendix.html#c.primme_params.eps
    eig::settings config;
    config.lib                 = eig::Lib::PRIMME;
    config.tol                 = meta.eigs_abstol; // 1e-12 is good. This Sets "eps" in primme, see link above.
    config.maxNev              = meta.eigs_nev;
    config.maxNcv              = meta.eigs_ncv;
    config.shift_invert        = eig::Shinv::OFF;
    config.maxIter             = settings::solvers::eig::iter_max; // We need them to actually converge;
    config.ritz                = eig::Ritz::primme_closest_abs;
    config.primme_targetShifts = {static_cast<double>(eigval_shift)};
    // config.primme_projection    = "primme_proj_refined";
    config.compute_eigvecs    = eig::Vecs::ON;
    config.primme_locking     = 1;
    config.loglevel           = 2;
    config.subspace_tol       = meta.optAlgo == OptAlgo::DMRG_X ? 1.0 - 1.0 / std::sqrt(2.0) : meta.subspace_tol;
    config.primme_convTestFun = convTestFun<T>;
    config.primme_method      = eig::PrimmeMethod::PRIMME_DEFAULT_MIN_TIME;

    if(initial_mps.size() <= settings::solvers::eig::max_size_shift_invert) {
        hamiltonian.factorization  = eig::Factorization::LU;
        config.shift_invert        = eig::Shinv::ON;
        config.ritz                = eig::Ritz::primme_largest_abs;
        config.sigma               = cx64(static_cast<double>(eigval_shift), 0.0);
        config.primme_projection   = "primme_proj_default";
        config.primme_locking      = true;
        config.primme_targetShifts = {};
    }
    // else {
    // config.primme_preconditioner = subspace::preconditioner_jacobi<Scalar>;
    // config.jcbMaxBlockSize       = 1; // meta.eigs_jcbMaxBlockSize;
    // }

    std::string reason = "exhausted";

    // Initialize eigvals/eigvecs containers that store the results
    VectorR eigvals;
    MatrixT eigvecs;
    // tools::log->info("initial: \n{}\n", linalg::matrix::to_string(initial_vec.transpose().real(), 8));
    auto nev_list = std::vector<int>{static_cast<int>(settings::solvers::eig::max_subspace_size)};
    // for(int nev = 2; nev <= static_cast<int>(settings::solvers::eig::max_subspace_size); nev *= 4) { nev_list.emplace_back(nev); }

    for(auto nev : nev_list) {
        eig::solver solver;
        solver.config         = config;
        solver.config.maxNev  = nev;
        solver.config.maxNcv  = std::max(16, std::max(meta.eigs_ncv.value_or(nev * 2), nev * 2));
        solver.config.maxIter = nev * safe_cast<int>(settings::solvers::eig::iter_max);

        // Set the new initial guess if we are doing one more round
        if(eigvecs.size() == 0) {
            solver.config.initial_guess.push_back({init.data(), 0});
            config.primme_targetShifts = {static_cast<double>(eigval_shift)};
        } else {
            for(long n = 0; n < eigvecs.cols(); ++n) { solver.config.initial_guess.push_back({eigvecs.col(n).data(), n}); }
            // if(solver.config.shift_invert == eig::Shinv::OFF) {
            //     config.primme_target_shifts.clear();
            //     for(long n = 0; n < eigvals.size(); ++n) { config.primme_target_shifts.push_back({eigvals[n]}); }
            // }
        }
        tools::log->trace("Running eigensolver | nev {} | ncv {} | factorization {} | initial guesses {}", solver.config.maxNev.value(),
                          solver.config.maxNcv.value(), eig::FactorizationToString(hamiltonian.factorization), solver.config.initial_guess.size());
        solver.eigs(hamiltonian);
        auto &eigvals_vec = solver.result.get_eigvals<RealScalar<T>>();
        auto &eigvecs_vec = solver.result.get_eigvecs<T, eig::Form::SYMM>();
        auto  rows        = static_cast<long>(hamiltonian.rows());
        auto  cols        = static_cast<long>(solver.config.maxNev.value());
        eigvals           = Eigen::Map<VectorR>(eigvals_vec.data(), cols);
        eigvecs           = Eigen::Map<MatrixT>(eigvecs_vec.data(), rows, cols);

        // eigvals = eig::view::get_eigvals<fp64>(solver.result, false);
        // eigvecs = eig::view::get_eigvecs<Scalar>(solver.result, eig::Side::R, false);
        // Normalize the columns (they are not normalized if primme hasn't converged!)
        // Normalize the columns (they are not necessarily normalized if primme hasn't converged!)
        if(solver.result.meta.nev_converged != nev) {
            auto mgs = linalg::matrix::modified_gram_schmidt(eigvecs); // Orthogonalize
            eigvecs  = std::move(mgs.Q);
            std::vector<long> valid_cols;
            for(long col = 0; col < eigvecs.cols(); ++col) {
                if(solver.result.meta.residual_norms.at(static_cast<size_t>(col)) > solver.result.meta.problemNorm * solver.config.tol.value()) continue;
                if(eigvecs.col(col).isZero()) continue;

                valid_cols.emplace_back(col);
            }
            if(valid_cols.empty()) continue;
            eigvals = eigvals(valid_cols).eval();
            eigvecs = eigvecs(Eigen::placeholders::all, valid_cols).colwise().normalized().eval();
        }
        // else {
        // eigvals = eigvals_map;
        // eigvecs = eigvecs_map;
        // }

        // Check the quality of the subspace
        VectorR overlaps = (initial_vec.adjoint() * eigvecs).cwiseAbs().real();
        // tools::log->info("eigvecs: \n{}\n", linalg::matrix::to_string(eigvecs.real(), 8));
        // tools::log->info("norms  : \n{}\n", linalg::matrix::to_string(eigvecs.colwise().norm(), 8));
        // tools::log->info("eigvals: \n{}\n", linalg::matrix::to_string(eigvals.real().transpose(), 8));
        // tools::log->info("overlaps: \n{}\n", linalg::matrix::to_string(overlaps.real().transpose(), 8));

        R      max_overlap    = overlaps.maxCoeff();
        R      min_overlap    = overlaps.minCoeff();
        R      sq_sum_overlap = overlaps.cwiseAbs2().sum();
        R      subspace_error = R{1} - sq_sum_overlap;
        double lu_time        = hamiltonian.t_factorOP.get()->get_last_interval();
        double ham_time       = hamiltonian.t_genMat.get()->get_last_interval();
        slog.subs_add_entry(nev, max_overlap, min_overlap, subspace_error, solver.result.meta.time_total, ham_time, lu_time, solver.result.meta.iter,
                            solver.result.meta.num_mv, solver.result.meta.num_pc);
        // if(max_overlap > 1.0 + 1e-6) throw except::runtime_error("max_overlap larger than one: {:.16f}", max_overlap);
        // if(sq_sum_overlap > 1.0 + 1e-6) throw except::runtime_error("eps larger than one: {:.16f}", sq_sum_overlap);
        // if(min_overlap < 0.0) throw except::runtime_error("min_overlap smaller than zero: {:.16f}", min_overlap);
        if(num::gt(max_overlap, 1.0 + 1e-6)) tools::log->debug("max_overlap larger than one: {:.16f}", max_overlap);
        if(num::gt(sq_sum_overlap, 1.0 + 1e-6)) tools::log->debug("eps larger than one: {:.16f}", sq_sum_overlap);
        if(num::lt(min_overlap, 0.0)) tools::log->debug("min_overlap smaller than zero: {:.16f}", min_overlap);

        tools::log->debug("Found {} eigenpairs | nev {} converged {} | subspace error {:.3e} | iters {}", eigvals.size(), nev, eigvecs.cols(), subspace_error,
                          solver.result.meta.iter);

        if(num::lt(subspace_error, static_cast<R>(meta.subspace_tol.value_or(1e-10)))) {
            reason = fmt::format("subspace error is low enough: {:.3e} < threshold {:.3e}", fp(subspace_error), meta.subspace_tol.value_or(1e-10));
            break;
        }
        if(meta.optAlgo == OptAlgo::DMRG_X and num::geq(sq_sum_overlap, 1.0 / std::sqrt(2.0))) {
            reason = fmt::format("Overlap is sufficient:  {:.16f} >= threshold {:.16f}", fp(max_overlap), 1.0 / std::sqrt(2.0));
            break;
        }
    }
    tools::log->debug("Finished iterative eigensolver -- reason: {}", reason);
    if(eigvals.size() == 0 or eigvecs.size() == 0) {
        eigvecs = Eigen::Map<MatrixType<T>>(init.data(), init.size(), 1);
        eigvals.resize(1);
        eigvals(0) = eigval_shift;
        return std::make_pair(eigvecs, eigvals);
    }

    if(config.shift_invert == eig::Shinv::ON)
        for(auto &e : eigvals) e = R{1} / e + eigval_shift;

    return std::make_pair(eigvecs, eigvals);
}

//

template<typename T, typename Scalar>
std::pair<MatrixType<T>, VectorReal<T>> subspace::find_subspace_dense(const TensorsFinite<Scalar> &tensors, const Eigen::Tensor<T, 3> &initial_mps, reports::subs_log<Scalar> &slog) {
    tools::log->trace("find_subspace_dense");
    auto t_full = tid::tic_scope("full");
    using R     = RealScalar<T>;
    static_assert(std::is_same_v<R, RealScalar<Scalar>>);
    // The caches hold the native scalar type. Contract real inputs directly into the solver's work matrix.
    auto effective_hamiltonian = [&]() {
        if constexpr(std::is_same_v<T, Scalar>) {
            return tensors.template get_effective_hamiltonian<Scalar>();
        } else {
            auto t_ham = tid::tic_scope("ham");
            const auto &mpo = tensors.template get_multisite_mpo<Scalar>();
            const auto env = tensors.get_multisite_env_ene_block();
            return contract_mpo_env<T>(tenx::asScalarType<T>(mpo), tenx::asScalarType<T>(env.L), tenx::asScalarType<T>(env.R));
        }
    }();

    // Create a solver and diagonalize the local effective Hamiltonian
    eig::solver solver;
    solver.eig<eig::Form::SYMM>(effective_hamiltonian.data(), effective_hamiltonian.dimension(0), eig::Vecs::ON);

    tools::log->debug("Finished eigensolver -- reason: Full diagonalization");

    const auto multisite_vec = Eigen::Map<const VectorType<T>>(initial_mps.data(), initial_mps.size());

    auto          eigvals  = eig::view::get_eigvals<R>(solver.result);
    auto          eigvecs  = eig::view::get_eigvecs<T>(solver.result);
    VectorReal<T> overlaps = (multisite_vec.adjoint() * eigvecs).cwiseAbs().real();
    int           idx;
    R             max_overlap    = overlaps.maxCoeff(&idx);
    R             min_overlap    = overlaps.minCoeff();
    R             sq_sum_overlap = overlaps.cwiseAbs2().sum();
    R             subspace_error = R{1} - sq_sum_overlap;
    long          nev            = eigvecs.cols();
    auto          time_eig       = tid::get("eig").get_last_interval();
    auto          time_ham       = tid::get("ham").get_last_interval();
    slog.subs_add_entry(nev, max_overlap, min_overlap, subspace_error, time_eig, time_ham, 0, 1, 0, 0);
    return {eigvecs, eigvals};
}

template<typename T, typename Scalar>
MatrixType<T> subspace::get_hamiltonian_in_subspace(const ModelFinite<Scalar> &model, const EdgesFinite<Scalar> &edges,
                                                    const std::vector<opt_mps<Scalar>> &eigvecs) {
    // First, make sure every candidate is actually a basis vector; otherwise this computation would turn difficult if we have to skip rows and columns
    auto t_ham = tid::tic_scope("ham_sub");
    for(const auto &eigvec : eigvecs)
        if(not eigvec.is_basis_vector)
            throw std::runtime_error("One eigvec is not a basis vector. When constructing a hamiltonian subspace matrix, make sure the candidates are all "
                                     "eigenvectors/basis vectors");

    const auto &env1 = edges.template get_multisite_env_ene_block_as<T>();
    const auto &mpo1 = model.template get_multisite_mpo<T>();

    tools::log->trace("Generating H² in a subspace of {} eigenvectors of H", eigvecs.size());
    long dim0   = mpo1.dimension(2);
    long dim1   = env1.L.dimension(0);
    long dim2   = env1.R.dimension(0);
    long eignum = safe_cast<long>(eigvecs.size()); // Number of eigenvectors

    Eigen::Tensor<T, 0> H1_ij;
    Eigen::Tensor<T, 3> H1_mps(dim0, dim1, dim2); // The local hamiltonian multiplied by mps at column j.
    MatrixType<T>       H1_sub(eignum, eignum);   // The local hamiltonian projected to the subspace (spanned by eigvecs)
    for(auto col = 0; col < eignum; col++) {
        const auto mps_j = std::next(eigvecs.begin(), col)->template get_tensor_as<T>();
        tools::common::contraction::matrix_vector_product(H1_mps, mps_j, mpo1, env1.L, env1.R);
        auto &threads = tenx::threads::get();
        for(auto row = col; row < eignum; row++) {
            const auto mps_i            = std::next(eigvecs.begin(), row)->template get_tensor_as<T>();
            H1_ij.device(*threads->dev) = mps_i.conjugate().contract(H1_mps, tenx::idx({0, 1, 2}, {0, 1, 2}));
            H1_sub(row, col)            = H1_ij(0);
            if constexpr(sfinae::is_std_complex_v<T>) {
                H1_sub(col, row) = std::conj(H1_ij(0));
            } else {
                H1_sub(col, row) = H1_ij(0);
            }
        }
    }
    return H1_sub;
}

template<typename T, typename Scalar>
MatrixType<T> subspace::get_hamiltonian_squared_in_subspace(const ModelFinite<Scalar> &model, const EdgesFinite<Scalar> &edges,
                                                            const std::vector<opt_mps<Scalar>> &eigvecs) {
    // First, make sure every candidate is actually a basis vector, otherwise this computation would turn difficult if we have to skip rows and columns
    auto t_ham = tid::tic_scope("ham²_sub");
    for(const auto &eigvec : eigvecs)
        if(not eigvec.is_basis_vector)
            throw std::runtime_error("One eigvec is not a basis vector. When constructing a hamiltonian subspace matrix, make sure the candidates are all "
                                     "eigenvectors/basis vectors");

    const auto &env2 = edges.template get_multisite_env_var_block_as<T>();
    const auto &mpo2 = model.template get_multisite_mpo_squared<T>();

    tools::log->trace("Generating H² in a subspace of {} eigenvectors of H", eigvecs.size());
    long dim0   = mpo2.dimension(2);
    long dim1   = env2.L.dimension(0);
    long dim2   = env2.R.dimension(0);
    long eignum = safe_cast<long>(eigvecs.size()); // Number of eigenvectors

    Eigen::Tensor<T, 0> H2_ij;
    Eigen::Tensor<T, 3> H2_mps(dim0, dim1, dim2); // The local hamiltonian multiplied by mps at column j.
    MatrixType<T>       H2_sub(eignum, eignum);   // The local hamiltonian projected to the subspace (spanned by eigvecs)
    for(auto col = 0; col < eignum; col++) {
        const auto mps_j = std::next(eigvecs.begin(), col)->template get_tensor_as<T>();
        tools::common::contraction::matrix_vector_product(H2_mps, mps_j, mpo2, env2.L, env2.R);
        auto &threads = tenx::threads::get();
        for(auto row = col; row < eignum; row++) {
            const auto mps_i            = std::next(eigvecs.begin(), row)->template get_tensor_as<T>();
            H2_ij.device(*threads->dev) = mps_i.conjugate().contract(H2_mps, tenx::idx({0, 1, 2}, {0, 1, 2}));
            H2_sub(row, col)            = H2_ij(0);
            if constexpr(sfinae::is_std_complex_v<T>) {
                H2_sub(col, row) = std::conj(H2_ij(0));
            } else {
                H2_sub(col, row) = H2_ij(0);
            }
        }
    }
    return H2_sub;
}
