#include "solver.h"
#include "debug/exceptions.h"
#include "log.h"
#include "matvec/matvec_dense.h"
#include "matvec/matvec_mpo.h"
#include "matvec/matvec_mpos.h"
#include "matvec/matvec_sparse.h"
#include "matvec/matvec_zero.h"
#include "solver_arpack/solver_arpack.h"
#include "solver_spectra/solver_spectra.h"
#include "tid/tid.h"
#include <algorithm>
#include <general/sfinae.h>
#include "solver_eig.inst.inc"
#include "solver_eigs.inst.inc"

int eig::getBasisSize(long L, int nev, std::optional<int> basisSize) {
    if(L <= 0) throw except::runtime_error("eig::getBasisSize requires L > 0, got {}", L);
    if(not basisSize.has_value() or basisSize.value() <= 0) {
        auto log2L = std::ceil(std::log2(static_cast<double>(L)));
        basisSize = nev * safe_cast<int>(log2L);
    }
    return std::clamp(basisSize.value(), 2 * nev, safe_cast<int>(L));
}

eig::solver::solver() {
    if(config.loglevel)
        eig::setLevel(config.loglevel.value());
    else
        eig::setLevel(2);
    eig::setTimeStamp();
    log = eig::log;
}

eig::solver::solver(const eig::settings &config_) : eig::solver::solver() { config = config_; }

void eig::solver::setLogLevel(size_t loglevel) {
    config.loglevel = loglevel;
    eig::setLevel(loglevel);
}

void eig::solver::eig_init(Form form, Type type, Vecs compute_eigvecs) {
    eig::log->trace("eig init");
    result.reset();
    config.compute_eigvecs = compute_eigvecs;
    config.type            = type;
    config.form            = form;
    config.side            = config.side.value_or(Side::LR);
    config.storage         = config.storage.value_or(Storage::DENSE);
}

template<eig::Form form, typename Scalar>
void eig::solver::eig(Scalar *matrix, size_type L, Vecs compute_eigvecs_) {
    static_assert(!std::is_const_v<Scalar>);
    auto t_eig = tid::tic_scope("eig");
    try {
        if constexpr(std::is_same_v<Scalar, fp32>) {
            eig_init(form, Type::FP32, compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}lapack ssyevd", config.tag, config.tag.empty() ? "" : " ");
                ssyevd(matrix, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}lapack sgeev", config.tag, config.tag.empty() ? "" : " ");
                sgeev(matrix, L);
            }
        } else if constexpr(std::is_same_v<Scalar, fp64>) {
            eig_init(form, Type::FP64, compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}lapack dsyevd", config.tag, config.tag.empty() ? "" : " ");
                dsyevd(matrix, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}lapack dgeev", config.tag, config.tag.empty() ? "" : " ");
                dgeev(matrix, L);
            }
        } else if constexpr(std::is_same_v<Scalar, cx32>) {
            eig_init(form, Type::CX32, compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}lapack cheevd", config.tag, config.tag.empty() ? "" : " ");
                cheevd(matrix, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}lapack cgeev", config.tag, config.tag.empty() ? "" : " ");
                cgeev(matrix, L);
            }
        } else if constexpr(std::is_same_v<Scalar, cx64>) {
            eig_init(form, Type::CX64, compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}lapack zheevd", config.tag, config.tag.empty() ? "" : " ");
                zheevd(matrix, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}lapack zgeev", config.tag, config.tag.empty() ? "" : " ");
                zgeev(matrix, L);
            }
#if DMRG_NOMINAL_PRECISION == 80 || DMRG_NOMINAL_PRECISION == 128
        } else if constexpr(std::is_same_v<Scalar, Real> or std::is_same_v<Scalar, Cplx>) {
            eig_init(form, ScalarToType<Scalar>(), compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}eigen selfadjoint", config.tag, config.tag.empty() ? "" : " ");
                if constexpr(std::is_same_v<Scalar, Real>) syevd_eigen(matrix, L);
                else heevd_eigen(matrix, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}eigen geev", config.tag, config.tag.empty() ? "" : " ");
                geev_eigen(matrix, L);
            }
#endif
        } else {
            throw except::runtime_error("Unknown type");
        }

    } catch(std::exception &ex) {
        eig::log->error("Eigenvalue solver failed: {}", ex.what());
        throw except::runtime_error("Eigenvalue solver failed: {}", ex.what());
    }
}
template<eig::Form form, typename Scalar>
void eig::solver::eig(Scalar *matrixA, Scalar *matrixB, size_type L, Vecs compute_eigvecs_) {
    static_assert(!std::is_const_v<Scalar>);
    auto t_eig = tid::tic_scope("eig");
    try {
        if(matrixB == nullptr) return eig<form>(matrixA, L, compute_eigvecs_);
        if constexpr(std::is_same_v<Scalar, fp32>) {
            eig_init(form, Type::FP32, compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}lapack ssygvd", config.tag, config.tag.empty() ? "" : " ");
                ssygvd(matrixA, matrixB, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}lapack sggev", config.tag, config.tag.empty() ? "" : " ");
                sggev(matrixA, matrixB, L);
            }
        } else if constexpr(std::is_same_v<Scalar, fp64>) {
            eig_init(form, Type::FP64, compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}lapack dsygvd", config.tag, config.tag.empty() ? "" : " ");
                dsygvd(matrixA, matrixB, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}lapack dggev", config.tag, config.tag.empty() ? "" : " ");
                dggev(matrixA, matrixB, L);
            }
        } else if constexpr(std::is_same_v<Scalar, cx32>) {
            eig_init(form, Type::CX32, compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}lapack chegvd", config.tag, config.tag.empty() ? "" : " ");
                chegvd(matrixA, matrixB, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}lapack cggev", config.tag, config.tag.empty() ? "" : " ");
                cggev(matrixA, matrixB, L);
            }
        } else if constexpr(std::is_same_v<Scalar, cx64>) {
            eig_init(form, Type::CX64, compute_eigvecs_);
            if constexpr(form == Form::SYMM) {
                config.tag = fmt::format("{}{}lapack zhegvd", config.tag, config.tag.empty() ? "" : " ");
                zhegvd(matrixA, matrixB, L);
            } else if constexpr(form == Form::NSYM) {
                config.tag = fmt::format("{}{}lapack zggev", config.tag, config.tag.empty() ? "" : " ");
                zggev(matrixA, matrixB, L);
            }
#if DMRG_NOMINAL_PRECISION == 80 || DMRG_NOMINAL_PRECISION == 128
        } else if constexpr(std::is_same_v<Scalar, Real> or std::is_same_v<Scalar, Cplx>) {
            if constexpr(form == Form::NSYM) throw except::logic_error("Generalized nonsymmetric eigensolver is not implemented");
            eig_init(form, ScalarToType<Scalar>(), compute_eigvecs_);
            config.tag = fmt::format("{}{}eigen generalized selfadjoint", config.tag, config.tag.empty() ? "" : " ");
            if constexpr(std::is_same_v<Scalar, Real>) sygvd_eigen(matrixA, matrixB, L);
            else hegvd_eigen(matrixA, matrixB, L);
#endif
        } else {
            throw except::runtime_error("Unknown type");
        }

    } catch(std::exception &ex) {
        eig::log->error("Eigenvalue solver failed: {}", ex.what());
        throw except::runtime_error("Eigenvalue solver Failed: {}", ex.what());
    }
}
// Eigen returns the full spectrum in ascending order. Match LAPACK's one-based indices and half-open value interval (vl, vu].
void eig::solver::select_eigenpairs(char range, int il, int iu, Real vl, Real vu) {
    auto &values = result.eigvals_real;
    auto  first  = values.begin();
    auto  last   = values.end();
    switch(range) {
        case 'A': return;
        case 'I':
            if(il < 1 or iu < il or iu > result.meta.n) throw except::logic_error("Invalid eigenvalue indices [{}, {}] for size {}", il, iu, result.meta.n);
            first += il - 1;
            last = values.begin() + iu;
            break;
        case 'V':
            if(not (vl < vu)) throw except::logic_error("Invalid eigenvalue interval: expected vl < vu");
            first = std::upper_bound(values.begin(), values.end(), vl);
            last  = std::upper_bound(first, values.end(), vu);
            break;
        default: throw except::logic_error("Invalid eigenvalue range '{}'", range);
    }

    auto offset = safe_cast<size_t>(first - values.begin());
    auto count  = safe_cast<size_t>(last - first);
    auto rows   = safe_cast<size_t>(result.meta.rows);
    if(result.meta.eigvecsR_found) {
        auto select_columns = [offset, count, rows](auto &vectors) {
            vectors.resize((offset + count) * rows);
            vectors.erase(vectors.begin(), vectors.begin() + offset * rows);
        };
        if(result.eigvecs_are_real()) select_columns(result.eigvecsR_real);
        else select_columns(result.eigvecsR_cplx);
    }
    values.erase(last, values.end());
    values.erase(values.begin(), values.begin() + offset);
    result.meta.cols           = safe_cast<size_type>(count);
    result.meta.nev            = safe_cast<int>(count);
    result.meta.nev_converged  = result.meta.nev;
    result.meta.eigvals_found  = count > 0;
    result.meta.eigvecsR_found = count > 0 and result.meta.eigvecsR_found;
}

template<eig::Form form, typename Scalar, typename RealScalar>
void eig::solver::eig(Scalar *matrix, size_type L, char range, int il, int iu, RealScalar vl, RealScalar vu, Vecs compute_eigvecs_) {
    static_assert(form == Form::SYMM, "Range selection requires a symmetric or Hermitian problem");
    static_assert(!std::is_const_v<Scalar>);
    auto t_eig = tid::tic_scope("eig");
    try {
        if constexpr(std::is_same_v<Scalar, fp32>) {
            eig_init(form, Type::FP32, compute_eigvecs_);
            config.tag = fmt::format("{}{}lapack ssyevr", config.tag, config.tag.empty() ? "" : " ");
            ssyevr(matrix, L, range, il, iu, vl, vu);
        } else if constexpr(std::is_same_v<Scalar, fp64>) {
            eig_init(form, Type::FP64, compute_eigvecs_);
            config.tag = fmt::format("{}{}lapack dsyevr", config.tag, config.tag.empty() ? "" : " ");
            dsyevr(matrix, L, range, il, iu, vl, vu);
        } else if constexpr(std::is_same_v<Scalar, cx32>) {
            eig_init(form, Type::CX32, compute_eigvecs_);
            config.tag = fmt::format("{}{}lapack cheevr", config.tag, config.tag.empty() ? "" : " ");
            cheevr(matrix, L, range, il, iu, vl, vu);
        } else if constexpr(std::is_same_v<Scalar, cx64>) {
            eig_init(form, Type::CX64, compute_eigvecs_);
            config.tag = fmt::format("{}{}lapack zheevr", config.tag, config.tag.empty() ? "" : " ");
            zheevr(matrix, L, range, il, iu, vl, vu);
#if DMRG_NOMINAL_PRECISION == 80 || DMRG_NOMINAL_PRECISION == 128
        } else if constexpr(std::is_same_v<Scalar, Real> or std::is_same_v<Scalar, Cplx>) {
            eig<form>(matrix, L, compute_eigvecs_);
            select_eigenpairs(range, il, iu, vl, vu);
#endif
        } else {
            throw except::runtime_error("Unknown type");
        }

    } catch(std::exception &ex) {
        eig::log->error("Eigenvalue solver failed: {}", ex.what());
        throw except::runtime_error("Eigenvalue solver Failed: {}", ex.what());
    }
}
template<eig::Form form, typename Scalar, typename RealScalar>
void eig::solver::eig(Scalar *matrixA, Scalar *matrixB, size_type L, char range, int il, int iu, RealScalar vl, RealScalar vu, Vecs compute_eigvecs_) {
    static_assert(form == Form::SYMM, "Range selection requires a symmetric or Hermitian problem");
    static_assert(!std::is_const_v<Scalar>);
    auto t_eig = tid::tic_scope("eig");
    try {
        if(matrixB == nullptr) return eig<form>(matrixA, L, range, il, iu, vl, vu, compute_eigvecs_);
        if constexpr(std::is_same_v<Scalar, fp32>) {
            eig_init(form, Type::FP32, compute_eigvecs_);
            config.tag = fmt::format("{}{}lapack ssygvx", config.tag, config.tag.empty() ? "" : " ");
            ssygvx(matrixA, matrixB, L, range, il, iu, vl, vu);
        } else if constexpr(std::is_same_v<Scalar, fp64>) {
            eig_init(form, Type::FP64, compute_eigvecs_);
            config.tag = fmt::format("{}{}lapack dsygvx", config.tag, config.tag.empty() ? "" : " ");
            dsygvx(matrixA, matrixB, L, range, il, iu, vl, vu);
        } else if constexpr(std::is_same_v<Scalar, cx32>) {
            eig_init(form, Type::CX32, compute_eigvecs_);
            config.tag = fmt::format("{}{}lapack chegvx", config.tag, config.tag.empty() ? "" : " ");
            chegvx(matrixA, matrixB, L, range, il, iu, vl, vu);
        } else if constexpr(std::is_same_v<Scalar, cx64>) {
            eig_init(form, Type::CX64, compute_eigvecs_);
            config.tag = fmt::format("{}{}lapack zhegvx", config.tag, config.tag.empty() ? "" : " ");
            zhegvx(matrixA, matrixB, L, range, il, iu, vl, vu);
#if DMRG_NOMINAL_PRECISION == 80 || DMRG_NOMINAL_PRECISION == 128
        } else if constexpr(std::is_same_v<Scalar, Real> or std::is_same_v<Scalar, Cplx>) {
            eig<form>(matrixA, matrixB, L, compute_eigvecs_);
            select_eigenpairs(range, il, iu, vl, vu);
#endif
        } else {
            throw except::runtime_error("Unknown type");
        }

    } catch(std::exception &ex) {
        eig::log->error("Eigenvalue solver failed: {}", ex.what());
        throw except::runtime_error("Eigenvalue solver Failed: {}", ex.what());
    }
}
template<typename Scalar>
void eig::solver::eigs_init(size_type L, int nev, int ncv, Ritz ritz, Form form, Type type, Side side, std::optional<cx64> sigma, Shinv shift_invert,
                            Storage storage, Vecs compute_eigvecs, Scalar *residual, Lib lib) {
    if(config.loglevel) eig::setLevel(config.loglevel.value());
    eig::log->trace("eigs init");
    result.reset();
    config.lib = config.lib.value_or(lib);

    // Precision settings which are overridden manually
    config.tol     = config.tol.value_or(1e-12);
    config.maxIter = config.maxIter.value_or(1000);

    // Other settings that we pass on each invocation of eigs
    config.compute_eigvecs = config.compute_eigvecs.value_or(compute_eigvecs);
    config.maxNev          = config.maxNev.value_or(nev);
    config.maxNcv          = config.maxNcv.value_or(ncv);
    config.sigma           = config.sigma.value_or(sigma.value_or(cx64(0.0, 0.0)));
    config.shift_invert    = config.shift_invert.value_or(shift_invert);
    config.type            = config.type.value_or(type);
    config.form            = config.form.value_or(form);
    config.ritz            = config.ritz.value_or(ritz);
    config.side            = config.side.value_or(side);
    config.storage         = config.storage.value_or(storage);

    if(config.initial_guess.empty()) config.initial_guess.push_back({residual, 0});
    config.maxNev.value() = std::clamp(config.maxNev.value(), 1, safe_cast<int>(L));
    if(config.form == Form::NSYM) {
        if(config.maxNev.value() == 1) { config.maxNev = 2; }
    }

    config.maxNcv = getBasisSize(L, config.maxNev.value(), config.maxNcv); // Adjust ncv if <= 0 (autoselect) <= 2nev(clamp) or > L (clamp)
    assert(1 <= config.maxNev.value() and config.maxNev.value() <= L);
    assert(config.maxNev <= config.maxNcv.value() and config.maxNcv.value() <= L);

    if(config.shift_invert == Shinv::ON and not config.sigma) throw std::runtime_error("Sigma must be set to use shift-invert mode");
    config.checkRitz();

    if(not config.logTime) {
        if(eig::log->level() == spdlog::level::trace) config.logTime = 10.0;
        if(eig::log->level() == spdlog::level::debug) config.logTime = 60.0;
        if(eig::log->level() >= spdlog::level::info) config.logTime = 60.0 * 10;
    }
    if(not config.logIter) {
        if(eig::log->level() == spdlog::level::trace) config.logIter = 100;
        if(eig::log->level() == spdlog::level::debug) config.logIter = 1000;
        if(eig::log->level() >= spdlog::level::info) config.logIter = 5000;
    }
}
/* clang-format off */
/* clang-format on */

template<typename MatrixProductType>
void eig::solver::set_default_config(const MatrixProductType &matrix) {
    if(config.loglevel) eig::setLevel(config.loglevel.value());
    eig::log->trace("eigs init");

    if(not config.lib) config.lib = eig::Lib::PRIMME;

    // Precision settings which are overridden manually
    config.tol     = config.tol.value_or(1e-12);
    config.maxIter = config.maxIter.value_or(2000);

    // Other settings that we pass on each invocation of eigs
    config.compute_eigvecs = config.compute_eigvecs.value_or(eig::Vecs::OFF);
    config.maxNev          = config.maxNev.value_or(1);
    config.maxNcv          = config.maxNcv.value_or(-1);
    config.shift_invert    = config.shift_invert.value_or(Shinv::OFF);
    config.type            = config.type.value_or(matrix.get_type());
    config.form            = config.form.value_or(matrix.get_form());
    config.side            = config.side.value_or(matrix.get_side());
    config.ritz            = config.ritz.value_or(eig::Ritz::SA);
    config.storage         = config.storage.value_or(MatrixProductType::storage);

    config.maxNev.value() = std::clamp(config.maxNev.value(), 1, safe_cast<int>(matrix.rows()));
    if(config.form == Form::NSYM) {
        if(config.maxNev.value() == 1) { config.maxNev = 2; }
    }

    config.maxNcv = getBasisSize(matrix.rows(), config.maxNev.value(), config.maxNcv); // Adjust ncv if <= 0 (autoselect) <= 2nev(clamp) or > L (clamp)
    assert(1 <= config.maxNev.value() and config.maxNev.value() <= matrix.rows());
    assert(config.maxNev <= config.maxNcv.value() and config.maxNcv.value() <= matrix.rows());

    if(config.shift_invert == Shinv::ON and not config.sigma) throw std::runtime_error("Sigma must be set to use shift-invert mode");
    config.checkRitz();

    if(not config.logTime) {
        if(eig::log->level() == spdlog::level::trace) config.logTime = 10.0;
        if(eig::log->level() == spdlog::level::debug) config.logTime = 60.0;
        if(eig::log->level() >= spdlog::level::info) config.logTime = 60.0 * 10;
    }
    if(not config.logIter) {
        if(eig::log->level() == spdlog::level::trace) config.logIter = 100;
        if(eig::log->level() == spdlog::level::debug) config.logIter = 1000;
        if(eig::log->level() == spdlog::level::info) config.logIter = 5000;
    }
}
template<typename Scalar, eig::Storage storage>
void eig::solver::eigs(const Scalar *matrix, size_type L, int nev, int ncv, Ritz ritz, Form form, Side side, std::optional<cx64> sigma, Shinv shift_invert,
                       Vecs compute_eigvecs, Scalar *residual) {
    auto t_eig = tid::tic_scope("eig");
    static_assert(storage != Storage::MPS and "Can't build MatVecMPO from a pointer");
    if constexpr(storage == Storage::DENSE) {
        auto matrix_dense = MatVecDense<Scalar>(matrix, L, true, form, side);
        eigs(matrix_dense, nev, ncv, ritz, form, side, sigma, shift_invert, compute_eigvecs, residual);
    } else if constexpr(storage == Storage::SPARSE) {
        auto matrix_sparse = MatVecSparse<Scalar, false>(matrix, L, true);
        eigs(matrix_sparse, nev, ncv, ritz, form, side, sigma, shift_invert, compute_eigvecs, residual);
    }
}

template<typename MatrixProductType>
void eig::solver::eigs(MatrixProductType &matrix, int nev, int ncv, Ritz ritz, Form form, Side side, std::optional<cx64> sigma, Shinv shift_invert,
                       Vecs compute_eigvecs, typename MatrixProductType::Scalar *residual) {
    auto t_eig   = tid::tic_scope("eig");
    using Scalar = typename MatrixProductType::Scalar;
    Type type    = eig::ScalarToType<Scalar>();
    eigs_init(matrix.rows(), nev, ncv, ritz, form, type, side, sigma, shift_invert, matrix.storage, compute_eigvecs, residual);
    switch(config.lib.value()) {
        case Lib::ARPACK: {
            if constexpr(sfinae::is_any_v<Scalar, fp32, fp64, cx32, cx64>) {
                solver_arpack<MatrixProductType> solver(matrix, config, result);
                solver.eigs();
                break;
            } else {
                eig::log->warn("Type {} has not been implemented for ARPACK. Trying with with another solver ...", sfinae::type_name<Scalar>());
                [[fallthrough]];
            }
        }
        case Lib::PRIMME: {
            if constexpr(sfinae::is_any_v<Scalar, fp32, fp64, cx32, cx64>) {
                eigs_primme(matrix);
                break;
            } else {
                eig::log->warn("Type {} has not been implemented for PRIMME. Trying with with another solver ...", sfinae::type_name<Scalar>());
                [[fallthrough]];
            }
        }
        case Lib::SPECTRA: {
            solver_spectra<MatrixProductType> solver(matrix, config, result);
            solver.eigs();
            break;
        }
        case Lib::EIGSMPO: {
            throw except::runtime_error("You must call the Lib::EIGSMPO solvers directly");
            break;
        }
        case Lib::GRIT: {
            throw except::runtime_error("You must call the Lib::GRIT solvers directly");
            break;
        }
    }
}
template<typename MatrixProductType>
void eig::solver::eigs(MatrixProductType &matrix) {
    auto t_eig   = tid::tic_scope("eig");
    using Scalar = typename MatrixProductType::Scalar;
    result.reset();
    set_default_config(matrix);
    switch(config.lib.value()) {
        case Lib::ARPACK: {
            if constexpr(sfinae::is_any_v<Scalar, fp32, fp64, cx32, cx64>) {
                config.tag = fmt::format("{}{}arpack", config.tag, config.tag.empty() ? "" : " ");
                solver_arpack<MatrixProductType> solver(matrix, config, result);
                solver.eigs();
                break;
            } else {
                eig::log->warn("Type {} has not been implemented for ARPACK. Trying with with another solver ...", sfinae::type_name<Scalar>());
                [[fallthrough]];
            }
        }
        case Lib::PRIMME: {
            if constexpr(sfinae::is_any_v<Scalar, fp32, fp64, cx32, cx64>) {
                config.tag = fmt::format("{}{}primme", config.tag, config.tag.empty() ? "" : " ");
                eigs_primme(matrix);
                break;
            } else {
                eig::log->warn("Type {} has not been implemented for PRIMME. Trying with with another solver ...", sfinae::type_name<Scalar>());
                [[fallthrough]];
            }
        }
        case Lib::SPECTRA: {
            config.tag = fmt::format("{}{}spectra", config.tag, config.tag.empty() ? "" : " ");
            solver_spectra<MatrixProductType> solver(matrix, config, result);
            solver.eigs();
            break;
        }
        case Lib::EIGSMPO: {
            throw except::runtime_error("You must call the Lib::EIGSMPO solvers directly");
            break;
        }
        case Lib::GRIT: {
            throw except::runtime_error("You must call the Lib::GRIT solvers directly");
            break;
        }
    }
}
