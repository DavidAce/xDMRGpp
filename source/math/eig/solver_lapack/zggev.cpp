#include "lapack_interface.h"

#include "../log.h"
#include "../solver.h"
#include "math/cast.h"
#include <chrono>
#include <cmath>

int eig::solver::zggev(cx64 *matrixA, cx64 *matrixB, size_type L) {
    eig::log->trace("Starting eig zggev");
    auto       t_start         = std::chrono::high_resolution_clock::now();
    const bool compute_vectors = config.compute_eigvecs == Vecs::ON;
    int        Lint            = safe_cast<int>(L);
    char       jobz            = compute_vectors ? 'V' : 'N';
    cx64       lwork_query     = {};

    auto &eigvals  = result.get_eigvals<Form::NSYM, Type::CX64>();
    auto &eigvecsR = result.get_eigvecs<Form::NSYM, Type::CX64, Side::R>();
    auto &eigvecsL = result.get_eigvecs<Form::NSYM, Type::CX64, Side::L>();
    eigvals.resize(safe_cast<size_t>(L));
    if(compute_vectors) {
        eigvecsR.resize(safe_cast<size_t>(L * L));
        eigvecsL.resize(safe_cast<size_t>(L * L));
    }
    std::vector<fp64> rwork(safe_cast<size_t>(8 * L));
    std::vector<cx64> beta(safe_cast<size_t>(L));

    int info = DMRG_zggev_work(LAPACK_COL_MAJOR, jobz, jobz, Lint, matrixA, Lint, matrixB, Lint, eigvals.data(), beta.data(),
                               eigvecsL.data(), Lint, eigvecsR.data(), Lint, &lwork_query, -1, rwork.data());
    if(info != 0) throw std::runtime_error("LAPACK zggev query failed with error: " + std::to_string(info));

    int               lwork = safe_cast<int>(std::ceil(static_cast<double>(lwork_query.real()) * 2.0));
    std::vector<cx64> work(safe_cast<size_t>(lwork));
    auto              t_prep = std::chrono::high_resolution_clock::now();
    info = DMRG_zggev_work(LAPACK_COL_MAJOR, jobz, jobz, Lint, matrixA, Lint, matrixB, Lint, eigvals.data(), beta.data(),
                           eigvecsL.data(), Lint, eigvecsR.data(), Lint, work.data(), lwork, rwork.data());
    if(info != 0) throw std::runtime_error("LAPACK zggev failed with error: " + std::to_string(info));

    // The solution stores finite eigenvalues, while GGEV returns homogeneous pairs (alpha, beta).
    for(size_t i = 0; i < beta.size(); ++i) {
        if(beta[i] == cx64{0}) throw std::runtime_error("LAPACK zggev returned beta = 0 for eigenvalue " + std::to_string(i));
        eigvals[i] /= beta[i];
        if(not std::isfinite(eigvals[i].real()) or not std::isfinite(eigvals[i].imag()))
            throw std::runtime_error("LAPACK zggev returned a non-finite eigenvalue at index " + std::to_string(i));
    }
    auto t_total = std::chrono::high_resolution_clock::now();
    result.meta.eigvecsR_found = compute_vectors;
    result.meta.eigvecsL_found = compute_vectors;
    result.meta.eigvals_found  = true;
    result.meta.rows           = L;
    result.meta.cols           = L;
    result.meta.nev            = Lint;
    result.meta.nev_converged  = Lint;
    result.meta.n              = L;
    result.meta.form           = Form::NSYM;
    result.meta.type           = Type::CX64;
    result.meta.time_prep      = std::chrono::duration<double>(t_prep - t_start).count();
    result.meta.time_total     = std::chrono::duration<double>(t_total - t_start).count();
    return info;
}
