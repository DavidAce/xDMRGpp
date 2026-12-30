#include "lapack_interface.h"

#include "../log.h"
#include "../solver.h"
#include "math/cast.h"
#include <chrono>
#include <cmath>

int eig::solver::dggev(fp64 *matrixA, fp64 *matrixB, size_type L) {
    eig::log->trace("Starting eig dggev");
    auto       t_start         = std::chrono::high_resolution_clock::now();
    const bool compute_vectors = config.compute_eigvecs == Vecs::ON;
    int        Lint            = safe_cast<int>(L);
    char       jobz            = compute_vectors ? 'V' : 'N';
    fp64       lwork_query     = {};

    auto &eigvals_real = result.eigvals_real;
    auto &eigvals_imag = result.eigvals_imag;
    eigvals_real.resize(safe_cast<size_t>(L));
    eigvals_imag.resize(safe_cast<size_t>(L));
    const auto vector_size = compute_vectors ? safe_cast<size_t>(L * L) : 0;
    std::vector<fp64> eigvecsR_tmp(vector_size);
    std::vector<fp64> eigvecsL_tmp(vector_size);
    std::vector<fp64> beta(safe_cast<size_t>(L));

    int info = DMRG_dggev_work(LAPACK_COL_MAJOR, jobz, jobz, Lint, matrixA, Lint, matrixB, Lint, eigvals_real.data(), eigvals_imag.data(), beta.data(),
                               eigvecsL_tmp.data(), Lint, eigvecsR_tmp.data(), Lint, &lwork_query, -1);
    if(info != 0) throw std::runtime_error("LAPACK dggev query failed with error: " + std::to_string(info));

    int               lwork = safe_cast<int>(std::ceil(static_cast<double>(lwork_query) * 2.0));
    std::vector<fp64> work(safe_cast<size_t>(lwork));
    auto              t_prep = std::chrono::high_resolution_clock::now();
    info = DMRG_dggev_work(LAPACK_COL_MAJOR, jobz, jobz, Lint, matrixA, Lint, matrixB, Lint, eigvals_real.data(), eigvals_imag.data(), beta.data(),
                           eigvecsL_tmp.data(), Lint, eigvecsR_tmp.data(), Lint, work.data(), lwork);
    if(info != 0) throw std::runtime_error("LAPACK dggev failed with error: " + std::to_string(info));

    // The solution stores finite eigenvalues, while GGEV returns homogeneous pairs (alpha, beta).
    for(size_t i = 0; i < beta.size(); ++i) {
        if(beta[i] == fp64{0}) throw std::runtime_error("LAPACK dggev returned beta = 0 for eigenvalue " + std::to_string(i));
        eigvals_real[i] /= beta[i];
        eigvals_imag[i] /= beta[i];
        if(not std::isfinite(eigvals_real[i]) or not std::isfinite(eigvals_imag[i]))
            throw std::runtime_error("LAPACK dggev returned a non-finite eigenvalue at index " + std::to_string(i));
    }

    const auto &eigvals = result.get_eigvals<Cplx>();
    if(compute_vectors) {
        internal::lapack_interface::unpack_geev_vectors(eigvals, eigvecsR_tmp, result.eigvecsR_cplx);
        internal::lapack_interface::unpack_geev_vectors(eigvals, eigvecsL_tmp, result.eigvecsL_cplx);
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
    result.meta.type           = Type::FP64;
    result.meta.time_prep      = std::chrono::duration<double>(t_prep - t_start).count();
    result.meta.time_total     = std::chrono::duration<double>(t_total - t_start).count();
    return info;
}
