#include "lapack_interface.h"

#include "../log.h"
#include "../solver.h"
#include "math/cast.h"
#include <chrono>

int eig::solver::sgeev(fp32 *matrix, size_type L) {
    eig::log->trace("Starting eig_sgeev (non-optimized)");
    auto  t_start      = std::chrono::high_resolution_clock::now();
    auto &eigvals_real = result.eigvals_real_fp32;
    auto &eigvals_imag = result.eigvals_imag_fp32;
    eigvals_real.resize(safe_cast<size_t>(L));
    eigvals_imag.resize(safe_cast<size_t>(L));
    const bool compute_vectors = config.compute_eigvecs == Vecs::ON;
    const auto vector_size = compute_vectors ? safe_cast<size_t>(L * L) : 0;
    std::vector<fp32> eigvecsR_tmp(vector_size);
    std::vector<fp32> eigvecsL_tmp(vector_size);

    int    info = 0;
    int    Lint = safe_cast<int>(L);
    fp32 lwork_query;
    char   jobz = compute_vectors ? 'V' : 'N';

    info = DMRG_sgeev_work(LAPACK_COL_MAJOR, jobz, jobz, Lint, matrix, safe_cast<int>(L), eigvals_real.data(), eigvals_imag.data(), eigvecsL_tmp.data(),
                              Lint, eigvecsR_tmp.data(), safe_cast<int>(L), &lwork_query, -1);
    auto              lwork_opt = std::ceil(static_cast<double>(lwork_query) * 2.0); // Make it twice as big for performance.
    int               lwork     = safe_cast<int>(lwork_opt);
    std::vector<fp32> work(safe_cast<size_t>(lwork));
    auto              t_prep = std::chrono::high_resolution_clock::now();
    info = DMRG_sgeev_work(LAPACK_COL_MAJOR, jobz, jobz, Lint, matrix, safe_cast<int>(L), eigvals_real.data(), eigvals_imag.data(), eigvecsL_tmp.data(),
                              Lint, eigvecsR_tmp.data(), safe_cast<int>(L), work.data(), lwork);
    auto t_total = std::chrono::high_resolution_clock::now();
    if(info == 0) {
        result.meta.eigvecsR_found = compute_vectors;
        result.meta.eigvecsL_found = compute_vectors;
        result.meta.eigvals_found  = true;
        result.meta.rows           = L;
        result.meta.cols           = L;
        result.meta.nev            = Lint;
        result.meta.nev_converged  = Lint;
        result.meta.n              = L;
        result.meta.form           = Form::NSYM;
        result.meta.type           = Type::FP32;
        result.meta.time_prep      = std::chrono::duration<double>(t_prep - t_start).count();
        result.meta.time_total     = std::chrono::duration<double>(t_total - t_start).count();
    } else {
        throw std::runtime_error("LAPACK sgeev failed with error: " + std::to_string(info));
    }

    auto &eigvals  = result.eigvals_cx32;
    auto &eigvecsR = result.eigvecsR_cx32;
    auto &eigvecsL = result.eigvecsL_cx32;
    eigvals.resize(safe_cast<size_t>(L));

    // Copy eigenvalues
    for(size_t i = 0; i < safe_cast<size_t>(L); i++) eigvals[i] = cx32(eigvals_real[i], eigvals_imag[i]);
    // Release real/imag parts
    eigvals_real.clear();
    eigvals_imag.clear();
    if(compute_vectors) {
        internal::lapack_interface::unpack_geev_vectors(eigvals, eigvecsR_tmp, eigvecsR);
        internal::lapack_interface::unpack_geev_vectors(eigvals, eigvecsL_tmp, eigvecsL);
    }
    return info;
}
