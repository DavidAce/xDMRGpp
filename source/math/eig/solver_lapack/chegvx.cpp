#include "lapack_interface.h"
#include "../log.h"
#include "../solver.h"
#include "math/cast.h"
#include <chrono>

using namespace eig;

int eig::solver::chegvx(cx32 *matrixA, cx32 *matrixB, size_type L, char range, int il, int iu, fp32 vl, fp32 vu) {
    eig::log->trace("Starting eig chegvx | range {} | i [{},{}] | v [{},{}]", range, il, iu, vl, vu);
    auto t_start = std::chrono::high_resolution_clock::now();

    char jobz  = config.compute_eigvecs == Vecs::ON ? 'V' : 'N';
    int  itype = 1;
    int  info  = 0;
    int  n     = safe_cast<int>(L);
    int  lda   = std::max(1, n);
    int  ldb   = std::max(1, n);
    int  ldz   = std::max(1, n);
    int  m_req = n; // For range == 'V' the number of eigenvalues in (vl,vu] is unknown.
    if(range == 'I') {
        if(il < 1 or iu < il or iu > n) throw std::invalid_argument("LAPACK chegvx invalid eigenvalue indices");
        m_req = iu - il + 1;
    }

    int               m_found = 0;
    cx32              lwork_query[1] = {};
    std::vector<fp32> rwork(safe_cast<size_t>(L) * 7ul);
    std::vector<int>  iwork(safe_cast<size_t>(L) * 5ul);
    std::vector<int>  ifail(safe_cast<size_t>(L), 0);

    auto &eigvals = result.get_eigvals<Form::SYMM, Type::CX32>();
    auto &eigvecs = result.get_eigvecs<Form::SYMM, Type::CX32>();
    eigvals.resize(safe_cast<size_t>(ldz));
    if(jobz == 'V') eigvecs.resize(safe_cast<size_t>(ldz) * safe_cast<size_t>(m_req));

    info = DMRG_chegvx_work(LAPACK_COL_MAJOR, itype, jobz, range, 'U', n, matrixA, lda, matrixB, ldb, vl, vu, il, iu, 2 * DMRG_slamch('S'), &m_found,
                            eigvals.data(), eigvecs.data(), ldz, lwork_query, -1, rwork.data(), iwork.data(), ifail.data());
    if(info != 0) throw std::runtime_error("LAPACK chegvx query failed with error: " + std::to_string(info));
    int lwork = safe_cast<int>(lwork_query[0].real());
    eig::log->trace("lwork  = {}", lwork);

    std::vector<cx32> work(safe_cast<size_t>(lwork));
    auto              t_prep = std::chrono::high_resolution_clock::now();
    info = DMRG_chegvx_work(LAPACK_COL_MAJOR, itype, jobz, range, 'U', n, matrixA, lda, matrixB, ldb, vl, vu, il, iu, 2 * DMRG_slamch('S'), &m_found,
                            eigvals.data(), eigvecs.data(), ldz, work.data(), lwork, rwork.data(), iwork.data(), ifail.data());
    if(info != 0) throw std::runtime_error("LAPACK chegvx failed with error: " + std::to_string(info));

    auto t_total = std::chrono::high_resolution_clock::now();
    eig::log->trace("Found {} eigenvalues", m_found);
    eigvals.resize(safe_cast<size_t>(m_found));
    if(jobz == 'V') eigvecs.resize(safe_cast<size_t>(ldz) * safe_cast<size_t>(m_found));
    result.meta.eigvecsR_found = jobz == 'V' and m_found > 0;
    result.meta.eigvals_found  = m_found > 0;
    result.meta.rows           = L;
    result.meta.cols           = m_found;
    result.meta.nev            = m_found;
    result.meta.nev_converged  = m_found;
    result.meta.n              = L;
    result.meta.form           = Form::SYMM;
    result.meta.type           = Type::CX32;
    result.meta.time_prep      = std::chrono::duration<double>(t_prep - t_start).count();
    result.meta.time_total     = std::chrono::duration<double>(t_total - t_start).count();
    return info;
}
