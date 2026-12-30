#pragma once
#include "enums.h"
#include "settings.h"
#include "solution.h"
#include "tools/common/log.h"
struct primme_params;

namespace eig {
    int getBasisSize(long L, int nev, std::optional<int> basisSize);

    class solver {
        public:
        eig::settings       config;
        eig::solution       result;
        tools::LoggerHandle log;
        solver();
        solver(const eig::settings &config);
        void setLogLevel(size_t loglevel);

        // Functions for full diagonalization of explicit matrix
        int sgeev(fp32 *matrix, size_type L);
        int sggev(fp32 *matrixA, fp32 *matrixB, size_type L);
        int ssyevd(fp32 *matrix, size_type L);
        int ssyevr(fp32 *matrix, size_type L, char range, int il, int iu, fp32 vl, fp32 vu);
        int ssyevx(fp32 *matrix, size_type L, char range, int il, int iu, fp32 vl, fp32 vu);
        int ssygvd(fp32 *matrixA, fp32 *matrixB, size_type L);
        int ssygvx(fp32 *matrixA, fp32 *matrixB, size_type L, char range, int il, int iu, fp32 vl, fp32 vu);

        int dgeev(fp64 *matrix, size_type L);
        int dggev(fp64 *matrixA, fp64 *matrixB, size_type L);
        int dsyevd(fp64 *matrix, size_type L);
        int dsyevr(fp64 *matrix, size_type L, char range, int il, int iu, fp64 vl, fp64 vu);
        int dsyevx(fp64 *matrix, size_type L, char range, int il, int iu, fp64 vl, fp64 vu);
        int dsygvd(fp64 *matrixA, fp64 *matrixB, size_type L);
        int dsygvx(fp64 *matrixA, fp64 *matrixB, size_type L, char range, int il, int iu, fp64 vl, fp64 vu);

#if DMRG_NOMINAL_PRECISION == 80 || DMRG_NOMINAL_PRECISION == 128
        int geev_eigen(Real *matrix, size_type L);
        int syevd_eigen(Real *matrix, size_type L);
        int sygvd_eigen(Real *matrixA, Real *matrixB, size_type L);
#endif

        int cheev(cx32 *matrix, size_type L);
        int cheevd(cx32 *matrix, size_type L);
        int cheevr(cx32 *matrix, size_type L, char range, int il, int iu, fp32 vl, fp32 vu);
        int cgeev(cx32 *matrix, size_type L);
        int chegv(cx32 *matrixA, cx32 *matrixB, size_type L);
        int chegvd(cx32 *matrixA, cx32 *matrixB, size_type L);
        int chegvx(cx32 *matrixA, cx32 *matrixB, size_type L, char range, int il, int iu, fp32 vl, fp32 vu);
        int cggev(cx32 *matrixA, cx32 *matrixB, size_type L);

        int zheev(cx64 *matrix, size_type L);
        int zheevd(cx64 *matrix, size_type L);
        int zheevr(cx64 *matrix, size_type L, char range, int il, int iu, double vl, double vu);
        int zgeev(cx64 *matrix, size_type L);
        int zhegv(cx64 *matrixA, cx64 *matrixB, size_type L);
        int zhegvd(cx64 *matrixA, cx64 *matrixB, size_type L);
        int zhegvx(cx64 *matrixA, cx64 *matrixB, size_type L, char range, int il, int iu, double vl, double vu);
        int zggev(cx64 *matrixA, cx64 *matrixB, size_type L);

#if DMRG_NOMINAL_PRECISION == 80 || DMRG_NOMINAL_PRECISION == 128
        int geev_eigen(Cplx *matrix, size_type L);
        int heevd_eigen(Cplx *matrix, size_type L);
        int hegvd_eigen(Cplx *matrixA, Cplx *matrixB, size_type L);
#endif

        void eig_init(Form form, Type type, Vecs compute_eigvecs);
        void select_eigenpairs(char range, int il, int iu, Real vl, Real vu);
        template<Form form = Form::SYMM, typename Scalar>
        void eig(Scalar *matrix, size_type L, Vecs compute_eigvecs = Vecs::ON);

        template<Form form = Form::SYMM, typename Scalar>
        void eig(Scalar *matrixA, Scalar *matrixB, size_type L, Vecs compute_eigvecs = Vecs::ON);

        template<Form form = Form::SYMM, typename Scalar, typename RealScalar>
        void eig(Scalar *matrix, size_type L, char range, int il, int iu, RealScalar vl, RealScalar vu, Vecs compute_eigvecs = Vecs::ON);
        template<Form form = Form::SYMM, typename Scalar, typename RealScalar>
        void eig(Scalar *matrixA, Scalar *matrixB, size_type L, char range, int il, int iu, RealScalar vl, RealScalar vu, Vecs compute_eigvecs = Vecs::ON);

        // Functions for few eigensolutions
        template<typename Scalar>
        void eigs_init(size_type L, int nev, int ncv, Ritz ritz = Ritz::LM, Form form = Form::SYMM, Type type = Type::FP64, Side side = Side::R,
                       std::optional<cx64> sigma = std::nullopt, Shinv shinv = Shinv::OFF, Storage storage = Storage::DENSE, Vecs compute_eigvecs_ = Vecs::OFF,
                       Scalar *residual = nullptr, Lib lib = Lib::ARPACK);

        template<typename MatrixProductType>
        void set_default_config(const MatrixProductType &matrix);

        template<typename Scalar, Storage storage = Storage::DENSE>
        void eigs(const Scalar *matrix, size_type L, int nev, int ncv, Ritz ritz = Ritz::SR, Form form = Form::SYMM, Side side = Side::R,
                  std::optional<cx64> sigma = std::nullopt, Shinv shinv = Shinv::OFF, Vecs vecs = Vecs::ON,
                  Scalar *residual = nullptr);

        template<typename MatrixProductType>
        void eigs(MatrixProductType &matrix, int nev, int ncv, Ritz ritz = Ritz::SR, Form form = Form::SYMM, Side side = Side::R,
                  std::optional<cx64> sigma = std::nullopt, Shinv shinv = Shinv::OFF, Vecs vecs = Vecs::ON,
                  typename MatrixProductType::Scalar *residual = nullptr);

        template<typename MatrixProductType>
        void eigs(MatrixProductType &matrix);

        template<typename MatrixProductType>
        int eigs_primme(MatrixProductType &matrix);

        private:
        template<typename MatrixProductType>
        static void MultAx_wrapper(void *x, int *ldx, void *y, int *ldy, int *blockSize, primme_params *primme, int *ierr);
        template<typename MatrixProductType>
        static void MultOPv_wrapper(void *x, int *ldx, void *y, int *ldy, int *blockSize, primme_params *primme, int *ierr);
    };
}
