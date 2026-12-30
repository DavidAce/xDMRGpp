#pragma once
#include "enums.h"
#include "math/float.h"
#include <deque>
#include <limits>
#include <string>
#include <typeindex>
#include <vector>

namespace eig {
    class solver;
    template<typename MatrixType>
    class solver_arpack;

    class solution {
        public:
        friend class solver;
        template<typename MatrixType>
        friend class solver_arpack;

        private:
        mutable std::vector<Real> eigvals_real, eigvals_imag;
        mutable std::vector<Cplx> eigvals_cplx;
        mutable std::vector<Real> eigvecsR_real, eigvecsR_imag, eigvecsL_real, eigvecsL_imag;
        mutable std::vector<Cplx> eigvecsR_cplx, eigvecsL_cplx;

        struct Meta {
            eig::size_type rows           = 0;
            eig::size_type cols           = 0;
            int            iter           = 0; // Number of iterations reported by solver
            int            nev            = 0; // Requested eigenvectors. aka cols
            int            nev_converged  = 0; // Converged eigenvectors
            eig::size_type n              = 0; // Linear dimension of the input matrix to diagonalize, aka rows.
            int            ncv            = 0;
            long           jcb            = -1l; // Size of jacobi blocks
            double         tol            = 0;
            long           num_mv         = 0; // Number of matrix-vector multiplications counted
            long           num_pc         = 0; // Number of preconditioner operations y = A⁻¹x counted
            long           num_op         = 0; // Number of operations, for instance in primme if maxblocksize > 1
            double         time_total     = 0;
            double         time_mv        = 0;
            double         time_op        = 0;
            double         time_pc        = 0;
            double         time_prep      = 0;
            bool           eigvals_found  = false;
            bool           eigvecsR_found = false;
            bool           eigvecsL_found = false;
            bool           arnoldi_found  = false;

            std::vector<double>  residual_norms = {}; /*!< For each eigenpair, stores the norm of its residual_norm vector (Ax - λx) */
            double               last_eval      = std::numeric_limits<double>::quiet_NaN();
            double               last_rnorm     = std::numeric_limits<double>::quiet_NaN();
            double               last_grad_max  = std::numeric_limits<double>::quiet_NaN();
            long                 last_grad_iter = 0;
            double               last_grad_time = 0;
            long                 last_conv_iter = 0;
            long                 last_conv_mvec = 0;
            double               last_conv_time = 0;
            long                 last_log_iter  = 0;
            double               last_log_time  = 0;
            std::deque<double>   recent_evals;
            std::deque<double>   recent_rnorms;
            bool                 subspace_ok = false; // Used for subspace convergence check in hybrid xdmrg++-x
            double               problemNorm = std::numeric_limits<double>::quiet_NaN();
            Form                 form;
            Type                 type;
            std::string          tag;
            std::string          ritz;
            std::complex<double> sigma = std::complex<double>(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
        };

        public:
        Meta meta;

        template<typename Scalar, Side side = Side::R>
        std::vector<Scalar> &get_eigvecs() const;

        template<typename Scalar>
        std::vector<Scalar> &get_eigvecs(Side side = Side::R) const;

        template<Form form, Type type, Side side = Side::R>
        auto &get_eigvecs() const {
            static_assert(type == ScalarToType<Real>() || type == ScalarToType<Cplx>());
            if constexpr(form == Form::SYMM && type == ScalarToType<Real>())
                return get_eigvecs<Real, side>();
            else
                return get_eigvecs<Cplx, side>();
        }

        template<Type type, Form form, Side side = Side::R>
        auto &get_eigvecs() const {
            return get_eigvecs<form, type, side>();
        }

        template<typename Scalar, Form form, Side side = Side::R>
        std::vector<Scalar> &get_eigvecs() const;

        template<typename Scalar>
        std::vector<Scalar> &get_eigvals() const;

        template<typename Scalar, Form form>
        auto &get_eigvals() const {
            using RealScalar = decltype(std::real(std::declval<Scalar>()));
            using CplxScalar = std::complex<RealScalar>;
            if constexpr(form == Form::SYMM) { return get_eigvals<RealScalar>(); }
            if constexpr(form == Form::NSYM) { return get_eigvals<CplxScalar>(); }
        }

        template<Form form, Type type>
        auto &get_eigvals() const {
            static_assert(type == ScalarToType<Real>() || type == ScalarToType<Cplx>());
            return get_eigvals<Real, form>();
        }

        const std::vector<double> &get_resnorms() const;

        void reset();

        bool eigvecs_are_real() const;

        bool eigvals_are_real() const;

        std::type_index get_eigvecs_type() const;
    };
}
