#include "solution.h"
#include <algorithm>
#include "solution.inst.inc"
namespace eig {

    template<typename Scalar, Side side>
    std::vector<Scalar> &solution::get_eigvecs() const {
        static_assert(side == Side::R || side == Side::L);
        auto &real = side == Side::R ? eigvecsR_real : eigvecsL_real;
        auto &imag = side == Side::R ? eigvecsR_imag : eigvecsL_imag;
        auto &cplx = side == Side::R ? eigvecsR_cplx : eigvecsL_cplx;
        if constexpr(std::same_as<Scalar, Real>) {
            if(real.empty() && !cplx.empty()) {
                for(auto z : cplx)
                    if(z.imag() != Real{0})
                        throw std::runtime_error("Cannot convert eigenvector with nonzero imaginary part to real");
                real.resize(cplx.size());
                for(size_t i = 0; i < cplx.size(); ++i) real[i] = cplx[i].real();
                cplx.clear();
            }
            return real;
        } else {
            if(cplx.empty()) {
                cplx.resize(std::max(real.size(), imag.size()));
                for(size_t i = 0; i < cplx.size(); ++i)
                    cplx[i] = Cplx(i < real.size() ? real[i] : 0, i < imag.size() ? imag[i] : 0);
                real.clear();
                imag.clear();
            }
            return cplx;
        }
    }

    template<typename Scalar>
    std::vector<Scalar> &solution::get_eigvecs(Side side) const {
        if(side == Side::R) return get_eigvecs<Scalar, Side::R>();
        if(side == Side::L) return get_eigvecs<Scalar, Side::L>();
        throw std::runtime_error("Cannot return both L and R eigenvectors");
    }

    template<typename Scalar, Form form, Side side>
    std::vector<Scalar> &solution::get_eigvecs() const {
        return get_eigvecs<form, ScalarToType<Scalar>(), side>();
    }

    template<typename Scalar>
    std::vector<Scalar> &solution::get_eigvals() const {
        if constexpr(std::same_as<Scalar, Real>) {
            if(eigvals_real.empty() && !eigvals_cplx.empty()) {
                eigvals_real.resize(eigvals_cplx.size());
                eigvals_imag.resize(eigvals_cplx.size());
                for(size_t i = 0; i < eigvals_cplx.size(); ++i) {
                    eigvals_real[i] = eigvals_cplx[i].real();
                    eigvals_imag[i] = eigvals_cplx[i].imag();
                }
                eigvals_cplx.clear();
            }
            return eigvals_real;
        } else {
            if(eigvals_cplx.empty()) {
                if(!eigvals_imag.empty() && eigvals_real.size() != eigvals_imag.size())
                    throw std::runtime_error("Mismatched real and imaginary eigenvalue counts");
                eigvals_cplx.resize(eigvals_real.size());
                for(size_t i = 0; i < eigvals_real.size(); ++i)
                    eigvals_cplx[i] = Cplx(eigvals_real[i], eigvals_imag.empty() ? Real{0} : eigvals_imag[i]);
                eigvals_real.clear();
                eigvals_imag.clear();
            }
            return eigvals_cplx;
        }
    }

    const std::vector<double> &solution::get_resnorms() const { return meta.residual_norms; }

    void solution::reset() {
        eigvals_real.clear();
        eigvals_imag.clear();
        eigvals_cplx.clear();
        eigvecsR_real.clear();
        eigvecsR_imag.clear();
        eigvecsL_real.clear();
        eigvecsL_imag.clear();
        eigvecsR_cplx.clear();
        eigvecsL_cplx.clear();

        meta = Meta();
    }

    bool solution::eigvecs_are_real() const {
        return meta.form == Form::SYMM and (meta.type == Type::FP32 or meta.type == Type::FP64 or meta.type == Type::FP80 or meta.type == Type::FP128);
    }

    bool solution::eigvals_are_real() const { return meta.form == Form::SYMM; }

    std::type_index solution::get_eigvecs_type() const {
        return eigvecs_are_real() ? typeid(Real) : typeid(Cplx);
    }
}
