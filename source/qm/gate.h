#pragma once
// #include "debug/exceptions.h"
#include "math/float.h"
#include "math/tenx.h"
#include <array>
#include <cmath>
#include <complex>
#include <deque>
#include <functional>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace iter {
    enum class order;
}
namespace Eigen {
    template<typename Idx>
    struct IndexPair;
}
enum class GateOp;
namespace qm {

    // Let the math library reduce the full angle. A rounded 2π loses precision over many rotations.
    [[nodiscard]] inline CplxHi exp_diagonal_entry(CplxHi z) {
        if(not std::isfinite(z.imag())) throw std::runtime_error("Non-finite phase in diagonal gate exponential");
        return std::exp(z);
    }

    /* clang-format off */
    class Gate;
    template<typename L>
    [[nodiscard]] std::vector<std::vector<size_t>> get_gate_sequence(const L & layer, bool reverse_odd = true);
    template<iter::order o>
    [[nodiscard]] std::vector<std::vector<size_t>>   get_lightcone(const std::vector<std::vector<qm::Gate>> & layers, size_t pos);
    [[nodiscard]] std::vector<std::vector<size_t>>   get_lightcone_intersection(const std::vector<std::vector<qm::Gate>> & layers, size_t pos_tau, size_t pos_sig);
    [[nodiscard]] std::vector<std::deque<qm::Gate>>  get_lightcone_gate_selection(const std::vector<std::vector<qm::Gate>> & layers,
                                                                                  const std::vector<std::vector<size_t>> & lightcone_intersection, bool reverse_odd = true);
    [[nodiscard]] std::vector<std::deque<qm::Gate>> get_lightcone_gate_selection(const std::vector<std::vector<qm::Gate>> & layers, size_t pos_tau, size_t pos_sig, bool reverse_odd = true);
    [[nodiscard]] std::vector<std::string> get_lightcone_picture(const std::vector<std::vector<qm::Gate>> & layers,
                                                                const std::vector<std::vector<size_t>> & cone, std::string_view tag,
                                                                size_t point_width = 3, std::string_view sep = ",");
    [[nodiscard]] qm::Gate insert(const qm::Gate & middle_gate , const qm::Gate & updown_gate);
    [[nodiscard]] qm::Gate connect(const qm::Gate & dn_gate , const qm::Gate & up_gate);
    [[nodiscard]] qm::Gate trace_idx(const qm::Gate & gate , const std::vector<long> & idx);
    [[nodiscard]] qm::Gate trace_pos(const qm::Gate & gate , const std::vector<size_t> & pos);
    [[nodiscard]] qm::Gate trace_pos(const qm::Gate & gate , size_t pos);
    [[nodiscard]] Cplx   trace(const qm::Gate & gate);
    template<auto N>
    [[nodiscard]] qm::Gate trace(const qm::Gate & gate , const std::array<Eigen::IndexPair<Eigen::Index>, N>  & idxpair);


    class Gate {
        protected:
        void check_dimensions(long rows, long cols) const;
        template<typename scalar_t, typename alpha_t>
            requires tenx::sfinae::is_std_complex_v<scalar_t>
        Eigen::Tensor<scalar_t, 2> exp_internal(const Eigen::Tensor<scalar_t,2> & op_, alpha_t alpha) const;
        enum class Side {L, R};
//        mutable std::optional<std::vector<Eigen::Tensor<Cplx,2>>> op_split;
//        mutable std::optional<Eigen::Tensor<Cplx,2>> cnj = std::nullopt;
//        mutable std::optional<Eigen::Tensor<Cplx,2>> adj = std::nullopt;
//        mutable std::optional<Eigen::Tensor<Cplx,2>> trn = std::nullopt;

        public:
        Eigen::Tensor<Cplx,2> op;
        Eigen::Tensor<CplxHi, 2> op_hi;
        [[nodiscard]] const auto &high_precision_op() const {
            if constexpr(std::same_as<Cplx, CplxHi>) return op;
            else return op_hi;
        }
        std::vector<size_t> pos;
        std::vector<long> dim;
        Gate() = default;

        template<typename T>
        Gate(const Eigen::TensorBase<T, Eigen::ReadOnlyAccessors> &op_, std::vector<size_t> pos_, std::vector<long> dim_)
            : pos(std::move(pos_)), dim(std::move(dim_)) {
            [[maybe_unused]] auto dim_prod = std::accumulate(std::begin(dim), std::end(dim), 1, std::multiplies<>());
            assert(pos.size() == dim.size());
            auto &threads = tenx::threads::get();
            op.resize(tenx::array2{dim_prod, dim_prod});
            op.device(*threads->dev) = op_.eval().template cast<Cplx>();
            if constexpr(!std::same_as<Cplx, CplxHi> && std::same_as<typename T::Scalar, CplxHi>) {
                op_hi.resize(tenx::array2{dim_prod, dim_prod});
                op_hi.device(*threads->dev) = op_.eval();
            }
        }
        template<typename T>
        Gate(const Eigen::EigenBase<T> & op_, std::vector<size_t> pos_, std::vector<long> dim_)
            : Gate(tenx::TensorCast(op_), std::move(pos_), std::move(dim_)) {}

        template<typename Scalar, typename Alpha>
        explicit Gate(const Eigen::Tensor<Scalar, 2> &matrix, std::vector<size_t> positions, std::vector<long> dimensions, Alpha alpha)
            : pos(std::move(positions)), dim(std::move(dimensions)) {
            check_dimensions(matrix.dimension(0), matrix.dimension(1));
            if constexpr(!std::same_as<Cplx, CplxHi> &&
                         (std::same_as<Scalar, CplxHi> || std::same_as<Alpha, CplxHi>)) {
                if constexpr(std::same_as<Scalar, CplxHi>)
                    op_hi = exp_internal(matrix, static_cast<CplxHi>(alpha));
                else
                    op_hi = exp_internal(tenx::asScalarType<CplxHi>(matrix), static_cast<CplxHi>(alpha));
                op = op_hi.template cast<Cplx>();
            } else {
                op = exp_internal(matrix, static_cast<Cplx>(alpha));
            }
        }

        template<typename Alpha>
        [[nodiscard]] Gate exp(Alpha alpha) const {
            if(op_hi.size()) return Gate(op_hi, pos, dim, alpha);
            return Gate(op, pos, dim, alpha);
        }
        [[nodiscard]] bool isUnitary() const;
        [[nodiscard]] bool isUnitary(Real tolerance) const;
        [[nodiscard]] Eigen::Tensor<Cplx,2> conjugate() const;
        [[nodiscard]] Eigen::Tensor<Cplx,2> transpose() const;
        [[nodiscard]] Eigen::Tensor<Cplx,2> adjoint() const;
        [[nodiscard]] Eigen::Tensor<Cplx,2> unaryOp(GateOp unop) const;
        [[nodiscard]] Gate insert(const Gate & other) const;
        [[nodiscard]] Gate connect_above(const Gate & other) const;
        [[nodiscard]] Gate connect_below(const Gate & other) const;
        template<auto N>
        [[nodiscard]] Gate trace(const std::array<Eigen::IndexPair<Eigen::Index>, N> & idxpair) const;
        [[nodiscard]] Gate trace_idx(const std::vector<long> & idx_) const;
        [[nodiscard]] Gate trace_pos(const std::vector<size_t> & pos_) const;
        [[nodiscard]] Gate trace_pos(size_t pos_) const;
        [[nodiscard]] Cplx trace() const;
        template<auto rank, Side s = Side::R>
        [[nodiscard]] std::array<long,rank> shape() const;
        template<auto rank>
        [[nodiscard]] std::array<long, rank> shape(const std::array<size_t,rank/2> & pos_partition) const;
        [[nodiscard]] std::vector<size_t> idx() const;
        [[nodiscard]] std::vector<size_t> idx_up() const;
        [[nodiscard]] std::vector<size_t> idx_dn() const;
        [[nodiscard]] std::vector<size_t> idx(const std::vector<size_t> &pos_) const;
        [[nodiscard]] std::vector<size_t> idx_up(const std::vector<size_t> &pos_) const;
        [[nodiscard]] std::vector<size_t> idx_dn(const std::vector<size_t> &pos_) const;
        [[nodiscard]] bool has_pos(const std::vector<size_t> &pos_) const;
        [[nodiscard]] std::vector<size_t> pos_intersection(const std::vector<size_t> &pos_) const;
        [[nodiscard]] std::vector<size_t> pos_difference(const std::vector<size_t> &pos_) const;
        void draw_pos(std::string & layer_str, std::optional<std::string> layer_tag = std::nullopt) const;
    };
    /* clang-format on */
    struct Rwap;
    struct Swap {
        size_t posL, posR;
        Swap() = default;
        Swap(size_t posL, size_t posR);
        bool operator==(const Rwap &rwap) const;
    };
    struct Rwap {
        size_t posL, posR;
        Rwap() = default;
        Rwap(size_t posL, size_t posR);
        bool operator==(const Swap &swap) const;
    };
    class SwapGate : public Gate {
        using Gate::Gate;

        public:
        std::deque<Swap>       swaps;
        std::deque<Rwap>       rwaps; // swaps sequence and reverse swap sequence
        template<typename Alpha>
        [[nodiscard]] SwapGate exp(Alpha alpha) const {
            if(op_hi.size()) return SwapGate(op_hi, pos, dim, alpha);
            return SwapGate(op, pos, dim, alpha);
        }
        void                   generate_swap_sequences();
        size_t                 cancel_swaps(std::deque<Rwap> &other_rwaps);
        size_t                 cancel_rwaps(std::deque<Swap> &other_swaps);
    };

    class MpoGate : public Gate {
        protected:
        std::vector<Eigen::Tensor<Cplx, 4>> ops;

        public:
        [[nodiscard]] MpoGate                insert(const MpoGate &other) const;
        [[nodiscard]] MpoGate                insert(const Gate &other) const;
        [[nodiscard]] Eigen::Tensor<Cplx, 4> get_op();
        [[nodiscard]] Eigen::Tensor<Cplx, 4> get_op(const std::vector<size_t> &pos);
        [[nodiscard]] Gate                   split() const; /*!< Split into individual sites with svd */
    };
}
