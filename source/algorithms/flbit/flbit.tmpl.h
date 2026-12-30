#pragma once
#include "../AlgorithmFinite.h"
#include "qm/gate.h"
#include "qm/lbit.h"
#include <algorithm>
#include <deque>

/*!
// * \brief Class that runs the finite LBIT algorithm.
 */

template<typename Scalar>
class StateFinite;

template<typename Scalar>
struct flbit_tmpl {
    static std::string format_time(RealHi value);
    static std::string format_time(CplxHi value);

    template<typename GateType>
    static bool is_unitary(const std::vector<GateType> &gates) {
        return std::all_of(gates.begin(), gates.end(), [](const auto &gate) { return gate.isUnitary(); });
    }

    static std::pair<StateFinite<Scalar>, AlgorithmStatus> update_state(const size_t time_index, CplxHi time_point, const StateFinite<Scalar> &state_lbit_init,
                                                                        const std::vector<std::vector<qm::SwapGate>> &gates_tevo,
                                                                        const std::vector<std::vector<qm::Gate>>     &unitary_circuit,
                                                                        const AlgorithmStatus                        &status_init);

    static std::vector<std::vector<qm::SwapGate>> get_time_evolution_gates(const CplxHi                                  &time_point,
                                                                           const std::vector<std::vector<qm::SwapGate>> &ham_swap_gates);

    static StateFinite<Scalar> time_evolve_lbit_state(const StateFinite<Scalar> &state_lbit_init, const std::vector<std::vector<qm::SwapGate>> &gates_tevo,
                                                      const AlgorithmStatus &status);

    static StateFinite<Scalar> transform_to_real_basis(const StateFinite<Scalar> &state_lbit, const std::vector<std::vector<qm::Gate>> &unitary_circuit,
                                                       const AlgorithmStatus &status);

    static AlgorithmStatus check_convergence(const AlgorithmStatus &status);

    static void print_status(const StateFinite<Scalar> &state_real, const AlgorithmStatus &status);
};
