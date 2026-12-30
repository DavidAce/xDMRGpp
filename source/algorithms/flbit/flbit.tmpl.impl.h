#include "../flbit.h"
#include "config/enums/AlgorithmStop.h"
#include "config/enums/CircuitOp.h"
#include "config/enums/GateMove.h"
#include "config/enums/NormPolicy.h"
#include "config/enums/TimeScale.h"
#include "config/settings.h"
#include "debug/exceptions.h"
#include "debug/info.h"
#include "flbit.tmpl.h"
#include "general/iter.h"
#include "math/eig/view.h"
#include "math/float.h"
#include "math/num.h"
#include "math/svd.h"
#include "qm/lbit.h"
#include "tensors/state/StateFinite.h"
#include "tid/tid.h"
#include "tools/common/log.h"
#include "tools/finite/measure/dimensions.h"
#include "tools/finite/measure/entanglement_entropy.h"
#include "tools/finite/measure/number_entropy.h"
#include "tools/finite/mps.h"
#include "tools/finite/ops.h"
#include <complex>
#include <limits>
#include <unsupported/Eigen/CXX11/Tensor>

template<typename Scalar>
std::string flbit_tmpl<Scalar>::format_time(RealHi value) {
    return f128_t(value).string(std::numeric_limits<RealHi>::max_digits10, 0, 'e');
}

template<typename Scalar>
std::string flbit_tmpl<Scalar>::format_time(CplxHi value) {
    return fmt::format("({},{})", format_time(value.real()), format_time(value.imag()));
}

template<typename Scalar>
std::pair<StateFinite<Scalar>, AlgorithmStatus>
    flbit_tmpl<Scalar>::update_state(const size_t time_index, CplxHi time_point, const StateFinite<Scalar> &state_lbit_init,
                                     const std::vector<std::vector<qm::SwapGate>> &gates_tevo, const std::vector<std::vector<qm::Gate>> &unitary_circuit,
                                     const AlgorithmStatus &status_init) {
    /*!
     * \fn void update_state()
     */
    tools::log->debug("Starting fLBIT: iter {} | t = {:.2e}", time_index + 1, fp(time_point));
    auto t_step = tid::tic_scope("upd");

    // Each worker evolves a fresh copy of the initial state to its own target time.
    AlgorithmStatus status_tevo = status_init;
    status_tevo.delta_t         = format_time(time_point);
    status_tevo.phys_time       = format_time(std::abs(time_point));
    auto state_tevo = time_evolve_lbit_state(state_lbit_init, gates_tevo, status_tevo);
    state_tevo      = transform_to_real_basis(state_tevo, unitary_circuit, status_tevo);

    status_tevo.iter            = time_index + 1;
    status_tevo.step            = time_index * settings::model::model_size;
    status_tevo.position        = state_tevo.template get_position<long>();
    status_tevo.direction       = state_tevo.get_direction();
    return {state_tevo, check_convergence(status_tevo)};
}

template<typename Scalar>
std::vector<std::vector<qm::SwapGate>> flbit_tmpl<Scalar>::get_time_evolution_gates(const CplxHi                                  &time_point,
                                                                                    const std::vector<std::vector<qm::SwapGate>> &ham_swap_gates) {
    auto t_upd = tid::tic_scope("gen_swap_gates", tid::level::normal);
    tools::log->debug("Updating time evolution swap gates to t = {:.2e}", fp(time_point));
    auto time_swap_gates = std::vector<std::vector<qm::SwapGate>>();
    for(const auto &hams : ham_swap_gates) { // ham_swap_gates contain 1body, 2body and 3body hamiltonian terms (each as a layer of swap gates)
        time_swap_gates.emplace_back(qm::lbit::get_time_evolution_swap_gates(time_point, hams));
    }
    return time_swap_gates;
}

template<typename Scalar>
StateFinite<Scalar> flbit_tmpl<Scalar>::time_evolve_lbit_state(const StateFinite<Scalar>                    &state_lbit_init,
                                                               const std::vector<std::vector<qm::SwapGate>> &gates_tevo, const AlgorithmStatus &status) {
    auto t_evo      = tid::tic_scope("time_evo", tid::level::normal);
    auto svd_cfg    = svd::config(status.bond_lim, status.trnc_lim);
    svd_cfg.svd_lib = svd::lib::lapack;
    svd_cfg.svd_rtn = svd::rtn::geauto;
    auto delta_t    = status.delta_t.to_floating_point<CplxHi>();
    tools::log->debug("Applying time evolution swap gates Δt = {:.2e}", fp(delta_t));
    auto state_lbit_tevo = state_lbit_init;
    for(const auto &gates : gates_tevo) { tools::finite::mps::apply_swap_gates(state_lbit_tevo, gates, CircuitOp::NONE, GateMove::AUTO, svd_cfg); }

    tools::finite::mps::normalize_state(state_lbit_tevo, std::nullopt, NormPolicy::IFNEEDED);

    if constexpr(settings::debug) {
        // The adjoint reverses unitary evolution only.
        if(delta_t.imag() != 0) return state_lbit_tevo;
        for(const auto &gates : gates_tevo)
            if(not is_unitary(gates)) return state_lbit_tevo;
        auto state_lbit_init_debug = state_lbit_tevo;
        for(const auto &gates : iter::reverse(gates_tevo)) {
            tools::finite::mps::apply_swap_gates(state_lbit_init_debug, gates, CircuitOp::ADJ, GateMove::AUTO, svd_cfg);
        }
        tools::finite::mps::normalize_state(state_lbit_init_debug, std::nullopt, NormPolicy::IFNEEDED);
        auto overlap = tools::finite::ops::overlap<Scalar>(state_lbit_init, state_lbit_init_debug);
        tools::log->info("Debug overlap after time evolution: {:.16f}", fp(overlap));
        if(std::abs(overlap - Real{1}) > 10 * status.trnc_lim)
            throw except::runtime_error("State overlap after backwards time evolution is not 1: Got {:.16f}", fp(overlap));
    }
    return state_lbit_tevo;
}
template<typename Scalar>
StateFinite<Scalar> flbit_tmpl<Scalar>::transform_to_real_basis(const StateFinite<Scalar>                &state_lbit,
                                                                const std::vector<std::vector<qm::Gate>> &unitary_circuit, const AlgorithmStatus &status) {
    assert(unitary_circuit.size() == settings::model::lbit::u_depth);
    auto svd_cfg    = svd::config(status.bond_lim, status.trnc_lim);
    svd_cfg.svd_lib = svd::lib::lapack;
    svd_cfg.svd_rtn = svd::rtn::geauto;
    return qm::lbit::transform_to_real_basis(state_lbit, unitary_circuit, svd_cfg);
}

template<typename Scalar>
AlgorithmStatus flbit_tmpl<Scalar>::check_convergence(const AlgorithmStatus &status_init) {
    auto status = status_init;
    if(status.entanglement_saturated_for > 0)
        status.algorithm_saturated_for++;
    else
        status.algorithm_saturated_for = 0;

    status.algorithm_converged_for = status.iter + 1 - std::min(settings::flbit::time_num_steps, status.iter + 1);
    status.algorithm_has_succeeded = status.algorithm_converged_for > 0;
    if(status.algorithm_saturated_for > 0 and status.algorithm_converged_for == 0)
        status.algorithm_has_stuck_for++;
    else
        status.algorithm_has_stuck_for = 0;

    status.algorithm_has_to_stop = false; // Never stop due to saturation

    tools::log->debug("Simulation report: converged {} | saturated {} | stuck {} | succeeded {} | has to stop {}", status.algorithm_converged_for,
                      status.algorithm_saturated_for, status.algorithm_has_stuck_for, status.algorithm_has_succeeded, status.algorithm_has_to_stop);
    status.algo_stop = AlgorithmStop::NONE;
    if(status.iter >= settings::flbit::iter_min) {
        if(status.iter >= settings::flbit::iter_max) status.algo_stop = AlgorithmStop::MAX_ITERS;
        if(status.iter >= settings::flbit::time_num_steps) status.algo_stop = AlgorithmStop::SUCCESS;
        if(status.algorithm_has_to_stop) status.algo_stop = AlgorithmStop::SATURATED;
    }
    return status;
}

template<typename Scalar>
void flbit_tmpl<Scalar>::print_status(const StateFinite<Scalar> &state_real, const AlgorithmStatus &status) {
    if(num::mod(status.iter, settings::print_freq(status.algo_type)) != 0) return;
    if(settings::print_freq(status.algo_type) == 0) return;
    auto        t_print = tid::tic_scope("print", tid::level::normal);
    std::string report;
    report += fmw::format("{:<} ", state_real.get_name());
    report += fmw::format("iter:{:<4} ", status.iter);
    report += fmw::format("step:{:<5} ", status.step);
    report += fmw::format("t:{:>2}/{:<2}", omp_get_thread_num(), omp_get_num_threads());
    report += fmw::format("L:{} ", state_real.get_length());
    report += fmw::format("l:{:<2} ", state_real.get_position());
    report += fmw::format("ε:{:<8.2e} ", state_real.get_truncation_error_midchain());
    report += fmw::format("Sₑ(L/2):{:<18.16f} ", fp(tools::finite::measure::entanglement_entropy_midchain(state_real)));
    report += fmw::format("Sₙ(L/2):{:<18.16f} ", fp(tools::finite::measure::number_entropy_midchain<Scalar>(state_real)));
    report += fmw::format("χ:{:<3}|{:<3}|{:<3} ", status.bond_max, status.bond_lim, tools::finite::measure::bond_dimension_midchain(state_real));
    if(settings::flbit::time_scale == TimeScale::LOGSPACED)
        report += fmw::format("ptime:{:<} ", fmt::format("{:>.2e}s", status.phys_time.to_floating_point<fp64>()));
    if(settings::flbit::time_scale == TimeScale::LINSPACED)
        report += fmw::format("ptime:{:<} ", fmt::format("{:>.6f}s", status.phys_time.to_floating_point<fp64>()));
    report += fmw::format("wtime:{:<} ", fmt::format("{:>.1f}s", status.wall_time));
    report += fmw::format("mem[rss {:<.1f}|peak {:<.1f}|vm {:<.1f}]MB ", debug::mem_rss_in_mb(), debug::mem_hwm_in_mb(), debug::mem_vm_in_mb());
    tools::log->info(report);
}
