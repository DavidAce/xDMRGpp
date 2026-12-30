#include "config/enums/AlgorithmStop.h"
#include "config/enums/AlgorithmType.h"
#include "config/enums/OptRitz.h"
#include "config/enums/StateInit.h"
#include "config/enums/ScalarDomain.h"
#include "config/enums/StorageEvent.h"
#include "config/settings.h"
#include "debug/exceptions.h"
#include "general/iter.h"
#include "io/hdf5_types.h"
#include "tid/tid.h"
#include "tools/common/h5.h"
#include "tools/common/log.h"
#include <h5pp/h5pp.h>

namespace tools::common::h5 {
    AlgorithmStatus getStatusRecord(const h5pp::File &h5file, std::string_view status_path, hsize_t offset) {
        // Read elements individually if they exist.
        // This allows us to add new fields to status and retain compatibility with older hdf5 files.
        AlgorithmStatus status;
        const auto      table = h5file.table(status_path);
        /* clang-format off */
        status.iter                          = table.readField<std::optional<size_t>>("iter", offset).value_or(0);
        status.step                          = table.readField<std::optional<size_t>>("step", offset).value_or(0);
        status.position                      = table.readField<std::optional<long>>("position", offset).value_or(0);
        status.direction                     = table.readField<std::optional<int>>("direction", offset).value_or(1);
        status.event                         = table.readField<std::optional<StorageEvent>>("event", offset).value_or(StorageEvent::NONE);
        status.opt_ritz                      = table.readField<std::optional<OptRitz>>("opt_ritz", offset).value_or(OptRitz::NONE);
        status.algo_type                     = table.readField<std::optional<AlgorithmType>>("algo_type", offset).value_or(AlgorithmType::ANY);
        status.algo_stop                     = table.readField<std::optional<AlgorithmStop>>("algo_stop", offset).value_or(AlgorithmStop::NONE);
        status.min_iters                     = table.readField<std::optional<size_t>>("min_iters", offset).value_or(0);
        status.bond_lim                      = table.readField<std::optional<long>>("bond_lim", offset).value_or(0);
        status.bond_max                      = table.readField<std::optional<long>>("bond_max", offset).value_or(0);
        status.bond_min                      = table.readField<std::optional<long>>("bond_min", offset).value_or(0);
        status.trnc_lim                      = table.readField<std::optional<double>>("trnc_lim", offset).value_or(0);
        status.trnc_min                      = table.readField<std::optional<double>>("trnc_min", offset).value_or(0);
        status.trnc_max                      = table.readField<std::optional<double>>("trnc_max", offset).value_or(0);
        status.energy_min                    = table.readField<std::optional<double>>("energy_min", offset).value_or(std::numeric_limits<double>::quiet_NaN());
        status.energy_max                    = table.readField<std::optional<double>>("energy_max", offset).value_or(std::numeric_limits<double>::quiet_NaN());
        status.energy_tgt                    = table.readField<std::optional<double>>("energy_tgt", offset).value_or(std::numeric_limits<double>::quiet_NaN());
        status.energy_dens                   = table.readField<std::optional<double>>("energy_dens", offset).value_or(std::numeric_limits<double>::quiet_NaN());
        status.energy_dens_target            = table.readField<std::optional<double>>("energy_dens_target", offset).value_or(std::numeric_limits<double>::quiet_NaN());
        status.energy_variance_lowest        = table.readField<std::optional<double>>("energy_variance_lowest", offset).value_or(1.0);
        status.energy_variance_max_digits    = table.readField<std::optional<size_t>>("energy_variance_max_digits", offset).value_or(0);
        status.energy_variance_prec_limit    = table.readField<std::optional<double>>("energy_variance_prec_limit", offset).value_or(0);
        status.mixing_factor                 = table.readField<std::optional<double>>("mixing_factor", offset).value_or(0.0);
        status.phys_time                     = table.readField<std::optional<h5pp::fstr_t<64>>>("phys_time", offset).value_or(h5pp::fstr_t<64>{});
        status.wall_time                     = table.readField<std::optional<double>>("wall_time", offset).value_or(0);
        status.algo_time                     = table.readField<std::optional<double>>("algo_time", offset).value_or(0);
        status.delta_t                       = table.readField<std::optional<h5pp::fstr_t<128>>>("delta_t", offset).value_or(h5pp::fstr_t<128>{});
        status.algorithm_has_finished        = table.readField<std::optional<bool>>("algorithm_has_finished", offset).value_or(false);
        status.algorithm_has_succeeded       = table.readField<std::optional<bool>>("algorithm_has_succeeded", offset).value_or(false);
        status.algorithm_has_to_stop         = table.readField<std::optional<bool>>("algorithm_has_to_stop", offset).value_or(false);
        status.algorithm_has_stuck_for       = table.readField<std::optional<size_t>>("algorithm_has_stuck_for", offset).value_or(0);
        status.algorithm_saturated_for       = table.readField<std::optional<size_t>>("algorithm_saturated_for", offset).value_or(0);
        status.algorithm_converged_for       = table.readField<std::optional<size_t>>("algorithm_converged_for", offset).value_or(0);
        status.energy_mpo_saturated_for      = table.readField<std::optional<size_t>>("energy_mpo_saturated_for", offset).value_or(0);
        status.entanglement_saturated_for    = table.readField<std::optional<size_t>>("entanglement_saturated_for", offset).value_or(0);
        status.locinfoscale_saturated_for    = table.readField<std::optional<size_t>>("locinfoscale_saturated_for", offset).value_or(0);
        status.variance_mpo_converged_for    = table.readField<std::optional<size_t>>("variance_mpo_converged_for", offset).value_or(0);
        status.variance_mpo_saturated_for    = table.readField<std::optional<size_t>>("variance_mpo_saturated_for", offset).value_or(0);
        status.variance_ham_converged_for    = table.readField<std::optional<size_t>>("variance_ham_converged_for", offset).value_or(0);
        status.variance_ham_saturated_for    = table.readField<std::optional<size_t>>("variance_ham_saturated_for", offset).value_or(0);
        status.variance_mom_converged_for    = table.readField<std::optional<size_t>>("variance_mom_converged_for", offset).value_or(0);
        status.variance_mom_saturated_for    = table.readField<std::optional<size_t>>("variance_mom_saturated_for", offset).value_or(0);
        status.bond_limit_has_reached_max    = table.readField<std::optional<bool>>("bond_limit_has_reached_max", offset).value_or(false);
        status.trnc_limit_has_reached_min    = table.readField<std::optional<bool>>("trnc_limit_has_reached_min", offset).value_or(false);
        status.spin_parity_has_converged     = table.readField<std::optional<bool>>("spin_parity_has_converged", offset).value_or(false);
        status.trnc_error_has_converged      = table.readField<std::optional<bool>>("trnc_error_has_converged", offset).value_or(false);
        status.time_step_has_converged       = table.readField<std::optional<bool>>("time_step_has_converged", offset).value_or(false);
        /* clang-format on*/
        return status;
    }
    struct StatusTriplet {
        size_t iter;
        size_t step;
        StorageEvent event;
    }__attribute__((packed));
    static_assert(sizeof(StatusTriplet) == sizeof(StatusTriplet::iter)+sizeof(StatusTriplet::step)+sizeof(StatusTriplet::event));

    void load::status(const h5pp::File &h5file, std::string_view state_prefix, AlgorithmStatus &status, const MpsInfo &info) {
        auto tic        = tid::tic_scope("status", tid::level::highest);
        auto table_path = fmt::format("{}/status", state_prefix);
        if(h5file.link(table_path).exists()) {
            tools::log->info("Loading status from table: [{}]", table_path);
            if(info.iter != storage_idx_undefined or info.step != storage_idx_undefined or info.event != StorageEvent::NONE) {
                // Load the whole table and find the right entry
                auto recs = h5file.table(table_path).readField<std::vector<StatusTriplet>>(std::initializer_list<std::string_view>{"iter", "step", "event"}, h5pp::TableSelection::ALL);
                for(const auto &[offset, rec] : iter::enumerate_reverse(recs)) {
                    if(info.iter != storage_idx_undefined and rec.iter != info.iter) continue;
                    if(info.step != storage_idx_undefined and rec.step != info.step) continue;
                    if(info.event != StorageEvent::NONE and rec.event != info.event) continue;
                    // We have a match!
                    h5file.table(table_path).readInto(status, offset); // Reads the last entry by default
                    // status = getStatusRecord(h5file, table_path, offset);
                    return;
                }
                throw except::load_error("Could not find status entry matching iter {} | step {} | event {}", info.iter, info.step, enum2sv(info.event));
            } else {
                h5file.table(table_path).readInto(status, h5pp::TableSelection::LAST); // Reads the last entry by default
            }
        } else {
            throw except::runtime_error("Could not find table [status] for state [{}] in file [{}] at table path [{}]", state_prefix,
                                        fmw::wrap(h5file.getFilePath()), table_path);
        }
    }

    void load::status_old(const h5pp::File &h5file, std::string_view state_prefix, AlgorithmStatus &status, const MpsInfo &info) {
        auto tic        = tid::tic_scope("status", tid::level::highest);
        auto table_path = fmt::format("{}/status", state_prefix);
        if(h5file.link(table_path).exists()) {
            tools::log->info("Loading status from table: [{}]", table_path);
            if(info.iter != storage_idx_undefined or info.step != storage_idx_undefined or info.event != StorageEvent::NONE) {
                // Load the whole table and find the right entry
                auto statusRecords = h5file.table(table_path).readRecords<std::vector<AlgorithmStatus>>(h5pp::TableSelection::ALL);
                for(const auto &statusRecord : iter::reverse(statusRecords)) {
                    if(info.iter != storage_idx_undefined and statusRecord.iter != info.iter) continue;
                    if(info.step != storage_idx_undefined and statusRecord.step != info.step) continue;
                    if(info.event != StorageEvent::NONE and statusRecord.event != info.event) continue;
                    // We have a match!
                    status = statusRecord;
                    return;
                }
                throw except::load_error("Could not find status entry matching iter {} | step {} | event {}", info.iter, info.step, enum2sv(info.event));
            } else {
                h5file.table(table_path).readInto(status, h5pp::TableSelection::LAST); // Reads the last entry by default
            }
        } else {
            throw except::runtime_error("Could not find table [status] for state [{}] in file [{}] at table path [{}]", state_prefix,
                                        fmw::wrap(h5file.getFilePath()), table_path);
        }
    }

    void load::timer(const h5pp::File &h5file, std::string_view state_prefix, [[maybe_unused]] const AlgorithmStatus &status) {
        auto table_path = fmt::format("{}/timers", state_prefix);
        if(h5file.link(table_path).exists()) {
            tools::log->info("Loading timers from table: [{}]", table_path);
            auto table = h5file.table(table_path).readRecords<std::vector<h5pp_ur::item>>(h5pp::TableSelection::ALL);
            for(const auto &t : table) {
                tools::log->trace("Loading {}", t.name);
                auto &t_ur = tid::get(t.name.c_str());
                t_ur.set_time(t.time);
                t_ur.set_level(static_cast<tid::level>(t.level));
                t_ur.set_count(t.count);
            }
        } else {
            tools::log->info("Could not load table: link does not exist: [{}]", table_path);
        }
    }

    void load::initial_state_attrs(const h5pp::File &h5file, std::string_view state_prefix, std::string &pattern) {
        auto dset_path = fmt::format("{}/initial_pattern", state_prefix); // For the old style initial_pattern
        if(h5file.link(dset_path).exists()) {
            pattern = h5file.dataset(dset_path).read<std::string>();
            tools::log->info("Loading initial pattern: [{}]", pattern);
            if(pattern.size() != settings::model::model_size) {
                throw except::runtime_error("Loaded pattern size {} != model size {}", pattern.size(), settings::model::model_size);
            }
        }

        if(h5file.attribute(state_prefix, "initial_pattern").exists()) {
            pattern = h5file.attribute(state_prefix, "initial_pattern").read<std::string>();
        } else {
            throw except::load_error("Could not load pattern: dset or attribute [initial_pattern] does not exist in: [{}]", state_prefix);
        }
        if(h5file.attribute(state_prefix, "initial_domain").exists()) {
            auto initial_domain = h5file.attribute(state_prefix, "initial_domain").read<std::string>();
            if(initial_domain != enum2sv(settings::state::init::initial_domain)) {
                throw except::load_error("Mismatching initial_domain: file {} != config {}", initial_domain, enum2sv(settings::state::init::initial_domain));
            }
        }
        if(h5file.attribute(state_prefix, "initial_axis").exists()) {
            auto initial_axis = h5file.attribute(state_prefix, "initial_axis").read<std::string>();
            if(initial_axis != settings::state::init::initial_axis) {
                throw except::load_error("Mismatching initial_axis: file {} != config {}", initial_axis, settings::state::init::initial_axis);
            }
        }
        if(h5file.attribute(state_prefix, "initial_state").exists()) {
            auto initial_state = h5file.attribute(state_prefix, "initial_state").read<std::string>();
            if(initial_state != enum2sv(settings::state::init::initial_state)) {
                throw except::load_error("Mismatching initial_axis: file {} != config {}", initial_state, enum2sv(settings::state::init::initial_state));
            }
        }
    }
}
