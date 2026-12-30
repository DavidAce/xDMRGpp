
#include "algorithms/AlgorithmStatus.h"
#include "config/enums/AlgorithmStop.h"
#include "config/enums/AlgorithmType.h"
#include "config/enums/StateInit.h"
#include "config/enums/ScalarDomain.h"
#include "config/enums/StorageEvent.h"
#include "config/enums/StoragePolicy.h"
#include "config/settings.h"
#include "debug/exceptions.h"
#include "debug/info.h"
#include "general/iter.h"
#include "io/hdf5_types.h"
#include "math/eig/enums.h"
#include "tid/tid.h"
#include "tools/common/h5.h"
#include "tools/common/log.h"
#include <h5pp/h5pp.h>
#include <string>

namespace tools::common::h5 {
    bool save::should_save(const StorageInfo &sinfo, StoragePolicy policy) {
        if(policy == StoragePolicy::NONE) return false;
        if(has_flag(policy, StoragePolicy::ALWAYS)) return true;
        if(sinfo.storage_event == StorageEvent::INIT) {
            // TODO: Check that this is during initialization rather than "when storing the initial state"
            return has_flag(policy, StoragePolicy::INIT);
        }
        if(sinfo.storage_event == StorageEvent::MODEL) { return has_flag(policy, StoragePolicy::INIT); }
        if(sinfo.storage_event == StorageEvent::ITERATION) {
            return has_flag(policy, StoragePolicy::ITER) and sinfo.iter % settings::storage::storage_interval == 0;
        }
        if(sinfo.storage_event == StorageEvent::FINISHED) {
            bool has_failed   = sinfo.algorithm_has_finished and not sinfo.algorithm_has_succeeded;
            bool has_suceeded = sinfo.algorithm_has_finished and sinfo.algorithm_has_succeeded;
            bool has_finished = sinfo.algorithm_has_finished;
            if(has_failed and has_flag(policy, StoragePolicy::FAILURE)) return true;
            if(has_suceeded and has_flag(policy, StoragePolicy::SUCCESS)) return true;
            return has_finished and has_flag(policy, StoragePolicy::FINISH);
        }
        if(sinfo.storage_event == StorageEvent::EMIN) { return has_flag(policy, StoragePolicy::EMIN); }
        if(sinfo.storage_event == StorageEvent::EMAX) { return has_flag(policy, StoragePolicy::EMAX); }
        if(sinfo.storage_event == StorageEvent::PROJECTION) { return has_flag(policy, StoragePolicy::PROJ); }
        if(sinfo.storage_event == StorageEvent::BOND_UPDATE) { return has_flag(policy, StoragePolicy::BOND); }
        if(sinfo.storage_event == StorageEvent::TRNC_UPDATE) { return has_flag(policy, StoragePolicy::TRNC); }
        if(sinfo.storage_event == StorageEvent::RBDS_STEP) { return has_flag(policy, StoragePolicy::BOND) or has_flag(policy, StoragePolicy::RBDS); }
        if(sinfo.storage_event == StorageEvent::RTES_STEP) { return has_flag(policy, StoragePolicy::TRNC) or has_flag(policy, StoragePolicy::RTES); }
        throw except::logic_error("Storage policy [{}] has not been implemented for event [{}]", enum2sv(policy), enum2sv(sinfo.storage_event));
    }

    void save::bootstrap_meta_log(std::unordered_map<std::string, AlgorithmStatus> &save_log, const h5pp::File &h5file, std::string_view state_prefix) {
        if(save_log.empty()) {
            try {
                AlgorithmStatus status;
                if(h5file.link("common/status").exists()) status = h5file.attribute("common/status", state_prefix).read<AlgorithmStatus>();
                save_log.insert(std::make_pair(state_prefix, status));
            } catch(const std::exception &ex) { tools::log->warn("Could not bootstrap save_log for {}: {}", state_prefix, ex.what()); }
        }
    }

    void save::status(h5pp::File &h5file, const StorageInfo &sinfo, const AlgorithmStatus &status) {
        if(not should_save(sinfo, settings::storage::table::status::policy)) return;
        auto t_hdf = tid::tic_scope("status", tid::level::highest);
        sinfo.assert_well_defined();

        // Define the table
        std::string table_path = fmt::format("{}/status", sinfo.get_state_prefix());

        // Check if the current entry has already been appended
        auto attrs = tools::common::h5::save::get_save_attrs(h5file, table_path);
        if(attrs == sinfo) return;
        // if(attrs.link_exists) {
        //      auto type_info = h5file.getTypeInfoDataset(table_path);
        //      if(type_info.h5Size.value() != H5Tget_size(h5pp_table_algorithm_status::get_h5t())) {
        //          tools::log->warn("AlgorithmStatus: table size mismatch | replacing ...");
        //          h5file.deleteLink(table_path);
        //          h5file.createTable(h5pp_table_algorithm_status::get_h5t(), table_path, "Algorithm Status");
        //          attrs = tools::common::h5::save::get_save_attrs(h5file, table_path);
        //      }
        // }

        if(!attrs.link_exists) { h5file.table(table_path).create(h5pp_table_algorithm_status::get_h5t(), "Algorithm Status"); }
        auto offset = tools::common::h5::save::get_table_offset(h5file, table_path, sinfo, attrs);
        tools::log->trace("Writing to table: {} | event {} | offset {} | policy {}", table_path, enum2sv(sinfo.storage_event), offset,
                          flag2str(settings::storage::table::status::policy));
        h5file.table(table_path).writeRecords(status, offset);
        h5file.attribute(sinfo.get_state_prefix(), "status_is_saved").write(table_path);
        save::set_save_attrs(h5file, table_path, sinfo);
    }

    void save::memory(h5pp::File &h5file, const StorageInfo &sinfo) {
        if(not should_save(sinfo, settings::storage::table::memory::policy)) return;
        auto t_hdf = tid::tic_scope("mem", tid::level::highest);
        sinfo.assert_well_defined();

        // Define the table
        std::string table_path = fmt::format("{}/memory", sinfo.get_state_prefix());

        // Check if the current entry has already been appended
        auto attrs = tools::common::h5::save::get_save_attrs(h5file, table_path);
        if(not attrs.link_exists) h5file.table(table_path).create(h5pp_table_memory_usage::get_h5t(), "Memory usage");
        if(attrs == sinfo) return;
        auto offset = tools::common::h5::save::get_table_offset(h5file, table_path, sinfo, attrs);

        // Define the table entry
        h5pp_table_memory_usage::table memory_entry{};
        memory_entry.iter     = sinfo.iter;
        memory_entry.step     = sinfo.step;
        memory_entry.position = sinfo.position;
        memory_entry.event    = sinfo.storage_event;
        memory_entry.bond_lim = sinfo.bond_lim;
        memory_entry.rss      = debug::mem_rss_in_mb();
        memory_entry.hwm      = debug::mem_hwm_in_mb();
        memory_entry.vm       = debug::mem_vm_in_mb();
        tools::log->trace("Writing to table: {} | event {} | offset {} | policy {}", table_path, enum2sv(sinfo.storage_event), offset,
                          flag2str(settings::storage::table::memory::policy));
        h5file.table(table_path).writeRecords(memory_entry, offset);
        save::set_save_attrs(h5file, table_path, sinfo);
    }

    void save::timer(h5pp::File &h5file, const StorageInfo &sinfo) {
        if(not should_save(sinfo, settings::storage::table::timers::policy)) return;
        auto t_timers = tid::tic_token("timers", tid::level::higher);

        // Define the table
        auto table_path = fmt::format("{}/timers", sinfo.get_state_prefix());
        auto attrs      = tools::common::h5::save::get_save_attrs(h5file, table_path);
        if(not attrs.link_exists) h5file.table(table_path).create(h5pp_ur::get_h5t(), fmt::format("{} Timings", sinfo.algo_name));
        if(attrs == sinfo) return;

        // Make a table entry
        auto tid_tree    = tid::search(sinfo.algo_name);
        auto table_items = std::vector<h5pp_ur::item>{};
        table_items.reserve(tid_tree.size());
        for(const auto &[i, t] : iter::enumerate(tid_tree)) {
            if(settings::storage::table::timers::level == tid::level::normal and t->get_level() > tid::level::normal) continue;
            if(settings::storage::table::timers::level == tid::level::higher and t->get_level() > tid::level::higher) continue;
            if(settings::storage::table::timers::level == tid::level::highest and t->get_level() > tid::level::highest) continue;
            table_items.emplace_back(h5pp_ur::item{t.key, t->get_time(), t.sum, t.frac * 100, t->get_time_avg(), t->get_level(), t->get_tic_count()});
        }
        tools::log->trace("Writing to table: {} | event {} | policy {}", table_path, enum2sv(sinfo.storage_event),
                          flag2str(settings::storage::table::timers::policy));
        h5file.table(table_path).writeRecords(table_items, 0);
        save::set_save_attrs(h5file, table_path, sinfo);
    }
    std::optional<std::string> find::find_duplicate_save(const h5pp::File &h5file, std::string_view state_prefix, const AlgorithmStatus &status) {
        if(not h5file.link("common/status").exists()) return std::nullopt;
        if(not h5file.link("common/state_root").exists()) return std::nullopt;
        AlgorithmStatus h5_status;
        for(const auto &h5_state_prefix : h5file.link("common/status").getAttributeNames()) {
            if(state_prefix == h5_state_prefix) continue; // Skip self
            auto h5_state_root_exists = h5file.attribute("common/state_root", h5_state_prefix).exists();
            if(not h5_state_root_exists) return std::nullopt;

            auto h5_state_root = h5file.attribute("common/state_root", h5_state_prefix).read<std::string>();
            if(state_prefix.find(h5_state_root) != std::string_view::npos) {
                // We have a match! A state on file with the same root as the given state prefix
                // A state_prefix is something like xDMRG/state_0/checkpoint/iter_last
                // A state_root   is something like xDMRG/state_0
                // If roots match they are trying to describe the same state.

                // Now read the status of the found state prefix
                h5file.attribute("common/status", h5_state_prefix)
                    .readInto(h5_status, h5pp::AttributeReadOptions{.h5Type = h5pp_table_algorithm_status::get_h5t()});

                if(status.algo_type != h5_status.algo_type) continue;
                if(status.iter != h5_status.iter) continue;
                if(status.step != h5_status.step) continue;
                if(status.position != h5_status.position) continue;
                if(status.bond_lim != h5_status.bond_lim) continue;
                // We have a match: Saving state_prefix would create a duplicate of h5_state_prefix!
                return h5_state_prefix;
            }
        }
        return std::nullopt;
    }

    StorageAttrs save::get_save_attrs(const h5pp::File &h5file, std::string_view link_path) {
        StorageAttrs attrs;
        attrs.link_exists = h5file.link(link_path).exists();
        if(attrs.link_exists) {
            auto iter = h5file.attribute(link_path, "iter").read<std::optional<uint64_t>>();
            auto step = h5file.attribute(link_path, "step").read<std::optional<uint64_t>>();
            auto blim = h5file.attribute(link_path, "bond_lim").read<std::optional<int64_t>>();
            auto bmax = h5file.attribute(link_path, "bond_max").read<std::optional<int64_t>>();
            auto trnc = h5file.attribute(link_path, "trnc_lim").read<std::optional<double>>();
            auto evnt = h5file.attribute(link_path, "storage_event").read<std::optional<StorageEvent>>();
            if(iter) attrs.iter = iter.value();
            if(step) attrs.step = step.value();
            if(blim) attrs.bond_lim = blim.value();
            if(bmax) attrs.bond_max = bmax.value();
            if(trnc) attrs.trnc_lim = trnc.value();
            if(evnt) attrs.storage_event = evnt.value();
        }
        return attrs;
    }
    void save::set_save_attrs(h5pp::File &h5file, std::string_view link_path, const StorageAttrs &info) {
        bool link_exists = info.link_exists or h5file.link(link_path).exists();
        if(link_exists) {
            h5file.attribute(link_path, "iter").write(info.iter);
            h5file.attribute(link_path, "step").write(info.step);
            h5file.attribute(link_path, "bond_lim").write(info.bond_lim);
            h5file.attribute(link_path, "bond_max").write(info.bond_max);
            h5file.attribute(link_path, "trnc_lim").write(info.trnc_lim);
            h5file.attribute(link_path, "storage_event").write(info.storage_event, h5pp::AttributeWriteOptions{.h5Type = h5_enum_storage_event::get_h5t()});
        }
    }
    void save::set_save_attrs(h5pp::File &h5file, std::string_view link_path, const StorageInfo &sinfo) {
        bool link_exists = h5file.link(link_path).exists();
        if(link_exists) {
            h5file.attribute(link_path, "iter").write(sinfo.iter);
            h5file.attribute(link_path, "step").write(sinfo.step);
            h5file.attribute(link_path, "bond_lim").write(sinfo.bond_lim);
            h5file.attribute(link_path, "bond_max").write(sinfo.bond_max);
            h5file.attribute(link_path, "trnc_lim").write(sinfo.trnc_lim);
            h5file.attribute(link_path, "storage_event").write(sinfo.storage_event, h5pp::AttributeWriteOptions{.h5Type = h5_enum_storage_event::get_h5t()});
        }
    }
    void save::initial_state_attrs(h5pp::File &h5file, const StorageInfo &sinfo) {
        if(sinfo.storage_event != StorageEvent::INIT) return;
        auto state_prefix = sinfo.get_state_prefix();
        h5file.group(state_prefix).create();
        // Save the initial state pattern (rather than the MPS itself) and the initial state type
        h5file.attribute(state_prefix, "initial_state").write(enum2sv(settings::state::init::initial_state));
        h5file.attribute(state_prefix, "initial_domain").write(enum2sv(settings::state::init::initial_domain));
        h5file.attribute(state_prefix, "initial_axis").write(settings::state::init::initial_axis);
        h5file.attribute(state_prefix, "target_axis").write(settings::state::sector::target_axis);
        if(!settings::state::init::initial_pattern.empty()) { h5file.attribute(state_prefix, "initial_pattern").write(settings::state::init::initial_pattern); }
    }

    void save::resume_attrs(h5pp::File &h5file, const StorageInfo &sinfo) {
        using enum StorageEvent;

        if(has_any_flags(sinfo.storage_event, INIT, MODEL, EMIN, PROJECTION, BOND_UPDATE, TRNC_UPDATE, ITERATION, FINISHED)) {
            auto state_prefix = sinfo.get_state_prefix();
            // Determine whether enough is stored about this state for the algorithm to resume
            auto mps_is_saved   = h5file.attribute(state_prefix, "mps_is_saved").read<std::optional<std::string>>();
            auto model_is_saved = h5file.attribute(state_prefix, "model_is_saved").read<std::optional<std::string>>();
            if(not mps_is_saved.has_value()) {
                auto mps_info = resume::find_fully_stored_mps(h5file, state_prefix);
                if(not mps_info.empty()) {
                    mps_is_saved = mps_info.back().pfx;
                    h5file.attribute(state_prefix, "mps_is_saved").write(mps_is_saved.value());
                }
            }
            if(not model_is_saved.has_value() and h5file.link(fmt::format("{}/model/hamiltonian", enum2sv(sinfo.algo_type))).exists()) {
                model_is_saved = fmt::format("{}/model/hamiltonian", enum2sv(sinfo.algo_type));
                h5file.attribute(state_prefix, "model_is_saved").write(model_is_saved.value());
            }
            h5file.attribute(state_prefix, "algorithm_can_resume").write(mps_is_saved.has_value() and model_is_saved.has_value());
            h5file.attribute(state_prefix, "algorithm_has_finished").write(sinfo.algorithm_has_finished);
            h5file.attribute(state_prefix, "algorithm_has_succeeded").write(sinfo.algorithm_has_succeeded);
            h5file.attribute(state_prefix, "algorithm_stop").write(enum2sv(sinfo.algo_stop));
        }
    }

    hsize_t save::get_table_offset(const h5pp::File &h5file, std::string_view table_path, const StorageInfo &sinfo, const StorageAttrs &attrs) {
        // Get the table index where we should append the current entry
        auto dims   = h5file.dataset(table_path).getInfo().dsetDims.value();
        auto offset = dims.back();

        // Some types of events are not indexed by iteration number
        if(sinfo.storage_event == StorageEvent::RBDS_STEP) {
            auto status_path = fmt::format("{}/{}", sinfo.get_state_prefix(), "status");
            if(h5file.link(status_path).exists()) {
                auto events = h5file.table(status_path).readField<std::vector<StorageEvent>>("event", h5pp::TableSelection::ALL);
                auto bonds  = h5file.table(status_path).readField<std::vector<long>>("bond_lim", h5pp::TableSelection::ALL);
                for(size_t idx = 0; idx < std::min(events.size(), bonds.size()); ++idx) {
                    auto event    = events[idx];
                    auto bond_lim = bonds[idx];
                    if(event == sinfo.storage_event and sinfo.bond_lim == bond_lim) offset = idx;
                }
            }
            return offset;
        }
        if(sinfo.storage_event == StorageEvent::RTES_STEP) {
            auto status_path = fmt::format("{}/{}", sinfo.get_state_prefix(), "status");
            if(h5file.link(status_path).exists()) {
                auto events = h5file.table(status_path).readField<std::vector<StorageEvent>>("event", h5pp::TableSelection::ALL);
                auto truncs = h5file.table(status_path).readField<std::vector<double>>("trnc_lim", h5pp::TableSelection::ALL);
                for(size_t idx = 0; idx < std::min(events.size(), truncs.size()); ++idx) {
                    auto event    = events[idx];
                    auto trnc_lim = truncs[idx];
                    if(event == sinfo.storage_event and std::abs(sinfo.trnc_lim - trnc_lim) < 1e-12) offset = idx; // Found an existing record
                }
            }
            return offset;
        }
        auto istable = h5file.attribute(table_path, "CLASS").read<std::optional<std::string>>() == "TABLE";
        if(!istable) return offset;
        bool replace = has_flag(sinfo.get_table_storage_policy(table_path), StoragePolicy::REPLACE);
        if(replace) {
            // Try to find the last occurrence of this event type, to replace it
            if(h5file.table(table_path).fieldExists("event")) {
                auto events = h5file.table(table_path).readField<std::vector<StorageEvent>>("event", h5pp::TableSelection::ALL);
                offset      = events.size(); // This should point one past the latest table entry, so that we append
                for(const auto &[off, evn] : iter::enumerate_reverse(events)) {
                    if(evn == sinfo.storage_event) {
                        offset = off;
                        break;
                    }
                }
                return offset;
            }
        } else {
            // In this case we are saving everything, unless it is a duplicate
            if(sinfo.iter > attrs.iter) {
                // The current iter is later than any of the entries in the table, so we just append
                return dims.front();
            } else {
                // The current iter may already have been written, so we should compare with existing
                if(h5file.table(table_path).fieldExists("event") and h5file.table(table_path).fieldExists("iter")) {
                    auto events = h5file.table(table_path).readField<std::vector<StorageEvent>>("event", h5pp::TableSelection::ALL);
                    auto iters  = h5file.table(table_path).readField<std::vector<uint64_t>>("iter", h5pp::TableSelection::ALL);
                    offset      = events.size(); // This should point one past the latest table entry, so that we append
                    for(const auto &[off, evn] : iter::enumerate_reverse(events)) {
                        auto iter = iters.at(off);
                        if(evn == sinfo.storage_event and iter == sinfo.iter) {
                            // We have a match. We can overwrite this entry!
                            offset = off;
                            break;
                        }
                    }
                    return offset;
                }
            }
        }
        return offset;
    }
}
