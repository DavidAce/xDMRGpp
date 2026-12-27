#include "algorithms/AlgorithmLauncher.h"
#include "algorithms/fdmrg.h"
#include "algorithms/flbit.h"
#include "algorithms/idmrg.h"
#include "algorithms/itebd.h"
#include "algorithms/xdmrg.h"
#include "config/enums/FileCollisionPolicy.h"
#include "config/enums/FileResumePolicy.h"
#include "config/enums/ResumePolicy.h"
#include "config/enums/ScalarType.h"
#include "config/settings.h"
#include "debug/exceptions.h"
#include "debug/info.h"
#include "env/environment.h"
#include "general/iter.h"
#include "math/rnd.h"
#include "tensors/state/StateFinite.h"
#include "tools/common/h5.h"
#include "tools/common/log.h"
#include "tools/common/prof.h"
#include <cstdlib>
#include <h5pp/h5pp.h>
#include <memory>

AlgorithmLauncher::AlgorithmLauncher() {
    tools::log = tools::Logger::setLogger("xDMRG++ launch", settings::console::loglevel, settings::console::timestamp);
    // Called in reverse order
    std::atexit(debug::print_mem_usage);
    std::atexit(tools::common::timer::print_timers);
    std::at_quick_exit(debug::print_mem_usage);
    std::at_quick_exit(tools::common::timer::print_timers);

    start_h5file();
    setup_temp_path();
}

void AlgorithmLauncher::start_h5file() {
    // There are two possibilities depending on settings::storage::output_filename
    // 1) The .h5 file exists
    //    It is important to honor settings::storage::file_policy
    //      A) Load simulation state from existing .h5, resume the simulation and continue appending data to the same file.
    //      B) Load simulation state from existing .h5, resume the simulation but add new data to a new file.
    //      C) Remove the .h5 file and start from scratch (i.e. go to 2))

    // 2) The .h5 file does not exist yet -> start new simulation

    if(h5pp::fs::exists(settings::storage::output_filepath)) {
        tools::log->info("Found an existing HDF5 file: [{}] | policy {}", settings::storage::output_filepath,
                         enum2sv(settings::storage::file_collision_policy));
        switch(settings::storage::file_collision_policy) {
            case FileCollisionPolicy::REVIVE:
            case FileCollisionPolicy::RESUME: {
                // Inspecting the file in READWRITE mode updates the file modification time stamp.
                // Therefore, we must first inspect the file in READONLY mode, then reopen in READWRITE.
                // If the file is somehow damaged or invalid, we simply truncate it and start from scratch.

                try {
                    h5file = std::make_shared<h5pp::File>(settings::storage::output_filepath, h5pp::FileAccess::READONLY);
                    tools::log->info("Checking if the HDF5 file is valid: [{}]", settings::storage::output_filepath);
                    if(not h5file->fileIsValid())
                        throw except::runtime_error("The HDF5 file is not valid: {}", fmw::wrap(settings::storage::output_filepath));

                    // Let's first consider the new resume check method, which looks for attributes in the state_prefix.
                    auto states_that_may_resume = tools::common::h5::resume::find_states_that_may_resume(*h5file, settings::storage::resume_policy);
                    if(states_that_may_resume.empty()) {
                        tools::log->info("Could not find any resumable states");
                    } else {
                        // We did find states that may be resumed using the new method.
                        tools::log->info("Found resumable states. Attempting to open file with READWRITE access");
                        h5file = std::make_shared<h5pp::File>(settings::storage::output_filepath, h5pp::FileAccess::READWRITE);
                        break;
                    }

                    // If we get to this point we should try the old method.
                    // If the file has a fully processed set of simulations, then [common/finished_all] = true,
                    // in which case we consult settings::storage::file_resume_policy, to either exit or keep going
                    // and consult .cfg if there is anything more to be done.

                    if(not h5file->link("common/finished_all").exists())
                        throw except::runtime_error("Could not find link common/finished_all in file: {}", fmw::wrap(settings::storage::output_filepath));
                    auto finished_all = h5file->dataset("common/finished_all").read<bool>();

                    // For fLBIT simulations we can check if we actually got the expected number of iterations
                    auto time_num_steps    = h5file->attribute("fLBIT/state_real", "time_num_steps").read<std::optional<size_t>>();
                    auto measurements_iter = h5file->attribute("fLBIT/state_real/measurements", "iter").read<std::optional<size_t>>();
                    if(time_num_steps.has_value() and measurements_iter.has_value()) {
                        if(measurements_iter.value() < time_num_steps.value()) {
                            tools::log->info("Detected missing iterations in 'fLBIT/state_real'");
                            finished_all = false;
                        }
                    }
                    if(settings::storage::file_resume_policy == FileResumePolicy::FAST and finished_all) {
                        tools::log->info("Detected file_resume_policy == FileResumePolicy::FAST");
                        tools::log->info("Detected [common/finished_all] = true");
                        tools::log->info("All simulations have finished. Nothing more to do.");
                        exit(0);
                    }
                    tools::log->info("Found dataset [finished_all = {}]. Attempting to open file with READWRITE access", finished_all);
                    h5file = std::make_shared<h5pp::File>(settings::storage::output_filepath, h5pp::FileAccess::READWRITE);
                } catch(const std::exception &ex) {
                    tools::log->error("Failed to recover simulation with policy [{}]: {}", enum2sv(settings::storage::file_collision_policy), ex.what());
                    if(settings::storage::file_collision_policy == FileCollisionPolicy::REVIVE) {
                        tools::log->info("Truncating file [{}]", settings::storage::output_filepath);
                        h5file = std::make_shared<h5pp::File>(settings::storage::output_filepath, h5pp::FileAccess::REPLACE);
                    } else
                        throw;
                }
                break;
            }
            case FileCollisionPolicy::RENAME: {
                h5file                   = std::make_shared<h5pp::File>(settings::storage::output_filepath, h5pp::FileAccess::RENAME);
                std::string new_filepath = h5file->getFilePath();
                tools::log->info("Renamed output file: [{}] -> [{}]", settings::storage::output_filepath, new_filepath);
                settings::storage::output_filepath = new_filepath;
                break;
            }
            case FileCollisionPolicy::BACKUP: {
                h5file = std::make_shared<h5pp::File>(settings::storage::output_filepath, h5pp::FileAccess::BACKUP);
                tools::log->info("Renamed existing file: [{}] -> [{}]", settings::storage::output_filepath, settings::storage::output_filepath + ".bak");
                break;
            }
            case FileCollisionPolicy::REPLACE: {
                h5file = std::make_shared<h5pp::File>(settings::storage::output_filepath, h5pp::FileAccess::REPLACE);
                tools::log->info("Replaced the existing file: [{}]", settings::storage::output_filepath);
                break;
            }
        }
    } else {
        h5file = std::make_shared<h5pp::File>(settings::storage::output_filepath, h5pp::FileAccess::COLLISION_FAIL);
    }
    h5file->setCompressionLevel(settings::storage::compression_level);
    if(h5file) h5file->dataset("common/finished_all").write(false);

    // Put git metadata in file
    h5file->dataset(".env/xDMRG++/exec/datetime").write(debug::datetime());
    h5file->dataset(".env/xDMRG++/exec/hostname").write(debug::hostname());
    h5file->dataset(".env/xDMRG++/exec/cpu_type").write(debug::cpu_info());
    h5file->dataset(".env/xDMRG++/build/datetime").write(env::build::datetime);
    h5file->dataset(".env/xDMRG++/build/hostname").write(env::build::hostname);
    h5file->dataset(".env/xDMRG++/build/cpu_type").write(env::build::cpu_type);
    h5file->dataset(".env/xDMRG++/build/os_name").write(env::build::os_name);
    h5file->dataset(".env/xDMRG++/build/os_release").write(env::build::os_release);
    h5file->dataset(".env/xDMRG++/build/os_version").write(env::build::os_version);
    h5file->dataset(".env/xDMRG++/build/os_platform").write(env::build::os_platform);
    h5file->dataset(".env/xDMRG++/build/compiler").write(env::build::compiler);
    h5file->dataset(".env/xDMRG++/build/compiler_flags").write(env::build::compiler_flags);
    h5file->dataset(".env/xDMRG++/build/linker_flags").write(env::build::linker_flags);
    h5file->dataset(".env/xDMRG++/git/branch").write(env::git::branch);
    h5file->dataset(".env/xDMRG++/git/commit").write(env::git::commit_hash);
    h5file->dataset(".env/xDMRG++/git/revision").write(env::git::revision);
    h5file->dataset("common/seed").write(settings::input::seed);
    h5file->dataset("common/config_filename").write(settings::input::config_filename);
}

void AlgorithmLauncher::setup_temp_path() {
    if(not h5file) return tools::log->warn("Can't set temporary path to a nullptr h5pp file");

    settings::storage::tmp::hdf5_final_path = h5file->getFilePath();
    if(not settings::storage::use_temp_dir) return;
    if(not h5pp::fs::exists(settings::storage::output_filepath))
        throw std::runtime_error("Can't set temporary path to non-existent file path: " + settings::storage::output_filepath);

    tools::common::h5::tmp::register_new_file(settings::storage::output_filepath);
    settings::storage::tmp::hdf5_final_path = tools::common::h5::tmp::get_original_filepath(h5file->getFilePath());
    settings::storage::tmp::hdf5_temp_path  = tools::common::h5::tmp::get_temporary_filepath(h5file->getFilePath());
    tools::log->info("Moving to temporary path [{}] --> [{}]", settings::storage::tmp::hdf5_final_path, settings::storage::tmp::hdf5_temp_path);
    h5file->moveFileTo(settings::storage::tmp::hdf5_temp_path, h5pp::FileAccess::REPLACE);
}

void AlgorithmLauncher::run_algorithms() {
    if(h5file) h5file->dataset("common/finished_all").write(false);
    switch(settings::precision::algoScalar) {
        #if defined(DMRG_ENABLE_FP32)
        case ScalarType::FP32: {
            run_idmrg<fp32>();
            run_fdmrg<fp32>();
            run_flbit<fp32>();
            run_xdmrg<fp32>();
            run_itebd<fp32>();
            break;
        }
        #endif
        #if defined(DMRG_ENABLE_FP64)
        case ScalarType::FP64: {
            run_idmrg<fp64>();
            run_fdmrg<fp64>();
            run_flbit<fp64>();
            run_xdmrg<fp64>();
            run_itebd<fp64>();
            break;
        }
        #endif
        #if defined(DMRG_ENABLE_FP80)
        case ScalarType::FP80: {
            run_idmrg<fp80>();
            run_fdmrg<fp80>();
            run_flbit<fp80>();
            run_xdmrg<fp80>();
            run_itebd<fp80>();
            break;
        }
        #endif
        #if defined(DMRG_ENABLE_FP128)
        case ScalarType::FP128: {
            run_idmrg<fp128>();
            run_fdmrg<fp128>();
            run_flbit<fp128>();
            run_xdmrg<fp128>();
            run_itebd<fp128>();
            break;
        }
        #endif
        #if defined(DMRG_ENABLE_CX32)
        case ScalarType::CX32: {
            run_idmrg<cx32>();
            run_fdmrg<cx32>();
            run_flbit<cx32>();
            run_xdmrg<cx32>();
            run_itebd<cx32>();
            break;
        }
        #endif
        #if defined(DMRG_ENABLE_CX64)
        case ScalarType::CX64: {
            run_idmrg<cx64>();
            run_fdmrg<cx64>();
            run_flbit<cx64>();
            run_xdmrg<cx64>();
            run_itebd<cx64>();
            break;
        }
        #endif
        #if defined(DMRG_ENABLE_CX80)
        case ScalarType::CX80: {
            run_idmrg<cx80>();
            run_fdmrg<cx80>();
            run_flbit<cx80>();
            run_xdmrg<cx80>();
            run_itebd<cx80>();
            break;
        }
        #endif
        #if defined(DMRG_ENABLE_CX128)
        case ScalarType::CX128: {
            run_idmrg<cx128>();
            run_fdmrg<cx128>();
            run_flbit<cx128>();
            run_xdmrg<cx128>();
            run_itebd<cx128>();
            break;
        }
        #endif
        default: throw except::runtime_error("Scalar type [{}] was not enabled in this build", enum2sv(settings::precision::algoScalar));
    }

    if(h5file) {
        h5file->dataset("common/finished_all").write(true);
        tools::log->info("Simulation data written to file: {}", settings::storage::tmp::hdf5_final_path);
    }
    tools::log->info("All simulations finished");
}
template<typename Scalar>
void AlgorithmLauncher::run_idmrg() {
    if(settings::idmrg::on) {
        idmrg<Scalar> idmrg(h5file);
        idmrg.run();
    }
}

template<typename Scalar>
void AlgorithmLauncher::run_fdmrg() {
    if(settings::fdmrg::on) {
        fdmrg<Scalar> fdmrg(h5file);
        fdmrg.run();
    }
}

template<typename Scalar>
void AlgorithmLauncher::run_flbit() {
    if(settings::flbit::on) {
        if constexpr(std::is_same_v<Scalar, cx64>) {
            try {
                flbit<Scalar> algo(h5file);
                algo.run();
            } catch(const except::resume_error &ex) {
                tools::log->error("Failed to resume simulation: {}", ex.what());

                if(settings::storage::file_collision_policy != FileCollisionPolicy::REVIVE) throw;

                auto stale_path = h5file ? h5file->getFilePath() : settings::storage::output_filepath;
                tools::log->warn("Truncating file [{}]", stale_path);

                if(h5pp::fs::exists(stale_path)) h5pp::fs::remove(stale_path);
                if(stale_path != settings::storage::output_filepath and h5pp::fs::exists(settings::storage::output_filepath))
                    h5pp::fs::remove(settings::storage::output_filepath);

                rnd::seed(settings::input::seed);
                start_h5file();
                setup_temp_path();

                flbit<Scalar> revived(h5file);
                revived.run();
            }

        } else {
            throw except::runtime_error("flbit is only supported for cx64. Got [{}]", sfinae::type_name<Scalar>());
        }
    }
}

template<typename Scalar>
void AlgorithmLauncher::run_xdmrg() {
    try {
        xdmrg<Scalar> algo(h5file);
        algo.run();
    } catch(const except::resume_error &ex) {
        tools::log->error("Failed to resume simulation: {}", ex.what());

        if(settings::storage::file_collision_policy != FileCollisionPolicy::REVIVE) throw;

        auto stale_path = h5file ? h5file->getFilePath() : settings::storage::output_filepath;
        tools::log->warn("Truncating file [{}]", stale_path);

        if(h5pp::fs::exists(stale_path)) h5pp::fs::remove(stale_path);
        if(stale_path != settings::storage::output_filepath and h5pp::fs::exists(settings::storage::output_filepath))
            h5pp::fs::remove(settings::storage::output_filepath);

        rnd::seed(settings::input::seed);
        start_h5file();
        setup_temp_path();

        xdmrg<Scalar> revived(h5file);
        revived.run();
    }
}

template<typename Scalar>
void AlgorithmLauncher::run_itebd() {
    if(settings::itebd::on) {
        if constexpr(std::is_same_v<Scalar, cx64>) {
            itebd<Scalar> itebd(h5file);
            itebd.run();
        } else {
            throw except::runtime_error("itebd is only supported for cx64. Got [{}]", sfinae::type_name<Scalar>());
        }
    }
}
