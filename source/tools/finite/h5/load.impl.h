#pragma once
#include "algorithms/AlgorithmStatus.h"
#include "config/enums/AlgorithmType.h"
#include "config/enums/ModelType.h"
#include "config/enums/ResetReason.h"
#include "config/settings.h"
#include "debug/exceptions.h"
#include "io/hdf5_types.h"
#include "math/float.h"
#include "math/num.h"
#include "math/tenx.h"
#include "tensors/model/ModelFinite.h"
#include "tensors/site/mpo/MpoSite.h"
#include "tensors/site/mps/MpsSite.h"
#include "tensors/state/StateFinite.h"
#include "tensors/TensorsFinite.h"
#include "tid/tid.h"
#include "tools/common/h5.h"
#include "tools/common/log.h"
#include "tools/finite/h5.h"
#include "tools/finite/measure/hamiltonian.h"
#include "tools/finite/mps.h"
#include "tools/finite/pos.h"
#include "tools/finite/print.h"
#include <complex>
#include <typeindex>
#include <h5pp/h5pp.h>

// Load model, state and simulation status from HDF5
template<typename Scalar>
void tools::finite::h5::load::simulation(const h5pp::File &h5file, std::string_view state_prefix, TensorsFinite<Scalar> &tensors, AlgorithmStatus &status,
                                         AlgorithmType algo_type) {
    try {
        if(algo_type == AlgorithmType::fLBIT) {
            // To successfully load a simulation there has to be a clearly defined initial state, either a pattern or an initial state selection
            tensors = TensorsFinite<Scalar>(algo_type, settings::model::model_type, settings::model::model_size, 0);
            tools::common::h5::load::initial_state_attrs(h5file, state_prefix, settings::state::init::initial_pattern);
            tensors.initialize_state(ResetReason::INIT, settings::state::init::initial_state,
                                     tools::finite::mps::StateInitConfig{.domain             = settings::state::init::initial_domain,
                                                                         .axis             = settings::state::init::initial_axis,
                                                                         .use_eigenspinors = settings::state::init::use_eigenspinors,
                                                                         .bond_lim         = status.bond_lim,
                                                                         .pattern          = settings::state::init::initial_pattern});
            tools::common::h5::load::status(h5file, state_prefix, status);
            tools::finite::h5::load::model(h5file, algo_type, *tensors.model);
            tools::common::h5::load::timer(h5file, state_prefix, status);
            tools::finite::h5::load::validate(h5file, state_prefix, tensors, status, algo_type);
        } else {
            // To successfully load a simulation there has to be an MPS
            tensors = TensorsFinite<Scalar>(algo_type, settings::model::model_type, settings::model::model_size, 0);
            MpsInfo info;
            tools::finite::h5::load::state(h5file, state_prefix, *tensors.state, info);
            tools::common::h5::load::status(h5file, state_prefix, status, info);
            tools::finite::h5::load::model(h5file, algo_type, *tensors.model);
            tools::common::h5::load::timer(h5file, state_prefix, status);
            tools::finite::h5::load::validate(h5file, state_prefix, tensors, status, algo_type);
        }
    } catch(const std::exception &ex) { throw except::load_error("error loading from state prefix [{}]: {}", state_prefix, ex.what()); }
}

namespace {
    template<typename Scalar, int Rank, typename Stored, typename Source>
    Eigen::Tensor<Scalar, Rank> read_mps_components(const Source &source, std::string_view name) {
        // Read the stored scalar type so h5pp can handle the Eigen layout and check the element size.
        auto tensor = source.template read<Eigen::Tensor<Stored, Rank>>();
        if constexpr(std::is_same_v<Scalar, Stored>) {
            return tensor;
        } else if constexpr(sfinae::is_std_complex_v<Stored> && !sfinae::is_std_complex_v<Scalar>) {
            // Judge roundoff at the precision of the running simulation.
            const auto &converted = tenx::asScalarType<std::complex<Scalar>>(tensor);
            if(not tenx::isApproxReal(converted, settings::numeric::imag_tolerance<Scalar>()))
                throw except::load_error("Cannot load [{}] into a real MPS: imaginary components exceed numeric::max_imag_slack", name);
            return converted.real();
        } else {
            return tensor.template cast<Scalar>();
        }
    }

    template<typename Scalar, int Rank, typename Source>
    Eigen::Tensor<Scalar, Rank> read_mps_tensor(const Source &source, std::string_view name) {
        const auto info = source.getTypeInfo();
        if(info.h5Rank != Rank) throw except::load_error("Expected rank {} for [{}]", Rank, name);
        const auto type = info.cppTypeIndex.value();
        if(type == typeid(fp32)) return read_mps_components<Scalar, Rank, fp32>(source, name);
        if(type == typeid(fp64)) return read_mps_components<Scalar, Rank, fp64>(source, name);
        if(type == typeid(fp80)) return read_mps_components<Scalar, Rank, fp80>(source, name);
        if(type == typeid(cx32)) return read_mps_components<Scalar, Rank, cx32>(source, name);
        if(type == typeid(cx64)) return read_mps_components<Scalar, Rank, cx64>(source, name);
        if(type == typeid(cx80)) return read_mps_components<Scalar, Rank, cx80>(source, name);
#if defined(H5PP_USE_FLOAT128)
        if(type == typeid(h5pp::fp128)) return read_mps_components<Scalar, Rank, h5pp::fp128>(source, name);
        if(type == typeid(h5pp::cx128)) return read_mps_components<Scalar, Rank, h5pp::cx128>(source, name);
#endif
        throw except::load_error("Unsupported MPS scalar type for [{}]: {}", name, info.cppTypeName.value_or("unknown"));
    }
}

template<typename Scalar>
void tools::finite::h5::load::state(const h5pp::File &h5file, std::string_view state_prefix, StateFinite<Scalar> &state, MpsInfo &info) {
    try {
        // To successfully load a state there has to be an MPS with StorageLevel::FULL
        auto mps_info = tools::common::h5::resume::find_fully_stored_mps(h5file, state_prefix);
        if(mps_info.empty()) throw except::load_error("No mps with StorageLevel::FULL are stored under [{}]", state_prefix);
        info            = mps_info.back();
        auto model_size = h5file.attribute(info.pfx, "model_size").read<size_t>();
        auto algo_type  = h5file.attribute(info.pfx, "algo_type").read<AlgorithmType>();

        std::vector<std::unique_ptr<MpsSite<Scalar>>> sites;
        sites.reserve(model_size);
        for(long pos = 0; pos < safe_cast<long>(model_size); ++pos) {
            auto dset_M_name = fmt::format("{}/M_{}", info.pfx, pos);
            auto position    = h5file.attribute(dset_M_name, "position").read<long>();
            if(position != pos) { throw except::load_error("MPS position mismatch: dataset {} has position {} but expected {}", dset_M_name, position, pos); }
            auto M     = read_mps_tensor<Scalar, 3>(h5file.dataset(dset_M_name), dset_M_name);
            auto L     = read_mps_tensor<Scalar, 1>(h5file.attribute(dset_M_name, "L"), dset_M_name + "/L");
            auto error = h5file.attribute(dset_M_name, "truncation_error").read<double>();
            auto label = h5file.attribute(dset_M_name, "label").read<std::string>();
            sites.emplace_back(std::make_unique<MpsSite<Scalar>>(M, L, position, error, label));

            auto isCenter = h5file.attribute(dset_M_name, "isCenter").read<bool>();
            if(isCenter) {
                auto LC       = read_mps_tensor<Scalar, 1>(h5file.attribute(dset_M_name, "LC"), dset_M_name + "/LC");
                auto error_LC = h5file.attribute(dset_M_name, "truncation_error_LC").read<double>();
                sites.back()->set_LC(LC, error_LC);
            }
            tools::log->trace("Loaded mps: {}({})", sites.back()->get_label(), sites.back()->get_position());
        }
        state.mps_sites = std::move(sites);
        state.set_algorithm(algo_type);
        state.set_positions();
    } catch(const std::exception &ex) { throw except::load_error("load state error: {}", ex.what()); }
}
template<typename Scalar>
void tools::finite::h5::load::model(const h5pp::File &h5file, AlgorithmType algo_type, ModelFinite<Scalar> &model) {
    auto model_path = fmt::format("{}/model", enum2sv(algo_type));
    try {
        // Find the path to the model
        auto table_path = fmt::format("{}/hamiltonian", model_path);
        tools::log->info("Loading hamiltonian from table: [{}]", table_path);
        auto model_type = h5file.attribute(table_path, "model_type").read<ModelType>();
        auto model_size = h5file.attribute(table_path, "model_size").read<size_t>();
        if(model_type != settings::model::model_type)
            throw std::runtime_error(
                fmt::format("model_type [{}] != settings::model::model_type [{}]", enum2sv(model_type), enum2sv(settings::model::model_type)));
        if(model_size != settings::model::model_size)
            throw except::runtime_error("model_size [{}] != settings::model::model_size [{}]", model_size, settings::model::model_size);
        for(const auto &mpo : model.MPO) mpo->load_hamiltonian(h5file, model_path);
        for(const auto &mpo : model.MPO) tools::log->trace("Loaded mpo: {}({})", enum2sv(mpo->model_type), mpo->get_position());
        tools::log->debug("Finished loading model");
        tools::finite::print::model(model);
    } catch(const std::exception &ex) { throw except::load_error("failed to load model [{}]: {}", model_path, ex.what()); }
}

template<typename T1, typename T2, typename T3>
requires std::is_floating_point_v<T1> and std::is_floating_point_v<T2>
void compare(T1 val1, T2 val2, T3 tol, std::string_view tag) {
    if(val2 == 0) {
        tools::log->warn("Value mismatch after resume: {} = {:.16f} | expected {:.16f} | diff = {:.16f} | tol = {:.16f}", tag, val1, val2,
                         std::abs(val1 - val2), tol);
        tools::log->warn("Value 2 is zero: It may not have been initialized in the previous simulation");
        return;
    }
    if(num::gt(std::abs(val1 - val2), tol))
        throw except::runtime_error("Value mismatch after resume: {} = {:.16f} | expected {:.16f} | diff = {:.16f} | tol = {:.16f}", tag, fp(val1), fp(val2),
                                    fp(std::abs(val1 - val2)), fp(tol));
    else
        tools::log->debug("{} matches measurement on file: {:.16f} == {:.16f} | diff = {:.16f} | tol = {:.16f}", tag, val1, val2, std::abs(val1 - val2), tol);
}
template<typename Scalar>
void tools::finite::h5::load::validate(const h5pp::File &h5file, std::string_view state_prefix, TensorsFinite<Scalar> &tensors, AlgorithmStatus &status,
                                       AlgorithmType algo_type) {
    auto t_val = tid::tic_scope("validate");
    tools::log->info("Validating state: [{}]", state_prefix);
    tensors.rebuild_mpo();
    tensors.rebuild_mpo_squared();
    tools::finite::pos::activate_sites(tensors, {tensors.template get_position<size_t>()});
    tensors.rebuild_edges();
    tools::log->debug("State labels: {}", tensors.state->get_labels());
    tensors.state->clear_cache();
    tensors.state->clear_measurements();

    if(algo_type == AlgorithmType::fLBIT) {
        // Check that the time limits are the same
        tools::log->info("Validating time series: [{}]", state_prefix);
        auto time_scale          = h5file.attribute(state_prefix, "time_scale").read<std::optional<std::string>>();
        auto time_start          = h5file.attribute(state_prefix, "time_start").read<std::optional<cx64>>();
        auto time_final          = h5file.attribute(state_prefix, "time_final").read<std::optional<cx64>>();
        auto time_num_steps      = h5file.attribute(state_prefix, "time_num_steps").read<std::optional<uint64_t>>();
        auto expected_time_start = cx64(settings::flbit::time_start_real, settings::flbit::time_start_imag);
        auto expected_time_final = cx64(settings::flbit::time_final_real, settings::flbit::time_final_imag);
        if(time_scale.has_value() and time_scale.value() != enum2sv(settings::flbit::time_scale)) {
            throw except::load_error("Mismatching time scale: file {} != config {}", time_scale, enum2sv(settings::flbit::time_scale));
        }
        if(time_start.has_value() and time_start->real() != expected_time_start.real()) {
            throw except::load_error("Mismatching time start real: file {} != config {}", time_start->real(), expected_time_start.real());
        }
        if(time_start.has_value() and time_start->imag() != expected_time_start.imag()) {
            throw except::load_error("Mismatching time start imag: file {} != config {}", time_start->imag(), expected_time_start.imag());
        }
        if(time_final.has_value() and time_final->real() != expected_time_final.real()) {
            throw except::load_error("Mismatching time final real: file {} != config {}", time_final->real(), expected_time_final.real());
        }
        if(time_final.has_value() and time_final->imag() != expected_time_final.imag()) {
            throw except::load_error("Mismatching time final imag: file {} != config {}", time_final->imag(), expected_time_final.imag());
        }
        if(time_num_steps.has_value() and time_num_steps.value() != settings::flbit::time_num_steps) {
            throw except::load_error("Mismatching time num steps: file {} != config {}", time_num_steps.value(), settings::flbit::time_num_steps);
        }
        if(status.algo_time != std::clamp<double>(status.algo_time, std::abs(expected_time_start), std::abs(expected_time_final))) {
            throw except::load_error("Current status.algo_time == [{}] is outside the expected time interval [{} -> {}]", status.algo_time, expected_time_start,
                                     expected_time_final);
        }
    }

    if(algo_type != AlgorithmType::fLBIT) {
        auto measurements_path = fmt::format("{}/measurements", state_prefix);
        auto expected_measurements =
            h5file.table(measurements_path).readRecords<std::optional<typename h5pp_table_measurements_finite<Scalar>::table>>(h5pp::TableSelection::LAST);
        if(expected_measurements.has_value() and expected_measurements.value().iter == status.iter) {
            // In this case we have loaded state_real from file.
            // In the fLBIT case, the MPO's belong to state_lbit, so measuring the energy on state_real w.r.t the lbit-hamiltonian makes no sense.
            const auto &expected = expected_measurements.value();
            tools::log->debug("Validating resumed state energy: [{}]", state_prefix);
            tensors.clear_measurements();
            compare(tools::finite::measure::energy(tensors), expected.energy, 1e-5, "Energy");
            auto energy_variance_raw = tools::finite::measure::energy_variance(tensors);
            if(energy_variance_raw < RealScalar<Scalar>{0} and expected.energy_variance >= RealScalar<Scalar>{0}) {
                tools::log->debug("Skipping strict energy variance validation: raw local value {:.16e}, reported value {:.16e}", energy_variance_raw,
                                  expected.energy_variance);
            } else {
                compare(energy_variance_raw, expected.energy_variance, 1e-5, "Energy variance");
            }
        }
    }
}
