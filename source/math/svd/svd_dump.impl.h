
#pragma once
#include "../svd.h"
#include "config/blas_backend.h"
#include "config/settings.h"
#include <Eigen/src/Core/util/Macros.h>
#include <h5pp/h5pp.h>
namespace svd::internal {
    template<typename Scalar>
    DumpSVD<Scalar>::~DumpSVD() {
        if(svd_save == save::NONE) return;
        auto directory  = h5pp::fs::path(settings::storage::output_filepath).parent_path().string();
        auto filepath   = fmt::format("{}/svd-save-{}.h5", directory, settings::input::seed);
        auto file       = h5pp::File(filepath, h5pp::FileAccess::READWRITE);
        auto group_num  = 0;
        auto group_name = fmt::format("svd_{}", group_num);
        if(svd_save == save::ALL)
            while(file.link(group_name).exists()) group_name = fmt::format("svd_{}", ++group_num);
        if(svd_save == save::LAST) group_name = "svd-last";
        if(svd_save == save::FAIL) group_name = "svd-fail";
        std::string sfx;
        if(std::is_same_v<Scalar, fp32>) sfx = "fp32";
        if(std::is_same_v<Scalar, fp64>) sfx = "fp64";
        if(std::is_same_v<Scalar, fp80>) sfx = "fp80";
        if(sfinae::is_fp128_v<Scalar>) sfx = "fp128";
        if(std::is_same_v<Scalar, cx32>) sfx = "cx32";
        if(std::is_same_v<Scalar, cx64>) sfx = "cx64";
        if(std::is_same_v<Scalar, cx80>) sfx = "cx80";
        if(sfinae::is_cx128_v<Scalar>) sfx = "cx128";

        if(A.size() > 0)
            file.dataset(fmt::format("{}/A_{}", group_name, sfx)).create(A, h5pp::DatasetCreateOptions{.h5Layout = H5D_layout_t::H5D_CHUNKED}).write(A);
        if(U.size() > 0)
            file.dataset(fmt::format("{}/U_{}", group_name, sfx)).create(U, h5pp::DatasetCreateOptions{.h5Layout = H5D_layout_t::H5D_CHUNKED}).write(U);
        if(S.size() > 0)
            file.dataset(fmt::format("{}/S_{}", group_name, sfx)).create(S, h5pp::DatasetCreateOptions{.h5Layout = H5D_layout_t::H5D_CHUNKED}).write(S);
        if(VT.size() > 0)
            file.dataset(fmt::format("{}/VT_{}", group_name, sfx)).create(VT, h5pp::DatasetCreateOptions{.h5Layout = H5D_layout_t::H5D_CHUNKED}).write(VT);

        file.attribute(group_name, "seed").write(settings::input::seed);
        file.attribute(group_name, "rank_max").write(rank_max);
        file.attribute(group_name, "svd_lib").write(enum2sv(svd_lib));
        file.attribute(group_name, "svd_rtn").write(enum2sv(svd_rtn));
        file.attribute(group_name, "truncation_lim").write(truncation_lim);
        file.attribute(group_name, "switchsize_gejsv").write(switchsize_gejsv);
        file.attribute(group_name, "switchsize_gesvd").write(switchsize_gesvd);
        file.attribute(group_name, "switchsize_gesdd").write(switchsize_gesdd);
        file.attribute(group_name, "info").write(info);
        file.attribute(group_name, "truncation_error").write(truncation_error);

        if(svd_lib == svd::lib::lapack) {
            file.attribute(group_name, "blas_backend").write(std::string(::config::blas::backend_name()));
            file.attribute(group_name, "blas_backend_description").write(::config::blas::description());
        } else if(svd_lib == svd::lib::eigen) {
            auto eigen_version = fmt::format("{}.{}.{}", EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION);
            file.attribute(group_name, "Eigen Version").write(eigen_version);
        }
    }
}
