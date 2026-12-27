
unset(PKG_IS_RUNNING CACHE) # Remove from cache when this file is included
unset(PKG_INSTALL_SUCCESS CACHE) # Recheck the dependency manifests on each configure.

function(pkg_install_dependencies  package_name)
    if(NOT PKG_INSTALL_SUCCESS AND NOT PKG_IS_RUNNING)
        message(STATUS "pkg_install_dependencies running with package_name: ${package_name}")
        unset(PKG_INSTALL_SUCCESS CACHE)
        set(PKG_IS_RUNNING TRUE CACHE INTERNAL "" FORCE)
        include(${CMAKE_CURRENT_FUNCTION_LIST_DIR}/PKGInstall.cmake)

        # For the PCG random number generator
        pkg_install(pcg-cpp)

        # Iterative Eigenvalue solver for a few eigenvalues/eigenvectors using Arnoldi method.
        pkg_install(arpack-ng)

        # C++ frontend for arpack-ng. Custom find module.
        pkg_install(arpack++)

        # Eigen3 numerical library
        pkg_install(Eigen3 CMAKE_ARGS -DXDMRG_EIGEN_BUILD_BLAS_LAPACK:BOOL=OFF)

        # C++ re-implementation of arpack
        pkg_install(spectra)

        # cli11 for parsing cli arguments
        pkg_install(cli11)

        # h5pp for writing to file binary in format
        set(h5pp_tag v2.0.0-rc.2)
        pkg_install(h5pp VERSION ${h5pp_tag} CMAKE_ARGS
                    -DXDMRG_H5PP_TAG:STRING=${h5pp_tag}
                    -DH5PP_USE_QUADMATH:BOOL=${DMRG_USE_QUADMATH}
                    -DH5PP_USE_FLOAT128:BOOL=${DMRG_USE_FLOAT128})

        # Backward for printing pretty stack traces
        pkg_install(Backward)

#         For parsing toml config files (work in progress)
        pkg_install(tomlplusplus)

        # For parsing toml config files (work in progress)
        pkg_install(toml11 VERSION 4.4.0)

        # ceres-solver (for L-BFGS routine)
#        pkg_install(gflags)
#        pkg_install(glog)
#        pkg_install(Ceres)

        pkg_install(primme)

        pkg_install(grit CMAKE_ARGS
                    -DGRIT_ENABLE_32BIT:BOOL=${DMRG_ENABLE_32BIT}
                    -DGRIT_ENABLE_64BIT:BOOL=${DMRG_ENABLE_64BIT}
                    -DGRIT_ENABLE_80BIT:BOOL=${DMRG_ENABLE_80BIT}
                    -DGRIT_ENABLE_128BIT:BOOL=${DMRG_ENABLE_128BIT})

        if(DMRG_ENABLE_TBLIS)
#            pkg_install(tblis)
            pkg_install(TBLIS)
        endif()

        set(PKG_INSTALL_SUCCESS TRUE CACHE BOOL "PKG dependency install has been invoked and was successful")
        set(PKG_IS_RUNNING FALSE CACHE INTERNAL "" FORCE)
    endif()

    find_package(${ARGN} BYPASS_PROVIDER)
endfunction()
