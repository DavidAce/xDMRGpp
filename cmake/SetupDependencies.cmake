
##############################################################################
###  Optional Intel MKL support. Uses OpenBLAS as fall-back                ###
##############################################################################
if(NOT DEFINED BLA_VENDOR AND NOT DEFINED $ENV{BLA_VENDOR})
    message(FATAL_ERROR  "BLA_VENDOR is undefined: https://cmake.org/cmake/help/latest/module/FindBLAS.html" )
endif()
if(BLA_VENDOR MATCHES Intel OR ENV{BLA_VENDOR} MATCHES Intel)
    find_package(MKL REQUIRED BYPASS_PROVIDER) # Will try to find MKLconfig.cmake in the Intel MKL install dir
endif()


### Set the floating point type high-precision arithmetic (used in lbit Hamiltonian parameters
### for accurate long time-scale evolution)
if(DMRG_USE_FLOAT128)
    include(cmake/CheckStdFloat128.cmake)
    check_std_float128_t()
    target_compile_definitions(xdmrg++-flags INTERFACE DMRG_USE_FLOAT128 DMRG_HIGHPREC_REAL=fp128 DMRG_HIGHPREC_CPLX=cx128 H5PP_USE_FLOAT128 GRIT_USE_FLOAT128)
elseif(DMRG_USE_QUADMATH)
    find_package(quadmath REQUIRED BYPASS_PROVIDER)
    target_compile_definitions(xdmrg++-flags INTERFACE DMRG_USE_QUADMATH DMRG_HIGHPREC_REAL=fp128 DMRG_HIGHPREC_CPLX=cx128 H5PP_USE_QUADMATH)
    target_link_libraries(xdmrg++-deps INTERFACE quadmath::quadmath)
else()
    target_compile_definitions(xdmrg++-flags INTERFACE DMRG_HIGHPREC_REAL=fp80 DMRG_HIGHPREC_CPLX=cx80)
endif ()



# Setup dependencies
find_package(Threads                      REQUIRED BYPASS_PROVIDER)
find_package(OpenMP                       REQUIRED BYPASS_PROVIDER COMPONENTS CXX)
find_package(gfortran                     REQUIRED BYPASS_PROVIDER)
find_package(atomic                       QUIET MODULE BYPASS_PROVIDER)
find_package(BLAS                         REQUIRED MODULE BYPASS_PROVIDER)
find_package(LAPACK                       REQUIRED MODULE BYPASS_PROVIDER)
find_package(pcg-cpp                      REQUIRED)
find_package(Eigen3       5.0.0...5.1.0   REQUIRED)                                         # Eigen3 numerical library
find_package(h5pp         2.0.0...<3      REQUIRED CONFIG)                                         # h5pp for writing to file binary in format
find_package(ZLIB                         REQUIRED BYPASS_PROVIDER)
find_package(spdlog       1.11.0...1.17.0 REQUIRED)
find_package(fmt          11.0.0...12.9.0 REQUIRED)
find_package(CLI11        2.4.1...2.6.0   REQUIRED)                                         # Command line argument parser
find_package(Backward     1.6             REQUIRED)
find_package(toml11       4.4.0           REQUIRED)
find_package(tomlplusplus 3.4.0           REQUIRED)
#find_package(arpack++   2.3.0  REQUIRED)                                          # C++ frontend for arpack-ng. Custom find module.
#find_package(mpfr       4.1.0  REQUIRED)

include(cmake/SetupBlasBackend.cmake)

# Install dependencies that need manual installation
include(cmake/cmake_dependency_provider/PKGInstall.cmake)
pkg_install(arpack-ng)
pkg_install(arpack++)
pkg_install(primme)
#pkg_install(LBFGSpp)
pkg_install(spectra)
pkg_install(cppoptlib)
pkg_install(grit CMAKE_ARGS
            -DGRIT_ENABLE_32BIT:BOOL=${DMRG_ENABLE_32BIT}
            -DGRIT_ENABLE_64BIT:BOOL=${DMRG_ENABLE_64BIT}
            -DGRIT_ENABLE_80BIT:BOOL=${DMRG_ENABLE_80BIT}
            -DGRIT_ENABLE_128BIT:BOOL=${DMRG_ENABLE_128BIT})

find_package(arpack-ng 3.8.0...3.9.0 REQUIRED MODULE BYPASS_PROVIDER)
find_package(arpack++                REQUIRED MODULE BYPASS_PROVIDER)
find_package(primme                  REQUIRED MODULE BYPASS_PROVIDER)
#find_package(lbfgspp   0.3.0         REQUIRED CONFIG BYPASS_PROVIDER)
find_package(spectra   1.1.0         REQUIRED CONFIG BYPASS_PROVIDER)
find_package(cppoptlib               REQUIRED MODULE BYPASS_PROVIDER)
find_package(grit      1.0.0         REQUIRED CONFIG BYPASS_PROVIDER)

# Link all dependencies to xdmrg++-deps
if(NOT TARGET xdmrg++-deps)
    add_library(xdmrg++-deps INTERFACE)
endif()
if(NOT TARGET xdmrg++-flags)
    add_library(xdmrg++-flags INTERFACE)
endif()
target_link_libraries(xdmrg++-flags INTERFACE OpenMP::OpenMP_CXX)
target_link_libraries(xdmrg++-deps INTERFACE
            CLI11::CLI11
            pcg-cpp::pcg-cpp
            h5pp::h5pp
            ZLIB::ZLIB
            Eigen3::Eigen
            fmt::fmt
            spdlog::spdlog
            BLAS::BLAS
            LAPACK::LAPACK
            gfortran::gfortran
            arpack++::arpack++
            arpack-ng::arpack-ng
            primme::primme
#            lbfgspp
            Spectra::Spectra
            cppoptlib::cppoptlib
            grit::grit
            # We link Backward::Backward on the xdmrg++-stacktrace object directly
            )

if(TARGET atomic::atomic)
    target_link_libraries(xdmrg++-deps INTERFACE atomic::atomic)
endif()

if(DMRG_ENABLE_TBLIS)
#    pkg_install(tblis)
#    find_package(tblis REQUIRED MODULE BYPASS_PROVIDER)
#    target_link_libraries(xdmrg++-deps INTERFACE tblis::tblis)

    pkg_install(TBLIS)
    find_package(TCI REQUIRED CONFIG BYPASS_PROVIDER)
    find_package(MArray REQUIRED CONFIG BYPASS_PROVIDER)
    find_package(TBLIS REQUIRED CONFIG BYPASS_PROVIDER)
    target_link_libraries(xdmrg++-deps INTERFACE TBLIS::tblis)
endif()

if(DMRG_ENABLE_CUTENSOR)
    find_package(CUDAToolkit REQUIRED BYPASS_PROVIDER)
    find_package(cuTENSOR REQUIRED MODULE BYPASS_PROVIDER)
    target_link_libraries(xdmrg++-deps INTERFACE CUDA::cudart cuTENSOR::cuTENSOR)
endif()

# Configure Eigen
if(TARGET Eigen3::Eigen)
    set_property(TARGET Eigen3::Eigen APPEND PROPERTY INTERFACE_COMPILE_OPTIONS $<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>) # Silence ABI warnings

    if(EIGEN_USE_THREADS)
        target_compile_definitions(Eigen3::Eigen INTERFACE EIGEN_USE_THREADS)
    endif()
    if(TARGET MKL::MKL)
        message(STATUS "Eigen will use MKL")
        target_link_libraries(Eigen3::Eigen INTERFACE MKL::MKL)
        target_compile_definitions(Eigen3::Eigen INTERFACE EIGEN_USE_MKL_ALL)
    elseif(TARGET BLAS::BLAS)
        message(STATUS "Eigen will use BLAS")
        target_link_libraries(Eigen3::Eigen INTERFACE BLAS::BLAS)
        target_compile_definitions(Eigen3::Eigen INTERFACE EIGEN_USE_BLAS)
    endif()
else()
    message(FATAL_ERROR "Target not defined: Eigen3::Eigen")
endif()
