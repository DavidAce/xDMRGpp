set(eig_lapack_sources)
dmrg_append_if_scalar_enabled(eig_lapack_sources fp32
        sgeev.cpp
        sggev.cpp
        ssyevd.cpp
        ssyevx.cpp
        ssyevr.cpp
        ssygvd.cpp
        ssygvx.cpp
        )
dmrg_append_if_scalar_enabled(eig_lapack_sources fp64
        dgeev.cpp
        dggev.cpp
        dsyevd.cpp
        dsyevx.cpp
        dsyevr.cpp
        dsygvd.cpp
        dsygvx.cpp
        )
dmrg_append_if_scalar_enabled(eig_lapack_sources cx32
        cgeev.cpp
        cggev.cpp
        cheevd.cpp
        chegvd.cpp
        cheev.cpp
        chegvx.cpp
        chegv.cpp
        cheevr.cpp
        )
dmrg_append_if_scalar_enabled(eig_lapack_sources cx64
        zgeev.cpp
        zggev.cpp
        zheevd.cpp
        zhegvd.cpp
        zheev.cpp
        zhegvx.cpp
        zhegv.cpp
        zheevr.cpp
        )
if(DMRG_NOMINAL_PRECISION EQUAL 80 OR DMRG_NOMINAL_PRECISION EQUAL 128)
    list(APPEND eig_lapack_sources
        geev_eigen.cpp
        syevd_eigen.cpp
        sygvd_eigen.cpp
        complex_geev_eigen.cpp
        heevd_eigen.cpp
        hegvd_eigen.cpp
        )
endif()

add_source_target(xdmrg++-math-eig-lapack
        TARGET_SOURCES
        ${eig_lapack_sources}
        OBJECT_LINK_LIBRARIES
        xdmrg++-deps xdmrg++-flags
        INTERFACE_LINK_LIBRARIES
        xdmrg++-math-eig-o
        )
