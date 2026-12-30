set(DMRG_EIG_SCALARS ${DMRG_NOMINAL_SCALARS})
dmrg_filter_enabled_scalars(DMRG_EIGS_SCALARS fp32 cx32 fp64 cx64)

add_subdirectory(solver_arpack)
add_subdirectory(solver_spectra)
add_subdirectory(solver_primme)
add_subdirectory(solver_lapack)
add_subdirectory(solver_eigsmpo)
add_subdirectory(matvec)

generate_scalar_instantiation_include(solution_inst_include
        TEMPLATE solution.inst.cpp.in
        SCALARS ${DMRG_NOMINAL_SCALARS}
        OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated/solver)

generate_scalar_instantiation_include(dense_solver_inst_include
        TEMPLATE solver_eig.inst.cpp.in
        SCALARS ${DMRG_EIG_SCALARS}
        OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated/solver)

generate_scalar_instantiation_include(iterative_solver_inst_include
        TEMPLATE solver_eigs.inst.cpp.in
        SCALARS ${DMRG_EIGS_SCALARS}
        OUTPUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated/solver)

add_source_target(xdmrg++-math-eig
        TARGET_SOURCES
        log.cpp
        settings.cpp
        solver.cpp
        solution.cpp
        OBJECT_LINK_LIBRARIES
        xdmrg++-deps xdmrg++-flags
        INTERFACE_LINK_LIBRARIES
        xdmrg++-tid
        xdmrg++-math-eig-matvec
        xdmrg++-math-eig-arpack
        xdmrg++-math-eig-lapack
        xdmrg++-math-eig-primme
        xdmrg++-math-eig-spectra
        xdmrg++-math-eig-eigsmpo
        )

target_include_directories(xdmrg++-math-eig-o PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_BINARY_DIR}/generated/solver)
