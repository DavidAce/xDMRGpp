# Model parameters stored as double also call rnd::normal and rnd::uniform.
generate_scalar_instantiation_include(rnd_inst_include TEMPLATE rnd.inst.cpp.in
        SCALARS ${DMRG_NOMINAL_SCALARS} ${DMRG_HIGHEST_REAL} fp64)

add_source_target(xdmrg++-math-rnd
        TARGET_SOURCES
        rnd.cpp
        OBJECT_LINK_LIBRARIES
        xdmrg++-deps xdmrg++-flags
        )
target_include_directories(xdmrg++-math-rnd-o PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
