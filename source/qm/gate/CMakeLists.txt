add_source_target(xdmrg++-qm-gate
        INST_PAIR_TEMPLATE_FILES
        internal/exp_internal.pair.inst.cpp.in
        INST_PAIRS
        ${DMRG_NOMINAL_CPLX}:${DMRG_NOMINAL_CPLX}
        ${DMRG_HIGHEST_CPLX}:${DMRG_HIGHEST_CPLX}
        TARGET_SOURCES
        gate.cpp
        swap.cpp
        circuit.cpp
        OBJECT_LINK_LIBRARIES
        xdmrg++-config-enums
        xdmrg++-deps xdmrg++-flags
        INTERFACE_LINK_LIBRARIES
        xdmrg++-math-tenx
        xdmrg++-tools-common-log
#        COMPILE_OPTIONS
#        -mlong-double-128
        )
