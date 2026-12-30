generate_scalar_instantiation_include(hdf5_inst_include TEMPLATE hdf5_types.inst.cpp.in)

add_source_target(xdmrg++-io
                  TARGET_SOURCES
                  hdf5_types.cpp
                  OBJECT_LINK_LIBRARIES
                  xdmrg++-deps xdmrg++-flags
                  )
target_include_directories(xdmrg++-io-o PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
