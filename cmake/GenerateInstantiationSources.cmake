function(_dmrg_resolve_instantiation_template out_template_path out_template_dir out_output_stem template_arg)
    if(IS_ABSOLUTE "${template_arg}")
        set(template_path "${template_arg}")
    else()
        set(template_path "${CMAKE_CURRENT_SOURCE_DIR}/${template_arg}")
    endif()

    get_filename_component(template_name "${template_path}" NAME)
    if(template_name MATCHES "^(.*)\\.pair\\.inst\\.cpp\\.in$")
        set(output_stem "${CMAKE_MATCH_1}")
    elseif(template_name MATCHES "^(.*)\\.inst\\.cpp\\.in$")
        set(output_stem "${CMAKE_MATCH_1}")
    elseif(template_name MATCHES "^(.*)\\.cpp\\.in$")
        set(output_stem "${CMAKE_MATCH_1}")
    else()
        string(REGEX REPLACE "\\.in$" "" output_stem "${template_name}")
    endif()

    get_filename_component(template_dir "${template_path}" DIRECTORY)

    set(${out_template_path} "${template_path}" PARENT_SCOPE)
    set(${out_template_dir} "${template_dir}" PARENT_SCOPE)
    set(${out_output_stem} "${output_stem}" PARENT_SCOPE)
endfunction()

function(_dmrg_get_default_instantiation_output_dir out_var template_dir)
    file(RELATIVE_PATH template_rel_dir "${CMAKE_CURRENT_SOURCE_DIR}" "${template_dir}")
    if(template_rel_dir STREQUAL "")
        set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
    else()
        set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/${template_rel_dir}")
    endif()
    set(${out_var} "${output_dir}" PARENT_SCOPE)
endfunction()

function(dmrg_filter_enabled_scalars out_var)
    set(filtered_scalars)
    foreach(dmrg_scalar IN LISTS ARGN)
        if(dmrg_scalar IN_LIST DMRG_NOMINAL_SCALARS)
            list(APPEND filtered_scalars "${dmrg_scalar}")
        endif()
    endforeach()
    set(${out_var} "${filtered_scalars}" PARENT_SCOPE)
endfunction()

function(dmrg_append_if_scalar_enabled out_var dmrg_scalar)
    set(filtered_sources ${${out_var}})
    if(dmrg_scalar IN_LIST DMRG_NOMINAL_SCALARS)
        list(APPEND filtered_sources ${ARGN})
    endif()
    set(${out_var} "${filtered_sources}" PARENT_SCOPE)
endfunction()

# generate_scalar_instantiations(<out_var>
#     TEMPLATE <path/to/file.inst.cpp.in>
#     SCALARS <fp32> <fp64> ...
#     OUTPUT_DIR <dir>)
#
# Expands one instantiation template into one generated translation unit per
# scalar type and returns the generated source list in <out_var>.
#
# TEMPLATE may be absolute or relative to CMAKE_CURRENT_SOURCE_DIR.
# SCALARS is optional; if omitted, the function falls back to the project-wide
# DMRG_NOMINAL_SCALARS list assembled from the nominal precision.
# OUTPUT_DIR is optional; if omitted, generated files are placed under
# CMAKE_CURRENT_BINARY_DIR/generated while preserving the template's relative
# source-tree layout.
#
# The template receives @SCALAR@ and the numeric helper flag
# @SCALAR_IS_COMPLEX@ so one file can preserve conditional
# instantiations without duplicating CMake-side scalar lists.
#
# Each generated source receives the template directory as an include path so
# local includes such as #include "foo.impl.h" continue to work.
function(generate_scalar_instantiations out_var)
    set(options)
    set(oneValueArgs TEMPLATE OUTPUT_DIR)
    set(multiValueArgs SCALARS)
    cmake_parse_arguments(PARSE_ARGV 1 DMRG_INST "${options}" "${oneValueArgs}" "${multiValueArgs}")

    if(NOT DMRG_INST_TEMPLATE)
        message(FATAL_ERROR "generate_scalar_instantiations requires TEMPLATE")
    endif()

    _dmrg_resolve_instantiation_template(template_path template_dir output_stem "${DMRG_INST_TEMPLATE}")

    if(DEFINED DMRG_INST_SCALARS OR SCALARS IN_LIST DMRG_INST_KEYWORDS_MISSING_VALUES)
        set(dmrg_inst_scalars ${DMRG_INST_SCALARS})
    else()
        set(dmrg_inst_scalars ${DMRG_NOMINAL_SCALARS})
    endif()
    list(REMOVE_DUPLICATES dmrg_inst_scalars)

    if(DMRG_INST_OUTPUT_DIR)
        set(output_dir "${DMRG_INST_OUTPUT_DIR}")
    else()
        _dmrg_get_default_instantiation_output_dir(output_dir "${template_dir}")
    endif()

    file(MAKE_DIRECTORY "${output_dir}")

    # Materialize one translation unit per scalar and let each generated file
    # resolve local includes relative to the original template directory.
    set(generated_sources)
    foreach(dmrg_scalar IN LISTS dmrg_inst_scalars)
        set(SCALAR "${dmrg_scalar}")
        if(dmrg_scalar MATCHES "^cx")
            set(SCALAR_IS_COMPLEX 1)
        else()
            set(SCALAR_IS_COMPLEX 0)
        endif()
        set(output_path "${output_dir}/${output_stem}.${dmrg_scalar}.cpp")
        configure_file("${template_path}" "${output_path}" @ONLY)
        set_property(SOURCE "${output_path}" APPEND PROPERTY INCLUDE_DIRECTORIES "${template_dir}")
        list(APPEND generated_sources "${output_path}")
    endforeach()

    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${template_path}")
    set(${out_var} "${generated_sources}" PARENT_SCOPE)
endfunction()

# generate_scalar_instantiation_include(<out_var>
#     TEMPLATE <path/to/file.inst.cpp.in>
#     SCALARS <fp32> <fp64> ...
#     OUTPUT_DIR <dir>)
#
# Convenience wrapper that materializes the scalar fragments with
# generate_scalar_instantiations() and writes a single include file that pulls
# them all into one translation unit.
function(generate_scalar_instantiation_include out_var)
    set(options)
    set(oneValueArgs TEMPLATE OUTPUT_DIR)
    set(multiValueArgs SCALARS)
    cmake_parse_arguments(PARSE_ARGV 1 DMRG_INST "${options}" "${oneValueArgs}" "${multiValueArgs}")

    if(NOT DMRG_INST_TEMPLATE)
        message(FATAL_ERROR "generate_scalar_instantiation_include requires TEMPLATE")
    endif()

    _dmrg_resolve_instantiation_template(template_path template_dir output_stem "${DMRG_INST_TEMPLATE}")

    if(DEFINED DMRG_INST_SCALARS OR SCALARS IN_LIST DMRG_INST_KEYWORDS_MISSING_VALUES)
        set(dmrg_inst_scalars ${DMRG_INST_SCALARS})
    else()
        set(dmrg_inst_scalars ${DMRG_NOMINAL_SCALARS})
    endif()
    list(REMOVE_DUPLICATES dmrg_inst_scalars)

    if(DMRG_INST_OUTPUT_DIR)
        set(output_dir "${DMRG_INST_OUTPUT_DIR}")
    else()
        _dmrg_get_default_instantiation_output_dir(output_dir "${template_dir}")
    endif()

    generate_scalar_instantiations(generated_sources TEMPLATE "${template_path}" SCALARS ${dmrg_inst_scalars} OUTPUT_DIR "${output_dir}")

    set(include_path "${output_dir}/${output_stem}.inst.inc")
    file(WRITE "${include_path}" "/* clang-format off */\n")
    foreach(generated_source IN LISTS generated_sources)
        get_filename_component(generated_name "${generated_source}" NAME)
        file(APPEND "${include_path}" "#include \"${generated_name}\"\n")
    endforeach()
    file(APPEND "${include_path}" "/* clang-format on */\n")

    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${template_path}")
    set(${out_var} "${include_path}" PARENT_SCOPE)
endfunction()

# generate_scalar_pair_instantiations(<out_var>
#     TEMPLATE <path/to/file.pair.inst.cpp.in>
#     DIAGONAL
#     OUTER_SCALARS <fp32> <fp64> ...
#     INNER_SCALARS <fp32> <fp64> ...
#     OUTPUT_DIR <dir>)
#
# Expands one instantiation template into one generated translation unit per
# scalar pair and returns the generated source list in <out_var>.
#
# TEMPLATE may be absolute or relative to CMAKE_CURRENT_SOURCE_DIR.
# PAIRS accepts ordered outer:inner tokens instead of scalar lists or DIAGONAL.
# DIAGONAL is optional; when set, only <scalar, scalar> pairs are generated.
# OUTER_SCALARS and INNER_SCALARS are optional; when omitted they each fall
# back to the project-wide DMRG_NOMINAL_SCALARS list from the top-level
# nominal precision.
# OUTPUT_DIR is optional; if omitted, generated files are placed under
# CMAKE_CURRENT_BINARY_DIR/generated while preserving the template's relative
# source-tree layout.
#
# The template receives @OUTER_SCALAR@ and @INNER_SCALAR@ and the flags @OUTER_SCALAR_EQUALS_INNER@ and @INNER_SCALAR_IS_FP32@
# so templates can preserve special-case instantiation rules without duplicating
# CMake-side pair lists.
#
# Each generated source receives the template directory as an include path so
# local includes such as #include "../foo.impl.h" continue to work.
function(generate_scalar_pair_instantiations out_var)
    set(options DIAGONAL)
    set(oneValueArgs TEMPLATE OUTPUT_DIR)
    set(multiValueArgs PAIRS OUTER_SCALARS INNER_SCALARS)
    cmake_parse_arguments(PARSE_ARGV 1 DMRG_PAIR "${options}" "${oneValueArgs}" "${multiValueArgs}")

    if(NOT DMRG_PAIR_TEMPLATE)
        message(FATAL_ERROR "generate_scalar_pair_instantiations requires TEMPLATE")
    endif()

    _dmrg_resolve_instantiation_template(template_path template_dir output_stem "${DMRG_PAIR_TEMPLATE}")

    if(DEFINED DMRG_PAIR_PAIRS OR PAIRS IN_LIST DMRG_PAIR_KEYWORDS_MISSING_VALUES)
        if(DMRG_PAIR_DIAGONAL OR DEFINED DMRG_PAIR_OUTER_SCALARS OR DEFINED DMRG_PAIR_INNER_SCALARS)
            message(FATAL_ERROR "PAIRS cannot be combined with DIAGONAL or scalar lists")
        endif()
        set(pairs ${DMRG_PAIR_PAIRS})
    else()
        foreach(side IN ITEMS OUTER INNER)
            if(DEFINED DMRG_PAIR_${side}_SCALARS OR ${side}_SCALARS IN_LIST DMRG_PAIR_KEYWORDS_MISSING_VALUES)
                set(${side}_scalars ${DMRG_PAIR_${side}_SCALARS})
            else()
                set(${side}_scalars ${DMRG_NOMINAL_SCALARS})
            endif()
        endforeach()
        set(pairs)
        foreach(outer IN LISTS OUTER_scalars)
            foreach(inner IN LISTS INNER_scalars)
                if(NOT DMRG_PAIR_DIAGONAL OR outer STREQUAL inner)
                    list(APPEND pairs "${outer}:${inner}")
                endif()
            endforeach()
        endforeach()
    endif()
    list(REMOVE_DUPLICATES pairs)

    if(DMRG_PAIR_OUTPUT_DIR)
        set(output_dir "${DMRG_PAIR_OUTPUT_DIR}")
    else()
        _dmrg_get_default_instantiation_output_dir(output_dir "${template_dir}")
    endif()

    file(MAKE_DIRECTORY "${output_dir}")

    # Materialize one translation unit per scalar pair. The first scalar is
    # encoded in the output subdirectory so pair expansions mirror the current
    # handwritten layout of <outer>/<inner>.cpp.
    set(generated_sources)
    foreach(pair IN LISTS pairs)
        if(NOT pair MATCHES "^((fp|cx)(32|64|80|128)):((fp|cx)(32|64|80|128))$")
            message(FATAL_ERROR "Invalid scalar pair '${pair}'. Expected outer:inner")
        endif()
        set(dmrg_outer_scalar "${CMAKE_MATCH_1}")
        set(dmrg_inner_scalar "${CMAKE_MATCH_4}")
        if(DEFINED DMRG_ALL_SCALARS AND
           (NOT dmrg_outer_scalar IN_LIST DMRG_ALL_SCALARS OR NOT dmrg_inner_scalar IN_LIST DMRG_ALL_SCALARS))
            message(FATAL_ERROR "Scalar pair '${pair}' is outside configured scalar types: ${DMRG_ALL_SCALARS}")
        endif()
        set(pair_output_dir "${output_dir}/${dmrg_outer_scalar}")
        file(MAKE_DIRECTORY "${pair_output_dir}")
        set(OUTER_SCALAR "${dmrg_outer_scalar}")
        set(INNER_SCALAR "${dmrg_inner_scalar}")
        if(dmrg_outer_scalar STREQUAL dmrg_inner_scalar)
            set(OUTER_SCALAR_EQUALS_INNER 1)
        else()
            set(OUTER_SCALAR_EQUALS_INNER 0)
        endif()
        if(dmrg_inner_scalar STREQUAL "fp32")
            set(INNER_SCALAR_IS_FP32 1)
        else()
            set(INNER_SCALAR_IS_FP32 0)
        endif()
        set(output_path "${pair_output_dir}/${dmrg_inner_scalar}.cpp")
        configure_file("${template_path}" "${output_path}" @ONLY)
        set_property(SOURCE "${output_path}" APPEND PROPERTY INCLUDE_DIRECTORIES "${template_dir}")
        list(APPEND generated_sources "${output_path}")
    endforeach()

    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${template_path}")
    set(${out_var} "${generated_sources}" PARENT_SCOPE)
endfunction()
