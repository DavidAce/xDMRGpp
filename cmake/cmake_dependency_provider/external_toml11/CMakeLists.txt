cmake_minimum_required(VERSION 3.21)
project(external-toml11)
if(INIT_CACHE_FILE)
    set(INIT_CACHE_ARG -C${INIT_CACHE_FILE})
endif()
include(GNUInstallDirs)
include(ExternalProject)
include(CheckCXXCompilerFlag)

# toml11 4.4.0 uses the deprecated C++23 spelling of operator""_toml and enables -Werror.
check_cxx_compiler_flag("-Wno-error=deprecated-literal-operator" TOML11_HAS_LITERAL_OPERATOR_WARNING)
if(TOML11_HAS_LITERAL_OPERATOR_WARNING)
    set(toml11_warning_arg "-DCMAKE_CXX_FLAGS:STRING=${CMAKE_CXX_FLAGS} -Wno-error=deprecated-literal-operator")
endif()

ExternalProject_Add(external_toml11
#        URL https://github.com/ToruNiina/toml11/archive/refs/tags/v4.3.0.tar.gz
        URL https://github.com/ToruNiina/toml11/archive/refs/tags/v4.4.0.tar.gz
#        URL_MD5 0235d45af6aa3ef4e70f22d99598b92e
        URL_MD5 b576218153c21742e54920c061ff33cb
        BUILD_ALWAYS TRUE
        PREFIX ${CMAKE_BINARY_DIR}
        INSTALL_DIR ${CMAKE_INSTALL_PREFIX}
        #Give Ninja access to the terminal.
        USES_TERMINAL_DOWNLOAD TRUE
        USES_TERMINAL_UPDATE TRUE
        USES_TERMINAL_CONFIGURE TRUE
        USES_TERMINAL_BUILD TRUE
        USES_TERMINAL_INSTALL TRUE
        USES_TERMINAL_TEST TRUE

        PATCH_COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_LIST_DIR}/patch_cmp0127.cmake

        CMAKE_ARGS
        -Wno-deprecated
        ${INIT_CACHE_ARG}
        -DCMAKE_POLICY_DEFAULT_CMP0074=NEW
        -DCMAKE_INSTALL_PREFIX:PATH=<INSTALL_DIR>
        -DCMAKE_INSTALL_RPATH:PATH=<INSTALL_DIR>/${CMAKE_INSTALL_LIBDIR}
        -DCMAKE_INSTALL_RPATH_USE_LINK_PATH:BOOL=ON
        -DCMAKE_INSTALL_MESSAGE=LAZY
        ${toml11_warning_arg}
        -DTOML11_PRECOMPILE:BOOL=TRUE
        -DTOML11_COMPILE_SOURCES:BOOL=TRUE
        )

