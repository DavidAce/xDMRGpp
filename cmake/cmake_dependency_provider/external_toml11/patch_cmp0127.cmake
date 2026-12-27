# ExternalProject runs the patch step in the extracted toml11 source directory.
file(READ CMakeLists.txt contents)
if(contents MATCHES "cmake_policy\\(SET CMP0127 OLD\\)")
    string(REPLACE "cmake_policy(SET CMP0127 OLD)" "cmake_policy(SET CMP0127 NEW)" contents "${contents}")
    file(WRITE CMakeLists.txt "${contents}")
endif()
