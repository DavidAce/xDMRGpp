# Installation

## Requirements

The project currently requires:

- A C++23 compiler. The code is tested with GCC 14 and newer, and with Clang 19.
- [CMake](https://cmake.org/) 3.26 or newer. The shipped presets require CMake 3.28 or newer.

Use a CMake dependency provider preset to download h5pp `v2.0.0-rc.3`. Conan builds are temporarily unavailable while the project uses the h5pp 2.0 release candidate.

## Dependencies

`xDMRG++` depends on a number of external libraries for dense and sparse linear algebra, tensor operations, file I/O, and command-line parsing.

- Some BLAS, LAPACK and Lapacke implementation. Typical choices are [FlexiBLAS](https://www.mpi-magdeburg.mpg.de/projects/flexiblas), [Intel MKL](https://software.intel.com/en-us/mkl), or [OpenBLAS](https://github.com/xianyi/OpenBLAS). The CMake variable [`BLA_VENDOR`](https://cmake.org/cmake/help/latest/module/FindBLAS.html) can be used to guide detection.
- [Eigen](https://eigen.tuxfamily.org/) for matrix algebra and tensor operations.
- [TBLIS](https://github.com/MatthewsResearchGroup/tblis) for selected tensor contractions.
- [Arpack](https://github.com/opencollab/arpack-ng) for iterative eigenvalue problems.
- [Arpackpp](https://github.com/m-reuter/eigsolver_properties) as a C++ front-end to Arpack.
- [PRIMME](https://github.com/primme/primme) for iterative eigenvalue calculations.
- [h5pp](https://github.com/DavidAce/h5pp) as the HDF5 wrapper used for simulation output.
- [CLI11](https://github.com/CLIUtils/CLI11) for command-line parsing.
- [Backward-cpp](https://github.com/bombela/backward-cpp) for stack traces.

If you use the `find` dependency mode, these libraries must already be visible to CMake through your environment, your package manager, or explicit hints such as `<PackageName>_ROOT`.

## Quick start with CMake Presets

The recommended way to configure the project is with [CMake presets](https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html). A preset gives a name to a complete CMake configuration, including the build directory, build type, dependency provider, and toolchain-related settings.

A typical example is `release-cmake-flexiblas-native`:

```bash
git clone git@github.com:DavidAce/xDMRGpp.git
cd xDMRGpp
cmake --list-presets
cmake --preset release-cmake-flexiblas-native
cmake --build --preset release-cmake-flexiblas-native
./build/release-cmake-flexiblas-native/xDMRG++ --config input/default_finite.cfg
```

The configure step creates the build tree under `build/release-cmake-flexiblas-native`. After the executable has been built, you can edit `input/default_finite.cfg` or point `--config` to another file under `input/`.

For most users this is the least error-prone way to build the project, because the preset already fixes the generator, build directory, and several toolchain choices.

## Automatic Dependency Installation

The CMake variable `DMRG_PACKAGE_MANAGER` selects how dependencies are found or installed:

| Option | Description |
| ---- | ---- |
| `find` **(default)** | Use CMake's `find_package` to locate dependencies that are already available in the environment. |
| `cmake` | Use the CMake dependency provider to download and install dependencies during configure. |
| `conan` | Temporarily unavailable during the h5pp 2.0 release candidate. |

The `find` mode is usually the right choice when you manage dependencies with your operating system, Conda, Spack, a site installation on a cluster, or a manually maintained environment. The `cmake` and `conan` modes are useful when you want a more self-contained setup.

## CMake Options

Pass CMake options as `-D<OPTION>=<VALUE>` during configure.

| Var | Default | Description |
| ---- | ---- | ---- |
| `DMRG_PACKAGE_MANAGER` | `find` | Select the automatic dependency manager: `find`, `cmake`, `conan`. |
| `DMRG_NOMINAL_PRECISION` | `64` | Precision of tensor data and ordinary calculations. |
| `DMRG_HIGHEST_PRECISION` | `80` | Width for sensitive calculations such as fLBIT gates. |
| `DMRG_ENABLE_TBLIS` | `FALSE` | Use [TBLIS](https://github.com/MatthewsResearchGroup/tblis) for selected tensor contractions instead of Eigen. |
| `DMRG_ENABLE_TESTS` | `FALSE` | Enable unit tests and CTest targets. |
| `DMRG_BUILD_EXAMPLES` | `FALSE` | Build example programs. |
| `DMRG_BUILD_TOOLS` | `FALSE` | Build auxiliary tools. |
| `DMRG_ENABLE_DOCS` | `FALSE` | Build the documentation. |
| `DMRG_CMAKE_DEBUG` | `FALSE` | Print extra information during CMake configuration. |
| `EIGEN_USE_THREADS` | `TRUE` | Enable threaded Eigen tensor operations. |

Both widths accept `32`, `64`, `80` and `128`. The highest width must be at least the nominal width.
For example, `-DDMRG_NOMINAL_PRECISION=64 -DDMRG_HIGHEST_PRECISION=128` keeps double-precision
tensor data and uses C++23 `std::float128_t` for sensitive calculations. Width 80 requires
extended `long double`. Use `cmake --fresh --preset debug-cmake-flexiblas` to migrate an existing cache.

Set `numeric::tensor_domain` to `REAL` or `CPLX`. The build's nominal precision determines
the width of tensors and local calculations. Use `state::init::initial_domain` to choose
the initial amplitudes independently. A complex tensor domain permits either initial domain,
while a real tensor domain requires real initial amplitudes. Both settings default to `REAL`.
The same keys apply to configuration text read from HDF5.
For fDMRG and xDMRG, dense Hermitian solves use LAPACK at widths 32 and 64 and Eigen at
widths 80 and 128. At extended precision Eigen computes the full spectrum before selecting
the requested eigenpairs. GRIT is the default iterative solver for fDMRG, xDMRG and iDMRG
at all four widths. fLBIT and iTEBD require the nominal complex type.
The LAPACK and iterative solver benchmarks support nominal widths 32 and 64.

In addition, variables such as [`<PackageName>_ROOT`](https://cmake.org/cmake/help/latest/variable/PackageName_ROOT.html) and [`<PackageName>_DIR`](https://cmake.org/cmake/help/latest/command/find_package.html) can be used to help CMake locate dependencies when `DMRG_PACKAGE_MANAGER=find`.
