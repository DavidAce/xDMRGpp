#define CATCH_CONFIG_MAIN
#include "catch.hpp"
#include "math/eig/solver.h"
#include "math/eig/view.h"
#include <limits>

TEST_CASE("Real eigenvalues can be viewed as complex", "[eig]") {
    eig::solution result;
    REQUIRE(result.get_eigvals<Cplx>().empty());

    const std::vector<Real> real{1, 2};
    const std::vector<Cplx> complex{{1, 0}, {2, 0}};
    result.get_eigvals<Real>() = real;
    REQUIRE((result.get_eigvals<Cplx>() == complex));
    REQUIRE((result.get_eigvals<Cplx>() == complex));
    REQUIRE(result.get_eigvals<Real>() == real);

    result.reset();
    const std::vector<Cplx> pair{{1, 2}, {1, -2}};
    result.get_eigvals<Cplx>() = pair;
    REQUIRE(result.get_eigvals<Real>() == std::vector<Real>{1, 1});
    REQUIRE((result.get_eigvals<Cplx>() == pair));

    result.get_eigvals<Real>().pop_back();
    REQUIRE_THROWS_AS(result.get_eigvals<Cplx>(), std::runtime_error);
    REQUIRE(result.get_eigvals<Real>().size() == 1);
}

TEMPLATE_TEST_CASE("Dense ranges select matching columns of the sorted spectrum", "[eig]", Real, Cplx) {
    using Scalar = TestType;
    using Matrix = Eigen::Matrix<Scalar, 4, 4>;
    Matrix matrix = Matrix::Zero();
    matrix.diagonal() << Scalar{4}, Scalar{1}, Scalar{3}, Scalar{2};
    const Matrix original = matrix;
    eig::solver  solver;

    SECTION("One-based indices") { solver.eig(matrix.data(), 4, 'I', 2, 3, Real{0}, Real{1}); }
    SECTION("Half-open value interval") { solver.eig(matrix.data(), 4, 'V', 1, 1, Real{1}, Real{3}); }
    SECTION("Generalized problem") {
        Matrix metric = Matrix::Identity();
        solver.eig(matrix.data(), metric.data(), 4, 'I', 2, 3, Real{0}, Real{1});
    }

    const auto values  = eig::view::get_eigvals<Real>(solver.result);
    const auto vectors = eig::view::get_eigvecs<Scalar>(solver.result);
    REQUIRE(values.size() == 2);
    REQUIRE(vectors.rows() == 4);
    REQUIRE(vectors.cols() == 2);
    REQUIRE(solver.result.meta.nev_converged == 2);
    REQUIRE(values(0) == Real{2});
    REQUIRE(values(1) == Real{3});
    for(Eigen::Index i = 0; i < values.size(); ++i) {
        const auto residual = original * vectors.col(i) - values(i) * vectors.col(i);
        REQUIRE(residual.norm() < Real{32} * std::numeric_limits<Real>::epsilon());
    }
}

TEST_CASE("Dense range selection handles empty intervals and eigenvalues alone", "[eig]") {
    Real        matrix[]{1, 0, 0, 2};
    eig::solver solver;
    SECTION("Empty interval") {
        solver.eig(matrix, 2, 'V', 1, 1, Real{2}, Real{3});
        REQUIRE_FALSE(solver.result.meta.eigvals_found);
        REQUIRE(solver.result.meta.cols == 0);
        REQUIRE(solver.result.get_eigvals<Real>().empty());
    }
    SECTION("Eigenvalues only") {
        solver.eig(matrix, 2, 'I', 2, 2, Real{0}, Real{1}, eig::Vecs::OFF);
        REQUIRE(solver.result.get_eigvals<Real>() == std::vector<Real>{2});
        REQUIRE_FALSE(solver.result.meta.eigvecsR_found);
    }
    REQUIRE(solver.result.get_eigvecs<Real>(eig::Side::R).empty());
}

#if DMRG_NOMINAL_PRECISION == 32 || DMRG_NOMINAL_PRECISION == 64
TEMPLATE_TEST_CASE("Generalized nonsymmetric LAPACK eigenvectors satisfy both equations", "[eig][lapack]", Real, Cplx) {
    using Scalar = TestType;
    using Matrix = Eigen::Matrix<Scalar, 3, 3>;
    Matrix A, B;
    A << Scalar{0}, Scalar{-2}, Scalar{1}, Scalar{1}, Scalar{0}, Scalar{2}, Scalar{0}, Scalar{0}, Scalar{5};
    B = Matrix::Zero();
    B.diagonal() << Scalar{2}, Scalar{1}, Scalar{3};
    if constexpr(std::is_same_v<Scalar, Cplx>) {
        A(0, 2) = Scalar{1, 2};
        B(2, 2) = Scalar{3, 1};
    }

    auto matrixA = A;
    auto matrixB = B;
    eig::solver solver;
    solver.eig<eig::Form::NSYM>(matrixA.data(), matrixB.data(), 3);
    const auto values = eig::view::get_eigvals<Cplx>(solver.result);
    const auto left   = eig::view::get_eigvecs<Cplx>(solver.result, eig::Side::L);
    const auto right  = eig::view::get_eigvecs<Cplx>(solver.result, eig::Side::R);
    REQUIRE(solver.result.meta.type == eig::ScalarToType<Scalar>());
    REQUIRE(values.size() == 3);
    REQUIRE(left.cols() == 3);
    REQUIRE(right.cols() == 3);

    const auto Ac = A.template cast<Cplx>().eval();
    const auto Bc = B.template cast<Cplx>().eval();
    const auto tolerance = Real{128} * std::numeric_limits<Real>::epsilon();
    for(Eigen::Index i = 0; i < values.size(); ++i) {
        const auto u = left.col(i);
        const auto v = right.col(i);
        REQUIRE(u.norm() > 0);
        REQUIRE(v.norm() > 0);
        REQUIRE((Ac * v - values(i) * Bc * v).norm() < tolerance);
        REQUIRE((Ac.adjoint() * u - std::conj(values(i)) * Bc.adjoint() * u).norm() < tolerance);
    }
}

TEMPLATE_TEST_CASE("Generalized nonsymmetric LAPACK handles eigenvalues alone and singular pencils", "[eig][lapack]", Real, Cplx) {
    using Scalar = TestType;
    Scalar matrixA[]{1, 0, 0, 6};
    Scalar matrixB[]{2, 0, 0, 3};
    eig::solver solver;
    SECTION("Eigenvalues only") {
        solver.eig<eig::Form::NSYM>(matrixA, matrixB, 2, eig::Vecs::OFF);
        const auto values = eig::view::get_eigvals<Cplx>(solver.result);
        REQUIRE(values.size() == 2);
        REQUIRE(values.real().minCoeff() == Real{0.5});
        REQUIRE(values.real().maxCoeff() == Real{2});
        REQUIRE(values.imag().isZero());
        REQUIRE_FALSE(solver.result.meta.eigvecsL_found);
        REQUIRE_FALSE(solver.result.meta.eigvecsR_found);
        REQUIRE(solver.result.get_eigvecs<Cplx>(eig::Side::L).empty());
        REQUIRE(solver.result.get_eigvecs<Cplx>(eig::Side::R).empty());
    }
    SECTION("Zero beta cannot be represented by a finite eigenvalue") {
        matrixB[3] = Scalar{0};
        REQUIRE_THROWS(solver.eig<eig::Form::NSYM>(matrixA, matrixB, 2));
        REQUIRE_FALSE(solver.result.meta.eigvals_found);
    }
}

TEST_CASE("Generalized Hermitian LAPACK selects a value interval", "[eig][lapack]") {
    Cplx matrixA[]{4, 0, 0, 8};
    Cplx matrixB[]{4, 0, 0, 4};
    eig::solver solver;
    solver.eig(matrixA, matrixB, 2, 'V', 1, 1, Real{1}, Real{2}, eig::Vecs::OFF);
    REQUIRE(solver.result.get_eigvals<Real>() == std::vector<Real>{2});
    REQUIRE_FALSE(solver.result.meta.eigvecsR_found);
}

TEST_CASE("Real nonsymmetric LAPACK eigenvectors occupy columns", "[eig][lapack]") {
    using Matrix = eig::view::MatrixType<Real>;
    Matrix input;
    SECTION("Conjugate pair") {
        input.resize(2, 2);
        input << 0, -2, 1, 0;
    }
    SECTION("Distinct real eigenvalues") {
        input.resize(2, 2);
        input << 1, 3, 0, 2;
    }
    SECTION("Real eigenvalue and conjugate pair") {
        input.resize(3, 3);
        input << 3, 1, 2, 0, 0, -2, 0, 1, 0;
    }

    auto matrix = input;
    eig::solver solver;
    solver.eig<eig::Form::NSYM>(matrix.data(), matrix.rows());
    const auto values = eig::view::get_eigvals<Cplx>(solver.result);
    const auto left = eig::view::get_eigvecs<Cplx>(solver.result, eig::Side::L);
    const auto right = eig::view::get_eigvecs<Cplx>(solver.result, eig::Side::R);
    REQUIRE(values.size() == input.rows());
    REQUIRE(left.cols() == values.size());
    REQUIRE(right.cols() == values.size());

    const auto a = input.cast<Cplx>().eval();
    const auto tolerance = 64 * std::numeric_limits<Real>::epsilon();
    for(Eigen::Index col = 0; col < values.size(); ++col) {
        const auto scale = a.norm() + std::abs(values[col]);
        const auto u = left.col(col);
        const auto v = right.col(col);
        REQUIRE(u.norm() > 0);
        REQUIRE(v.norm() > 0);
        const auto left_error = (a.adjoint() * u - std::conj(values[col]) * u).norm() / (scale * u.norm());
        const auto right_error = (a * v - values[col] * v).norm() / (scale * v.norm());
        INFO("Column " << col << " left residual " << left_error << " right residual " << right_error);
        REQUIRE(left_error < tolerance);
        REQUIRE(right_error < tolerance);
    }
}

TEST_CASE("Real nonsymmetric eigenvalue-only solve skips vectors", "[eig][lapack]") {
    Real matrix[]{0, 1, -2, 0};
    eig::solver solver;
    solver.eig<eig::Form::NSYM>(matrix, 2, eig::Vecs::OFF);
    const auto values = eig::view::get_eigvals<Cplx>(solver.result);
    REQUIRE(values.size() == 2);
    REQUIRE(std::abs(values[0].imag()) == Approx(std::sqrt(Real{2})));
    REQUIRE(values[1] == std::conj(values[0]));
    REQUIRE_FALSE(solver.result.meta.eigvecsL_found);
    REQUIRE_FALSE(solver.result.meta.eigvecsR_found);
    REQUIRE(solver.result.get_eigvecs<Cplx>(eig::Side::L).empty());
    REQUIRE(solver.result.get_eigvecs<Cplx>(eig::Side::R).empty());
}
#endif
