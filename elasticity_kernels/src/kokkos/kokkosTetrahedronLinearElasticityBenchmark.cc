#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <tetrahedron_linear_elasticity.hpp>
#include <benchmark_printer.hpp>

constexpr unsigned int max_p     = 3u;
constexpr unsigned int blockSize = 256u;

constexpr unsigned int tet_num_modes(const unsigned int p) {
    return (p + 1u) * (p + 2u) * (p + 3u) / 6u;
}

constexpr unsigned int tet_num_quad(const unsigned int p) {
    constexpr unsigned int nq_curved[4] = { 0u, 14u, 35u, 59u };
    return (p >= 1u && p <= max_p) ? nq_curved[p] : 0u;
}

template <typename T, const unsigned int p>
void run_test(const unsigned int nelmt, const unsigned int ntests)
{
    constexpr unsigned int nm    = tet_num_modes(p);
    constexpr unsigned int nq    = tet_num_quad(p);
    constexpr unsigned int ncomp = 3u;

    const T lambda = static_cast<T>(1.0);
    const T mu     = static_cast<T>(1.0);

    const std::size_t nTotalM = static_cast<std::size_t>(nelmt) * ncomp * nm;
    const std::size_t nTotalQ = static_cast<std::size_t>(nelmt) * nq;
    const std::size_t nTotalG = static_cast<std::size_t>(10u) * nTotalQ;

    std::vector<T> dbasis0(static_cast<std::size_t>(nm) * nq);
    std::vector<T> dbasis1(static_cast<std::size_t>(nm) * nq);
    std::vector<T> dbasis2(static_cast<std::size_t>(nm) * nq);
    std::vector<T> G(nTotalG);
    std::vector<T> in(nTotalM);
    std::vector<T> out(nTotalM, T(0.0));

    for(std::size_t i = 0; i < nTotalM; ++i) {
        in[i] = static_cast<T>(std::sin(static_cast<double>(i)));
    }
    for(unsigned int i = 0u; i < nm; ++i) {
        for(unsigned int q = 0u; q < nq; ++q) {
            dbasis0[i * nq + q] = static_cast<T>(std::sin(static_cast<double>(i * nq + q)));
            dbasis1[i * nq + q] = static_cast<T>(std::cos(static_cast<double>(i * nq + q)));
            dbasis2[i * nq + q] = static_cast<T>(std::sin(static_cast<double>(i * nq + q + 1u)));
        }
    }
    for(std::size_t i = 0; i < nTotalG; ++i) {
        G[i] = static_cast<T>(std::cos(static_cast<double>(i)));
    }

    BenchmarkPrinter<double> printer;
    printer.print_header();

    const std::vector<double> results = LinearElasticity::Parallel::Kokkos_LinearElasticityOperator<T, nm, nq, blockSize>(
        nelmt, blockSize, dbasis0.data(), dbasis1.data(), dbasis2.data(),
        G.data(), in.data(), out.data(), ntests, lambda, mu);

    const double DOFs = results[0];
    const double sum  = results[1];
    const double time = results[2];

    constexpr unsigned int nelmtPerBatch = LinearElasticity::Parallel::tet_elements_per_batch(nm, nq, blockSize);
    const unsigned int numBlocks         = LinearElasticity::Parallel::tet_num_blocks(nelmt, nm, nq, blockSize);
    const uint64_t nDOF                  = static_cast<uint64_t>(ncomp) * nm * nelmt;
    const uint64_t nQuad                 = static_cast<uint64_t>(nq) * nelmt;
    const double bw                      = 1.0e-9 * static_cast<double>(2u * nDOF + 10u * nQuad) * sizeof(T) / time;

    printer("LinearElastTet", p, nelmt, nelmtPerBatch, numBlocks, blockSize,
            nDOF, time, DOFs, bw, std::sqrt(sum));
}

int main(int argc, char** argv)
{
    using T = double;

    Kokkos::initialize(argc, argv);

    const unsigned int p      = (argc > 1) ? static_cast<unsigned int>(std::atoi(argv[1])) : 2u;
    const unsigned int nelmt  = (argc > 2) ? static_cast<unsigned int>(std::max(1, std::atoi(argv[2]))) : (1u << 16);
    const unsigned int ntests = (argc > 3) ? static_cast<unsigned int>(std::max(1, std::atoi(argv[3]))) : 10u;

    if(p < 1u || p > max_p) {
        std::cerr << "Error: Unsupported p value. Please use a value between 1 and " << max_p << "." << std::endl;
        Kokkos::finalize();
        return 1;
    }

    std::cout.precision(8);

    switch(p) {
        case 1u: run_test<T, 1u>(nelmt, ntests); break;
        case 2u: run_test<T, 2u>(nelmt, ntests); break;
        case 3u: run_test<T, 3u>(nelmt, ntests); break;
    }

    Kokkos::finalize();

    return 0;
}