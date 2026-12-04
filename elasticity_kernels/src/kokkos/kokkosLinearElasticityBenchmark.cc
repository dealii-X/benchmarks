#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <kokkos_kernels/linear_elasticity.hpp>
#include <benchmark_printer.hpp>

constexpr unsigned int blockSize = 128u;

template <typename T, const unsigned int nq>
void run_test(const std::size_t nelmt, const unsigned int ntests)
{
    constexpr unsigned int nm    = nq - 1u;
    constexpr unsigned int nquad = nq * nq * nq;
    constexpr unsigned int ncomp = 3u;
    constexpr unsigned int ndof1 = nm * nm * nm;

    const T lambda = static_cast<T>(1.0);
    const T mu     = static_cast<T>(1.0);

    const std::size_t nTotalM = nelmt * ncomp * ndof1;
    const std::size_t nTotalG = nelmt * 10u * nquad;

    std::vector<T> basis(static_cast<std::size_t>(nm) * nq);
    std::vector<T> dbasis(static_cast<std::size_t>(nq) * nq);
    std::vector<T> G(nTotalG);
    std::vector<T> in(nTotalM);
    std::vector<T> out(nTotalM, T(0.0));

    for(std::size_t i = 0; i < nTotalM; ++i) {
        in[i] = static_cast<T>(std::sin(static_cast<double>(i)));
    }
    for(unsigned int p = 0u; p < nq; ++p) {
        for(unsigned int i = 0u; i < nm; ++i) {
            basis[i * nq + p] = static_cast<T>(std::sin(static_cast<double>(i * nq + p)));
        }
    }
    for(unsigned int i = 0u; i < nq; ++i) {
        for(unsigned int p = 0u; p < nq; ++p) {
            dbasis[i * nq + p] = static_cast<T>(std::cos(static_cast<double>(i * nq + p)));
        }
    }
    for(std::size_t i = 0; i < nTotalG; ++i) {
        G[i] = static_cast<T>(std::cos(static_cast<double>(i)));
    }

    BenchmarkPrinter<double> printer;
    printer.print_header();

    const std::vector<double> results = LinearElasticity::Parallel::Kokkos_LinearElasticityOperator<T, nq, blockSize>(
        nelmt, blockSize, basis.data(), dbasis.data(),
        G.data(), in.data(), out.data(), ntests, lambda, mu);

    const double DOFs = results[0];
    const double sum  = results[1];
    const double time = results[2];

    constexpr unsigned int nelmtPerBatch = LinearElasticity::Parallel::hex_elements_per_batch<T>(nq, blockSize);
    constexpr unsigned int teamSize      = LinearElasticity::Parallel::hex_team_size<T>(nq, blockSize);
    const unsigned int numBlocks         = LinearElasticity::Parallel::hex_num_blocks<T>(nelmt, nq, blockSize);
    const uint64_t nDOF                  = static_cast<uint64_t>(ncomp) * ndof1 * nelmt;
    const uint64_t nQuad                 = static_cast<uint64_t>(nquad) * nelmt;
    const double bw                      = 1.0e-9 * static_cast<double>(2u * nDOF + 10u * nQuad) * sizeof(T) / time;

    printer("LinearElasticity", static_cast<int>(nq - 2u), static_cast<int>(nelmt),
            static_cast<int>(nelmtPerBatch), static_cast<int>(numBlocks), static_cast<int>(teamSize),
            static_cast<int>(nDOF), time, DOFs, bw, std::sqrt(sum));
}

int main(int argc, char** argv)
{
    using T = double;

    Kokkos::initialize(argc, argv);

    const unsigned int p      = (argc > 1) ? static_cast<unsigned int>(std::atoi(argv[1])) : 2u;
    const std::size_t  nelmt  = (argc > 2) ? std::stoull(argv[2]) : (1ULL << 16);
    const unsigned int ntests = (argc > 3) ? static_cast<unsigned int>(std::max(1, std::atoi(argv[3]))) : 10u;
    const unsigned int nq     = p + 2u;

    std::cout.precision(8);

    switch(nq) {
        case 3u:  run_test<T, 3u>(nelmt, ntests);  break;
        case 4u:  run_test<T, 4u>(nelmt, ntests);  break;
        case 5u:  run_test<T, 5u>(nelmt, ntests);  break;
        case 6u:  run_test<T, 6u>(nelmt, ntests);  break;
        case 7u:  run_test<T, 7u>(nelmt, ntests);  break;
        case 8u:  run_test<T, 8u>(nelmt, ntests);  break;
        case 9u:  run_test<T, 9u>(nelmt, ntests);  break;
        case 10u: run_test<T, 10u>(nelmt, ntests); break;
        default:
            std::cerr << "Error: Unsupported p value. Please use a value between 1 and 8." << std::endl;
            break;
    }

    Kokkos::finalize();
    return 0;
}