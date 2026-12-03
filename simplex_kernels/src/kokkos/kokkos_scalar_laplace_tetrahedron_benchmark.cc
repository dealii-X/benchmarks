#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#include <kokkos_scalar_laplace_tetrahedron.hpp>
#include <benchmark_printer.hpp>

constexpr unsigned int max_p = 8u;

constexpr unsigned int tet_num_modes(const unsigned int p) {
    return (p + 1u) * (p + 2u) * (p + 3u) / 6u;
}

constexpr unsigned int tet_num_quad(const unsigned int p) {
    constexpr unsigned int nq_curved[9] = {
        0u,   // unused (p = 0)
        14u,  // p = 1
        35u,  // p = 2
        59u,  // p = 3
        110u, // p = 4
        172u, // p = 5
        264u, // p = 6
        364u, // p = 7
        487u  // p = 8
    };
    return (p >= 1u && p <= max_p) ? nq_curved[p] : 0u;
}

template <typename T, const unsigned int p, const unsigned int blockSize>
void run_test(const unsigned int nelmt, const unsigned int ntests)
{
    constexpr unsigned int nm = tet_num_modes(p);
    constexpr unsigned int nq = tet_num_quad(p);

    const std::size_t nTotalM = static_cast<std::size_t>(nelmt) * nm;
    const std::size_t nTotalQ = static_cast<std::size_t>(nelmt) * nq;
    const std::size_t nTotalG = static_cast<std::size_t>(6u) * nTotalQ;

    // Allocate and initialize host arrays
    std::vector<T> dbasis0(static_cast<std::size_t>(nm) * nq);
    std::vector<T> dbasis1(static_cast<std::size_t>(nm) * nq);
    std::vector<T> dbasis2(static_cast<std::size_t>(nm) * nq);
    std::vector<T> G(nTotalG);
    std::vector<T> in(nTotalM);
    std::vector<T> out(nTotalM, T(0.0));

    for(std::size_t i = 0; i < nTotalM; ++i) {
        in[i] = static_cast<T>(std::sin(static_cast<double>(i)));
    }

    // Precomputed 3D tetrahedral derivative basis matrices D_d [nm][nq]
    for(unsigned int i = 0u; i < nm; ++i) {
        for(unsigned int q = 0u; q < nq; ++q) {
            dbasis0[i * nq + q] = static_cast<T>(std::sin(static_cast<double>(i * nq + q)));
            dbasis1[i * nq + q] = static_cast<T>(std::cos(static_cast<double>(i * nq + q)));
            dbasis2[i * nq + q] = static_cast<T>(std::sin(static_cast<double>(i * nq + q + 1u)));
        }
    }

    // G (6 symmetric metric components scaled by JxW per quadrature point)
    for(std::size_t i = 0; i < nTotalG; ++i) {
        G[i] = static_cast<T>(std::cos(static_cast<double>(i)));
    }

    BenchmarkPrinter<T> printer;
    printer.print_header();

    // ------------------------- 1D Thread-per-Element -----------------------------
    {
        std::vector<double> results = ScalarLaplace::Parallel::Kokkos_LaplaceOperator<T, nm, nq, blockSize>(
            nelmt, blockSize, dbasis0.data(), dbasis1.data(), dbasis2.data(),
            G.data(), in.data(), out.data(), ntests);

        const double DOFs = results[0];
        const double sum  = results[1];
        const double time = results[2];

        const unsigned int numBlocks = (nelmt + blockSize - 1u) / blockSize;
        const uint64_t nDOF          = static_cast<uint64_t>(nm) * nelmt;
        const uint64_t nQuad         = static_cast<uint64_t>(nq) * nelmt;
        const double bw              = 1.0e-9 * static_cast<double>(2u * nDOF + 6u * nQuad) * sizeof(T) / time;

        printer("BK3-Opt", p, nelmt, blockSize, numBlocks, blockSize,
            nDOF, time, DOFs, bw, std::sqrt(sum));
    }
}

template <typename T, const unsigned int p>
void dispatch_block_size(const unsigned int nelmt, const unsigned int threadsPerBlock, const unsigned int ntests)
{
    if constexpr (p <= 4u) {
        switch(threadsPerBlock) {
            case 64u:  run_test<T, p, 64u>(nelmt, ntests);  break;
            case 128u: run_test<T, p, 128u>(nelmt, ntests); break;
            case 256u: run_test<T, p, 256u>(nelmt, ntests); break;
            default:
                std::cerr << "Error: Unsupported threadsPerBlock=" << threadsPerBlock
                          << ". Supported values: 64, 128, 256." << std::endl;
                break;
        }
    } else {
        run_test<T, p, 64u>(nelmt, ntests);
    }
}

int main(int argc, char** argv)
{
    using T = double;

    Kokkos::initialize(argc, argv);

    const unsigned int p               = (argc > 1) ? static_cast<unsigned int>(std::atoi(argv[1])) : 2u;
    const unsigned int nelmt           = (argc > 2) ? static_cast<unsigned int>(std::max(1, std::atoi(argv[2]))) : (1u << 16);
    const unsigned int threadsPerBlock = (argc > 3) ? static_cast<unsigned int>(std::max(1, std::atoi(argv[3]))) : 64u;
    const unsigned int ntests          = (argc > 4) ? static_cast<unsigned int>(std::max(1, std::atoi(argv[4]))) : 10u;

    if(p < 1u || p > max_p) {
        std::cerr << "Error: Unsupported p value. Please use a value between 1 and " << max_p << "." << std::endl;
        Kokkos::finalize();
        return 1;
    }

    if(threadsPerBlock < 64u) {
        std::cerr << "Error: Minimum threadsPerBlock is 64." << std::endl;
        Kokkos::finalize();
        return 1;
    }

    std::cout.precision(8);

    switch(p) {
        case 1u: dispatch_block_size<T, 1u>(nelmt, threadsPerBlock, ntests); break;
        case 2u: dispatch_block_size<T, 2u>(nelmt, threadsPerBlock, ntests); break;
        case 3u: dispatch_block_size<T, 3u>(nelmt, threadsPerBlock, ntests); break;
        case 4u: dispatch_block_size<T, 4u>(nelmt, threadsPerBlock, ntests); break;
        case 5u: dispatch_block_size<T, 5u>(nelmt, threadsPerBlock, ntests); break;
        case 6u: dispatch_block_size<T, 6u>(nelmt, threadsPerBlock, ntests); break;
        case 7u: dispatch_block_size<T, 7u>(nelmt, threadsPerBlock, ntests); break;
        case 8u: dispatch_block_size<T, 8u>(nelmt, threadsPerBlock, ntests); break;
    }

    Kokkos::finalize();

    return 0;
}
