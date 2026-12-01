#include <iostream>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <kokkos_scalar_mass_tetrahedron.hpp>
#include <timer.hpp>
#include <benchmark_printer.hpp>

constexpr unsigned int tet_num_modes(const unsigned int p){
    return (p + 1u) * (p + 2u) * (p + 3u) / 6u;
}

constexpr unsigned int tet_num_quad(const unsigned int p){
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
    return (p >= 1u && p <= 8u) ? nq_curved[p] : 0u;
}

template<typename T, const unsigned int p, const unsigned int nm, const unsigned int nq>
void run_test(const unsigned int nelmt, const unsigned int nelmtPerBatch,
    const unsigned int numBlocks, const unsigned int threadsPerBlock, const unsigned int ntests)
{
    const unsigned int ndof_total = nm;

    // Allocation of arrays
    T* basis = new T[static_cast<size_t>(nm) * nq];
    T* JxW   = new T[static_cast<size_t>(nelmt) * nq];
    T* in    = new T[static_cast<size_t>(nelmt) * ndof_total];
    T* out   = new T[static_cast<size_t>(nelmt) * ndof_total];

    // Initialize the input and output arrays
    for(size_t i = 0; i < static_cast<size_t>(nelmt) * ndof_total; ++i)
        in[i] = std::sin(i);

    std::fill(out, out + static_cast<size_t>(nelmt) * ndof_total, (T)0.0);

    // Initialize precomputed 3D tetrahedral basis matrix B [nm][nq]
    for(unsigned int q = 0u; q < nq; q++)
    {
        for(unsigned int i = 0u; i < nm; i++)
        {
            basis[i * nq + q] = std::sin(i * nq + q);
        }
    }

    // Initialize JxW (w * detJ = 1 scalar per quadrature point for curved elements)
    for(size_t i = 0; i < static_cast<size_t>(nelmt) * nq; i++)
    {
        JxW[i] = std::cos(i);
    }

    BenchmarkPrinter<T> printer;
    printer.print_header();

    // ------------------------- 1D Thread-per-Element (V7 Generic) ----------------------------
    {
        std::vector<double> results = BK1::Parallel::Kokkos_MassOperator_V7_Generic<T, nm, nq>(
            nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, basis, JxW, in, out, ntests);
        auto DOFs = results[0]; auto sum = results[1]; auto time = results[2];

        uint64_t nDOF  = (uint64_t)nm * nelmt;
        uint64_t nQuad = (uint64_t)nq * nelmt;
        T bw = 1.0e-9 * (2 * nDOF + nQuad) * sizeof(T) / time;
        printer("Mass", p, nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, nDOF, time, DOFs, bw, std::sqrt(sum));
    }

    delete[] basis; delete[] JxW; delete[] in; delete[] out;
}

int main(int argc, char **argv){
    using T = double;
    int shmemPerBlock = 40000;

    Kokkos::initialize(argc, argv);

    unsigned int p               = (argc > 1) ? atoi(argv[1]) : 2u;
    if(p < 1u || p > 8u){
        std::cerr << "Error: Unsupported p value. Please use a value between 1 and 8." << std::endl;
        Kokkos::finalize();
        return 1;
    }

    unsigned int nm              = tet_num_modes(p);
    unsigned int nq              = tet_num_quad(p);
    unsigned int nelmt           = (argc > 2) ? atoi(argv[2]) : 1 << 16;

    unsigned int stageCols       = std::max(nm | 1u, std::min(nq, 16u) | 1u);
    unsigned int nelmtPerBatch   = (argc > 3) ? atoi(argv[3])
                                              : std::min(256u, static_cast<unsigned int>(std::max<size_t>(1, shmemPerBlock / (stageCols * sizeof(T)))));
    unsigned int numBlocks       = (argc > 4) ? atoi(argv[4]) : std::max(1U, (nelmt + nelmtPerBatch - 1) / nelmtPerBatch);

    unsigned int threadsPerBlock = std::max(1u, nelmtPerBatch);
    threadsPerBlock              = (argc > 5) ? atoi(argv[5]) : threadsPerBlock;
    unsigned int ntests          = (argc > 6) ? atoi(argv[6]) : 10u;

    std::cout.precision(8);

    switch(p) {
        case 1: run_test<T, 1, tet_num_modes(1), tet_num_quad(1)>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 2: run_test<T, 2, tet_num_modes(2), tet_num_quad(2)>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 3: run_test<T, 3, tet_num_modes(3), tet_num_quad(3)>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 4: run_test<T, 4, tet_num_modes(4), tet_num_quad(4)>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 5: run_test<T, 5, tet_num_modes(5), tet_num_quad(5)>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 6: run_test<T, 6, tet_num_modes(6), tet_num_quad(6)>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 7: run_test<T, 7, tet_num_modes(7), tet_num_quad(7)>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 8: run_test<T, 8, tet_num_modes(8), tet_num_quad(8)>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        default:
            std::cerr << "Error: Unsupported p value. Please use a value between 1 and 8." << std::endl;
            Kokkos::finalize();
            return 1;
    }

    Kokkos::finalize();

    return 0;
}