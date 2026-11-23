#include <iostream>
#include <kernels/BK2/templated_kokkos_kernels.hpp>
#include <timer.hpp>
#include <benchmark_printer.hpp>

template<typename T, const unsigned int nq>
void run_test(const unsigned int nelmt, const unsigned int nelmtPerBatch, 
    const unsigned int numBlocks, const unsigned int threadsPerBlock, const unsigned int ntests)
{
    constexpr unsigned int nm = nq - 1;
    constexpr unsigned int ncomp = 3;
    
    //Allocation of arrays
    T* basis = new T[nm * nq];
    T* JxW   = new T[nelmt * nq * nq * nq];
    T* in    = new T[nelmt * ncomp * nm * nm * nm];
    T* out   = new T[nelmt * ncomp * nm * nm * nm];


    //Initialize the input and output arrays
    std::fill(JxW, JxW + nelmt * nq * nq * nq, (T)1.0f);
    std::fill(in, in + nelmt * ncomp * nm * nm * nm, (T)3.0f);
    std::fill(out, out + nelmt * ncomp * nm * nm * nm, (T)0.0f);


    //Initialization of basis functions
    for(unsigned int p = 0u; p < nq; p++)
    {
        for(unsigned int i = 0u; i < nm; i++)
        {
            basis[i * nq + p] = std::cos((T)(i * nq + p));
        }
    }

    BenchmarkPrinter<T> printer;
    printer.print_header();


    // ------------------------- 2D Block(pq)---------------------------------------------------
    {
        std::vector<double> results = BK2::Parallel::Kokkos_MassOperator<T, nq>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, basis, JxW, in, out, ntests);
        auto DOFs = results[0]; auto sum = results[1]; auto time = results[2];

        uint64_t nDOF = (uint64_t)ncomp * nm * nm * nm * nelmt; uint64_t nQuad = (uint64_t)nq * nq * nq * nelmt;
        T bw = 1.0e-9 *(2 * nDOF + nQuad) * sizeof(T) / time;
        printer("BK2", nm - 1, nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, nDOF, time, DOFs, bw, std::sqrt(sum));
    }


    delete[] basis; delete[] JxW; delete[] in; delete[] out;
}

int main(int argc, char **argv){
    using T = double;
    int shmemPerBlock = 10000;

    Kokkos::initialize(argc, argv);

    unsigned int p                 = (argc > 1) ? atoi(argv[1]) : 2u;    unsigned int nq = p + 2;
    unsigned int nelmt             = (argc > 2) ? atoi(argv[2]) : 1 << 16;

    unsigned int nelmtPerBatch     = (argc > 3) ? atoi(argv[3]) : std::max(1UL, shmemPerBlock / (2 * nq * nq * nq) / sizeof(T));
    unsigned int numBlocks         = (argc > 4) ? atoi(argv[4]) : std::max(1U, (nelmt + nelmtPerBatch - 1) / nelmtPerBatch);

    unsigned int threadsPerBlock   = nq * nq * std::max(1u, nelmtPerBatch);

    threadsPerBlock                = (argc > 5) ? atoi(argv[5]) : threadsPerBlock;
    unsigned int ntests            = (argc > 6) ? atoi(argv[6]) : 10u;

    std::cout.precision(8);

    switch(nq) {
        case 3: run_test<T, 3>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 4: run_test<T, 4>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 5: run_test<T, 5>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 6: run_test<T, 6>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 7: run_test<T, 7>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 8: run_test<T, 8>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 9: run_test<T, 9>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        case 10: run_test<T, 10>(nelmt, nelmtPerBatch, numBlocks, threadsPerBlock, ntests); break;
        default:
            std::cerr << "Error: Unsupported p value. Please use a value between 1 and 8." << std::endl;
            return 1;
    }

    Kokkos::finalize();
    return 0;
}