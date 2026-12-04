#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <serial_kernels/serial_tetrahedron_linear_elasticity.hpp>

inline unsigned int tet_num_quad(const unsigned int p){
    static constexpr unsigned int nq_curved[4] = {
        0u,   // unused (p = 0)
        14u,  // p = 1
        35u,  // p = 2
        59u   // p = 3
    };

    if(p < 1u || p > 3u){
        std::cerr << "Error: supported polynomial order is 1 <= p <= 3 (got p=" << p << ").\n";
        std::exit(EXIT_FAILURE);
    }
    return nq_curved[p];
}

template<typename T>
void run_test(const unsigned int nm, const unsigned int nq, const unsigned int nelmt){

    const unsigned int ncomp      = 3u;
    const unsigned int ndof_total = ncomp * nm;

    // Lame material parameters
    const T lambda = (T)1.0;
    const T mu     = (T)1.0;

    // Allocation of arrays
    const std::size_t nTotalM = static_cast<std::size_t>(nelmt) * ndof_total;
    const std::size_t nTotalG = static_cast<std::size_t>(nelmt) * 10u * nq;

    T* dbasis0 = new T[static_cast<std::size_t>(nm) * nq];
    T* dbasis1 = new T[static_cast<std::size_t>(nm) * nq];
    T* dbasis2 = new T[static_cast<std::size_t>(nm) * nq];
    T* G       = new T[nTotalG];
    T* in      = new T[nTotalM];
    T* out     = new T[nTotalM];

    // Initialize input and output arrays (3 components for vector field)
    for(std::size_t i = 0; i < nTotalM; ++i)
        in[i] = static_cast<T>(std::sin(static_cast<double>(i)));

    std::fill(out, out + nTotalM, (T)0.0);

    // Initialize precomputed 3D tetrahedral derivative basis matrices D_d [nm][nq]
    for(unsigned int i = 0u; i < nm; ++i)
    {
        for(unsigned int p = 0u; p < nq; ++p)
        {
            dbasis0[i * nq + p] = static_cast<T>(std::sin(static_cast<double>(i * nq + p)));
            dbasis1[i * nq + p] = static_cast<T>(std::cos(static_cast<double>(i * nq + p)));
            dbasis2[i * nq + p] = static_cast<T>(std::sin(static_cast<double>(i * nq + p + 1u)));
        }
    }

    // Initialize G (wdetJ and 3x3 inverse Jacobian J^{-1} = 10 scalars per quadrature point)
    for(std::size_t i = 0; i < nTotalG; ++i)
    {
        G[i] = static_cast<T>(std::cos(static_cast<double>(i)));
    }

    //---------------------------Serial Kernels--------------------------------------------------------
    double SerialExplicit = LinearElasticity::Serial::ExplicitBasis<T>(
        nm, nq, nelmt, dbasis0, dbasis1, dbasis2,
        G, in, out, lambda, mu);

    std::cout << "LinearElasticity SerialExplicit (nm=" << nm << ", nq=" << nq << ") norm = "
              << std::sqrt(std::abs(SerialExplicit)) << "\n";

    delete[] dbasis0; delete[] dbasis1; delete[] dbasis2; delete[] G;
    delete[] in; delete[] out;
}

int main(int argc, char **argv){
    unsigned int p     = (argc > 1) ? static_cast<unsigned int>(std::atoi(argv[1])) : 2u;
    unsigned int nelmt = (argc > 2) ? static_cast<unsigned int>(std::max(1, std::atoi(argv[2]))) : (1u << 16);

    unsigned int nm    = (p + 1u) * (p + 2u) * (p + 3u) / 6u;
    unsigned int nq    = (argc > 3) ? static_cast<unsigned int>(std::max(1, std::atoi(argv[3]))) : tet_num_quad(p);

    std::cout.precision(8);
    run_test<float>(nm, nq, nelmt);

    return 0;
}