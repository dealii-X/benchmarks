#include <iostream>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <serial_kernels/scalarMassTetrahedron.hpp>
#include <serial_kernels/scalarLaplaceTetrahedron.hpp>

inline unsigned int tet_num_quad(const unsigned int p){
    static constexpr unsigned int nq_curved[9] = {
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

    if(p < 1u || p > 8u){
        std::cerr << "Error: supported polynomial order is 1 <= p <= 8 (got p=" << p << ").\n";
        std::exit(EXIT_FAILURE);
    }
    return nq_curved[p];
}

template<typename T>
void run_test(const unsigned int nm, const unsigned int nq, const unsigned int nelmt){

    const unsigned int ndof_total = nm;

    // Allocation of shared arrays
    T* in      = new T[static_cast<size_t>(nelmt) * ndof_total];
    T* out     = new T[static_cast<size_t>(nelmt) * ndof_total];

    // Allocation of ScalarMass arrays
    T* basis   = new T[static_cast<size_t>(nm) * nq];
    T* JxW     = new T[static_cast<size_t>(nelmt) * nq];

    // Allocation of ScalarLaplace arrays
    T* dbasis0 = new T[static_cast<size_t>(nm) * nq];
    T* dbasis1 = new T[static_cast<size_t>(nm) * nq];
    T* dbasis2 = new T[static_cast<size_t>(nm) * nq];
    T* G       = new T[static_cast<size_t>(nelmt) * 6 * nq];

    // Initialize shared input and output arrays
    for(size_t i = 0; i < static_cast<size_t>(nelmt) * ndof_total; ++i)
        in[i] = std::sin(i);

    std::fill(out, out + static_cast<size_t>(nelmt) * ndof_total, (T)0.0);

    // Initialize precomputed 3D tetrahedral basis B [nm][nq] and derivatives D_d [nm][nq]
    for(unsigned int p = 0u; p < nq; p++)
    {
        for(unsigned int i = 0u; i < nm; i++)
        {
            basis[i * nq + p]   = std::sin(i * nq + p);
            dbasis0[i * nq + p] = std::sin(i * nq + p);
            dbasis1[i * nq + p] = std::cos(i * nq + p);
            dbasis2[i * nq + p] = std::sin(i * nq + p + 1u);
        }
    }

    // Initialize JxW (w * detJ = 1 scalar per quadrature point for curved elements)
    for(size_t i = 0; i < static_cast<size_t>(nelmt) * nq; i++)
    {
        JxW[i] = std::cos(i);
    }

    // Initialize G (6 symmetric metric components scaled by JxW per quadrature point)
    for(size_t i = 0; i < static_cast<size_t>(nelmt) * 6 * nq; i++)
    {
        G[i] = std::cos(i);
    }

    //---------------------------Serial Kernels--------------------------------------------------------
    T SerialExplicitMass = ScalarMass::Serial::ExplicitBasis<T>(
        nm, nq, nelmt, basis, JxW, in, out);

    std::cout << "ScalarMass    SerialExplicit (nm=" << nm << ", nq=" << nq << ") norm = "
              << std::sqrt(std::abs(SerialExplicitMass)) << "\n";

    std::fill(out, out + static_cast<size_t>(nelmt) * ndof_total, (T)0.0);

    T SerialExplicitLaplace = ScalarLaplace::Serial::ExplicitBasis<T>(
        nm, nq, nelmt, dbasis0, dbasis1, dbasis2, G, in, out);

    std::cout << "ScalarLaplace SerialExplicit (nm=" << nm << ", nq=" << nq << ") norm = "
              << std::sqrt(std::abs(SerialExplicitLaplace)) << "\n";

    delete[] basis; delete[] JxW;
    delete[] dbasis0; delete[] dbasis1; delete[] dbasis2; delete[] G;
    delete[] in; delete[] out;
}

int main(int argc, char **argv){
    unsigned int p     = (argc > 1) ? atoi(argv[1]) : 2u;
    unsigned int nelmt = (argc > 2) ? atoi(argv[2]) : 1 << 16;

    unsigned int nm    = (p + 1u) * (p + 2u) * (p + 3u) / 6u;
    unsigned int nq    = (argc > 3) ? atoi(argv[3]) : tet_num_quad(p);

    std::cout.precision(8);
    run_test<double>(nm, nq, nelmt);

    return 0;
}