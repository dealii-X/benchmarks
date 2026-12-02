#ifndef SCALARLAPLACETETRAHEDRON_HPP
#define SCALARLAPLACETETRAHEDRON_HPP

#include <algorithm>
#include <numeric>
#include <vector>

namespace ScalarLaplace{
namespace Serial{

template<typename T>
T ExplicitBasis(const unsigned int nm, const unsigned int nq,
    const unsigned int nelmt, const T *__restrict__ dbasis0,
    const T *__restrict__ dbasis1, const T *__restrict__ dbasis2,
    const T *__restrict__ G, T *__restrict__ in, T *__restrict__ out)
{
    std::vector<T> wsp0(nm);
    std::vector<T> wsp1(nq);
    std::vector<T> wsp2(nq);
    std::vector<T> wsp3(nq);

    for(unsigned int e = 0; e < nelmt; ++e){
        std::fill(wsp0.begin(), wsp0.end(), T(0.0));
        std::fill(wsp1.begin(), wsp1.end(), T(0.0));
        std::fill(wsp2.begin(), wsp2.end(), T(0.0));
        std::fill(wsp3.begin(), wsp3.end(), T(0.0));

        // step-1 : Copy from in to wsp0
        for(unsigned int i = 0; i < nm; ++i){
            wsp0[i] = in[e * nm + i];
        }

        // step-2 : Forward derivative evaluation (du_d = D_d * u_i)
        for(unsigned int i = 0; i < nm; ++i){
            const T u_i = wsp0[i];
            for(unsigned int p = 0; p < nq; ++p){
                wsp1[p] += u_i * dbasis0[i * nq + p];
                wsp2[p] += u_i * dbasis1[i * nq + p];
                wsp3[p] += u_i * dbasis2[i * nq + p];
            }
        }
        std::fill(wsp0.begin(), wsp0.end(), T(0.0));

        // step-3 : Multiply with symmetric metric tensor, weights, and determinant of Jacobian
        const T *__restrict__ g00 = G + e * 6 * nq + 0 * nq;
        const T *__restrict__ g01 = G + e * 6 * nq + 1 * nq;
        const T *__restrict__ g02 = G + e * 6 * nq + 2 * nq;
        const T *__restrict__ g11 = G + e * 6 * nq + 3 * nq;
        const T *__restrict__ g12 = G + e * 6 * nq + 4 * nq;
        const T *__restrict__ g22 = G + e * 6 * nq + 5 * nq;

        for(unsigned int p = 0; p < nq; ++p){
            const T du0 = wsp1[p];
            const T du1 = wsp2[p];
            const T du2 = wsp3[p];

            wsp1[p] = g00[p] * du0 + g01[p] * du1 + g02[p] * du2;
            wsp2[p] = g01[p] * du0 + g11[p] * du1 + g12[p] * du2;
            wsp3[p] = g02[p] * du0 + g12[p] * du1 + g22[p] * du2;
        }

        // Reverse Operations

        // step-4 : Adjoint integration (y_i = sum_d D_d^T * (G * du)_d)
        for(unsigned int i = 0; i < nm; ++i){
            T sum = T(0.0);
            for(unsigned int p = 0; p < nq; ++p){
                sum += wsp1[p] * dbasis0[i * nq + p]
                     + wsp2[p] * dbasis1[i * nq + p]
                     + wsp3[p] * dbasis2[i * nq + p];
            }
            wsp0[i] = sum;
        }

        // step-5 : Copy from wsp0 to out
        for(unsigned int i = 0; i < nm; ++i){
            out[e * nm + i] = wsp0[i];
        }
    }

    // return element-wise square of out array and apply sum reduction
    return std::transform_reduce(out, out + nelmt * nm,
        out, T{},
        [](T lhs, T rhs){return rhs + lhs;},
        [](T val1, T val2){return val1 * val2;});
}

} //namespace Serial
} //namespace ScalarLaplace

#endif //SCALARLAPLACETETRAHEDRON_HPP