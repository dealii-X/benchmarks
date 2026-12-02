#ifndef SCALARMASSTETRAHEDRON_HPP
#define SCALARMASSTETRAHEDRON_HPP

#include <algorithm>
#include <numeric>
#include <vector>

namespace ScalarMass{
namespace Serial{

template<typename T>
T ExplicitBasis(const unsigned int nm, const unsigned int nq,
    const unsigned int nelmt, const T *__restrict__ basis,
    const T *__restrict__ JxW, T *__restrict__ in, T *__restrict__ out)
{
    // Intermediate Arrays
    // nm: total nodal/modal DoFs per element (e.g., (p+1)(p+2)(p+3)/6 for tet)
    // nq: total quadrature points per element (simplex or collapsed-tensor)
    std::vector<T> wsp0(nm);
    std::vector<T> wsp1(nq);

    for(unsigned int e = 0; e < nelmt; ++e){
        std::fill(wsp0.begin(), wsp0.end(), T(0.0));
        std::fill(wsp1.begin(), wsp1.end(), T(0.0));

        // step-1 : Copy from in to wsp0
        for(unsigned int i = 0; i < nm; ++i){
            wsp0[i] = in[e * nm + i];
        }

        // step-2 : Forward evaluation (u_p = B * u_i)
        for(unsigned int i = 0; i < nm; ++i){
            const T u_i = wsp0[i];
            for(unsigned int p = 0; p < nq; ++p){
                wsp1[p] += u_i * basis[i * nq + p];
            }
        }
        std::fill(wsp0.begin(), wsp0.end(), T(0.0));

        // step-3 : Multiply with weights and determinant of Jacobian
        for(unsigned int p = 0; p < nq; ++p){
            wsp1[p] *= JxW[e * nq + p];
        }

        // Reverse Operations

        // step-4 : Adjoint integration (y_i = B^T * (JxW * u_p))
        for(unsigned int i = 0; i < nm; ++i){
            T sum = T(0.0);
            for(unsigned int p = 0; p < nq; ++p){
                sum += wsp1[p] * basis[i * nq + p];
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
} //namespace ScalarMass

#endif //SCALARMASSTETRAHEDRON_HPP
