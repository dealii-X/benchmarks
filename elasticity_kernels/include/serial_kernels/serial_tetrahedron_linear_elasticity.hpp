#ifndef LINEARELASTICITYTETRAHEDRON_HPP
#define LINEARELASTICITYTETRAHEDRON_HPP

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <vector>

namespace LinearElasticity{
namespace Serial{

template<typename T>
double ExplicitBasis(const unsigned int nm, const unsigned int nq,
    const unsigned int nelmt, const T *__restrict__ dbasis0,
    const T *__restrict__ dbasis1, const T *__restrict__ dbasis2,
    const T *__restrict__ G, T *__restrict__ in, T *__restrict__ out,
    const T lambda = (T)1, const T mu = (T)1)
{
    const unsigned int ncomp = 3u;
    const std::size_t component_offset = static_cast<std::size_t>(nelmt) * nm;
    const T two_mu = (T)2 * mu;

    std::vector<T> wsp0(ncomp * nm);
    std::vector<T> rqr(ncomp * nq);
    std::vector<T> rqs(ncomp * nq);
    std::vector<T> rqt(ncomp * nq);

    for(unsigned int e = 0u; e < nelmt; ++e){
        const std::size_t element_offset = static_cast<std::size_t>(e) * nm;
        const std::size_t g_offset       = static_cast<std::size_t>(e) * 10u * nq;

        std::fill(wsp0.begin(), wsp0.end(), T(0.0));
        std::fill(rqr.begin(),  rqr.end(),  T(0.0));
        std::fill(rqs.begin(),  rqs.end(),  T(0.0));
        std::fill(rqt.begin(),  rqt.end(),  T(0.0));

        // step-1 : Copy from in (component-major [3][nelmt][nm]) to wsp0
        for(unsigned int c = 0u; c < ncomp; ++c){
            const T *__restrict__ in_c = in + c * component_offset + element_offset;
            for(unsigned int i = 0u; i < nm; ++i){
                wsp0[c * nm + i] = in_c[i];
            }
        }

        // step-2 : Forward derivative evaluation (ur, us, ut = D_d * u_i) for all 3 components
        for(unsigned int c = 0u; c < ncomp; ++c){
            T *__restrict__ ur_c = rqr.data() + c * nq;
            T *__restrict__ us_c = rqs.data() + c * nq;
            T *__restrict__ ut_c = rqt.data() + c * nq;

            for(unsigned int i = 0u; i < nm; ++i){
                const T u_i = wsp0[c * nm + i];
                for(unsigned int p = 0u; p < nq; ++p){
                    ur_c[p] += u_i * dbasis0[i * nq + p];
                    us_c[p] += u_i * dbasis1[i * nq + p];
                    ut_c[p] += u_i * dbasis2[i * nq + p];
                }
            }
        }
        std::fill(wsp0.begin(), wsp0.end(), T(0.0));

        // step-3 : Load geometric factors, apply chain rule and constitutive law (eps : C : eps)
        for(unsigned int p = 0u; p < nq; ++p){
            const T wdetJ = G[g_offset + 0u * nq + p];
            const T drdx  = G[g_offset + 1u * nq + p];
            const T drdy  = G[g_offset + 2u * nq + p];
            const T drdz  = G[g_offset + 3u * nq + p];
            const T dsdx  = G[g_offset + 4u * nq + p];
            const T dsdy  = G[g_offset + 5u * nq + p];
            const T dsdz  = G[g_offset + 6u * nq + p];
            const T dtdx  = G[g_offset + 7u * nq + p];
            const T dtdy  = G[g_offset + 8u * nq + p];
            const T dtdz  = G[g_offset + 9u * nq + p];

            T dudx[3][3];
            for(unsigned int c = 0u; c < ncomp; ++c){
                const T ur_c = rqr[c * nq + p];
                const T us_c = rqs[c * nq + p];
                const T ut_c = rqt[c * nq + p];

                dudx[c][0] = ur_c * drdx + us_c * dsdx + ut_c * dtdx;
                dudx[c][1] = ur_c * drdy + us_c * dsdy + ut_c * dtdy;
                dudx[c][2] = ur_c * drdz + us_c * dsdz + ut_c * dtdz;
            }

            const T div_u = dudx[0][0] + dudx[1][1] + dudx[2][2];

            const T sigma_xx = lambda * div_u + two_mu * dudx[0][0];
            const T sigma_yy = lambda * div_u + two_mu * dudx[1][1];
            const T sigma_zz = lambda * div_u + two_mu * dudx[2][2];
            const T sigma_xy = mu * (dudx[0][1] + dudx[1][0]);
            const T sigma_xz = mu * (dudx[0][2] + dudx[2][0]);
            const T sigma_yz = mu * (dudx[1][2] + dudx[2][1]);

            const T sigma[3][3] = {
                {sigma_xx, sigma_xy, sigma_xz},
                {sigma_xy, sigma_yy, sigma_yz},
                {sigma_xz, sigma_yz, sigma_zz}
            };

            for(unsigned int c = 0u; c < ncomp; ++c){
                rqr[c * nq + p] = wdetJ * (sigma[c][0] * drdx + sigma[c][1] * drdy + sigma[c][2] * drdz);
                rqs[c * nq + p] = wdetJ * (sigma[c][0] * dsdx + sigma[c][1] * dsdy + sigma[c][2] * dsdz);
                rqt[c * nq + p] = wdetJ * (sigma[c][0] * dtdx + sigma[c][1] * dtdy + sigma[c][2] * dtdz);
            }
        }

        // Reverse Operations

        // step-4 : Adjoint integration (y_{c,i} = sum_p sum_d D_d^T * f_{d,c})
        for(unsigned int c = 0u; c < ncomp; ++c){
            const T *__restrict__ rqr_c = rqr.data() + c * nq;
            const T *__restrict__ rqs_c = rqs.data() + c * nq;
            const T *__restrict__ rqt_c = rqt.data() + c * nq;

            for(unsigned int i = 0u; i < nm; ++i){
                T sum = T(0.0);
                for(unsigned int p = 0u; p < nq; ++p){
                    sum += rqr_c[p] * dbasis0[i * nq + p]
                         + rqs_c[p] * dbasis1[i * nq + p]
                         + rqt_c[p] * dbasis2[i * nq + p];
                }
                wsp0[c * nm + i] = sum;
            }
        }

        // step-5 : Copy from wsp0 to out (component-major [3][nelmt][nm])
        for(unsigned int c = 0u; c < ncomp; ++c){
            T *__restrict__ out_c = out + c * component_offset + element_offset;
            for(unsigned int i = 0u; i < nm; ++i){
                out_c[i] = wsp0[c * nm + i];
            }
        }
    }

    // return element-wise square of out array and apply sum reduction (accumulated in double for FP32 safety)
    const std::size_t nTotalM = static_cast<std::size_t>(nelmt) * ncomp * nm;
    return std::transform_reduce(out, out + nTotalM,
        0.0,
        std::plus<double>{},
        [](T val){
            const double v = static_cast<double>(val);
            return v * v;
        });
}

} //namespace Serial
} //namespace LinearElasticity

#endif //LINEARELASTICITYTETRAHEDRON_HPP