#ifndef ceed_bp_verify_common_h
#define ceed_bp_verify_common_h

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mg_level_object.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/read_write_vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/vector.h>

#include <deal.II/multigrid/mg_matrix.h>

#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <memory>
#include <vector>

#include "ceed_bp_driver.h"

namespace CeedBPVerify
{
  using namespace dealii;

  template <int dim>
  class CurvedShearedManifold : public ChartManifold<dim, dim, dim>
  {
  public:
    static Point<dim>
    map_forward(const Point<dim> &chart_point)
    {
      const double xi   = chart_point[0];
      const double eta  = chart_point[1];
      const double zeta = chart_point[2];

      const double z = 0.7 * zeta;
      const double y = 1.1 * eta + 0.12 * std::sin(numbers::PI * zeta);
      const double x = 2.3 * xi + 0.18 * y +
                       0.15 * std::sin(numbers::PI * eta) *
                         std::cos(numbers::PI * zeta);
      return Point<dim>(x, y, z);
    }

    static Point<dim>
    map_backward(const Point<dim> &space_point)
    {
      const double x = space_point[0];
      const double y = space_point[1];
      const double z = space_point[2];

      const double zeta = z / 0.7;
      const double eta  = (y - 0.12 * std::sin(numbers::PI * zeta)) / 1.1;
      const double xi =
        (x - 0.18 * y -
         0.15 * std::sin(numbers::PI * eta) * std::cos(numbers::PI * zeta)) /
        2.3;
      return Point<dim>(xi, eta, zeta);
    }

    Point<dim>
    push_forward(const Point<dim> &chart_point) const override
    {
      return map_forward(chart_point);
    }

    Point<dim>
    pull_back(const Point<dim> &space_point) const override
    {
      return map_backward(space_point);
    }

    std::unique_ptr<Manifold<dim, dim>>
    clone() const override
    {
      return std::make_unique<CurvedShearedManifold<dim>>();
    }
  };

  template <int dim, typename Number = double>
  class ExactSolution : public Function<dim, Number>
  {
  public:
    explicit ExactSolution(const unsigned int n_components)
      : Function<dim, Number>(n_components)
    {}

    Number
    value(const Point<dim> &p, const unsigned int comp = 0) const override
    {
      const double scale = 1.0 + 0.3 * static_cast<double>(comp);
      return static_cast<Number>(scale * std::sin(numbers::PI * p[0]) *
                                 std::sin(numbers::PI * p[1]) *
                                 std::sin(numbers::PI * p[2]));
    }
  };

  template <int dim, typename Number = double>
  class ManufacturedPoissonRhs : public Function<dim, Number>
  {
  public:
    explicit ManufacturedPoissonRhs(const unsigned int n_components)
      : Function<dim, Number>(n_components)
    {}

    Number
    value(const Point<dim> &p, const unsigned int comp = 0) const override
    {
      const double scale = 1.0 + 0.3 * static_cast<double>(comp);
      return static_cast<Number>(scale * 3.0 * numbers::PI * numbers::PI *
                                 std::sin(numbers::PI * p[0]) *
                                 std::sin(numbers::PI * p[1]) *
                                 std::sin(numbers::PI * p[2]));
    }
  };

  template <typename Number>
  inline double
  relative_l2_diff_dev(
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &a,
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &b,
    const MPI_Comm                                                         comm)
  {
    const auto &owned = a.locally_owned_elements();
    LinearAlgebra::ReadWriteVector<Number> rw_a(owned);
    LinearAlgebra::ReadWriteVector<Number> rw_b(owned);
    rw_a.import_elements(a, VectorOperation::insert);
    rw_b.import_elements(b, VectorOperation::insert);

    double local_diff2 = 0.0;
    double local_ref2  = 0.0;
    for (const auto idx : owned)
      {
        const double va = static_cast<double>(rw_a[idx]);
        const double vb = static_cast<double>(rw_b[idx]);
        local_diff2 += (va - vb) * (va - vb);
        local_ref2 += vb * vb;
      }
    const double global_diff2 = Utilities::MPI::sum(local_diff2, comm);
    const double global_ref2  = Utilities::MPI::sum(local_ref2, comm);
    return std::sqrt(global_diff2 / std::max(1e-30, global_ref2));
  }

  template <typename Number>
  inline double
  relative_l2_diff_host_ref(
    const LinearAlgebra::distributed::Vector<Number, MemorySpace::Default> &a,
    const LinearAlgebra::distributed::Vector<double, MemorySpace::Host> &b_ref,
    const MPI_Comm                                                       comm)
  {
    const auto &owned = a.locally_owned_elements();
    LinearAlgebra::ReadWriteVector<Number> rw_a(owned);
    rw_a.import_elements(a, VectorOperation::insert);

    double local_diff2 = 0.0;
    double local_ref2  = 0.0;
    for (const auto idx : owned)
      {
        const double va = static_cast<double>(rw_a[idx]);
        const double vb = b_ref[idx];
        local_diff2 += (va - vb) * (va - vb);
        local_ref2 += vb * vb;
      }
    const double global_diff2 = Utilities::MPI::sum(local_diff2, comm);
    const double global_ref2  = Utilities::MPI::sum(local_ref2, comm);
    return std::sqrt(global_diff2 / std::max(1e-30, global_ref2));
  }

  template <CeedBP::BenchmarkKind Kind, int dim, int fe_degree, typename Number>
  inline bool
  verify_curved_operator(const MPI_Comm comm, ConditionalOStream &pcout)
  {
    using Traits       = CeedBP::BenchmarkTraits<Kind, dim, fe_degree, Number>;
    using OperatorType = typename Traits::OperatorType;
    constexpr int  n_components = Traits::n_components;
    constexpr bool is_mass =
      (Kind == CeedBP::BenchmarkKind::BP1 || Kind == CeedBP::BenchmarkKind::BP2);

    using DevVec =
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;
    using HostVec =
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Host>;
    using HostDoubleVec =
      LinearAlgebra::distributed::Vector<double, MemorySpace::Host>;

    parallel::distributed::Triangulation<dim> tria(comm);
    GridGenerator::subdivided_hyper_cube(tria, 2u, 0.0, 1.0);
    CurvedShearedManifold<dim> manifold;
    GridTools::transform(&CurvedShearedManifold<dim>::map_forward, tria);
    tria.set_all_manifold_ids(0);
    tria.set_manifold(0, manifold);

    auto            fe = Traits::make_fe();
    DoFHandler<dim> dof_handler(tria);
    dof_handler.distribute_dofs(fe);

    const IndexSet owned    = dof_handler.locally_owned_dofs();
    const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);

    AffineConstraints<Number> constraints;
    constraints.reinit(owned, relevant);
    if constexpr (Traits::apply_dirichlet)
      {
        VectorTools::interpolate_boundary_values(
          dof_handler,
          0,
          Functions::ZeroFunction<dim, Number>(n_components),
          constraints);
      }
    constraints.close();

    const auto part =
      std::make_shared<Utilities::MPI::Partitioner>(owned, relevant, comm);

    const MappingQ<dim> mapping(fe_degree);
    const Quadrature<1> quad_1d = Traits::make_quadrature_1d();

    // Exercise default construction, reinit(mapping, ...), clear(), and re-reinit
    OperatorType op_no_ovl;
    op_no_ovl.reinit(mapping, dof_handler, constraints, /*overlap=*/false, part);
    op_no_ovl.clear();
    op_no_ovl.reinit(mapping, dof_handler, constraints, /*overlap=*/false, part);

    // Exercise MGLevelObject<OperatorType> + mg::Matrix<DevVec> compatibility
    MGLevelObject<OperatorType> mg_ops(0, 0);
    mg_ops[0].reinit(mapping, dof_handler, constraints, /*overlap=*/true, part);
    mg::Matrix<DevVec> mg_matrix(mg_ops);

    DevVec  x, y_no_ovl, y_ovl, y_add_no_ovl, y_add_ovl, y_tvmult, y_tvmult_add;
    HostVec x_init_host;
    op_no_ovl.initialize_dof_vector(x);
    op_no_ovl.initialize_dof_vector(x_init_host);
    op_no_ovl.initialize_dof_vector(y_no_ovl);
    op_no_ovl.initialize_dof_vector(y_ovl);
    op_no_ovl.initialize_dof_vector(y_add_no_ovl);
    op_no_ovl.initialize_dof_vector(y_add_ovl);
    op_no_ovl.initialize_dof_vector(y_tvmult);
    op_no_ovl.initialize_dof_vector(y_tvmult_add);

    HostDoubleVec x_host(owned, relevant, comm);
    for (const auto gid : owned)
      {
        const Number val = static_cast<Number>(
          std::sin(0.17 * static_cast<double>(gid) + 0.3) +
          0.3 * std::cos(0.09 * static_cast<double>(gid)));
        x_init_host[gid] = val;
        x_host[gid]      = static_cast<double>(val);
      }
    x.import_elements(x_init_host, VectorOperation::insert);
    x_host.update_ghost_values();

    op_no_ovl.vmult(y_no_ovl, x);
    mg_matrix.vmult(0, y_ovl, x);

    y_add_no_ovl = x;
    y_add_no_ovl *= Number(0.5);
    op_no_ovl.vmult_add(y_add_no_ovl, x);

    y_add_ovl = x;
    y_add_ovl *= Number(0.5);
    mg_matrix.vmult_add(0, y_add_ovl, x);

    op_no_ovl.Tvmult(y_tvmult, x);
    y_tvmult_add = x;
    y_tvmult_add *= Number(0.5);
    op_no_ovl.Tvmult_add(y_tvmult_add, x);

    // Exact double-precision FEValues reference
    HostDoubleVec y_ref(owned, relevant, comm);
    HostDoubleVec y_add_ref(owned, relevant, comm);
    y_ref = 0.0;

    {
      FE_Q<dim>         fe_scalar(fe_degree);
      Quadrature<dim>   quad(quad_1d);
      const UpdateFlags flags =
        update_values | update_JxW_values |
        (is_mass ? update_default : update_gradients);
      FEValues<dim> fe_values(mapping, fe_scalar, quad, flags);

      const unsigned int n_scalar_dofs = fe_scalar.n_dofs_per_cell();
      const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
      const unsigned int n_q           = quad.size();

      std::vector<types::global_dof_index>          ldi(dofs_per_cell);
      std::array<std::vector<double>, n_components> x_local, y_local;
      for (int c = 0; c < n_components; ++c)
        {
          x_local[c].resize(n_scalar_dofs);
          y_local[c].resize(n_scalar_dofs);
        }

      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned())
          {
            cell->get_dof_indices(ldi);
            for (int c = 0; c < n_components; ++c)
              {
                for (unsigned int s = 0; s < n_scalar_dofs; ++s)
                  {
                    const unsigned int sys_i =
                      (n_components == 1) ?
                        s :
                        fe.component_to_system_index(c, s);
                    const types::global_dof_index gid = ldi[sys_i];
                    x_local[c][s] =
                      constraints.is_constrained(gid) ? 0.0 : x_host[gid];
                    y_local[c][s] = 0.0;
                  }
              }

            fe_values.reinit(cell);
            for (unsigned int q = 0; q < n_q; ++q)
              {
                const double jxw = fe_values.JxW(q);
                for (int c = 0; c < n_components; ++c)
                  {
                    if constexpr (is_mass)
                      {
                        double u_q = 0.0;
                        for (unsigned int s = 0; s < n_scalar_dofs; ++s)
                          u_q += fe_values.shape_value(s, q) * x_local[c][s];

                        for (unsigned int s = 0; s < n_scalar_dofs; ++s)
                          y_local[c][s] +=
                            fe_values.shape_value(s, q) * u_q * jxw;
                      }
                    else
                      {
                        Tensor<1, dim, double> grad_u_q;
                        for (unsigned int s = 0; s < n_scalar_dofs; ++s)
                          grad_u_q +=
                            fe_values.shape_grad(s, q) * x_local[c][s];

                        for (unsigned int s = 0; s < n_scalar_dofs; ++s)
                          y_local[c][s] +=
                            (fe_values.shape_grad(s, q) * grad_u_q) * jxw;
                      }
                  }
              }

            for (int c = 0; c < n_components; ++c)
              for (unsigned int s = 0; s < n_scalar_dofs; ++s)
                {
                  const unsigned int sys_i =
                    (n_components == 1) ? s : fe.component_to_system_index(c, s);
                  const types::global_dof_index gid = ldi[sys_i];
                  if (!constraints.is_constrained(gid))
                    y_ref[gid] += y_local[c][s];
                }
          }

      y_ref.compress(VectorOperation::add);

      for (const auto gid : owned)
        if (constraints.is_constrained(gid))
          y_ref[gid] = x_host[gid];

      for (const auto gid : owned)
        y_add_ref[gid] = 0.5 * x_host[gid] + y_ref[gid];
    }

    const double err_no_ovl = relative_l2_diff_host_ref(y_no_ovl, y_ref, comm);
    const double err_ovl    = relative_l2_diff_host_ref(y_ovl, y_ref, comm);
    const double err_add_no_ovl =
      relative_l2_diff_host_ref(y_add_no_ovl, y_add_ref, comm);
    const double err_add_ovl =
      relative_l2_diff_host_ref(y_add_ovl, y_add_ref, comm);
    const double err_tvmult = relative_l2_diff_host_ref(y_tvmult, y_ref, comm);
    const double err_tvmult_add =
      relative_l2_diff_host_ref(y_tvmult_add, y_add_ref, comm);

    const double tol =
      std::is_same_v<Number, float> ?
        ((!is_mass && fe_degree >= 5) ? 5e-4 : 5e-5) :
        1e-12;
    const bool ok = (err_no_ovl < tol) && (err_ovl < tol) &&
                    (err_add_no_ovl < tol) && (err_add_ovl < tol) &&
                    (err_tvmult < tol) && (err_tvmult_add < tol);

    pcout << "  [" << Traits::name << " Curved Q" << fe_degree << " "
          << (std::is_same_v<Number, float> ? "fp32" : "fp64") << "] "
          << "no_ovl=" << std::scientific << std::setprecision(2) << err_no_ovl
          << " ovl_mg=" << err_ovl << " add=" << err_add_no_ovl
          << " add_ovl=" << err_add_ovl << " T=" << err_tvmult
          << " T_add=" << err_tvmult_add << " -> " << (ok ? "PASS" : "FAIL")
          << "\n";
    return ok;
  }

  template <CeedBP::BenchmarkKind Kind, int dim, int fe_degree, typename Number>
  inline bool
  verify_dealii_cg(const MPI_Comm comm, ConditionalOStream &pcout)
  {
    using Traits               = CeedBP::BenchmarkTraits<Kind, dim, fe_degree, Number>;
    constexpr int n_components = Traits::n_components;
    using DevVec =
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;
    using HostVec =
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Host>;

    parallel::distributed::Triangulation<dim> tria(comm);
    GridGenerator::subdivided_hyper_cube(tria, 2u, 0.0, 1.0);
    CurvedShearedManifold<dim> manifold;
    GridTools::transform(&CurvedShearedManifold<dim>::map_forward, tria);
    tria.set_all_manifold_ids(0);
    tria.set_manifold(0, manifold);

    auto            fe = Traits::make_fe();
    DoFHandler<dim> dof_handler(tria);
    dof_handler.distribute_dofs(fe);

    const IndexSet owned    = dof_handler.locally_owned_dofs();
    const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dof_handler);

    AffineConstraints<Number> constraints;
    constraints.reinit(owned, relevant);
    if constexpr (Traits::apply_dirichlet)
      {
        VectorTools::interpolate_boundary_values(
          dof_handler,
          0,
          Functions::ZeroFunction<dim, Number>(n_components),
          constraints);
      }
    constraints.close();

    const auto part =
      std::make_shared<Utilities::MPI::Partitioner>(owned, relevant, comm);
    const MappingQ<dim> mapping(fe_degree);
    typename Traits::OperatorType op(
      mapping, dof_handler, constraints, /*overlap=*/true, part);

    DevVec  rhs, x_zero, x_nz, ax;
    HostVec rhs_host;
    op.initialize_dof_vector(rhs);
    op.initialize_dof_vector(rhs_host);
    op.initialize_dof_vector(x_zero);
    op.initialize_dof_vector(x_nz);
    op.initialize_dof_vector(ax);

    VectorTools::create_right_hand_side(
      mapping,
      dof_handler,
      Quadrature<dim>(Traits::make_quadrature_1d()),
      Functions::ConstantFunction<dim, Number>(Number(1), n_components),
      rhs_host,
      constraints);
    rhs.import_elements(rhs_host, VectorOperation::insert);

    const double abs_tol = std::is_same_v<Number, float> ? 1e-7 : 1e-16;
    const double rel_tol = std::is_same_v<Number, float> ? 1e-5 : 1e-9;

    ReductionControl c_zero(20000, abs_tol, rel_tol);
    x_zero = Number(0);
    {
      SolverCG<DevVec> cg(c_zero);
      cg.solve(op, x_zero, rhs, PreconditionIdentity());
    }

    ReductionControl c_nz(20000, abs_tol, rel_tol);
    x_nz = rhs;
    x_nz *= Number(0.01);
    {
      SolverCG<DevVec> cg(c_nz);
      cg.solve(op, x_nz, rhs, PreconditionIdentity());
    }

    op.vmult(ax, x_zero);
    const double res_zero = relative_l2_diff_dev(ax, rhs, comm);
    op.vmult(ax, x_nz);
    const double res_nz = relative_l2_diff_dev(ax, rhs, comm);
    const double err_nz = relative_l2_diff_dev(x_nz, x_zero, comm);

    const double tol = std::is_same_v<Number, float> ? 1e-4 : 1e-8;
    const bool   ok  = (res_zero < tol) && (res_nz < tol) && (err_nz < tol);

    pcout << "  [" << Traits::name << " CG Q" << fe_degree << " "
          << (std::is_same_v<Number, float> ? "fp32" : "fp64") << "] "
          << "iters(zero/nz)=" << c_zero.last_step() << "/" << c_nz.last_step()
          << " res_zero=" << std::scientific << std::setprecision(2) << res_zero
          << " res_nz=" << res_nz << " err_nz=" << err_nz << " -> "
          << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
  }

  template <CeedBP::BenchmarkKind Kind, int dim, int fe_degree, typename Number>
  inline bool
  verify_pde_convergence(const MPI_Comm comm, ConditionalOStream &pcout)
  {
    using Traits                = CeedBP::BenchmarkTraits<Kind, dim, fe_degree, Number>;
    constexpr int  nq           = Traits::nq;
    constexpr int  n_components = Traits::n_components;
    constexpr bool is_mass =
      (Kind == CeedBP::BenchmarkKind::BP1 || Kind == CeedBP::BenchmarkKind::BP2);

    using DevVec =
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Default>;
    using HostVec =
      LinearAlgebra::distributed::Vector<Number, MemorySpace::Host>;

    double l2_errors[2] = {0.0, 0.0};
    for (int level = 0; level < 2; ++level)
      {
        parallel::distributed::Triangulation<dim> tria(comm);
        GridGenerator::hyper_cube(tria, 0.0, 1.0);
        tria.refine_global(2 + level);

        auto            fe = Traits::make_fe();
        DoFHandler<dim> dof_handler(tria);
        dof_handler.distribute_dofs(fe);

        const IndexSet owned = dof_handler.locally_owned_dofs();
        const IndexSet relevant =
          DoFTools::extract_locally_relevant_dofs(dof_handler);

        AffineConstraints<Number> constraints;
        constraints.reinit(owned, relevant);
        if constexpr (Traits::apply_dirichlet)
          {
            VectorTools::interpolate_boundary_values(
              dof_handler,
              0,
              Functions::ZeroFunction<dim, Number>(n_components),
              constraints);
          }
        constraints.close();

        const auto part =
          std::make_shared<Utilities::MPI::Partitioner>(owned, relevant, comm);
        const MappingQ<dim> mapping(fe_degree);
        typename Traits::OperatorType op(
          mapping, dof_handler, constraints, /*overlap=*/true, part);

        DevVec  rhs, sol;
        HostVec rhs_host;
        op.initialize_dof_vector(rhs);
        op.initialize_dof_vector(rhs_host);
        op.initialize_dof_vector(sol);

        const Quadrature<dim> quad(Traits::make_quadrature_1d());
        if constexpr (is_mass)
          {
            ExactSolution<dim, Number> rhs_func(n_components);
            VectorTools::create_right_hand_side(
              mapping, dof_handler, quad, rhs_func, rhs_host, constraints);
          }
        else
          {
            ManufacturedPoissonRhs<dim, Number> rhs_func(n_components);
            VectorTools::create_right_hand_side(
              mapping, dof_handler, quad, rhs_func, rhs_host, constraints);
          }
        rhs.import_elements(rhs_host, VectorOperation::insert);

        const double abs_tol = std::is_same_v<Number, float> ? 1e-8 : 1e-16;
        const double rel_tol = std::is_same_v<Number, float> ? 1e-6 : 1e-11;
        ReductionControl control(20000, abs_tol, rel_tol);
        sol = Number(0);
        SolverCG<DevVec> cg(control);
        cg.solve(op, sol, rhs, PreconditionIdentity());

        LinearAlgebra::distributed::Vector<double, MemorySpace::Host> sol_host(
          owned, relevant, comm);
        LinearAlgebra::ReadWriteVector<Number> rw(owned);
        rw.import_elements(sol, VectorOperation::insert);
        for (const auto idx : owned)
          sol_host[idx] = static_cast<double>(rw[idx]);
        sol_host.update_ghost_values();

        Vector<double> cell_err(tria.n_active_cells());
        VectorTools::integrate_difference(mapping,
                                          dof_handler,
                                          sol_host,
                                          ExactSolution<dim, double>(n_components),
                                          cell_err,
                                          QGauss<dim>(nq + 2),
                                          VectorTools::L2_norm);
        l2_errors[level] =
          VectorTools::compute_global_error(tria, cell_err, VectorTools::L2_norm);
      }

    const double rate     = std::log2(l2_errors[0] / l2_errors[1]);
    const double expected = static_cast<double>(fe_degree + 1);
    const bool   ok       = rate > (expected - 0.30);

    pcout << "  [" << Traits::name << " L2 Conv Q" << fe_degree << " "
          << (std::is_same_v<Number, float> ? "fp32" : "fp64") << "] e0="
          << std::scientific << std::setprecision(2) << l2_errors[0]
          << " e1=" << l2_errors[1] << " rate=" << std::fixed
          << std::setprecision(2) << rate << " (expected " << expected
          << ") -> " << (ok ? "PASS" : "FAIL") << "\n";
    return ok;
  }

  template <CeedBP::BenchmarkKind Kind, typename Number = double>
  inline bool
  run_single_bp_suite(const MPI_Comm comm, ConditionalOStream &pcout)
  {
    static_assert(std::is_same_v<Number, double> ||
                    std::is_same_v<Number, float>,
                  "CeedBPVerify::run_single_bp_suite supports double (FP64) or "
                  "float (FP32).");
    using Meta = CeedBP::BenchmarkTraits<Kind, 3, 1, Number>;
    pcout << "\n-- " << Meta::name << " (" << Meta::description << ", "
          << (std::is_same_v<Number, float> ? "fp32" : "fp64") << ") --\n";

    bool ok = true;
    // Curved/sheared operator checks across p = 1..8 (vmult, vmult_add, Tvmult,
    // Tvmult_add, reinit/clear, MGLevelObject + mg::Matrix)
    ok &= verify_curved_operator<Kind, 3, 1, Number>(comm, pcout);
    ok &= verify_curved_operator<Kind, 3, 2, Number>(comm, pcout);
    ok &= verify_curved_operator<Kind, 3, 3, Number>(comm, pcout);
    ok &= verify_curved_operator<Kind, 3, 4, Number>(comm, pcout);
    ok &= verify_curved_operator<Kind, 3, 5, Number>(comm, pcout);
    ok &= verify_curved_operator<Kind, 3, 6, Number>(comm, pcout);
    ok &= verify_curved_operator<Kind, 3, 7, Number>(comm, pcout);
    ok &= verify_curved_operator<Kind, 3, 8, Number>(comm, pcout);

    // dealii::SolverCG & L2 convergence
    ok &= verify_dealii_cg<Kind, 3, 2, Number>(comm, pcout);
    if constexpr (Meta::n_components == 1)
      ok &= verify_dealii_cg<Kind, 3, 4, Number>(comm, pcout);
    ok &= verify_pde_convergence<Kind, 3, 2, Number>(comm, pcout);
    return ok;
  }

  bool verify_bp1(MPI_Comm comm, ConditionalOStream &pcout);
  bool verify_bp2(MPI_Comm comm, ConditionalOStream &pcout);
  bool verify_bp3(MPI_Comm comm, ConditionalOStream &pcout);
  bool verify_bp4(MPI_Comm comm, ConditionalOStream &pcout);
  bool verify_bp5(MPI_Comm comm, ConditionalOStream &pcout);
  bool verify_bp6(MPI_Comm comm, ConditionalOStream &pcout);
} // namespace CeedBPVerify

#endif // ceed_bp_verify_common_h
