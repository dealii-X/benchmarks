#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/multithread_info.h>

#include <iostream>

namespace CeedBPVerify
{
  bool verify_bp1(MPI_Comm comm, dealii::ConditionalOStream &pcout);
  bool verify_bp2(MPI_Comm comm, dealii::ConditionalOStream &pcout);
  bool verify_bp3(MPI_Comm comm, dealii::ConditionalOStream &pcout);
  bool verify_bp4(MPI_Comm comm, dealii::ConditionalOStream &pcout);
  bool verify_bp5(MPI_Comm comm, dealii::ConditionalOStream &pcout);
  bool verify_bp6(MPI_Comm comm, dealii::ConditionalOStream &pcout);
} // namespace CeedBPVerify

int
main(int argc, char *argv[])
{
  dealii::Utilities::MPI::MPI_InitFinalize mpi_init(argc, argv);
  const MPI_Comm                           comm = MPI_COMM_WORLD;
  dealii::ConditionalOStream               pcout(
    std::cout, dealii::Utilities::MPI::this_mpi_process(comm) == 0);

  pcout << "=== CeedBP BP1-BP6 Verification Suite (ranks="
        << dealii::Utilities::MPI::n_mpi_processes(comm)
        << ", threads=" << dealii::MultithreadInfo::n_threads()
        << ", device_mpi="
#ifdef DEAL_II_MPI_WITH_DEVICE_SUPPORT
        << "on"
#else
        << "off"
#endif
        << ") ===\n";

  bool all_ok = true;
  all_ok &= CeedBPVerify::verify_bp1(comm, pcout);
  all_ok &= CeedBPVerify::verify_bp2(comm, pcout);
  all_ok &= CeedBPVerify::verify_bp3(comm, pcout);
  all_ok &= CeedBPVerify::verify_bp4(comm, pcout);
  all_ok &= CeedBPVerify::verify_bp5(comm, pcout);
  all_ok &= CeedBPVerify::verify_bp6(comm, pcout);

  pcout << "\n=== OVERALL RESULT: " << (all_ok ? "ALL PASSED" : "FAILED")
        << " ===\n";
  return all_ok ? 0 : 1;
}
