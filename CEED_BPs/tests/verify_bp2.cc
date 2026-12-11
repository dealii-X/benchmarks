#include "verify_bp_common.h"

namespace CeedBPVerify
{
  // Change to `float` and rebuild to verify this benchmark in FP32.
  using Number = double;

  bool
  verify_bp2(MPI_Comm comm, ConditionalOStream &pcout)
  {
    return run_single_bp_suite<CeedBP::BenchmarkKind::BP2, Number>(comm, pcout);
  }
} // namespace CeedBPVerify
