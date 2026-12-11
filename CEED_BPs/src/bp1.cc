#include "ceed_bp_driver.h"

using Number = double;

int main(int argc, char *argv[])
{
  return CeedBP::run_benchmark_main<CeedBP::BenchmarkKind::BP1, Number>(argc, argv);
}
