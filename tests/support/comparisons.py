"""Simulated comparison runs with fixture hardware and real bounded CPU arithmetic."""

from uuid import uuid4

from hardware_benchmark.benchmarks.cpu_baseline import (
    BenchmarkConfig,
    result_to_dict,
    run_cpu_baseline,
)
from hardware_benchmark.experiments.comparison_cases import configuration
from hardware_benchmark.reporting import RunReport
from hardware_benchmark.reports.validation import validate_run_report
from tests.support.run_reports import saved_report


def simulated_run(config: BenchmarkConfig) -> RunReport:
    value = saved_report()
    value["run_id"] = str(uuid4())
    value["requested_configuration"] = configuration(config)
    value["benchmark"] = {
        "status": "ok",
        "error": None,
        "result": result_to_dict(run_cpu_baseline(config)),
    }
    return validate_run_report(value)
