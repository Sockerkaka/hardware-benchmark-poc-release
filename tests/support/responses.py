"""Small explicit substitutes for operating-system command responses."""

import json
import subprocess
from collections.abc import Sequence


def json_process(payload: object) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(payload), stderr="")


def simulated_command(
    arguments: Sequence[str],
    linux_gpu_sample: str,
) -> subprocess.CompletedProcess[str]:
    program: str = arguments[0]
    if program == "powershell.exe":
        if "Win32_Processor" in arguments[-1]:
            return json_process(
                [{"Name": "Windows test CPU", "NumberOfCores": 4, "NumberOfLogicalProcessors": 8}]
            )
        if "Win32_VideoController" in arguments[-1]:
            return json_process([{"Name": "Windows test GPU", "DriverVersion": "1.0"}])
    if program == "lscpu":
        return json_process({"lscpu": [{"field": "Model name:", "data": "Linux test CPU"}]})
    if program == "lspci":
        return subprocess.CompletedProcess(arguments, 0, stdout=linux_gpu_sample, stderr="")
    if program == "/usr/sbin/system_profiler":
        if arguments[1] == "SPHardwareDataType":
            return json_process({"SPHardwareDataType": [{"chip_type": "Mac test CPU"}]})
        if arguments[1] == "SPDisplaysDataType":
            return json_process({"SPDisplaysDataType": [{"sppci_model": "Mac test GPU"}]})
    raise AssertionError(f"Unexpected command in test: {arguments}")
