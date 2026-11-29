"""Commands return untrusted JSON; subprocess options enforce checked execution."""

import json
import subprocess
from unittest.mock import patch

import pytest

import hardware_benchmark.discovery as hardware


def test_json_command_decodes_stdout_and_sets_safe_options() -> None:
    response = subprocess.CompletedProcess(["example"], 0, '{"example": 1}', "")
    with patch.object(subprocess, "run", return_value=response) as runner:
        assert hardware.run_json_command(["example"]) == {"example": 1}
    runner.assert_called_once_with(
        ["example"],
        capture_output=True,
        text=True,
        encoding="utf-8-sig",
        check=True,
        timeout=20,
        env=None,
    )


def test_invalid_json_is_reported_precisely() -> None:
    response = subprocess.CompletedProcess(["example"], 0, "not JSON", "")
    with patch.object(subprocess, "run", return_value=response):
        with pytest.raises(json.JSONDecodeError):
            hardware.run_json_command(["example"])
