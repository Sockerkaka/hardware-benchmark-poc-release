"""CPU response parsing runs independently of the host operating system."""

import pytest

import hardware_benchmark.discovery as hardware


def test_windows_keeps_packages_separate() -> None:
    records: list[dict[str, object]] = [
        {
            "Name": "CPU A",
            "Manufacturer": "Example",
            "NumberOfCores": 4,
            "NumberOfLogicalProcessors": 8,
        },
        {"Name": "CPU B", "NumberOfCores": 6, "NumberOfLogicalProcessors": 12},
    ]
    devices = hardware.parse_cpus_windows(records)
    assert len(devices) == 2
    assert devices[0]["attributes"]["physical_core_count"] == 4
    assert devices[1]["attributes"]["physical_core_count"] == 6
    assert hardware.parse_cpus_windows(records[0]) == devices[:1]


def test_windows_missing_counts_are_unknown() -> None:
    device = hardware.parse_cpus_windows({"Name": "Example"})[0]
    assert device["attributes"]["physical_core_count"] is None


@pytest.mark.parametrize(
    "data, exception",
    [
        ([{"NumberOfCores": -1}], ValueError),
        (["bad record"], TypeError),
    ],
)
def test_windows_rejects_invalid_records(data: object, exception: type[Exception]) -> None:
    with pytest.raises(exception):
        hardware.parse_cpus_windows(data)


def test_linux_accepts_flat_and_nested_fields() -> None:
    flat = {
        "lscpu": [
            {"field": "Model name:", "data": "Example CPU"},
            {"field": "Vendor ID:", "data": "Example"},
        ]
    }
    nested = {
        "lscpu": [
            {
                "field": "Vendor ID:",
                "data": "Example",
                "children": [
                    {"field": "Model name:", "data": "Example CPU"},
                ],
            }
        ]
    }
    devices = hardware.parse_cpus_linux(flat)
    assert devices == hardware.parse_cpus_linux(nested)
    assert devices[0]["attributes"]["physical_core_count"] is None


@pytest.mark.parametrize(
    "row, exception",
    [
        ({"data": "missing label"}, ValueError),
        ({"field": 12, "data": "wrong label type"}, TypeError),
        ({"field": "Vendor ID:", "data": "missing model"}, ValueError),
    ],
)
def test_linux_rejects_malformed_fields(row: object, exception: type[Exception]) -> None:
    with pytest.raises(exception):
        hardware.parse_cpus_linux({"lscpu": [row]})


@pytest.mark.parametrize(
    "record, expected",
    [
        ({"chip_type": "Apple example"}, "Apple example"),
        ({"cpu_type": "Intel example"}, "Intel example"),
        ({"chip_type": None, "cpu_type": "Fallback"}, "Fallback"),
    ],
)
def test_macos_primary_and_fallback_names(record: object, expected: str) -> None:
    device = hardware.parse_cpus_darwin({"SPHardwareDataType": [record]})[0]
    assert device["name"] == expected
    assert device["attributes"]["scope"] == "system_summary"


INVALID_MACOS_RECORDS: list[tuple[object, type[Exception]]] = [
    ({}, ValueError),
    ({"SPHardwareDataType": []}, ValueError),
    ({"SPHardwareDataType": [{}]}, ValueError),
    ({"SPHardwareDataType": [{"chip_type": 123}]}, TypeError),
    ({"SPHardwareDataType": [{"chip_type": "", "cpu_type": "Fallback"}]}, ValueError),
]


@pytest.mark.parametrize("data, exception", INVALID_MACOS_RECORDS)
def test_macos_rejects_missing_or_invalid_name(data: object, exception: type[Exception]) -> None:
    with pytest.raises(exception):
        hardware.parse_cpus_darwin(data)
