"""GPU identity, optional drivers, and PCI filtering."""

import pytest

import hardware_benchmark.discovery as hardware


def test_linux_filters_non_graphics_and_preserves_ids(linux_gpu_sample: str) -> None:
    devices = hardware.parse_lspci_gpus(linux_gpu_sample)
    assert len(devices) == 2
    assert devices[0]["name"] == "Example Vendor [1234] Example GPU [5678]"
    assert devices[0]["attributes"]["pci_address"] == "0000:01:00.0"
    assert devices[0]["attributes"]["driver_name"] == "example_driver"
    assert devices[0]["attributes"]["driver_version"] is None
    assert devices[1]["attributes"]["driver_name"] is None


def test_linux_accepts_windows_newlines(linux_gpu_sample: str) -> None:
    assert hardware.parse_lspci_gpus(
        linux_gpu_sample.replace("\n", "\r\n")
    ) == hardware.parse_lspci_gpus(linux_gpu_sample)


@pytest.mark.parametrize("text", ["unexpected output", "Slot: 0000:01:00.0", "Class: VGA [0300]"])
def test_linux_rejects_malformed_pci_text(text: str) -> None:
    with pytest.raises(ValueError):
        hardware.parse_lspci_gpus(text)


def test_empty_gpu_results_are_successfully_empty() -> None:
    assert hardware.parse_lspci_gpus("") == []
    assert hardware.parse_gpus_windows([]) == []


def test_windows_driver_mapping() -> None:
    device = hardware.parse_gpus_windows(
        [
            {"Name": "Example GPU", "AdapterCompatibility": "Example", "DriverVersion": "1.2.3"},
        ]
    )[0]
    assert device["attributes"]["driver_version"] == "1.2.3"


def test_macos_primary_fallback_and_unknown_names() -> None:
    devices = hardware.parse_gpus_darwin(
        {
            "SPDisplaysDataType": [
                {"sppci_model": "Primary"},
                {"_name": "Fallback"},
                {},
            ]
        }
    )
    assert [device["name"] for device in devices] == ["Primary", "Fallback", None]
    assert all(device["attributes"]["driver_version"] is None for device in devices)


def test_macos_does_not_hide_invalid_primary_name() -> None:
    with pytest.raises(TypeError):
        hardware.parse_gpus_darwin(
            {"SPDisplaysDataType": [{"sppci_model": 12, "_name": "Fallback"}]}
        )
