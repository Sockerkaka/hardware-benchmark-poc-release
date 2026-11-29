"""Fresh standardized records and category-specific attributes."""

import pytest

import hardware_benchmark.discovery as hardware


def test_records_do_not_share_mutable_data() -> None:
    attributes: dict[str, object] = {"driver_version": "example"}
    sources: list[str] = ["example"]
    first = hardware.make_device("gpu", "First", attributes=attributes, sources=sources)
    second = hardware.make_device("gpu", "Second")
    first["attributes"]["driver_version"] = "changed"
    first["sources"].append("another")
    assert attributes == {"driver_version": "example"}
    assert sources == ["example"]
    assert second["attributes"]["driver_version"] is None
    assert second["sources"] == []


def test_unknown_attributes_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown cpu attributes"):
        hardware.make_device("cpu", "Example", attributes={"corez": 4})


def test_gpu_driver_version_has_to_be_text() -> None:
    with pytest.raises(TypeError, match="driver_version"):
        hardware.make_device("gpu", "Example", attributes={"driver_version": 12})


def test_system_summary_cannot_claim_package_counts() -> None:
    with pytest.raises(ValueError, match="System-wide counts"):
        hardware.make_device("cpu", "Example", attributes={"physical_core_count": 4})


def test_unknown_device_name_remains_explicitly_optional() -> None:
    assert hardware.make_device("gpu", None)["name"] is None
