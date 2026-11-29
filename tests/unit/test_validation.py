"""Value/type distinctions at untrusted input boundaries."""

import pytest

import hardware_benchmark.discovery as hardware


@pytest.mark.parametrize("value", [None, "", "   "])
def test_required_text_rejects_missing_or_empty(value: object) -> None:
    with pytest.raises(hardware.FieldValueError):
        hardware.require_text(value, "name")


@pytest.mark.parametrize("value", [123, True, [], {}, float("nan")])
def test_required_text_rejects_wrong_type(value: object) -> None:
    with pytest.raises(hardware.FieldTypeError):
        hardware.require_text(value, "name")


def test_text_is_trimmed_and_unknown_is_explicit() -> None:
    assert hardware.require_text(" CPU ", "name") == "CPU"
    assert hardware.optional_text(None, "name") is None


@pytest.mark.parametrize("value", [True, 1.0, "4", float("nan"), float("inf")])
def test_counts_require_actual_integers(value: object) -> None:
    with pytest.raises(TypeError):
        hardware.optional_count(value)


@pytest.mark.parametrize("value", [None, 0, 4])
def test_counts_accept_unknown_zero_and_positive(value: int | None) -> None:
    assert hardware.optional_count(value) == value


def test_negative_count_is_value_error() -> None:
    with pytest.raises(ValueError, match="negative"):
        hardware.optional_count(-1)


@pytest.mark.parametrize("data", [None, 1, "text", ["bad record"]])
def test_record_container_requires_objects(data: object) -> None:
    with pytest.raises(TypeError):
        hardware.records_from_json(data)


def test_missing_section_is_value_error() -> None:
    with pytest.raises(ValueError, match="Missing JSON section"):
        hardware.records_from_json({}, section="lscpu")


def test_object_keys_must_be_strings() -> None:
    with pytest.raises(TypeError):
        hardware.require_object({1: "value"}, "record")
