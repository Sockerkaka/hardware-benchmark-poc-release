"""Built-in starting profiles, reusable by source interfaces."""

from .rf_profiles import RFProfile, create_profile


def presets() -> dict[str, RFProfile]:
    """Return fresh immutable profiles; these do not change the legacy default."""
    return {
        "default": create_profile("Default sizes", [1024, 4096, 16384], 1),
        "repeatability": create_profile("Size repeatability", [1024, 4096], 3),
    }
