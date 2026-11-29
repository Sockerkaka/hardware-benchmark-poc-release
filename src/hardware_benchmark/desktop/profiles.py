"""Desktop profile state; failed imports never replace the current profile."""

from pathlib import Path
from uuid import uuid4

from ..experiments.rf_presets import presets
from ..experiments.rf_profiles import (
    RFResolvedPlan,
    create_profile,
    load_profile,
    profile_directory,
    resolve,
    save_profile,
)


class ProfileEditor:
    def __init__(self) -> None:
        self.profile = presets()["default"]
        self.plan: RFResolvedPlan | None = None

    def update(self, name: str, sizes: list[int], trials: int) -> None:
        self.plan = None
        self.profile = create_profile(name, sizes, trials)

    def load(self, path: Path) -> None:
        self.plan = None
        self.profile = load_profile(path)

    def preview(self) -> RFResolvedPlan:
        self.plan = resolve(self.profile)
        return self.plan

    def save(self, destination: Path | None = None) -> Path:
        path = destination or profile_directory() / f"profile-{uuid4().hex}.json"
        save_profile(self.profile, path)
        return path
