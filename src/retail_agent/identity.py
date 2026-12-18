"""Local prototype profiles. An authenticated service must supply the user ID in production."""

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class User(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    user_id: str = Field(min_length=1)
    categories: tuple[str, ...] = Field(min_length=1)

    @property
    def unrestricted(self) -> bool:
        return self.categories == ("*",)

    @model_validator(mode="after")
    def check_scope(self) -> Self:
        if "*" in self.categories and not self.unrestricted:
            raise ValueError("Wildcard must be the only category")
        if any(not category.strip() for category in self.categories):
            raise ValueError("Category names must not be blank")
        return self


def load_user(user_id: str, path: Path = Path("config/users.yaml")) -> User:
    profiles = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(profiles, dict) or user_id not in profiles:
        raise PermissionError("Unknown user")
    profile = profiles[user_id]
    if not isinstance(profile, dict) or "user_id" in profile:
        raise ValueError("Invalid user profile")
    return User(user_id=user_id, **profile)
