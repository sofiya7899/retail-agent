from pathlib import Path

import pytest

from retail_agent.identity import load_user


def test_profiles_are_scoped() -> None:
    assert load_user("alice").categories == ("Jeans",)
    assert load_user("bob").categories == ("Shorts",)
    assert not load_user("alice").unrestricted
    assert load_user("exec").unrestricted


def test_unknown_user_is_denied() -> None:
    with pytest.raises(PermissionError):
        load_user("nobody")


@pytest.mark.parametrize("scope", ["[]", '["*", Jeans]', '["  "]', "null", '"*"'])
def test_invalid_scope_is_denied(tmp_path: Path, scope: str) -> None:
    path = tmp_path / "users.yaml"
    path.write_text(f"alice:\n  categories: {scope}", encoding="utf-8")
    with pytest.raises(ValueError):
        load_user("alice", path)
