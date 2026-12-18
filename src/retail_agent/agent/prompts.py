"""Combine editable instructions with the trusted data context once per turn."""

from datetime import date
from hashlib import sha256
from pathlib import Path

from retail_agent.identity import User
from retail_agent.semantic.catalog import DATA_START, DIMENSIONS, METRICS


def prompt_version(directory: Path) -> str:
    digest = sha256()
    for path in sorted(directory.glob("*.md")):
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def system_prompt(directory: Path, user: User, as_of: date) -> str:
    instructions = (directory / "system.md").read_text(encoding="utf-8")
    persona = directory / "persona.md"
    if persona.is_file():
        instructions += "\n\nStyle guidance:\n" + persona.read_text(encoding="utf-8")
    scope = "all categories" if user.unrestricted else ", ".join(user.categories)
    return (
        f"{instructions}\n\nData as of {as_of} UTC. Earliest date {DATA_START}. "
        f"Authorized product categories: {scope}.\n"
        "Metric definitions:\n" + "\n".join(f"{k}: {v}" for k, v in METRICS.items())
        + f"\nDimensions: {', '.join(DIMENSIONS)}."
    )
