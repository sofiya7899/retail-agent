"""Typer entry point for the interactive retail assistant."""

import sqlite3
from functools import partial
from typing import Annotated

import typer
import yaml
from rich.console import Console

from .agent.models import live_agent
from .config import Settings
from .identity import load_user
from .repl import run_repl

app = typer.Typer(add_completion=False, pretty_exceptions_show_locals=False)


@app.command()
def main(user: Annotated[str, typer.Option("--user", help="Local profile name")]) -> None:
    """Start an interactive retail analytics session."""
    console = Console(markup=False, highlight=False)
    try:
        profile = load_user(user)
        settings = Settings()
    except PermissionError:
        console.print("Unknown or unavailable user.")
        raise typer.Exit(2) from None
    except (OSError, ValueError, yaml.YAMLError):
        console.print("Could not load settings. Check the project directory and configuration.")
        raise typer.Exit(2) from None
    try:
        run_repl(profile, settings.data_dir, console.print, partial(live_agent, settings, profile))
    except (OSError, sqlite3.Error):
        console.print("Local storage unavailable. Check DATA_DIR and try again.")
        raise typer.Exit(1) from None
