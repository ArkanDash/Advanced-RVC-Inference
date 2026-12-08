"""Smoke tests for the UI wiring and the CLI-to-script arguments."""

import inspect
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_cli_flags_are_accepted_by_target_scripts():
    cli = (ROOT / "arvc/app/api/cli.py").read_text(encoding="utf-8")
    configs = json.loads((ROOT / "arvc/configs/config.json").read_text(encoding="utf-8"))

    for body in re.split(r"\ndef ", cli):
        for key in re.findall(r'configs\["(\w+_path)"\]', body):
            if not configs.get(key, "").endswith(".py"):
                continue
            script = (ROOT / configs[key]).read_text(encoding="utf-8")
            for flag in re.findall(r'"(--\w+)"', body):
                assert f'"{flag}"' in script, f"{configs[key]} does not accept {flag}"


def test_ui_builds_on_one_core_and_handlers_match_inputs(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 1)
    from arvc.app.gui import create_app

    app = create_app(client_mode=False)
    for event in app.fns.values():
        if event.fn is not None:
            inspect.signature(event.fn).bind(*[None] * len(event.inputs))
