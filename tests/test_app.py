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


def test_every_cli_command_has_help_and_a_handler():
    from arvc.app.api.cli import create_parser

    parser = create_parser()
    commands = next(a for a in parser._actions if a.dest == "command").choices
    for name, sub in commands.items():
        assert sub.format_help(), name
        assert callable(sub.get_default("func")), name


def test_tool_commands_call_functions_with_valid_arguments():
    """Bind the long keyword call against the real signature."""
    import ast

    from arvc.engine.rvc.infer.inference import convert_with_whisper

    source = (ROOT / "arvc/app/api/commands_tools.py").read_text(encoding="utf-8")
    call = next(
        node for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "convert_with_whisper"
    )
    inspect.signature(convert_with_whisper).bind(**{k.arg: None for k in call.keywords})
