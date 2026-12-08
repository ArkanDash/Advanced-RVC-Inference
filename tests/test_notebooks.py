"""Check that notebook imports, calls and CLI flags match the code."""

import ast
import importlib
import inspect
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = sorted(ROOT.glob("*.ipynb")) + sorted(ROOT.glob("notebook/*.ipynb"))


def code_cells(path):
    for index, cell in enumerate(json.loads(path.read_text(encoding="utf-8"))["cells"]):
        if cell["cell_type"] == "code":
            yield index, "".join(cell["source"])


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_imports_and_calls(path):
    for index, source in code_cells(path):
        # Replace IPython magics so the cell parses as Python.
        python = re.sub(r"^(\s*)[!%].*(\\\n.*)*", r"\1pass", source, flags=re.M)
        tree = ast.parse(python)
        names = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("arvc"):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    names[alias.name] = getattr(module, alias.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) in names:
                target = names[node.func.id]
                if inspect.isfunction(target):
                    keywords = {k.arg: None for k in node.keywords if k.arg}
                    inspect.signature(target).bind(*[None] * len(node.args), **keywords)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_cli_flags(path):
    from arvc.app.api.cli import create_parser

    commands = next(a for a in create_parser()._actions if a.dest == "command").choices
    for index, source in code_cells(path):
        used = [c for c in re.findall(r"(?:arvc\.app\.api\.cli|\{CLI\}) ([\w-]+)", source) if c in commands]
        if not used or "pip install" in source:
            continue
        allowed = {flag for c in used for flag in commands[c]._option_string_actions}
        code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))
        flags = set(re.findall(r"(?<![\w-])--[a-zA-Z][\w-]*", code))
        assert flags <= allowed, f"cell {index}: unknown flags {sorted(flags - allowed)}"
