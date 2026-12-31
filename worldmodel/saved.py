"""The names of saved files hold a fingerprint of what made them: the code, the settings and the
files before them. So after a change of the code nothing old is scored by mistake, and after going
back the old files are found again. Comments and docstrings do not count."""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
from pathlib import Path


def _code(of: object) -> str:
    may_say = ast.Module | ast.ClassDef | ast.FunctionDef
    tree = ast.parse(textwrap.dedent(inspect.getsource(of)))  # type: ignore[arg-type]
    for part in ast.walk(tree):
        if isinstance(part, may_say) and ast.get_docstring(part):
            part.body = part.body[1:]
    return ast.dump(tree)


def fingerprint(*of: object) -> str:
    """Of modules, classes and functions their code, of a path the file, of the rest the value."""
    found = hashlib.sha256()
    for one in of:
        if isinstance(one, Path):
            found.update(one.read_bytes())
        elif inspect.ismodule(one) or inspect.isclass(one) or inspect.isfunction(one):
            found.update(_code(one).encode())
        else:
            found.update(repr(one).encode())
        found.update(b"|")
    return found.hexdigest()[:8]
