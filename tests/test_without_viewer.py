"""pycanha on a machine that has none of the packages the plots need."""

from __future__ import annotations

import re
import subprocess
import sys
from importlib.metadata import requires

import pytest

#: Makes the drawing packages look uninstalled. Run in its own interpreter:
#: this one has already imported them.
_HIDE = """
import sys

HIDDEN = {"PySide6", "matplotlib", "pyvista", "pyvistaqt", "vtk", "vtkmodules"}


class Hide:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in HIDDEN:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, Hide())

import numpy as np
import pycanha as pc

model = pc.ThermalModel("headless")
model.gmm.add(
    pc.gmm.GeometryItem(
        "plate",
        pc.gmm.Rectangle([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        pc.gmm.ThermalMesh(),
    )
)
"""


def _run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - our own interpreter and code
        [sys.executable, "-c", _HIDE + code], capture_output=True, text=True, check=False
    )


def test_every_subpackage_imports() -> None:
    done = _run("for name in pc.__all__:\n    getattr(pc, name)\nimport pycanha.plot\n")
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    "call",
    [
        "model.gmm.to_polydata()",
        "model.gmm.plot(off_screen=True)",
        "model.explore()",
        "model.gmm.explore()",
        "pc.plot.explore",
    ],
)
def test_drawing_says_what_to_install(call: str) -> None:
    done = _run(
        f"try:\n    {call}\n"
        "except ModuleNotFoundError as error:\n    print(error)\n"
        "else:\n    raise SystemExit('nothing raised')\n"
    )
    assert done.returncode == 0, done.stderr
    assert 'pip install "pycanha[viewer]"' in done.stdout


def test_a_plain_install_leaves_the_viewer_out() -> None:
    plain = [entry for entry in requires("pycanha") or [] if "extra ==" not in entry]
    names = {re.split(r"[^\w-]", entry)[0].lower() for entry in plain}
    assert names.isdisjoint({"matplotlib", "pyside6-essentials", "pyvista", "pyvistaqt"})
