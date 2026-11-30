"""Finding included files: missing ones, relocation, and the relative forms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from pycanha.gmm import GeometryItem, GeometryModel
from pycanha.io.esatan.errors import EsatanParseError
from pycanha.io.esatan.preprocessor import expand_includes

if TYPE_CHECKING:
    from pathlib import Path

#: The folder the model was written in, on another machine.
_OLD = "C:\\old\\project\\GMM"


def _plate(name: str, nbase: int) -> str:
    return (
        f"GEOMETRY {name};\n"
        f"{name} = SHELL_SCS_RECTANGLE(xmax = 1.0, ymax = 1.0, nbase1 = {nbase});\n"
    )


def _items(model: GeometryModel) -> set[str]:
    return {g.name for g in model.children_recursive() if isinstance(g, GeometryItem)}


def _moved_model(tmp_path: Path) -> Path:
    """A model whose includes name the folder it was written in, now under tmp_path."""
    gmm = tmp_path / "copy" / "GMM"
    (gmm / "parts").mkdir(parents=True)
    (gmm / "parts" / "a.gmm").write_text(
        _plate("A", 100) + f'INCLUDE "{_OLD}\\parts\\b.gmm"\n', encoding="utf-8"
    )
    (gmm / "parts" / "b.gmm").write_text(_plate("B", 200), encoding="utf-8")
    root = gmm / "model.erg"
    root.write_text(
        f'BEGIN_MODEL M\nINCLUDE "{_OLD}\\parts\\a.gmm"\nGEOMETRY M;\nM = A + B;\nEND_MODEL\n',
        encoding="utf-8",
    )
    return root


def test_a_missing_include_stops_the_read(tmp_path: Path) -> None:
    root = tmp_path / "model.erg"
    root.write_text('BEGIN_MODEL M\nINCLUDE "nowhere.gmm"\nEND_MODEL\n', encoding="utf-8")
    with pytest.raises(EsatanParseError, match=r"model\.erg:2: included file not found"):
        GeometryModel("M").io.read_esatan_erg(root)


def test_an_include_cycle_stops_the_read(tmp_path: Path) -> None:
    (tmp_path / "a.gmm").write_text('INCLUDE "b.gmm"\n', encoding="utf-8")
    (tmp_path / "b.gmm").write_text('INCLUDE "a.gmm"\n', encoding="utf-8")
    root = tmp_path / "model.erg"
    root.write_text('BEGIN_MODEL M\nINCLUDE "a.gmm"\nEND_MODEL\n', encoding="utf-8")
    with pytest.raises(EsatanParseError, match="include cycle"):
        GeometryModel("M").io.read_esatan_erg(root)


def test_a_moved_model_says_how_to_read_it(tmp_path: Path) -> None:
    with pytest.raises(EsatanParseError, match="with relocate_includes=True it would be read"):
        GeometryModel("M").io.read_esatan_erg(_moved_model(tmp_path))


def test_a_moved_model_is_read_with_one_relocation(tmp_path: Path) -> None:
    root = _moved_model(tmp_path)
    model = GeometryModel("M")
    report = model.io.read_esatan_erg(root, relocate_includes=True)
    # The nested include is relocated with the same pair.
    assert _items(model) == {"A", "B"}
    (note,) = [d for d in report if d.code == "ERG_INCLUDE_RELOCATED"]
    # Of the equivalent pairs, the one whose roots share the most trailing names.
    assert _OLD in note.message
    assert str(root.parent) in note.message


def test_an_include_outside_the_relocated_root_still_stops_the_read(tmp_path: Path) -> None:
    root = _moved_model(tmp_path)
    (root.parent / "parts" / "b.gmm").write_text(
        _plate("B", 200) + 'INCLUDE "D:\\elsewhere\\c.gmm"\n', encoding="utf-8"
    )
    with pytest.raises(EsatanParseError, match=r"c\.gmm"):
        GeometryModel("M").io.read_esatan_erg(root, relocate_includes=True)


def test_a_relative_include_is_found_next_to_the_model(tmp_path: Path) -> None:
    # Inside sub/, "b.gmm" is not next to the including file but next to the model.
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.gmm").write_text(_plate("A", 100) + 'INCLUDE "b.gmm"\n')
    (tmp_path / "b.gmm").write_text(_plate("B", 200))
    root = tmp_path / "model.erg"
    root.write_text('BEGIN_MODEL M\nINCLUDE "sub/a.gmm"\nGEOMETRY M;\nM = A + B;\nEND_MODEL\n')
    model = GeometryModel("M")
    model.io.read_esatan_erg(root)
    assert _items(model) == {"A", "B"}


def test_use_relative_path_follows_the_last_absolute_include(tmp_path: Path) -> None:
    library = tmp_path / "library"
    library.mkdir()
    (library / "a.gmm").write_text(_plate("A", 100))
    (library / "b.gmm").write_text(_plate("B", 200))
    root = tmp_path / "model" / "model.erg"
    root.parent.mkdir()
    root.write_text(
        f'BEGIN_MODEL M\nINCLUDE "{library / "a.gmm"}"\n'
        'INCLUDE use_relative_path "b.gmm"\nGEOMETRY M;\nM = A + B;\nEND_MODEL\n'
    )
    model = GeometryModel("M")
    model.io.read_esatan_erg(root)
    assert _items(model) == {"A", "B"}


def test_a_d_deck_is_relocated_the_same_way(tmp_path: Path) -> None:
    deck = tmp_path / "copy" / "TMM" / "model.d"
    (deck.parent / "inc").mkdir(parents=True)
    (deck.parent / "inc" / "nodes.dat").write_text("  D1 = 'a', T = 1.0;\n")
    deck.write_text('$MODEL M\n$NODES\n$INCLUDE "C:\\old\\TMM\\inc\\nodes.dat"\n$ENDMODEL M\n')
    with pytest.raises(EsatanParseError, match="included file not found"):
        expand_includes(deck)
    assert "D1 = 'a'" in expand_includes(deck, relocate_includes=True)
