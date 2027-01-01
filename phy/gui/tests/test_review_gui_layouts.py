"""Test the name typed for a view layout."""

from pytest import mark

from .test_layouts import gui  # noqa: F401


@mark.parametrize('name', ['2024-06', 'a,b', 'Pre-sort 2-3', '007', 'My layout'])
def test_rename_layout_keeps_the_typed_name(gui, name):  # noqa: F811
    gui.snippets.run(f':rename_layout {name}')
    assert gui.layouts.name(1) == name
