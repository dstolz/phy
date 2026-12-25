"""Which sections of the CI a change calls for: a wrong rule would skip checks in silence."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    'phy_ci', Path(__file__).resolve().parents[2] / 'tools' / 'ci.py'
)
ci = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci)


@pytest.mark.parametrize(
    'files,expected',
    [
        ([], []),
        (['AGENTS.md'], []),
        (['docs/gui.md'], ['docs']),
        (['docs/gui.md', 'plugins/recluster.py'], ['docs', 'apps']),
        (['scripts/diagnose_graphics.py'], ['lint', 'core', 'graphics']),
        # Code, dependencies, the workflow, and files that no rule knows call for everything.
        (['phy/apps/base.py'], list(ci.ALL)),
        (['uv.lock'], list(ci.ALL)),
        (['tools/ci.py'], list(ci.ALL)),
        (['.github/workflows/ci.yml'], list(ci.ALL)),
        (['.github/actions/setup/action.yml'], list(ci.ALL)),
        (['docs/gui.md', 'a_new_file.txt'], list(ci.ALL)),
    ],
)
def test_sections_for_changed_files(files, expected):
    assert ci.sections_for(files) == expected


def test_every_section_belongs_to_one_job():
    assert sorted(name for names in ci.JOBS.values() for name in names) == sorted(ci.SECTIONS)


def test_parse_sections():
    assert ci.parse_sections(['docs,lint', 'core'], base=None) == ['lint', 'docs', 'core']
    assert ci.parse_sections(['all'], base=None) == list(ci.ALL)
    with pytest.raises(ValueError, match='unknown section: tests'):
        ci.parse_sections(['tests'], base=None)
