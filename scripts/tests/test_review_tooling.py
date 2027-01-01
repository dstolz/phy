"""Regression tests of the release script, the doc generators, the graphics diagnostic and the
test runners."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(relative):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(f'review_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------------------
# Release script
# ------------------------------------------------------------------------------


def test_publish_pypi_uploads_the_new_build_without_printing_the_token(
    tmp_path, monkeypatch, capsys
):
    release = _load('scripts/release_publish.py')
    calls = []
    dist = tmp_path / 'dist'
    dist.mkdir()
    (dist / 'phy-2.2.0.dev0.tar.gz').touch()
    monkeypatch.setattr(release, 'REPO_ROOT', tmp_path)

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs.get('env')))
        if cmd[:2] == ['uv', 'build']:
            assert '--out-dir' in cmd
            out = Path(cmd[cmd.index('--out-dir') + 1])
            assert not list(out.iterdir())
            (out / 'phy-2.2.0-py3-none-any.whl').touch()
            (out / 'phy-2.2.0.tar.gz').touch()

    monkeypatch.setattr(release.subprocess, 'run', run)
    monkeypatch.setattr(release, 'get_current_version', lambda: '2.2.0')
    monkeypatch.setenv('PYPI_TOKEN', 'pypi-FAKE-SECRET')

    release.publish_pypi()

    publish, env = calls[-1]
    assert publish[:2] == ['uv', 'publish']
    assert [Path(p).name for p in publish[2:]] == [
        'phy-2.2.0-py3-none-any.whl',
        'phy-2.2.0.tar.gz',
    ]
    # The uploaded files are kept: the release checklist attaches them to the GitHub release.
    assert all(Path(p).parent == dist and Path(p).exists() for p in publish[2:])
    assert env['UV_PUBLISH_TOKEN'] == 'pypi-FAKE-SECRET'
    assert 'FAKE-SECRET' not in capsys.readouterr().out


# ------------------------------------------------------------------------------
# Graphics diagnostic
# ------------------------------------------------------------------------------


def test_redaction_of_escaped_and_forward_slash_paths(monkeypatch):
    diagnostic = _load('scripts/diagnose_graphics.py')
    home = 'C:\\Users\\Jos\u00e9'

    class FakePath:
        home = staticmethod(lambda: 'C:\\Users\\Jos\u00e9')
        cwd = staticmethod(lambda: 'C:\\Users\\Jos\u00e9\\kit')

    monkeypatch.setattr(diagnostic, 'Path', FakePath)
    forward = home.replace('\\', '/')
    for text in (
        home,
        forward,
        json.dumps({'path': home}),
        json.dumps({'path': home}, ensure_ascii=False),
        json.dumps({'path': forward}),
    ):
        redacted = diagnostic.redact(text + ' end')
        assert 'Users' not in redacted and '<HOME>' in redacted, redacted
    assert diagnostic.redact(forward + '/kit/a') == '<CWD>/a'
    if os.name == 'nt':
        assert diagnostic.redact(forward.lower()) == '<HOME>'


# ------------------------------------------------------------------------------
# Doc generators
# ------------------------------------------------------------------------------


def test_api_doc_does_not_depend_on_the_locale_encoding(tmp_path, monkeypatch):
    api = _load('tools/api.py')
    monkeypatch.setattr(api, '_generate_preamble', lambda *args: iter(['x \u2032 y']))
    monkeypatch.setattr(api, '_generate_paragraphs', lambda *args: iter(['z']))

    def windows_open(*args, **kwargs):
        kwargs.setdefault('encoding', 'cp1252')
        return open(*args, **kwargs)

    monkeypatch.setattr(api, 'open', windows_open, raising=False)
    api.generate_api_doc('phy', [], path=tmp_path / 'api.md')
    assert (tmp_path / 'api.md').read_bytes() == 'x \u2032 y\n\nz\n'.encode('utf-8')


def test_api_doc_does_not_depend_on_the_qt_platform():
    api = _load('tools/api.py')
    from phy.plot import BaseCanvas

    names = [method.__name__ for method in api._iter_methods(BaseCanvas, 'phy')]
    assert names
    assert 'grabFramebuffer' not in names


@pytest.mark.parametrize(
    'script,files',
    [
        ('plugins_doc.py', ['docs/plugins.md', 'plugins']),
        ('extract_shortcuts.py', ['docs']),
    ],
)
def test_doc_generators_read_and_write_utf8(tmp_path, script, files):
    for relative in files + [f'tools/{script}']:
        source, target = ROOT / relative, tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if source.is_dir() else shutil.copy)(source, target)
    # Bytes that cp1252 cannot decode, in a file that the script reads.
    name = 'plugins.md' if script == 'plugins_doc.py' else 'shortcuts.md'
    doc = tmp_path / 'docs' / name
    doc.write_text(doc.read_text(encoding='utf-8') + '\n\u201d\n', encoding='utf-8')
    env = {**os.environ, 'PYTHONUTF8': '0', 'PYTHONPATH': str(ROOT)}
    subprocess.run([sys.executable, str(tmp_path / 'tools' / script)], env=env, check=True)
    for path in (tmp_path / 'docs').glob('*.md'):
        path.read_text(encoding='utf-8')


# ------------------------------------------------------------------------------
# pytest --repeat
# ------------------------------------------------------------------------------


def test_repeat_applies_to_test_case_methods(tmp_path):
    (tmp_path / 'test_steps.py').write_text(
        'import unittest\n'
        'class StepTests(unittest.TestCase):\n'
        '    @classmethod\n'
        '    def setUpClass(cls):\n'
        '        cls.steps = []\n'
        '    def test_a(self):\n'
        '        self.assertEqual(self.steps, [])\n'
        '        self.steps.append(1)\n'
        '    def test_b(self):\n'
        '        self.assertEqual(self.steps, [1])\n'
        'def test_function():\n'
        '    pass\n'
    )
    (tmp_path / 'pytest.ini').write_text('[pytest]\n')
    env = {**os.environ, 'PYTHONPATH': str(ROOT)}
    command = [sys.executable, '-m', 'pytest', '-p', 'phy.conftest', '-p', 'no:cacheprovider']
    parallel = ['-n', '2', '--dist', 'loadgroup']
    for arguments, passed in (
        (['test_steps.py'], 9),
        (['test_steps.py::StepTests::test_a'], 3),
        (['test_steps.py', *parallel], 9),
    ):
        result = subprocess.run(
            command + arguments + ['--repeat', '3'],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert f'{passed} passed' in result.stdout, result.stdout


# ------------------------------------------------------------------------------
# Run-Tests.ps1
# ------------------------------------------------------------------------------

windows = pytest.mark.skipif(
    os.name != 'nt' or not shutil.which('powershell'), reason='Requires Windows PowerShell'
)


def _powershell(command, cwd):
    result = subprocess.run(
        ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', command],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=100,
    )
    return result.stdout + result.stderr


def _run_tests():
    path = str(ROOT / 'tools' / 'Run-Tests.ps1').replace("'", "''")
    python = sys.executable.replace("'", "''")
    return f"& '{path}' -Python '{python}'"


@windows
@pytest.mark.parametrize(
    'arguments,default_target',
    [
        ('phy/gui/tests/test_state.py', False),
        ('-- -k plugins', True),
        ('-- -k merge', True),
    ],
)
def test_run_tests_finds_the_named_tests(tmp_path, arguments, default_target):
    # Nothing runs with -DryRun.
    # A path is relative to the repository, and `-k plugins` has the name of a folder of it.
    cwd = ROOT if default_target else tmp_path
    out = _powershell(f"{_run_tests()} -DryRun -LogDir '{tmp_path}' {arguments}", cwd)
    assert '-m pytest' in out, out
    assert ('--ignore=phy/apps/' in out) == default_target, out


@windows
def test_run_tests_keeps_other_logs_and_the_environment(tmp_path):
    logs = tmp_path / 'logs'
    logs.mkdir()
    for name in ('phy.log', 'acquisition.log', '20000101_000000_000_1.log'):
        (logs / name).write_text('old')
    os.utime(logs / '20000101_000000_000_1.log', (0, 0))
    script = tmp_path / 'nothing.py'
    script.write_text('')
    # On the hidden desktop: no window is shown.
    out = _powershell(
        'Remove-Item env:QT_QPA_PLATFORM, env:PYTHONUNBUFFERED, env:PYTHONIOENCODING '
        '-ErrorAction SilentlyContinue; '
        f"{_run_tests()} -Script '{script}' -LogDir '{logs}' -Keep 1 -TimeoutSec 60 "
        f'-Desktop phy_review_{os.getpid()}; '
        'Write-Output "left=[$env:PYTHONUNBUFFERED$env:PYTHONIOENCODING]"',
        tmp_path,
    )
    assert 'left=[]' in out, out
    names = sorted(p.name for p in logs.iterdir())
    assert 'phy.log' in names and 'acquisition.log' in names, names
    assert '20000101_000000_000_1.log' not in names
    assert len(names) == 3
