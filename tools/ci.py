"""Run sections of the CI checks: the same commands on a computer and in GitHub Actions.

    python tools/ci.py --list
    python tools/ci.py --sections lint docs
    python tools/ci.py --sections changed        # what the changes since origin/master call for
    python tools/ci.py --sections all

`.github/workflows/ci.yml` calls this script for every job, and calls it with `--plan` to choose
the jobs. Only the standard library is imported, so that any Python 3.10+ can run it.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_ACTIONS = os.environ.get('GITHUB_ACTIONS') == 'true'

# ---- sections ----------------------------------------------------------------------------------

SECTIONS = {
    'lint': 'ruff check and ruff format --check',
    'docs': 'regenerate the checked-in documentation, fail on any difference, check the links',
    'build': 'build the package and import phy from the installed wheel',
    'core': 'tests outside phy/apps',
    'apps': 'tests of phy/apps, with the optional extras',
    'graphics': 'the graphics diagnostic with real OpenGL (Linux, needs xvfb)',
    'phylib': 'configuration and cache tests with the reviewed phylib revision',
    'spikeinterface': 'trace tests with SpikeInterface and the reviewed phylib revision',
}

# The sections that one job of the workflow runs together, on one machine.
JOBS = {
    'checks': ('lint', 'docs', 'build'),
    'tests': ('core', 'apps'),
    'graphics': ('graphics',),
    'compat': ('phylib', 'spikeinterface'),
}

ALL = tuple(SECTIONS)
NONE = ()

# What a changed file calls for: the first pattern that matches decides. A file that no pattern
# matches calls for every section, so a new kind of file is never skipped by accident.
RULES = (
    (r'README\.md$', ('docs', 'build')),
    (r'(LICENSE\.md|MANIFEST\.in)$', ('build',)),
    (r'(AGENTS|CLAUDE|CODE_OF_CONDUCT|CONTRIBUTE)\.md$|CITATION\.cff$', NONE),
    (r'\.github/(issue-audit/|dependabot\.yml$)', NONE),
    (r'\.github/workflows/(codespell|upstream-compat)\.yml$', NONE),
    # The pages in docs/ link to files here.
    (r'(docs|design)/|CHANGELOG\.md$|plugins/README\.md$', ('docs',)),
    (r'(deprecated|installer)/', NONE),
    # The app tests load every example plugin; docs/plugins.md shows their source.
    (r'plugins/', ('apps', 'docs')),
    (r'tools/(api|check_docs|extract_shortcuts|plugins_doc)\.py$', ('docs',)),
    (r'tools/(Run-Tests\.ps1|makefont\.py|release\.py)$', NONE),
    (r'scripts/', ('lint', 'core', 'graphics')),
)


def sections_for(files):
    """The sections that a change of these files calls for, in the order of `SECTIONS`."""
    out = set()
    for file in files:
        out.update(next((names for regex, names in RULES if re.match(regex, file)), ALL))
    return [name for name in SECTIONS if name in out]


def changed_files(base):
    """The files that differ from where this branch left `base`, uncommitted ones included."""

    def git(*args):
        out = subprocess.run(
            ('git', '-c', 'core.quotePath=false', *args),
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding='utf8',
        )
        return out.stdout.splitlines()

    (start,) = git('merge-base', base, 'HEAD')
    # Without rename detection, a moved file counts at both its old and its new path.
    return git('diff', '--name-only', '--no-renames', start) + git(
        'ls-files', '--others', '--exclude-standard'
    )


def parse_sections(values, base):
    """Section names from the command line, separated by spaces or commas."""
    names = [name for value in values for name in re.split(r'[\s,]+', value) if name]
    if unknown := set(names) - {*SECTIONS, 'all', 'changed'}:
        raise ValueError(f'unknown section: {", ".join(sorted(unknown))}')
    if not names:
        raise ValueError('no section given')
    out = set(ALL if 'all' in names else names)
    if 'changed' in out:
        out |= set(sections_for(changed_files(base)))
    return [name for name in SECTIONS if name in out]


# ---- commands ----------------------------------------------------------------------------------

LINT_PATHS = ('phy', 'scripts/diagnose_graphics.py', 'scripts/tests')
EXTRAS = ('--extra', 'recluster', '--extra', 'classifier', '--extra', 'labdb', '--extra', 'claude')
# The test dataset, from GitHub, which refuses a request now and then: try again for about a minute.
# `force` replaces the file that an interrupted download leaves, which is otherwise taken as it is.
DOWNLOAD = """
import time
from phylib.io.datasets import download_test_file
from phylib.io.tests.conftest import _FILES
from requests import RequestException

for name in _FILES:
    for delay in (5, 10, 20, 40, None):
        try:
            download_test_file(name, force=delay != 5)
            break
        except RequestException as e:
            if delay is None:
                raise
            print(f'{e}: trying again in {delay} s', flush=True)
            time.sleep(delay)
"""
PHYLIB = 'git+https://github.com/cortex-lab/phylib.git'

# Tests that need an unreleased phylib: what to install over the locked environment, a check that
# it has what the tests need (without it they would be skipped), and the tests.
COMPAT = {
    'phylib': (
        (f'phylib @ {PHYLIB}@86216fbd50fbb35a9b17662a452ef6625fcb1439',),
        'from inspect import signature\n'
        'from phylib.io.model import get_template_params\n'
        'from phylib.utils import _misc\n'
        "assert 'allow_python_execution' in signature(get_template_params).parameters\n"
        "assert hasattr(_misc, '_PICKLE_ALLOWED')\n",
        (
            'phy/apps/tests/test_config_execution.py',
            'phy/apps/tests/test_trace_prefetch.py',
            'phy/utils/tests/test_context.py',
        ),
    ),
    'spikeinterface': (
        (
            f'phylib[spikeinterface] @ {PHYLIB}@ded47ba902b4470405138e8af7febd8d02094b1b',
            'spikeinterface==0.105.3',
            'zarr<3',
        ),
        'import spikeinterface, zarr\nfrom phylib.io.traces import SpikeInterfaceEphysReader\n',
        (
            'phy/apps/tests/test_spikeinterface.py',
            'phy/apps/tests/test_trace_prefetch.py',
            'phy/apps/trace/tests/test_gui.py',
        ),
    ),
}


def run(*cmd, cwd=ROOT, **env):
    """Run a command, and raise `CalledProcessError` if it fails."""
    print('$', subprocess.list2cmdline(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **env}, check=True)


def on_display(*cmd):
    """The command on an X server of its own, where there is one: OpenGL needs it on Linux."""
    if sys.platform.startswith('linux') and shutil.which('xvfb-run'):
        return ('xvfb-run', '-a', '-s', '-screen 0 1400x900x24 -ac +extension GLX +render', *cmd)
    return cmd


def run_tests(names, options, uv_run):
    """The `core` and `apps` sections, in one run of pytest when both are wanted."""
    uv_run = (*uv_run, *EXTRAS)
    if 'apps' in names:
        # The app tests skip what is not installed: make sure that it is.
        run(*uv_run, 'python', '-c', 'import isosplit, sklearn, caraslabdb.gui')
    paths = {('core',): ('phy', 'scripts/tests', '--ignore=phy/apps'), ('apps',): ('phy/apps',)}
    cmd = ['pytest', *paths.get(tuple(names), ('phy', 'scripts/tests'))]
    if options.workers > 1:
        # The tests download their dataset where it is missing. Do it before there are several
        # processes, which would read the files that another one has not finished writing.
        run(*uv_run, 'python', '-c', DOWNLOAD)
        # `loadgroup`: see `pytest_collection_modifyitems()` in phy/conftest.py.
        cmd += ['-n', options.workers, '--dist', 'loadgroup']
    cmd += ['--cov=phy', '--cov-report=xml'] if options.coverage else ['--no-cov']
    # One thread per process for scikit-learn and BLAS: on the small datasets of the tests, their
    # own threads slow each other down, and much more so with several workers.
    env = {'QT_QPA_PLATFORM': 'offscreen', 'OMP_NUM_THREADS': '1'}
    if options.coverage:
        # The same line coverage at a lower cost, from Python 3.12 (older versions ignore it).
        env['COVERAGE_CORE'] = 'sysmon'
    run(*on_display(*uv_run, *cmd), **env)


def run_section(name, uv_run):
    """Any other section."""
    if name == 'lint':
        run(*uv_run, 'ruff', 'check', *LINT_PATHS)
        run(*uv_run, 'ruff', 'format', '--check', *LINT_PATHS)

    elif name == 'docs':
        for script in ('api', 'extract_shortcuts', 'plugins_doc', 'check_docs'):
            run(*uv_run, 'python', f'tools/{script}.py', PYTHONUTF8='1')
        run('git', 'diff', '--exit-code', '--', 'docs/', 'plugins/README.md')

    elif name == 'build':
        run('uv', 'build', '--no-sources')
        wheel = max((ROOT / 'dist').glob('*.whl'), key=lambda path: path.stat().st_mtime)
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / 'env'
            run('uv', 'venv', env)
            run('uv', 'pip', 'install', '--python', env, wheel)
            python = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
            # Not from the checkout, whose own phy directory would be imported instead.
            run(python, '-c', 'import phy; from phy.apps import phycli', cwd=tmp)

    elif name == 'graphics':
        if not (sys.platform.startswith('linux') and shutil.which('xvfb-run')):
            raise RuntimeError('the graphics section needs Linux and xvfb-run')
        # `-o addopts=`: no coverage. A new X server without a window manager keeps the geometry
        # of the native child windows stable.
        cmd = ('pytest', '-o', 'addopts=', 'scripts/tests/test_diagnose_graphics.py')
        tests = 'real_gl_controlled_faults or scene_ or xcb_glx_requires_matching'
        run(
            *on_display(*uv_run, *cmd, '-k', tests),
            QT_QPA_PLATFORM='xcb',
            QT_DEBUG_PLUGINS='1',
            LIBGL_ALWAYS_SOFTWARE='true',
            PHY_DIAGNOSTIC_GL_TESTS='1',
        )

    else:
        requirements, check, tests = COMPAT[name]
        # An environment of its own: the usual one keeps its released phylib.
        venv = ROOT / f'.venv-{name}'
        env = {'UV_PROJECT_ENVIRONMENT': str(venv)}
        run('uv', 'sync', '--frozen', '--dev', **env)
        run('uv', 'pip', 'install', '--python', venv, *requirements)
        uv_run = ('uv', 'run', '--no-sync')
        run(*uv_run, 'python', '-c', check, **env)
        run(*uv_run, 'python', '-c', DOWNLOAD, **env)
        run(
            *on_display(*uv_run, 'pytest', '--no-cov', *tests),
            QT_QPA_PLATFORM='offscreen',
            LIBGL_ALWAYS_SOFTWARE='1',
            **env,
        )


# ---- command line ------------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--sections',
        nargs='+',
        metavar='SECTION',
        help='sections to run (see --list), "all", or "changed" for what the changed files need',
    )
    parser.add_argument('--list', action='store_true', help='list the sections')
    parser.add_argument('--base', default='origin/master', help='what "changed" compares with')
    parser.add_argument(
        '--plan', action='store_true', help='print the sections of each CI job, and run nothing'
    )
    parser.add_argument('--coverage', action='store_true', help='write coverage.xml')
    parser.add_argument(
        '--workers',
        type=int,
        default=min(os.cpu_count() or 1, 4),
        help='test processes, up to 2 GB of memory each (default: %(default)s)',
    )
    parser.add_argument(
        '--no-sync', action='store_true', help='keep an override installed in the environment'
    )
    options = parser.parse_args(argv)

    if options.list:
        for name, description in SECTIONS.items():
            print(f'{name:16}{description}')
        return 0
    if not options.sections:
        parser.error('give --sections or --list')
    try:
        names = parse_sections(options.sections, options.base)
    except ValueError as e:
        parser.error(str(e))

    if options.plan:
        for job, members in JOBS.items():
            print(f'{job}={" ".join(name for name in names if name in members)}')
        return 0

    uv_run = ('uv', 'run', '--no-sync' if options.no_sync else '--frozen')
    tests = [name for name in names if name in JOBS['tests']]
    steps = [(name,) for name in names if name not in tests] + ([tuple(tests)] if tests else [])
    results = []
    for step in steps:
        title = ' + '.join(step)
        print(f'::group::{title}' if IN_ACTIONS else f'\n==== {title} ====', flush=True)
        start = time.monotonic()
        error = None
        try:
            if tests and step == tuple(tests):
                run_tests(step, options, uv_run)
            else:
                run_section(step[0], uv_run)
        except (subprocess.CalledProcessError, OSError, RuntimeError) as e:
            error = str(e)
        results.append((title, time.monotonic() - start, error))
        if IN_ACTIONS:
            print('::endgroup::', flush=True)
            if error:
                print(f'::error title={title}::{error}', flush=True)

    print()
    for title, seconds, error in results:
        print(f'{"FAILED" if error else "ok":8}{title:16}{seconds:6.0f} s  {error or ""}')
    if not results:
        print('No section to run.')
    return int(any(error for _, _, error in results))


if __name__ == '__main__':
    sys.exit(main())
