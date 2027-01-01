"""CLI tool."""


# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from traceback import format_exception

import click
from phylib import _Formatter, _logger_date_fmt, _logger_fmt, add_default_handler  # noqa  # noqa

from phy import __version_git__
from phy.gui.qt import QtDialogLogger
from phy.utils.profiling import _enable_pdb, _enable_profiler

from ._config import _config_execution_kwargs
from .base import BaseController, FeatureMixin, TemplateMixin, TraceMixin, WaveformMixin  # noqa

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# CLI utils
# ------------------------------------------------------------------------------

DEBUG = False
if '--debug' in sys.argv:  # pragma: no cover
    DEBUG = True
    sys.argv.remove('--debug')


if '--pdb' in sys.argv:  # pragma: no cover
    sys.argv.remove('--pdb')
    _enable_pdb()


# Add `profile` in the builtins.
if '--lprof' in sys.argv or '--prof' in sys.argv:  # pragma: no cover
    _enable_profiler('--lprof' in sys.argv)
    if '--prof' in sys.argv:
        sys.argv.remove('--prof')
    if '--lprof' in sys.argv:
        sys.argv.remove('--lprof')


# ------------------------------------------------------------------------------
# Set up logging with the CLI tool
# ------------------------------------------------------------------------------


def exceptionHandler(exception_type, exception, traceback):  # pragma: no cover
    tb = ''.join(format_exception(exception_type, exception, traceback))
    logger.error('An error has occurred (%s): %s\n%s', exception_type.__name__, exception, tb)


@contextmanager
def capture_exceptions():  # pragma: no cover
    """Log exceptions instead of crashing the GUI, and display an error dialog on errors."""
    logger.debug('Start capturing exceptions.')

    # Add a custom exception hook.
    excepthook = sys.excepthook
    sys.excepthook = exceptionHandler

    # Add a dialog exception handler.
    handler = QtDialogLogger()
    handler.setLevel(logging.ERROR)
    logging.getLogger('phy').addHandler(handler)

    yield

    # Reset the original exception hook.
    sys.excepthook = excepthook

    # Remove the dialog exception handler.
    logging.getLogger('phy').removeHandler(handler)

    logger.debug('Stop capturing exceptions.')


# ------------------------------------------------------------------------------
# Root CLI tool
# ------------------------------------------------------------------------------


@click.group()
@click.version_option(version=__version_git__)
@click.help_option('-h', '--help')
@click.pass_context
def phycli(ctx):
    """Interactive visualization and manual spike sorting of large-scale ephys data."""
    add_default_handler(level='DEBUG' if DEBUG else 'INFO', logger=logging.getLogger('phy'))
    add_default_handler(level='DEBUG' if DEBUG else 'INFO', logger=logging.getLogger('phylib'))
    add_default_handler(level='DEBUG' if DEBUG else 'INFO', logger=logging.getLogger('mtscomp'))


# ------------------------------------------------------------------------------
# GUI command wrapper
# ------------------------------------------------------------------------------


def _python_execution_option(f):
    return click.option(
        '--allow-python-execution',
        is_flag=True,
        default=False,
        help='Execute trusted legacy params.py files as Python. May run arbitrary code.',
    )(f)


def _gui_command(f):
    """Command options for GUI commands."""
    f = click.option(
        '--clear-cache/--no-clear-cache',
        default=False,
        help='Clear the .phy cache in the data directory.',
    )(f)
    f = click.option(
        '--clear-state/--no-clear-state',
        default=False,
        help='Clear the GUI state in `~/.phy/` and in `.phy`.',
    )(f)
    return f


# ------------------------------------------------------------------------------
# Raw data GUI
# ------------------------------------------------------------------------------


@phycli.command('trace-gui')  # pragma: no cover
@click.argument('dat-path', type=click.Path(exists=True))
@click.option('-s', '--sample-rate', type=float)
@click.option('-d', '--dtype', type=str)
@click.option('-n', '--n-channels', type=int)
@click.option('-h', '--offset', type=int, default=0)
@click.option('-f', '--fortran', type=bool, is_flag=True, help='Not supported yet.')
@_gui_command
@_python_execution_option
@click.pass_context
def cli_trace_gui(ctx, dat_path, **kwargs):
    """Launch the trace GUI on a raw data file."""
    from .trace.gui import trace_gui

    if kwargs.pop('fortran', None):
        raise click.UsageError(
            '--fortran is not supported: phy cannot read raw data files in Fortran order. '
            'Convert the file to C order, where the samples of all channels at one time are '
            'next to each other.'
        )
    with capture_exceptions():
        kwargs['n_channels_dat'] = kwargs.pop('n_channels')
        trace_gui(dat_path, **kwargs)


# ------------------------------------------------------------------------------
# Template GUI
# ------------------------------------------------------------------------------


@phycli.command('template-gui')  # pragma: no cover
@click.argument('params-path', type=click.Path(exists=True))
@_gui_command
@_python_execution_option
@click.pass_context
def cli_template_gui(ctx, params_path, **kwargs):
    """Launch the template GUI on a params.py file."""
    from .template.gui import template_gui

    prof = __builtins__.get('profile', None)
    with capture_exceptions():
        if prof:
            from phy.utils.profiling import _profile

            return _profile(prof, 'template_gui(params_path, **kwargs)', globals(), locals())
        template_gui(params_path, **kwargs)


@phycli.command('template-describe')
@click.argument('params-path', type=click.Path(exists=True))
@_python_execution_option
@click.pass_context
def cli_template_describe(ctx, params_path, allow_python_execution=False):
    """Describe a template file."""
    from .template.gui import template_describe

    template_describe(params_path, allow_python_execution=allow_python_execution)


# ------------------------------------------------------------------------------
# Unit classifier
# ------------------------------------------------------------------------------


@phycli.command('classifier-train')
@click.argument('params-paths', nargs=-1, type=click.Path(exists=True))
@click.option(
    '--recursive',
    '-r',
    is_flag=True,
    help=(
        'Take every params.py below each directory given as PARAMS_PATH, except in '
        'directories whose name starts with a dot.'
    ),
)
@click.option(
    '--backend',
    type=click.Choice(['hgb', 'logreg', 'mlp']),
    help='Model to train from now on (default: keep the current one, initially hgb).',
)
@click.option(
    '--feature-groups',
    help=(
        'Comma-separated groups of features to use from now on, among shape, footprint, raw, '
        'scalar and isolation (default: keep the current ones, initially all but isolation).'
    ),
)
@_python_execution_option
@click.pass_context
def cli_classifier_train(
    ctx,
    params_paths,
    recursive=False,
    backend=None,
    feature_groups=None,
    allow_python_execution=False,
):
    """Train the unit classifier on curated datasets.

    Each PARAMS_PATH is the params.py file of a dataset whose good, mua and noise groups were
    set or checked by a person. The datasets are added to the training data, or replaced
    there if they changed, and the model is trained on all the training data. Without
    PARAMS_PATH, the model is trained again on the existing training data.

    With --recursive, a PARAMS_PATH can be a directory: every dataset below it is taken, so
    give only directories whose datasets are all curated. A params.py is read only if its
    directory holds spike_clusters.npy, that is, if the dataset was opened in phy. A
    dataset that cannot be read is reported and left out.

    Nothing is written in the dataset directories.

    """
    from ._classifier import classifier_train

    if feature_groups is not None:
        feature_groups = tuple(name.strip() for name in feature_groups.split(',') if name.strip())
    try:
        classifier_train(
            params_paths,
            recursive=recursive,
            backend=backend,
            feature_groups=feature_groups,
            allow_python_execution=allow_python_execution,
            echo=click.echo,
        )
    except (ImportError, ValueError) as e:
        raise click.ClickException(str(e)) from e


@phycli.command('classifier-benchmark')
@click.option(
    '--output', type=click.Path(dir_okay=False), help='Also write the full report as JSON.'
)
@click.pass_context
def cli_classifier_benchmark(ctx, output=None):
    """Measure the unit classifier on the training data.

    Every model and group of features is trained on some datasets and tested on the others,
    so that no dataset is used for both. The report gives, for each of them and for the
    sorter's own labels, the precision and recall per group, the confusion matrix, the
    calibration of the confidence, and the accuracy among suggestions above each confidence.

    """
    from ._classifier import classifier_benchmark

    try:
        classifier_benchmark(output=output, echo=click.echo)
    except (ImportError, ValueError) as e:
        raise click.ClickException(str(e)) from e


@phycli.command('classifier-report')
@click.option(
    '--output',
    type=click.Path(dir_okay=False),
    help='HTML file to write (default: unit_classifier_report.html in the current directory).',
)
@click.option(
    '--no-benchmark',
    is_flag=True,
    help='Only describe the training data: do not measure the classifier, which takes longer.',
)
@click.option(
    '--benchmark-output',
    type=click.Path(dir_okay=False),
    help='Also write the benchmark as JSON, as `classifier-benchmark --output` does.',
)
@click.pass_context
def cli_classifier_report(ctx, output=None, no_benchmark=False, benchmark_output=None):
    """Write an HTML report on the unit classifier.

    The report shows the training data (datasets, groups, waveforms and features per group)
    and how well the classifier labels datasets that it was not trained on (models compared,
    confusion matrix, calibration of the confidence, accuracy per dataset, and the clusters
    on which it disagrees most confidently with the saved group).

    It reads the training data and writes only the report.

    """
    from ._classifier_report import classifier_report

    try:
        classifier_report(
            output=output,
            benchmark=not no_benchmark,
            benchmark_output=benchmark_output,
            echo=click.echo,
        )
    except (ImportError, ValueError) as e:
        raise click.ClickException(str(e)) from e


@phycli.command('classifier-status')
@click.pass_context
def cli_classifier_status(ctx):
    """Describe the training data and the model of the unit classifier."""
    from ._classifier import classifier_status

    classifier_status(echo=click.echo)


# ------------------------------------------------------------------------------
# Curation replay
# ------------------------------------------------------------------------------


@phycli.command('curation-replay')
@click.argument('params-paths', nargs=-1, required=True, type=click.Path(exists=True))
@click.option(
    '--recursive',
    '-r',
    is_flag=True,
    help=(
        'Take every params.py below each directory given as PARAMS_PATH, except in '
        'directories whose name starts with a dot.'
    ),
)
@click.option(
    '--output',
    '-o',
    required=True,
    type=click.Path(file_okay=False),
    help='Directory to write the replay set to, outside the datasets.',
)
@_python_execution_option
@click.pass_context
def cli_curation_replay(
    ctx, params_paths, recursive=False, output=None, allow_python_execution=False
):
    """Describe what was done to curated datasets, as a test set for automation.

    Each PARAMS_PATH is the params.py file of a curated dataset. For every dataset, the
    command compares the clusters of the sorter with the saved ones and writes the merges,
    the splits with their spikes and the groups; and it reads the dataset's phy.log for the
    actions in order, the clusters that were compared and not merged, and the time worked on
    each kind of action. It says for which datasets the log agrees with the saved state.

    With --recursive, a PARAMS_PATH can be a directory: every dataset below it is taken. A
    params.py is read only if its directory holds spike_clusters.npy, that is, if the
    dataset was opened in phy. A dataset that cannot be read is reported and left out.

    Nothing is written in the dataset directories.

    """
    from ._curation_replay import curation_replay

    try:
        curation_replay(
            params_paths,
            output,
            recursive=recursive,
            allow_python_execution=allow_python_execution,
            echo=click.echo,
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e


@phycli.command('curation-benchmark')
@click.argument('replay-dir', type=click.Path(exists=True, file_okay=False))
@click.option(
    '--proposals',
    '-p',
    multiple=True,
    type=click.Path(exists=True),
    help='A file of proposals, or a directory of such files. Can be given several times.',
)
@click.option(
    '--baseline',
    '-b',
    multiple=True,
    type=click.Choice(['ks-label', 'classifier', 'similarity', 'amplitude-dip']),
    help='Score what phy can already propose. Can be given several times.',
)
@click.option(
    '--group-by',
    help=(
        'Regular expression that finds, in the path of a dataset, the recordings that belong '
        'together, such as the name of the animal (its first group, if it has one). The '
        'classifier baseline is trained without the datasets of the same group.'
    ),
)
@click.option(
    '--target-precision',
    type=float,
    default=0.99,
    show_default=True,
    help='Precision that proposals need to be usable without review.',
)
@click.option(
    '--output', type=click.Path(dir_okay=False), help='Also write the full report as JSON.'
)
@click.option(
    '--write-baselines',
    type=click.Path(file_okay=False),
    help='Directory in which to write the proposals of the baselines, as examples of the format.',
)
@click.pass_context
def cli_curation_benchmark(
    ctx,
    replay_dir,
    proposals=(),
    baseline=(),
    group_by=None,
    target_precision=0.99,
    output=None,
    write_baselines=None,
):
    """Score proposals of curation actions against what a person did.

    REPLAY_DIR is the directory that `phy curation-replay` wrote. A proposal says that a
    cluster of the sorter should get a group, that clusters should be merged, or that a
    cluster should be split, with a confidence. The command reports, for each kind, how many
    proposals are right, how many of the person's decisions they make, and the confidence
    from which they are right often enough to be applied without review.

    A file of proposals is JSON: {"dataset_id": "...", "proposals": [{"kind": "label",
    "unit_ids": [12], "value": "noise", "confidence": 0.98}, {"kind": "merge", "unit_ids": [3,
    7], "confidence": 0.9}, {"kind": "split", "unit_ids": [5], "confidence": 0.7}]}, or
    {"datasets": [...]} with several such objects. --write-baselines writes examples.

    """
    from ._curation_benchmark import curation_benchmark

    try:
        curation_benchmark(
            replay_dir,
            proposals=proposals,
            baselines=baseline,
            group_by=group_by,
            target_precision=target_precision,
            output=output,
            write_baselines=write_baselines,
            echo=click.echo,
        )
    except (ImportError, ValueError) as e:
        raise click.ClickException(str(e)) from e


# ------------------------------------------------------------------------------
# Review with Claude
# ------------------------------------------------------------------------------


@phycli.command('review-list')
@click.argument('params-path', type=click.Path(exists=True, dir_okay=False))
@click.option('--merges', is_flag=True, help='List the candidate merges instead of the clusters.')
@click.option('--all', 'all_units', is_flag=True, help='Also take what is clearly noise.')
@click.option(
    '--basic-metrics',
    is_flag=True,
    help=('Leave out the missed spikes, isolation, outliers, d-prime and double-counted spikes.'),
)
@click.option('--json', 'as_json', is_flag=True, help='Write JSON.')
@_python_execution_option
@click.pass_context
def cli_review_list(
    ctx,
    params_path,
    merges=False,
    all_units=False,
    basic_metrics=False,
    as_json=False,
    allow_python_execution=False,
):
    """List what there is to review in a sorting, with its metrics.

    These are the clusters of the sorter, before any curation, without those with very few
    spikes and those that the unit classifier calls noise with confidence. With --merges, they
    are the pairs of clusters that could be one neuron. The groups that a person gave are not
    shown.

    Nothing is written.

    """
    from ._review import review_list

    try:
        review_list(
            params_path,
            merges=merges,
            all_units=all_units,
            evidence=not basic_metrics,
            as_json=as_json,
            allow_python_execution=allow_python_execution,
            echo=click.echo,
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e


@phycli.command('review-picture')
@click.argument('params-path', type=click.Path(exists=True, dir_okay=False))
@click.argument('unit-ids', nargs=-1, required=True, type=int)
@click.option(
    '--output',
    '-o',
    required=True,
    type=click.Path(dir_okay=False),
    help='The PNG file to write, outside the dataset.',
)
@_python_execution_option
@click.pass_context
def cli_review_picture(ctx, params_path, unit_ids, output=None, allow_python_execution=False):
    """Draw one cluster of the sorter, or compare two, in a PNG file.

    UNIT_IDS are one or two cluster ids of the sorter. The picture shows the waveforms, the
    correlograms, the amplitudes over the recording and the features, without opening a window.

    """
    from ._review import review_picture

    try:
        review_picture(
            params_path,
            unit_ids,
            output,
            allow_python_execution=allow_python_execution,
            echo=click.echo,
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e


@phycli.command('review-add')
@click.argument('params-path', type=click.Path(exists=True, dir_okay=False))
@click.argument('kind', type=click.Choice(['label', 'merge', 'split']))
@click.argument('unit-ids', nargs=-1, required=True, type=int)
@click.option(
    '--output',
    '-o',
    required=True,
    type=click.Path(dir_okay=False),
    help='The file of proposals to add to, outside the dataset. It is made if needed.',
)
@click.option(
    '--value', type=click.Choice(['good', 'mua', 'noise']), help='The group, for a label.'
)
@click.option(
    '--confidence',
    required=True,
    type=click.FloatRange(0, 1),
    help='How sure the proposal is, from 0 to 1.',
)
@click.option('--rationale', help='Why, in a sentence or two.')
@click.option('--source', help='Who proposes it.')
@_python_execution_option
@click.pass_context
def cli_review_add(ctx, params_path, kind, unit_ids, output=None, **kwargs):
    """Add one proposal to a file of proposals. Nothing is applied to the dataset.

    KIND is label, merge or split, and UNIT_IDS the cluster ids of the sorter. A proposal of the
    same kind about the same clusters is replaced. `phy curation-benchmark` scores the file, and
    `phy review-merges` shows its merges in phy.

    """
    from ._review import review_add

    try:
        review_add(params_path, output, kind, unit_ids, echo=click.echo, **kwargs)
    except ValueError as e:
        raise click.ClickException(str(e)) from e


@phycli.command('review-merges')
@click.argument('params-path', type=click.Path(exists=True, dir_okay=False))
@click.argument('proposals-path', type=click.Path(exists=True))
@click.option(
    '--min-confidence',
    type=click.FloatRange(0, 1),
    default=0.5,
    show_default=True,
    help='Leave out the merges below this confidence.',
)
@click.option('--force', is_flag=True, help='Replace a curation.json that exists.')
@click.option(
    '--output',
    '-o',
    type=click.Path(dir_okay=False),
    help='Write there instead of curation.json next to PARAMS_PATH.',
)
@_python_execution_option
@click.pass_context
def cli_review_merges(ctx, params_path, proposals_path, **kwargs):
    """Show the merges of a file of proposals in the Merge Propositions dock of phy.

    The command writes them, the surest first, in the curation.json of the dataset, where each
    waits for a person to accept or reject it. Merges of clusters that were changed since the
    sorter are left out. No other file of the dataset is changed.

    """
    from ._review_proposals import write_merge_propositions

    try:
        path, n_written, n_changed = write_merge_propositions(
            params_path, proposals_path, **kwargs
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f'Wrote {n_written} merges in {path}.')
    if n_changed:
        click.echo(f'Left out {n_changed} merges: their clusters were changed since the sorter.')


@phycli.command('review-claude')
@click.argument('params-paths', nargs=-1, required=True, type=click.Path(exists=True))
@click.option(
    '--recursive',
    '-r',
    is_flag=True,
    help=(
        'Take every params.py below each directory given as PARAMS_PATH, except in '
        'directories whose name starts with a dot.'
    ),
)
@click.option(
    '--output',
    '-o',
    required=True,
    type=click.Path(file_okay=False),
    help='Directory for the answers and the proposals, outside the datasets.',
)
@click.option(
    '--review',
    'reviews',
    multiple=True,
    type=click.Choice(['units', 'merges']),
    help='What to review: both by default.',
)
@click.option('--model', default='claude-opus-5-6', show_default=True, help='The Claude model.')
@click.option(
    '--effort',
    type=click.Choice(['low', 'medium', 'high', 'xhigh', 'max']),
    default='medium',
    show_default=True,
    help='How much Claude thinks. More costs more.',
)
@click.option(
    '--now',
    is_flag=True,
    help='Send the requests one by one, at twice the price of a batch.',
)
@click.option(
    '--no-wait',
    is_flag=True,
    help='Do not wait for the batches: run the command again later to read the answers.',
)
@click.option('--limit', type=click.IntRange(1), help='The most reviews to ask for in this run.')
@click.option('--all', 'all_units', is_flag=True, help='Also review what is clearly noise.')
@click.option(
    '--max-noise-confidence',
    type=click.FloatRange(0, 1),
    default=0.95,
    show_default=True,
    help='Skip the clusters that the unit classifier calls noise with this confidence or more.',
)
@click.option(
    '--basic-metrics',
    is_flag=True,
    help=(
        'Do not send the missed spikes, isolation, outliers, d-prime and double-counted '
        'spikes, to compare the proposals with and without them.'
    ),
)
@click.option(
    '--dry-run', is_flag=True, help='Only say what would be sent and about what it would cost.'
)
@click.option('--yes', '-y', is_flag=True, help='Do not ask before sending.')
@_python_execution_option
@click.pass_context
def cli_review_claude(
    ctx,
    params_paths,
    output=None,
    reviews=(),
    no_wait=False,
    basic_metrics=False,
    yes=False,
    **kw,
):
    """Have Claude review a sorting through the Claude API, and write its proposals.

    For each uncertain cluster, Claude proposes a group and says whether to split it; for each
    pair of clusters that could be one neuron, whether to merge them. The command writes
    proposals.json in the output directory, which `phy curation-benchmark` scores and whose
    merges `phy review-merges` shows in phy. Nothing is written in the dataset directories.

    The API is billed by use. Each request sends to Anthropic a picture of one or two clusters
    with their metrics, without the name or the path of the dataset. The command says about what
    it will cost and asks before it sends anything. Answers are kept in the output directory, so
    a second run asks only what has no answer.

    This needs the optional `anthropic` package and credentials of the Claude API.

    """
    from ._review_claude import claude_review

    kinds = {'units': 'unit', 'merges': 'pair'}
    try:
        result = claude_review(
            params_paths,
            output,
            kinds=tuple(kinds[name] for name in reviews or kinds),
            wait=not no_wait,
            evidence=not basic_metrics,
            confirm=None if yes else lambda text: click.confirm(f'{text} Send them?'),
            echo=click.echo,
            **kw,
        )
    except (ImportError, ValueError) as e:
        raise click.ClickException(str(e)) from e
    if result['failed']:
        ctx.exit(1)


# ------------------------------------------------------------------------------
# Unit matching between sessions
# ------------------------------------------------------------------------------


@phycli.command('match-units')
@click.argument('params-paths', nargs=-1, required=True, type=click.Path(exists=True))
@click.option(
    '-o',
    '--out-dir',
    type=click.Path(file_okay=False),
    help='Directory of the output files (default: the current directory).',
)
@click.option(
    '--threshold',
    type=click.FloatRange(0, 1),
    default=0.8,
    show_default=True,
    help='Lowest score of an accepted match, between 0 and 1.',
)
@click.option(
    '--max-distance-um',
    type=click.FloatRange(min=0, min_open=True),
    default=40.0,
    show_default=True,
    help='Largest distance between two matched units, after removing the probe shift, in µm.',
)
@click.option(
    '--max-shift-um',
    type=click.FloatRange(min=0),
    default=50.0,
    show_default=True,
    help='Largest probe shift between sessions looked for, in µm. 0: do not estimate a shift.',
)
@click.option(
    '--groups',
    type=click.Choice(['good', 'all']),
    default='good',
    show_default=True,
    help='Units to match: those labelled good, or all those not labelled noise.',
)
@click.option(
    '--no-control',
    is_flag=True,
    help='Skip the split-half control within each session.',
)
@_python_execution_option
@click.pass_context
def cli_match_units(
    ctx,
    params_paths,
    out_dir=None,
    threshold=0.8,
    max_distance_um=40.0,
    max_shift_um=50.0,
    groups='good',
    no_control=False,
    allow_python_execution=False,
):
    """Propose which units of several sessions of one probe are the same neurons.

    PARAMS_PATHS are the params.py files of two or more sorted datasets recorded with the
    same probe, in chronological order. Units are compared from their saved curation and the
    sorter's templates (waveforms on the channels both sessions have, positions after
    removing a rigid probe shift, amplitudes, autocorrelograms); the raw data is not read.
    With more than two sessions, consecutive sessions are matched and the matches are chained
    into tracked units.

    Writes unit_matches.tsv, unit_matches.html (a report with every match drawn and a
    control within each session) and, with more than two sessions, tracked_units.tsv.
    Nothing is written in the datasets: cluster ids and groups are left as they are.

    """
    from phylib.io.model import load_model

    from phy.cluster._unit_match import MatchParams

    from ._unit_match_report import match_units

    try:
        match_units(
            [Path(p) for p in params_paths],
            out_dir=out_dir,
            params=MatchParams(
                threshold=threshold, max_distance_um=max_distance_um, max_shift_um=max_shift_um
            ),
            groups=groups,
            control=not no_control,
            echo=click.echo,
            model_kwargs=_config_execution_kwargs(load_model, allow_python_execution),
        )
    except ValueError as e:
        raise click.ClickException(str(e)) from e


# ------------------------------------------------------------------------------
# Kwik GUI
# ------------------------------------------------------------------------------


# Create the `phy cluster-manual file.kwik` command.
@phycli.command('kwik-gui')  # pragma: no cover
@click.argument('path', type=click.Path(exists=True))
@click.option('--channel-group', type=int)
@click.option('--clustering', type=str)
@_gui_command
@click.pass_context
def cli_kwik_gui(ctx, path, channel_group=None, clustering=None, **kwargs):
    """Launch the Kwik GUI on a Kwik file."""
    from .kwik.gui import kwik_gui

    with capture_exceptions():
        assert path
        kwik_gui(path, channel_group=channel_group, clustering=clustering, **kwargs)


@phycli.command('kwik-describe')
@click.argument('path', type=click.Path(exists=True))
@click.option('--channel-group', type=int, help='channel group')
@click.option('--clustering', type=str, help='clustering')
@click.pass_context
def cli_kwik_describe(ctx, path, channel_group=0, clustering='main'):
    """Describe a Kwik file."""
    from .kwik.gui import kwik_describe

    assert path
    kwik_describe(path, channel_group=channel_group, clustering=clustering)


# ------------------------------------------------------------------------------
# Conversion
# ------------------------------------------------------------------------------


@phycli.command('alf-convert')
@click.argument('subdirs', nargs=-1, type=click.Path(exists=True, file_okay=False, dir_okay=True))
@click.argument('out_dir', type=click.Path())
@_python_execution_option
@click.pass_context
def cli_alf_convert(ctx, subdirs, out_dir, allow_python_execution=False):
    """Convert an ephys dataset into ALF. If several directories are specified, it is assumed
    that each directory contains the data for one probe of the same recording."""
    from phylib.io.alf import EphysAlfCreator
    from phylib.io.merge import Merger
    from phylib.io.model import load_model

    out_dir = Path(out_dir)

    if len(subdirs) >= 2:
        # Merge in the `merged` subdirectory inside the output directory.
        m = Merger(
            subdirs,
            out_dir / '_tmp_merged',
            **_config_execution_kwargs(Merger, allow_python_execution),
        )
        model = m.merge()
    else:
        model = load_model(
            Path(subdirs[0]) / 'params.py',
            **_config_execution_kwargs(load_model, allow_python_execution),
        )

    c = EphysAlfCreator(model)
    c.convert(out_dir, **_config_execution_kwargs(c.convert, allow_python_execution))


# ------------------------------------------------------------------------------
# Waveform extraction
# ------------------------------------------------------------------------------


@phycli.command('extract-waveforms')
@click.argument('params-path', type=click.Path(exists=True))
@click.argument('n_spikes_per_cluster', type=int, default=500)
@click.option('--nc', type=int, default=16)
@_python_execution_option
@click.pass_context
def template_extract_waveforms(
    ctx, params_path, n_spikes_per_cluster, nc=None, allow_python_execution=False
):  # pragma: no cover
    """Extract spike waveforms."""
    from phylib.io.model import load_model

    model = load_model(params_path, **_config_execution_kwargs(load_model, allow_python_execution))
    model.save_spikes_subset_waveforms(
        max_n_spikes_per_template=n_spikes_per_cluster, max_n_channels=nc
    )
    model.close()


# ------------------------------------------------------------------------------
# Lab database (optional extra `labdb`)
# ------------------------------------------------------------------------------


def _require_labdb():
    """The door to the lab database, or a one-line reason when its extra is not installed."""
    from . import _labdb

    ok, why = _labdb.available()
    if not ok:
        raise click.ClickException(why)
    return _labdb


@phycli.command('db-browse')  # pragma: no cover
@_python_execution_option
@click.pass_context
def cli_db_browse(ctx, allow_python_execution=False):
    """Choose a sorted recording in the lab database's browser and open it."""
    labdb = _require_labdb()
    with capture_exceptions():
        labdb.browse(allow_python_execution=allow_python_execution)


@phycli.command('db-roots')
@click.argument('name', required=False)
@click.argument('path', required=False, type=click.Path(exists=True, file_okay=False))
@click.pass_context
def cli_db_roots(ctx, name=None, path=None):
    """List where the lab database's storage roots are on this computer, or set one.

    Without arguments: the mapping, one line per storage root. With NAME and PATH: storage
    root NAME is the folder PATH here.
    """
    labdb = _require_labdb()
    if (name is None) != (path is None):
        raise click.UsageError('Give both NAME and PATH, or neither.')
    try:
        if name is None:
            for line in labdb.roots_lines():
                click.echo(line)
        else:
            click.echo(labdb.set_root(name, path))
    except Exception as e:
        raise click.ClickException(str(e)) from e


@phycli.command('db-send')
@click.option(
    '--retry-failed',
    is_flag=True,
    default=False,
    help='Also send again the saves the lab database refused before.',
)
@click.pass_context
def cli_db_send(ctx, retry_failed=False):
    """Send the saves of this computer that the lab database does not have yet."""
    labdb = _require_labdb()
    for line in labdb.send_lines(retry_failed=retry_failed):
        click.echo(line)
