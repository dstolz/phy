"""Testing the Template GUI."""

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------

import logging
import re
import unittest
from pathlib import Path

import numpy as np
from phylib.io.model import get_template_params, load_metadata, load_model
from phylib.io.tests.conftest import _make_dataset
from phylib.utils import emit
from phylib.utils.testing import captured_output
from pytest import approx, mark, raises

from phy.apps.tests.test_base import BaseControllerTests, GlobalViewsTests, MinimalControllerTests
from phy.plot.visuals import TextVisual

from ..gui import TemplateController, TemplateFeatureView, template_describe

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------


def _template_controller(tempdir, dir_path, **kwargs):
    kwargs.update(get_template_params(dir_path / 'params.py'))
    return TemplateController(
        config_dir=tempdir / 'config',
        plugin_dirs=[plugins_dir()],
        clear_cache=kwargs.pop('clear_cache', True),
        clear_state=True,
        enable_threading=False,
        **kwargs,
    )


def test_template_describe(qtbot, tempdir):
    model = load_model(_make_dataset(tempdir, param='dense', has_spike_attributes=False))
    try:
        with captured_output() as (stdout, stderr):
            template_describe(model.dir_path / 'params.py')
    finally:
        model.close()
    assert '314' in stdout.getvalue()


def test_template_controller_close(tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = _template_controller(tempdir, dataset.parent)
    mmaps = list(controller.model.traces._mmaps)

    controller.close()

    assert all(arr._mmap.closed for arr in mmaps)


def test_template_controller_without_templates_uses_stored_waveform_channels(qtbot, tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    model = load_model(dataset)
    spike_clusters = model.spike_clusters.copy()
    cluster_ids = np.unique(spike_clusters)[:2]
    spike_ids = np.concatenate(
        [np.flatnonzero(spike_clusters == cluster_id)[:2] for cluster_id in cluster_ids]
    )
    model.close()

    n_samples = 20
    channel_ids = np.array(((2, 3), (2, 3), (7, 6), (7, 6)), dtype=np.int32)
    waveforms = np.zeros((4, n_samples, 2), dtype=np.float32)
    ramp = np.linspace(-1, 1, n_samples)
    waveforms[:, :, 0] = 5 * ramp
    waveforms[:, :, 1] = 2 * ramp
    np.save(tempdir / '_phy_spikes_subset.waveforms.npy', waveforms)
    np.save(tempdir / '_phy_spikes_subset.channels.npy', channel_ids)
    np.save(tempdir / '_phy_spikes_subset.spikes.npy', spike_ids)
    (tempdir / 'templates.npy').unlink()

    controller = _template_controller(tempdir, dataset.parent)
    probe = controller.create_probe_view()
    try:
        assert controller.model.n_samples_waveforms == n_samples
        assert list(controller.get_best_channels(cluster_ids[0])) == [2, 3]
        assert list(controller.get_best_channels(cluster_ids[1])) == [7, 6]
        assert controller._get_waveforms(cluster_ids[0]).data.shape == (2, n_samples, 2)

        first_positions, _ = probe._get_clu_positions([cluster_ids[0]])
        second_positions, _ = probe._get_clu_positions([cluster_ids[1]])
        assert not np.array_equal(first_positions, second_positions)
    finally:
        probe.canvas.close()
        controller.close()


def _write_cluster_metric(dir_path, name, values):
    """Write a cluster metric file as Kilosort does."""
    lines = [f'cluster_id\t{name}'] + [f'{c}\t{v:.1f}' for c, v in values.items()]
    (dir_path / f'cluster_{name}.tsv').write_text('\n'.join(lines) + '\n')


def _largest_cluster(controller):
    spikes_per_cluster = controller.supervisor.clustering.spikes_per_cluster
    return max(spikes_per_cluster, key=lambda cluster_id: len(spikes_per_cluster[cluster_id]))


def _peak_to_peak(waveform):
    return (waveform.max(axis=0) - waveform.min(axis=0)).max()


@mark.parametrize('version', ['4', '2.5'])
def test_kilosort_amplitude_of_split_and_merged_clusters(tempdir, version):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    model = load_model(dataset)
    try:
        clusters = model.spike_clusters
        cluster_ids = np.unique(clusters)
        templates = np.asarray(model.sparse_templates.data, dtype=np.float64)
        if version == '4':
            # The norm of the cluster's template, as saved.
            values = {c: np.linalg.norm(templates[c]) for c in cluster_ids}
        else:
            # The mean spike amplitude times the template's peak-to-peak amplitude.
            values = {
                c: _peak_to_peak(model.get_template(c).template)
                * model.amplitudes[clusters == c].mean()
                for c in cluster_ids
            }
    finally:
        model.close()
    _write_cluster_metric(tempdir, 'Amplitude', values)

    controller = _template_controller(tempdir, dataset.parent)
    clustering = controller.supervisor.clustering

    def amplitude(cluster_id):
        return controller.supervisor.get_cluster_info(cluster_id)['Amplitude']

    try:
        cluster_id = _largest_cluster(controller)
        other = next(c for c in clustering.cluster_ids if c != cluster_id)
        assert amplitude(cluster_id) == float(f'{values[cluster_id]:.1f}')

        # The split clusters follow the amplitude of their spikes.
        spike_ids = clustering.spikes_per_cluster[cluster_id]
        spike_amplitudes = controller.model.amplitudes[spike_ids]
        larger = spike_amplitudes > np.median(spike_amplitudes)
        clustering.split(spike_ids, larger.astype(np.int64))
        for side in (larger, ~larger):
            new = clustering.spike_clusters[spike_ids[side][0]]
            relative = spike_amplitudes[side].mean() / spike_amplitudes.mean()
            assert amplitude(new) == approx(values[cluster_id] * relative, abs=0.051)

        # Each version defines the amplitude of a merged cluster differently.
        n = len(spike_ids)
        n_other = len(clustering.spikes_per_cluster[other])
        large = clustering.spike_clusters[spike_ids[larger][0]]
        small = clustering.spike_clusters[spike_ids[~larger][0]]
        whole = clustering.merge([large, small]).added[0]
        merged = clustering.merge([whole, other]).added[0]
        if version == '4':
            formula = '_kilosort4_amplitude'
            template = (n * templates[cluster_id] + n_other * templates[other]) / (n + n_other)
            expected = np.linalg.norm(template)
        else:
            formula = '_kilosort2_amplitude'
            expected = (n * values[cluster_id] + n_other * values[other]) / (n + n_other)
        assert controller._get_sorter_metric_formula('Amplitude').__name__ == formula
        assert amplitude(merged) == approx(expected, abs=0.051)
    finally:
        controller.close()


def _feature_channels(controller, cluster_id):
    """Return the channels on which the sorter stored PC features for a cluster's spikes."""
    model = controller.model
    spike_ids = controller.supervisor.clustering.spikes_per_cluster[cluster_id]
    templates = np.unique(model.spike_templates[spike_ids])
    return set(np.unique(model.sparse_features.cols[templates]).astype(int).tolist())


def test_feature_amplitudes_use_best_channel_of_each_new_selection(qtbot, tempdir):
    """A channel or feature dimension clicked for one selection does not carry over to the
    next. Kilosort stores PC features on a few channels per template, so a new cluster without
    features on the clicked channel used to show a flat Amplitude View at zero."""
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = _template_controller(tempdir, dataset.parent)
    gui = controller.create_gui(
        default_views=('WaveformView', 'FeatureView', 'AmplitudeView'), do_prompt_save=False
    )
    with qtbot.waitExposed(gui):
        gui.show()
    supervisor = controller.supervisor
    waveform_view = gui.get_view('WaveformView')
    feature_view = gui.get_view('FeatureView')
    gui.get_view('AmplitudeView').amplitudes_type = 'feature'

    def feature_amplitudes(cluster_id):
        (bunch,) = controller._amplitude_getter([cluster_id], name='feature')
        return bunch.spike_ids, bunch.amplitudes

    def features_on(spike_ids, channel_id, pc):
        return controller._get_spike_features(spike_ids, [channel_id]).data[:, 0, pc]

    try:
        # Two clusters: the best channel of the first holds no feature of the second.
        spc = supervisor.clustering.spikes_per_cluster
        clusters = sorted(spc, key=lambda c: -len(spc[c]))
        first, second = next(
            (a, b)
            for a in clusters
            for b in clusters
            if b != a and controller.get_best_channel(a) not in _feature_channels(controller, b)
        )
        clicked = controller.get_best_channel(first)
        best = controller.get_best_channel(second)

        for click in ('waveform channel', 'feature dimension'):
            supervisor.select([first])
            supervisor.block()
            if click == 'waveform channel':
                emit('select_channel', waveform_view, channel_id=clicked, key=None, button='Left')
                pc = 0
            else:
                emit('select_feature', feature_view, dim=f'{clicked}B', channel_id=clicked, pc=1)
                pc = 1
            # The click applies to the current selection.
            spike_ids, amplitudes = feature_amplitudes(first)
            np.testing.assert_array_equal(amplitudes, features_on(spike_ids, clicked, pc))

            supervisor.select([second])
            supervisor.block()
            spike_ids, amplitudes = feature_amplitudes(second)
            assert np.any(amplitudes != 0), click
            np.testing.assert_array_equal(amplitudes, features_on(spike_ids, best, 0))
    finally:
        gui.close()
        controller.close()


def test_unreproducible_kilosort_values_survive_saving(tempdir):
    # Clusters 0 and 1 are merged into a new cluster, as by an earlier phy session.
    dataset = _make_dataset(tempdir, param='merged', has_spike_attributes=False)
    model = load_model(dataset)
    try:
        cluster_ids = [int(c) for c in np.unique(model.spike_clusters)]
        merged = int(np.max(model.spike_clusters[np.isin(model.spike_templates, (0, 1))]))
    finally:
        model.close()
    # The clusters have too few spikes for Kilosort to label any of them `good`.
    labels = dict.fromkeys(cluster_ids, 'good')
    lines = ['cluster_id\tKSLabel'] + [f'{c}\t{label}' for c, label in labels.items()]
    path = tempdir / 'cluster_KSLabel.tsv'
    path.write_text('\n'.join(lines) + '\n')

    controller = _template_controller(tempdir, dataset.parent)
    supervisor = controller.supervisor
    clustering = supervisor.clustering

    def save():
        controller.on_save_clustering(supervisor, clustering.spike_clusters, {})
        return load_metadata(path)['KSLabel']

    try:
        assert controller._get_sorter_metric_formula('KSLabel') is None
        assert not controller._is_sorter_cluster(merged)
        assert supervisor.get_cluster_info(merged)['KSLabel'] == 'good'
        # Opening and saving the dataset keeps the values on disk.
        assert save() == labels

        # A split cluster has no value, and its parent's value comes back with an undo.
        spike_ids = clustering.spikes_per_cluster[merged]
        halves = (np.arange(len(spike_ids)) >= len(spike_ids) // 2).astype(np.int64)
        added = clustering.split(spike_ids, halves).added
        assert all(supervisor.get_cluster_info(c)['KSLabel'] is None for c in added)
        assert save() == {c: label for c, label in labels.items() if c != merged}
        clustering.undo()
        assert save() == labels
    finally:
        controller.close()


def test_primary_channel_similarity(tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    controller = _template_controller(tempdir, dataset.parent)
    clustering = controller.supervisor.clustering
    try:
        assert controller.similarity == 'primary_channel'
        assert list(controller.similarity_functions) == [
            'primary_channel',
            'merge_evidence',
            'peak_channel',
            'd_prime',
            'template',
        ]

        def ids(similarities):
            return [other for other, _ in similarities]

        cluster_id = _largest_cluster(controller)
        similar = controller.primary_channel_similarity(cluster_id)
        scores = [score for _, score in similar]
        assert similar and scores == sorted(scores, reverse=True)
        assert all(-1 <= score <= 1 for score in scores)
        assert cluster_id not in ids(similar)
        # Candidates are near the cluster's primary channel.
        waveform = controller._get_similarity_waveform(cluster_id)
        nearby = set(waveform.channel_ids) | set(controller.get_best_channels(cluster_id))
        for other in ids(similar):
            best_channels = list(controller.get_best_channels(other))
            assert waveform.primary_channel in best_channels or best_channels[0] in nearby

        # A neighbor whose rankings, computed now, include the cluster.
        neighbor = next(
            other
            for other in ids(similar)
            if cluster_id in ids(controller.peak_channel_similarity(other))
            and cluster_id in ids(controller.primary_channel_similarity(other))
        )

        # The two halves of a split cluster are the most similar to each other.
        spike_ids = clustering.spikes_per_cluster[cluster_id]
        halves = (np.arange(len(spike_ids)) % 2).astype(np.int64)
        first, second = clustering.split(spike_ids, halves).added
        similar = controller.primary_channel_similarity(first)
        assert similar[0][0] == second
        assert similar[0][1] > 0.95

        # Clusters created after a ranking appear in the next ranking.
        for similarity in (
            controller.peak_channel_similarity,
            controller.primary_channel_similarity,
        ):
            assert {first, second} <= set(ids(similarity(neighbor)))
            assert cluster_id not in ids(similarity(neighbor))
    finally:
        controller.close()


def test_similarity_metric_menu(qtbot, tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)

    def create_gui(clear_state):
        controller = TemplateController(
            config_dir=tempdir / 'config',
            plugin_dirs=[plugins_dir()],
            clear_cache=True,
            clear_state=clear_state,
            enable_threading=False,
            **get_template_params(dataset),
        )
        return controller, controller.create_gui(do_prompt_save=False)

    controller, gui = create_gui(clear_state=True)
    supervisor = controller.supervisor
    try:
        actions = controller._similarity_actions
        assert list(actions) == [
            'primary_channel',
            'merge_evidence',
            'peak_channel',
            'd_prime',
            'template',
        ]
        assert [action.text() for action in actions.values()] == [
            'Primary channel',
            'Merge evidence',
            'Peak channel',
            "d'",
            'Template',
        ]
        assert actions['primary_channel'].isChecked()
        assert supervisor.similarity == controller.primary_channel_similarity

        with qtbot.waitExposed(gui):
            gui.show()
        cluster_id = _largest_cluster(controller)
        supervisor.select([cluster_id])
        supervisor.block()
        nearby = supervisor.similarity_view.get_ids()

        actions['template'].trigger()
        supervisor.block()
        assert controller.similarity == 'template'
        assert actions['template'].isChecked()
        assert not actions['primary_channel'].isChecked()
        assert supervisor.similarity == controller.template_similarity
        assert supervisor.selected == [cluster_id]
        # Template similarity ranks every cluster, not only nearby ones.
        assert len(supervisor.similarity_view.get_ids()) > len(nearby)

        with raises(ValueError):
            controller.set_similarity('unknown')
    finally:
        gui.close()
        controller.close()

    # The choice is remembered in the next session.
    controller, gui = create_gui(clear_state=False)
    try:
        assert controller.similarity == 'template'
        assert controller._similarity_actions['template'].isChecked()
        assert controller.supervisor.similarity == controller.template_similarity
    finally:
        gui.close()
        controller.close()


def test_merge_evidence_similarity_columns(qtbot, tempdir):
    dataset = _make_dataset(tempdir, param='dense', has_spike_attributes=False)
    columns = ['similarity', 'shape', 'size', 'ccg', 'merged_contam']

    def create_gui(clear_state):
        controller = TemplateController(
            config_dir=tempdir / 'config',
            plugin_dirs=[plugins_dir()],
            clear_cache=True,
            clear_state=clear_state,
            enable_threading=False,
            **get_template_params(dataset),
        )
        return controller, controller.create_gui(do_prompt_save=False)

    controller, gui = create_gui(clear_state=True)
    supervisor = controller.supervisor
    view = supervisor.similarity_view
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        # The clusters of more than 10 spikes, the only ones whose spike trains compare.
        spikes_per_cluster = supervisor.clustering.spikes_per_cluster
        large = [c for c in supervisor.clustering.cluster_ids if len(spikes_per_cluster[c]) > 10]
        cluster_id = next(
            c
            for c in large
            if any(info['ccg'] is not None for *_, info in controller.merge_evidence_similarity(c))
        )
        supervisor.select([cluster_id])
        supervisor.block()
        assert view.columns[-1] == 'similarity'

        controller._similarity_actions['merge_evidence'].trigger()
        supervisor.block()
        assert controller.similarity == 'merge_evidence'
        assert supervisor.similarity == controller.merge_evidence_similarity
        assert supervisor.similarity_columns == tuple(columns[1:])
        assert view.columns[-5:] == columns
        assert supervisor.selected == [cluster_id]
        # The values of the ranking.
        similar = controller.merge_evidence_similarity(cluster_id)
        assert set(view.get_ids()) == {c for c, _, _ in similar}
        for c, similarity, info in similar:
            row = view.get(c)
            assert row['similarity'] == f'{similarity:.3f}'
            assert {name: row[name] for name in columns[1:]} == info
            assert row['shape'] is not None and row['size'] is not None
        assert any(view.get(c)['ccg'] is not None for c, _, _ in similar)

        # Another similarity removes the columns.
        controller._similarity_actions['primary_channel'].trigger()
        supervisor.block()
        assert supervisor.similarity_columns == ()
        assert view.columns[-1] == 'similarity'
        assert not set(columns[1:]) & set(view.columns)

        controller._similarity_actions['merge_evidence'].trigger()
        supervisor.block()
    finally:
        gui.close()
        controller.close()

    # The choice is restored in the next session, with its columns.
    controller, gui = create_gui(clear_state=False)
    try:
        assert controller.similarity == 'merge_evidence'
        assert controller._similarity_actions['merge_evidence'].isChecked()
        assert controller.supervisor.similarity == controller.merge_evidence_similarity
        assert controller.supervisor.similarity_columns == tuple(columns[1:])
        assert controller.supervisor.similarity_view.columns[-5:] == columns
    finally:
        gui.close()
        controller.close()


class TemplateControllerTests(GlobalViewsTests, BaseControllerTests):
    """Base template controller tests."""

    @classmethod
    def _create_dataset(cls, tempdir):  # pragma: no cover
        """To be overridden in child classes."""
        raise NotImplementedError()

    @classmethod
    def get_controller(cls, tempdir):
        cls._dataset = cls._create_dataset(tempdir)
        return _template_controller(tempdir, cls._dataset.parent)

    @property
    def template_feature_view(self):
        return self.gui.list_views(TemplateFeatureView)[0]

    def test_template_feature_view_split(self):
        self.next()
        self.next()
        self.assertEqual(len(self.selected), 2)
        # Need 2 selected clusters to split in the template feature view.

        n = max(self.cluster_ids)
        self.lasso(self.template_feature_view)
        self.split()

        # Split one cluster => Two new clusters should be selected after the split.
        self.assertTrue((n + 1) in self.selected)

    def test_template_split_init(self):
        self.supervisor.actions.split_init()

    def test_spike_attribute_views(self):
        """Open all available spike attribute views."""
        view_names = [
            name for name in self.controller.view_creator.keys() if name.startswith('Spike')
        ]
        for name in view_names:
            self.gui.create_and_add_view(name)
            self.qtbot.wait(250)


class TemplateControllerDenseTests(TemplateControllerTests, unittest.TestCase):
    """Template controller with a dense dataset."""

    @classmethod
    def _create_dataset(cls, tempdir):
        return _make_dataset(tempdir, param='dense', has_spike_attributes=False)

    def test_amplitude_view(self):
        """Change the amplitude type in the amplitude view."""
        self.next()
        for _ in range(4):
            self.amplitude_view.next_amplitudes_type()
        self.amplitude_view.previous_amplitudes_type()

    def test_z1_close_reopen(self):
        cluster_ids = self.cluster_ids
        spike_clusters = self.supervisor.clustering.spike_clusters

        # Save.
        self.supervisor.save()

        # Close the GUI.
        self.__class__._close_gui()
        self.__class__._controller.close()

        # Recreate the controller from the saved dataset.
        self.__class__._controller = _template_controller(
            self.__class__._tempdir, self.__class__._dataset.parent, clear_cache=False
        )
        self.__class__._create_gui()

        # Check that the data has been saved.
        self.assertTrue(np.all(self.cluster_ids == cluster_ids))
        self.assertTrue(np.all(self.supervisor.clustering.spike_clusters == spike_clusters))

        # Check the label.
        for cl, val in self.model.metadata[self.__class__._label_name].items():
            self.assertEqual(val, self.__class__._label_value)


class TemplateControllerSparseTests(TemplateControllerTests, unittest.TestCase):
    """Template controller with a sparse dataset."""

    @classmethod
    def _create_dataset(cls, tempdir):
        return _make_dataset(tempdir, param='sparse')


class TemplateControllerMiscTests(TemplateControllerTests, unittest.TestCase):
    """Template controller with a misc model."""

    @classmethod
    def _create_dataset(cls, tempdir):
        return _make_dataset(tempdir, param='misc')

    def test_a1_template_similarity(self):
        # Template similarity ranks every cluster, unlike the default primary channel
        # similarity, which only ranks nearby clusters.
        self.controller.set_similarity('template')
        try:
            self.cluster_view.sort_by('id', 'desc')
            cl = 63
            self.supervisor.select_actions.select(cl)
            self.next()
            self.similarity_view.sort_by('id', 'desc')

            self.assertEqual(self.selected, [cl])

            self.next()
            self.assertEqual(self.selected, [cl, cl - 1])

            self.next()
            self.assertEqual(self.selected, [cl, cl - 2])

            self.merge()

            self.next_best()
            self.next()
            self.assertEqual(self.selected, [cl - 1, cl + 1])
        finally:
            self.controller.set_similarity('primary_channel')

    def test_template_feature_view_split(self):
        # NOTE; the misc dataset has no template_features.
        return


# ------------------------------------------------------------------------------
# Test plugins
# ------------------------------------------------------------------------------


def plugins_dir():
    """Path to the directory with the builtin plugins."""
    return (Path(__file__).parent / '../../../../plugins').resolve()


def plugin_paths():
    """Iterate over the plugin files."""
    assert plugins_dir().exists()
    yield from sorted(plugins_dir().glob('*.py'))


def plugin_names():
    """Iterate over the builtin plugin names."""
    pattern = re.compile(r'class (\w+)\(IPlugin\)\:')
    for plugin_path in plugin_paths():
        yield pattern.search(Path(plugin_path).read_text()).group(1)


def _make_plugin_test_case(plugin_name):
    """Generate a special test class with a plugin attached to the controller."""

    class TemplateControllerPluginTests(MinimalControllerTests, unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            # `ExampleFontSizePlugin` changes the font size of all views created afterwards, also
            # in the tests that run next in the same process.
            font_size = TextVisual.default_font_size
            cls.addClassCleanup(setattr, TextVisual, 'default_font_size', font_size)
            super().setUpClass()

        @classmethod
        def _create_dataset(cls, tempdir):
            return _make_dataset(tempdir, param='dense', has_spike_attributes=False)

        @classmethod
        def get_controller(cls, tempdir):
            cls._dataset = cls._create_dataset(tempdir)
            return _template_controller(tempdir, cls._dataset.parent, plugins=[plugin_name])

        def test_a1_plugin_attached(self):
            """Check that the plugin has been attached."""
            self.assertTrue(plugin_name in self.controller.attached_plugins)

        def test_a2_minimal(self):
            """Select one cluster."""
            self.supervisor.reset_wizard()
            self.next_best()
            self.next()
            self.assertEqual(len(self.selected), 2)

    return TemplateControllerPluginTests


# Dynamically define test classes for each builtin plugin.
for plugin_name in plugin_names():
    globals()[f'TemplateController{plugin_name}Tests'] = _make_plugin_test_case(plugin_name)
