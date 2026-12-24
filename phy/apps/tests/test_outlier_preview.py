"""Test the outlier preview in a GUI with views."""

import numpy as np

from phy.cluster.views import AmplitudeView, FeatureView, WaveformView

from .test_base import MyControllerFull, MyModel, _mock_controller

# Spikes of cluster 0 whose waveform does not hold the spike of the cluster.
_CLUSTER = 0


def _get_waveforms(missing):
    """Return a function giving the same waveforms at every call: a spike on every channel
    with a noise SD of 1, except for the `missing` spikes, which are noise alone."""
    t = np.arange(MyModel.n_samples_waveforms)
    template = -40.0 * np.exp(-0.5 * ((t - 50) / 3.0) ** 2)

    def get_waveforms(spike_ids, channel_ids):
        n_channels = len(channel_ids) if channel_ids is not None else MyModel.n_channels
        out = np.empty((len(spike_ids), len(t), n_channels), dtype=np.float32)
        for i, spike_id in enumerate(np.asarray(spike_ids)):
            rng = np.random.default_rng(int(spike_id))
            out[i] = rng.normal(size=(len(t), MyModel.n_channels))[:, :n_channels]
            if spike_id not in missing:
                out[i] += template[:, np.newaxis]
        return out

    return get_waveforms


def test_outlier_preview_in_the_views(qtbot, tempdir):
    controller = _mock_controller(tempdir, MyControllerFull)
    cluster_spikes = np.flatnonzero(controller.model.spike_clusters == _CLUSTER)
    missing = cluster_spikes[[3, 50, 51, 200, 333, 400, 520]]
    controller.model.get_waveforms = _get_waveforms(set(missing.tolist()))
    # The mock model draws new random features at every call: make them stable.
    features = MyModel.features
    controller.model.get_features = lambda spike_ids, channel_ids: features[np.asarray(spike_ids)][
        :, np.asarray(channel_ids), :
    ].copy()
    supervisor = controller.supervisor
    preview = supervisor.outlier_preview
    gui = controller.create_gui(do_prompt_save=False)
    try:
        with qtbot.waitExposed(gui):
            gui.show()
        supervisor.select([_CLUSTER])
        supervisor.block()
        waveform = gui.list_views(WaveformView)[0]
        feature = gui.list_views(FeatureView)[0]
        amplitude = gui.list_views(AmplitudeView)[0]
        # The Amplitude View shows every spike of the cluster.
        amplitude.amplitudes_type = 'template'
        amplitude.plot()

        # The menu of the Waveform View has the two ways of measuring the distance.
        rms = waveform.actions.get('Outlier distance: waveform RMS')
        pca = waveform.actions.get('Outlier distance: PCA of the features')
        assert rms.isChecked() and not pca.isChecked()

        supervisor.actions.get('preview_outliers').trigger()
        assert preview.is_active
        qtbot.waitUntil(lambda: preview.is_scored)
        np.testing.assert_array_equal(preview.spike_ids, missing)
        assert preview.panel.isVisible()
        assert 'Shift+mouse wheel' in preview.panel.instructions.text()
        # The panel tells when the Waveform View cannot show the outliers.
        hint = 'individual waveforms'
        if waveform.waveforms_type != 'waveforms':
            assert hint in preview.panel.summary.text()
            waveform.waveforms_type = 'waveforms'
            waveform.plot()
            preview.update()
        assert hint not in preview.panel.summary.text()

        # Every view draws the outliers among the spikes it shows in the split color.
        shown = waveform._displayed_bunchs[0].spike_ids
        np.testing.assert_array_equal(
            waveform._split_preview_spike_ids, np.intersect1d(shown, missing)
        )
        for view in (feature, amplitude):
            assert view._split_preview[0] is preview
            assert np.all(np.isin(view._split_preview_spike_ids, missing))
        assert len(amplitude._split_preview_spike_ids) == len(missing)
        # The Waveform View also draws the waveforms of the outliers that it does not show.
        qtbot.waitUntil(lambda: not waveform._preview_wave_timer.isActive())
        not_shown = np.setdiff1d(missing, shown)
        assert len(not_shown)
        (drawn,) = waveform._preview_waves
        np.testing.assert_array_equal(np.sort(drawn.spike_ids), not_shown)
        assert not waveform.split_preview_waveform_visual._hidden

        # Shift and the mouse wheel in the Waveform View move the threshold changed last.
        assert supervisor.trim_rule.min_amplitude == 0.25
        waveform.canvas.emit('mouse_wheel', pos=(10, 10), delta=1.0, modifiers=('Shift',))
        assert supervisor.trim_rule.min_amplitude == 0.26
        waveform.canvas.emit('mouse_wheel', pos=(10, 10), delta=-1.0, modifiers=('Shift',))
        waveform.canvas.emit('mouse_wheel', pos=(10, 10), delta=-1.0, modifiers=('Control',))
        assert supervisor.trim_rule.min_amplitude == 0.25
        assert preview.panel.rows['amplitude'].text.text() == '25 %'

        # The menu changes the distance in the panel and in the rule.
        pca.trigger()
        assert supervisor.trim_rule.distance_method == 'pca'
        assert pca.isChecked() and not rms.isChecked()
        assert preview.panel.method.currentIndex() == 1
        qtbot.waitUntil(lambda: preview.is_scored)
        assert not preview._jobs[_CLUSTER].reasons(supervisor.trim_rule)
        preview.panel.method.setCurrentIndex(0)
        assert rms.isChecked() and not pca.isChecked()
        qtbot.waitUntil(lambda: preview.is_scored)
        np.testing.assert_array_equal(preview.spike_ids, missing)

        # The waveforms are scored again with another raw data filter.
        loaded = []
        load = supervisor.spike_waveforms
        supervisor.spike_waveforms = lambda c, ids: loaded.append(c) or load(c, ids)
        gui.view_actions.get('switch_raw_data_filter').trigger()
        qtbot.waitUntil(lambda: preview.is_scored)
        assert loaded

        # The outliers move to a new noise cluster, and the rest of the cluster stays selected.
        supervisor.actions.move_outliers_to_noise()
        supervisor.block()
        after = supervisor.clustering.spike_clusters
        noise_id = after[missing[0]]
        np.testing.assert_array_equal(np.flatnonzero(after == noise_id), preview_ids := missing)
        assert supervisor.cluster_meta.get('group', noise_id) == 'noise'
        rest = int(after[np.setdiff1d(cluster_spikes, preview_ids)[0]])
        assert supervisor.selected == [rest]
        assert preview.is_active

        # Leaving the preview removes it from the views.
        supervisor.actions.get('preview_outliers').trigger()
        assert not preview.is_active
        for view in (waveform, feature, amplitude):
            assert view._split_preview is None
            assert not len(view._split_preview_spike_ids)
        assert preview._wheel not in waveform.canvas._attached
        waveform.canvas.emit('mouse_wheel', pos=(10, 10), delta=1.0, modifiers=('Shift',))
        assert supervisor.trim_rule.min_amplitude == 0.25
    finally:
        gui.close()
        controller.close()
