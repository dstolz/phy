"""Which file of a dataset a metadata field is read from."""

from types import SimpleNamespace

from phylib.io.model import TemplateModel

from .._cluster_files import resolve_cluster_metadata


def _resolve(path, **kwargs):
    metadata = TemplateModel._load_metadata(SimpleNamespace(dir_path=path))
    return resolve_cluster_metadata(path, metadata, **kwargs)


def _write(path, *lines):
    path.write_text('\n'.join('\t'.join(line.split()) for line in lines) + '\n')


def test_file_of_the_field_wins(tmp_path, caplog):
    _write(tmp_path / 'cluster_group.tsv', 'cluster_id group', '1 good', '2 noise')
    _write(tmp_path / 'cluster_z.tsv', 'cluster_id group z', '1 mua 5', '2 noise 6')
    metadata, exported = _resolve(tmp_path)
    assert metadata == {'group': {1: 'good', 2: 'noise'}, 'z': {1: 5, 2: 6}}
    assert not exported
    assert 'cluster_z.tsv' in caplog.text


def test_cleared_labels_stay_cleared(tmp_path):
    """A file without any value is the file of a label that was removed from every cluster."""
    _write(tmp_path / 'cluster_a.tsv', 'cluster_id a')
    _write(tmp_path / 'cluster_metrics.tsv', 'cluster_id a b', '1 5 6')
    assert _resolve(tmp_path)[0] == {'a': {}, 'b': {1: 6}}


def test_usual_datasets_are_read_as_before_without_a_warning(tmp_path, caplog):
    # Kilosort writes its labels in both files.
    _write(tmp_path / 'cluster_group.tsv', 'cluster_id KSLabel', '1 good', '2 mua')
    _write(tmp_path / 'cluster_KSLabel.tsv', 'cluster_id KSLabel', '1 good', '2 mua')
    # Metrics in one file, with a column that phy also computes.
    _write(tmp_path / 'metrics.tsv', 'cluster_id depth snr', '1 10 3', '2 20 4')
    metadata, exported = _resolve(tmp_path, computed=('depth',))
    assert metadata == TemplateModel._load_metadata(SimpleNamespace(dir_path=tmp_path))
    assert set(metadata) == {'KSLabel', 'depth', 'snr'}
    assert not exported and 'ignored' not in caplog.text

    # An old sorter wrote `cluster_groups.csv`, and phy saved `cluster_group.tsv`.
    _write(tmp_path / 'cluster_groups.csv', 'cluster_id group', '1 mua')
    _write(tmp_path / 'cluster_group.tsv', 'cluster_id group', '1 good')
    assert _resolve(tmp_path)[0]['group'] == {1: 'good'}
    assert 'ignored' not in caplog.text


def test_copy_of_the_exported_table(tmp_path, caplog):
    _write(
        tmp_path / 'cluster_info_old.tsv',
        'cluster_id ch depth fr group n_spikes note',
        '1 3 10 2.5 mua 100 hello',
    )
    computed = ('ch', 'depth', 'fr', 'n_spikes')
    # Without a file of their own, the labels are still read.
    metadata, exported = _resolve(tmp_path, computed=computed)
    assert metadata == {'group': {1: 'mua'}, 'note': {1: 'hello'}}
    assert exported == {'group', 'note'}
    assert 'cluster_info_old.tsv is a copy' in caplog.text

    # Any other file wins over the copy, whatever their names.
    _write(tmp_path / 'a.tsv', 'cluster_id group', '1 good')
    metadata, exported = _resolve(tmp_path, computed=computed)
    assert metadata['group'] == {1: 'good'}
    assert exported == {'note'}
