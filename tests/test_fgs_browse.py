##########################################################################################
# tests/test_fgs_browse.py
#
# Tests of browse/fgs_browse.py, on small synthetic FGS science files.
##########################################################################################

import numpy as np
import pytest
from astropy.io import fits
from matplotlib.figure import Figure

from hst_pipeline.browse import fgs_browse as fgs_browse_module
from hst_pipeline.browse.fgs_browse import constant_value, fgs_browse, read_fgs_groups

PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
GROUPS = ('PMTXA', 'PMTXB', 'PMTYA', 'PMTYB', 'SSENCA', 'SSENCB', 'FLAGS')
FILL1 = 99999998
FILL2 = 99999999


def _write_fgs(path, data=None, steps=None, gtypes=GROUPS, table=True):
    """Write a synthetic FGS file; by default every group varies."""
    if data is None:
        n = 20
        data = np.array([np.arange(n) + 10 * k for k in range(len(gtypes))],
                        dtype='int32')
    hdu = fits.PrimaryHDU(data)
    for k, gtype in enumerate(gtypes):
        hdu.header[f'GTYPE{k+1}'] = gtype
    hdu.header['FGSNO'] = 3
    hdu.header['PASTMODE'] = 'POSITION'
    hdu.header['FILL1'] = FILL1
    hdu.header['FILL2'] = FILL2
    hdus = [hdu]
    if table:
        nrows = data.shape[0]
        steps = [0.025] * nrows if steps is None else steps
        hdus.append(fits.BinTableHDU.from_columns(
            [fits.Column(name='CRPIX1', format='E', array=[1.] * nrows),
             fits.Column(name='CD1_1', format='E', array=steps)]))
    fits.HDUList(hdus).writeto(path)
    return path


@pytest.fixture
def figures(monkeypatch):
    """Record the Figures that fgs_browse makes."""
    made = []

    class RecordingFigure(Figure):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(fgs_browse_module, 'Figure', RecordingFigure)
    return made


def test_writes_png_beside_fits_file(tmp_path):
    fits_path = _write_fgs(tmp_path / 'f5br0101m_a3f.fits')
    png_path = fgs_browse(str(fits_path))
    assert str(png_path) == str(tmp_path / 'f5br0101m_a3f.png')
    assert (tmp_path / 'f5br0101m_a3f.png').read_bytes()[:8] == PNG_SIGNATURE


def test_writes_png_in_output_dir(tmp_path):
    fits_path = _write_fgs(tmp_path / 'f5br0101m_a2f.fits')
    out_dir = tmp_path / 'browse' / 'nested'
    png_path = fgs_browse(fits_path, out_dir)
    assert str(png_path) == str(out_dir / 'f5br0101m_a2f.png')
    assert (out_dir / 'f5br0101m_a2f.png').read_bytes()[:8] == PNG_SIGNATURE
    assert not (tmp_path / 'f5br0101m_a2f.png').exists()


def test_read_fgs_groups_times_and_fill(tmp_path):
    data = np.array([[1, 2, FILL2, 4], [5, 6, 7, 8], [9, FILL1, FILL1, FILL1]],
                    dtype='int32')
    fits_path = _write_fgs(tmp_path / 'f5br0101m_a1f.fits', data=data,
                           steps=[0.025, 0.025, 0.15],
                           gtypes=('PMTXA', 'SSENCA', 'FLAGS'))
    header, series = read_fgs_groups(fits_path)
    assert header['FGSNO'] == 3
    times, values = series['PMTXA']
    assert np.allclose(times, [0., 0.025, 0.05, 0.075])
    assert np.isnan(values[2])
    assert list(values[[0, 1, 3]]) == [1., 2., 4.]
    assert np.allclose(series['FLAGS'][0], [0., 0.15, 0.3, 0.45])
    assert np.isnan(series['FLAGS'][1][1:]).all()


def test_panels_title_and_flags_omitted(tmp_path, figures):
    fits_path = _write_fgs(tmp_path / 'f5br0102m_a3f.fits')
    fgs_browse(fits_path)
    axes = figures[0].axes
    assert len(axes) == 4
    assert axes[0].get_title() == 'f5br0102m_a3f.fits   FGS3  POSITION'
    assert axes[-1].get_xlabel() == 'Time since start (s)'
    labels = [[line.get_label() for line in ax.lines] for ax in axes]
    assert labels == [['PMTXA', 'PMTXB'], ['PMTYA', 'PMTYB'], ['SSENCA'], ['SSENCB']]
    assert [ax.get_ylabel() for ax in axes] == ['PMT X (counts)', 'PMT Y (counts)',
                                                'Star selector A', 'Star selector B']
    assert not any(ax.texts for ax in axes)     # no panel is constant
    x, y = axes[2].lines[0].get_data()
    assert np.allclose(x[:3], [0., 0.025, 0.05])
    assert list(y[:3]) == [40., 41., 42.]


def test_constant_panels_are_labeled(tmp_path, figures):
    n = 10
    data = np.zeros((7, n), dtype='int32')
    data[4] = 265633                        # SSENCA constant
    data[5] = np.arange(n)                  # SSENCB varies
    data[2:4] = FILL2                       # PMT Y all bad data
    fits_path = _write_fgs(tmp_path / 'f5br0103m_a1f.fits', data=data)
    fgs_browse(fits_path)
    texts = [[t.get_text() for t in ax.texts] for ax in figures[0].axes]
    assert texts == [['PMTXA = 0 (constant), PMTXB = 0 (constant)'],
                     ['PMTYA: no data, PMTYB: no data'],
                     ['SSENCA = 265633 (constant)'],
                     []]


def test_panel_with_one_constant_group_is_not_labeled(tmp_path, figures):
    data = np.tile(np.arange(10, dtype='int32'), (7, 1))
    data[0] = 0                             # PMTXA constant, PMTXB varies
    fits_path = _write_fgs(tmp_path / 'f5br0104m_a3f.fits', data=data)
    fgs_browse(fits_path)
    assert not figures[0].axes[0].texts


def test_constant_value():
    assert constant_value(np.array([3., 3., np.nan])) == '3'
    assert constant_value(np.array([np.nan, np.nan])) == 'no data'
    assert constant_value(np.array([1314208., 1314208.])) == '1314208'
    assert constant_value(np.array([0.5, 0.5])) == '0.5'
    assert constant_value(np.array([1., 2.])) is None


def test_one_dimensional_data_raises(tmp_path):
    fits_path = tmp_path / 'f5br0105m_a3f.fits'
    fits.PrimaryHDU(np.zeros(10, dtype='int32')).writeto(fits_path)
    with pytest.raises(ValueError, match='not two-dimensional'):
        fgs_browse(fits_path)


def test_missing_time_table_raises(tmp_path):
    fits_path = _write_fgs(tmp_path / 'f5br0106m_a3f.fits', table=False)
    with pytest.raises(ValueError, match='time step'):
        fgs_browse(fits_path)


def test_missing_group_raises(tmp_path):
    gtypes = ('PMTXA', 'PMTXB', 'PMTYA', 'PMTYB', 'SSENCA', 'OTHER', 'FLAGS')
    fits_path = _write_fgs(tmp_path / 'f5br0107m_a3f.fits', gtypes=gtypes)
    with pytest.raises(ValueError, match='lacks groups SSENCB'):
        fgs_browse(fits_path)
    assert not (tmp_path / 'f5br0107m_a3f.png').exists()
