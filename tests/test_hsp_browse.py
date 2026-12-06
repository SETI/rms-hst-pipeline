##########################################################################################
# tests/test_hsp_browse.py
#
# Tests of browse/hsp_browse.py, on small synthetic HSP science files.
##########################################################################################

import numpy as np
import pytest
from astropy.io import fits
from matplotlib.figure import Figure

from hst_pipeline.browse import hsp_browse as hsp_browse_module
from hst_pipeline.browse.hsp_browse import hsp_browse, unit_label

PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def _write_fits(path, data, bunit='CT/S'):
    hdu = fits.PrimaryHDU(data)
    if bunit:
        hdu.header['BUNIT'] = bunit
    hdu.writeto(path)
    return path


def test_writes_png_beside_fits_file(tmp_path):
    fits_path = _write_fits(tmp_path / 'v0qj0401t_c0f.fits',
                            np.arange(100, dtype='float32'))
    png_path = hsp_browse(str(fits_path))
    assert str(png_path) == str(tmp_path / 'v0qj0401t_c0f.png')
    assert (tmp_path / 'v0qj0401t_c0f.png').read_bytes()[:8] == PNG_SIGNATURE


def test_writes_png_in_output_dir(tmp_path):
    fits_path = _write_fits(tmp_path / 'v0qj0601t_d2f.fits',
                            np.ones(50, dtype='float32'), bunit='DN')
    out_dir = tmp_path / 'browse' / 'nested'
    png_path = hsp_browse(fits_path, out_dir)
    assert str(png_path) == str(out_dir / 'v0qj0601t_d2f.png')
    assert (out_dir / 'v0qj0601t_d2f.png').read_bytes()[:8] == PNG_SIGNATURE
    assert not (tmp_path / 'v0qj0601t_d2f.png').exists()


def test_plot_title_and_labels(tmp_path, monkeypatch):
    figures = []

    class RecordingFigure(Figure):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            figures.append(self)

    monkeypatch.setattr(hsp_browse_module, 'Figure', RecordingFigure)
    data = np.array([3., 1., 4., 1., 5.], dtype='float32')
    fits_path = _write_fits(tmp_path / 'v0qj0401t_d3f.fits', data, bunit='DN')
    hsp_browse(fits_path)

    axes = figures[0].axes[0]
    assert axes.get_title() == 'v0qj0401t_d3f.fits'
    assert axes.get_xlabel() == 'Index'
    assert axes.get_ylabel() == 'Value (DN)'
    x, y = axes.lines[0].get_data()
    assert list(x) == [0, 1, 2, 3, 4]
    assert list(y) == list(data)


def test_ylabel_without_bunit(tmp_path, monkeypatch):
    figures = []

    class RecordingFigure(Figure):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            figures.append(self)

    monkeypatch.setattr(hsp_browse_module, 'Figure', RecordingFigure)
    fits_path = _write_fits(tmp_path / 'v0qj0401t_c1f.fits',
                            np.zeros(10, dtype='float32'), bunit=None)
    hsp_browse(fits_path)
    assert figures[0].axes[0].get_ylabel() == 'Value'


def test_no_data_raises(tmp_path):
    fits_path = tmp_path / 'v0qj0401t_c2f.fits'
    fits.PrimaryHDU().writeto(fits_path)
    with pytest.raises(ValueError, match='no data'):
        hsp_browse(fits_path)


def test_two_dimensional_data_raises(tmp_path):
    fits_path = _write_fits(tmp_path / 'v0qj0401t_c3f.fits',
                            np.zeros((4, 5), dtype='float32'))
    with pytest.raises(ValueError, match='not one-dimensional'):
        hsp_browse(fits_path)
    assert not (tmp_path / 'v0qj0401t_c3f.png').exists()


@pytest.mark.parametrize('bunit,label', [
    ('CT/S',           'counts/s'),
    ('CT/S/ARCSEC**2', 'counts/s/arcsec$^{2}$'),
    ('COUNTS',         'counts'),
    ('DN',             'DN'),
    ('DN/SEC',         'DN/s'),
    ('ARCSEC^2',       'arcsec$^{2}$'),
    (' ct / s ',       'counts/s'),
    ('ERG/CM**2',      'erg/cm$^{2}$'),
])
def test_unit_label(bunit, label):
    assert unit_label(bunit) == label
