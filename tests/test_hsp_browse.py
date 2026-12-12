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
from hst_pipeline.browse.hsp_browse import (HSP_LINE_WIDTH,
                                            HSP_MIN_RELATIVE_RANGE,
                                            hsp_browse,
                                            is_accumulated_unit,
                                            sample_times,
                                            unit_label,
                                            y_limits)

PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def _write_fits(path, data, bunit='CT/S', step=None, crpix=1.):
    """Write a synthetic HSP file; with step, its first axis is TIME, step s apart."""
    hdu = fits.PrimaryHDU(data)
    if bunit:
        hdu.header['BUNIT'] = bunit
    if step is not None:
        hdu.header['CTYPE1'] = 'TIME'
        hdu.header['CRPIX1'] = crpix
        hdu.header['CD1_1'] = step
        hdu.header['SAMPTIME'] = step
    hdu.writeto(path)
    return path


@pytest.fixture
def figures(monkeypatch):
    """Record the Figures that hsp_browse makes."""
    made = []

    class RecordingFigure(Figure):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(hsp_browse_module, 'Figure', RecordingFigure)
    return made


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


def test_plot_title_and_labels(tmp_path, figures):
    data = np.array([3., 1., 4., 1., 5.], dtype='float32')
    fits_path = _write_fits(tmp_path / 'v0qj0401t_d3f.fits', data, bunit='DN')
    hsp_browse(fits_path)

    axes = figures[0].axes[0]
    assert axes.get_title() == 'v0qj0401t_d3f.fits'
    assert axes.get_xlabel() == 'Index'
    assert axes.get_ylabel() == 'Value (DN)'
    assert axes.lines[0].get_linewidth() == HSP_LINE_WIDTH == 1.2
    x, y = axes.lines[0].get_data()
    assert list(x) == [0, 1, 2, 3, 4]
    assert list(y) == list(data)


def test_ylabel_without_bunit(tmp_path, figures):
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


def test_sample_times_from_time_axis():
    header = fits.Header({'CTYPE1': 'TIME', 'CRPIX1': 1., 'CD1_1': 0.05,
                          'SAMPTIME': 0.1})
    (times, step) = sample_times(header, 4)
    assert step == 0.05
    assert np.allclose(times, [0., 0.05, 0.1, 0.15])

    header['CRPIX1'] = 3.
    assert np.allclose(sample_times(header, 4)[0], [-0.1, -0.05, 0., 0.05])


def test_sample_times_from_samptime_or_none():
    (times, step) = sample_times(fits.Header({'SAMPTIME': 0.01}), 3)
    assert step == 0.01
    assert np.allclose(times, [0., 0.01, 0.02])
    # A first axis that is not time, or a zero step, is not used
    header = fits.Header({'CTYPE1': 'RA---TAN', 'CD1_1': 0.5})
    assert sample_times(header, 3) == (None, None)
    assert sample_times(fits.Header({'CTYPE1': 'TIME', 'CD1_1': 0.}), 3) == (None, None)


@pytest.mark.parametrize('bunit,accumulated', [
    ('COUNTS', True), ('DN', True), (' ct ', True),
    ('CT/S', False), ('CT/S/ARCSEC**2', False), ('', False),
])
def test_is_accumulated_unit(bunit, accumulated):
    assert is_accumulated_unit(bunit) is accumulated


def test_y_limits_widen_only_a_nearly_constant_series():
    # -1114.181 but for float32 rounding (v1jy0103t_c2f): widened about its middle
    values = np.array([-1114.18103, -1114.18096, np.nan])
    (low, high) = y_limits(values)
    assert high - low == pytest.approx(HSP_MIN_RELATIVE_RANGE * 1114.18103)
    assert (low + high) / 2 == pytest.approx(-1114.180995)
    # A series that varies enough, all zeros, or all NaNs: left to matplotlib
    assert y_limits(np.array([1., 2.])) is None
    assert y_limits(np.zeros(3)) is None
    assert y_limits(np.full(3, np.nan)) is None


def test_every_raw_count_is_plotted_as_a_rate_against_time(tmp_path, figures):
    # 2500 samples of 1 count each, 0.05 s apart: each a rate of 20 counts/s, none
    # averaged, at its own time
    count = 2500
    fits_path = _write_fits(tmp_path / 'v0qj0401t_d1f.fits',
                            np.ones(count, dtype='float32'), bunit='COUNTS', step=0.05)
    hsp_browse(fits_path)

    axes = figures[0].axes[0]
    assert axes.get_title() == 'v0qj0401t_d1f.fits'
    assert axes.get_xlabel() == 'Time since start (s)'
    assert axes.get_ylabel() == 'Rate (counts/s)'
    x, y = axes.lines[0].get_data()
    assert len(x) == count
    assert np.allclose(y, 20.)
    assert np.allclose(x, np.arange(count) * 0.05)
    assert axes.get_xlim() == pytest.approx((0., 2499 * 0.05))


def test_short_raw_counts_are_a_rate(tmp_path, figures):
    fits_path = _write_fits(tmp_path / 'v0qj0401t_d2f.fits',
                            np.array([1., 2., 3.], dtype='float32'), bunit='DN',
                            step=0.5)
    hsp_browse(fits_path)
    axes = figures[0].axes[0]
    assert axes.get_title() == 'v0qj0401t_d2f.fits'
    assert axes.get_ylabel() == 'Rate (DN/s)'
    x, y = axes.lines[0].get_data()
    assert list(x) == [0., 0.5, 1.]
    assert list(y) == [2., 4., 6.]


def test_rates_are_plotted_as_they_are_and_nans_are_gaps(tmp_path, figures):
    values = np.arange(2000, dtype='float32')
    values[10:12] = np.nan
    fits_path = _write_fits(tmp_path / 'v0qj0401t_c1f.fits', values,
                            bunit='CT/S/ARCSEC**2', step=0.01)
    hsp_browse(fits_path)
    axes = figures[0].axes[0]
    assert axes.get_title() == 'v0qj0401t_c1f.fits'
    assert axes.get_ylabel() == 'Value (counts/s/arcsec$^{2}$)'
    x, y = axes.lines[0].get_data()
    assert len(y) == 2000
    assert np.isnan(y[10]) and np.isnan(y[11])
    assert np.allclose(np.delete(y, [10, 11]), np.delete(np.arange(2000.), [10, 11]))


def test_series_without_times_is_plotted_against_index(tmp_path, figures):
    fits_path = _write_fits(tmp_path / 'v0qj0401t_c2f.fits',
                            np.arange(1500, dtype='float32'), bunit='COUNTS')
    hsp_browse(fits_path)
    axes = figures[0].axes[0]
    # Without a sample interval, counts cannot become a rate
    assert axes.get_xlabel() == 'Index'
    assert axes.get_ylabel() == 'Value (counts)'
    x, y = axes.lines[0].get_data()
    assert np.allclose(x[:2], [0., 1.])
    assert np.allclose(y[:2], [0., 1.])


def test_nearly_constant_series_is_flat_without_an_offset(tmp_path, figures):
    values = np.full(24000, -1114.181, dtype='float32')
    values[100] = -1114.1794
    fits_path = _write_fits(tmp_path / 'v1jy0103t_c2f.fits', values, step=0.1)
    hsp_browse(fits_path)
    axes = figures[0].axes[0]
    (low, high) = axes.get_ylim()
    assert high - low == pytest.approx(HSP_MIN_RELATIVE_RANGE * 1114.181, rel=1e-3)
    assert axes.yaxis.get_major_formatter().get_useOffset() is False
