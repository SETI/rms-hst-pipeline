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
                                            HSP_MAX_POINTS,
                                            bin_series,
                                            hsp_browse,
                                            is_accumulated_unit,
                                            sample_times,
                                            unit_label)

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


def test_bin_series_ignores_nans_and_keeps_partial_bin():
    values = np.array([1., 2., np.nan, 4., np.nan, np.nan, 7.])
    (sums, counts) = bin_series(values, 3)
    assert list(sums) == [3., 4., 7.]
    assert list(counts) == [2, 1, 1]
    (sums, counts) = bin_series(values[:2], 5)
    assert list(sums) == [3.] and list(counts) == [2]


def test_raw_counts_are_binned_into_a_rate_against_time(tmp_path, figures):
    # 2500 samples of 1 count each, 0.05 s apart: binned 3 to a bin (834 bins, the last
    # holding one sample), each a rate of 20 counts/s, plotted at the middle of its bin.
    count = 2500
    fits_path = _write_fits(tmp_path / 'v0qj0401t_d1f.fits',
                            np.ones(count, dtype='float32'), bunit='COUNTS', step=0.05)
    hsp_browse(fits_path)

    axes = figures[0].axes[0]
    bin_size = -(-count // HSP_MAX_POINTS)
    assert bin_size == 3
    assert axes.get_title() == 'v0qj0401t_d1f.fits   (3-sample bins, 0.15 s)'
    assert axes.get_xlabel() == 'Time since start (s)'
    assert axes.get_ylabel() == 'Rate (counts/s)'
    x, y = axes.lines[0].get_data()
    assert len(x) == 834
    assert np.allclose(y, 20.)
    assert np.allclose(x[:2], [0.05, 0.2])
    assert np.isclose(x[-1], 2499 * 0.05)
    assert axes.get_xlim() == pytest.approx((0., 2499 * 0.05))


def test_unbinned_raw_counts_are_still_a_rate(tmp_path, figures):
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


def test_rates_are_averaged_and_empty_bins_are_gaps(tmp_path, figures):
    # 2000 samples binned 2 to a bin; the rate is averaged, not converted again, and a
    # bin of fill values (NaN) is a gap.
    values = np.repeat(np.arange(1000, dtype='float32'), 2)
    values[10:12] = np.nan
    values[13] = np.nan
    fits_path = _write_fits(tmp_path / 'v0qj0401t_c1f.fits', values,
                            bunit='CT/S/ARCSEC**2', step=0.01)
    hsp_browse(fits_path)
    axes = figures[0].axes[0]
    assert axes.get_title() == 'v0qj0401t_c1f.fits   (2-sample bins, 0.02 s)'
    assert axes.get_ylabel() == 'Value (counts/s/arcsec$^{2}$)'
    x, y = axes.lines[0].get_data()
    assert len(y) == 1000
    assert np.isnan(y[5])
    assert y[6] == 6.
    assert np.allclose(np.delete(y, 5), np.delete(np.arange(1000.), 5))


def test_long_series_without_times_is_binned_against_index(tmp_path, figures):
    fits_path = _write_fits(tmp_path / 'v0qj0401t_c2f.fits',
                            np.arange(1500, dtype='float32'), bunit='COUNTS')
    hsp_browse(fits_path)
    axes = figures[0].axes[0]
    # Without a sample interval, counts cannot become a rate; they are averaged
    assert axes.get_title() == 'v0qj0401t_c2f.fits   (2-sample bins)'
    assert axes.get_xlabel() == 'Index'
    assert axes.get_ylabel() == 'Value (counts)'
    x, y = axes.lines[0].get_data()
    assert np.allclose(x[:2], [0.5, 2.5])
    assert np.allclose(y[:2], [0.5, 2.5])
