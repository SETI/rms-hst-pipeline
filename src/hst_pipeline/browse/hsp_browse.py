##########################################################################################
# browse/hsp_browse.py
#
# Plots the data of an HSP science file (c0f-c3f, d0f-d3f) against time, binned, as a PNG
# browse product.
##########################################################################################

import math

import numpy as np

from astropy.io import fits
from filecache import FCPath
from matplotlib.figure import Figure

from hst_pipeline.browse.browse_utils import save_browse_plot

# Size of the plots in inches, and their resolution.
HSP_BROWSE_FIGSIZE = (10, 6)
HSP_BROWSE_DPI = 100

# Width of the plotted line, in points.
HSP_LINE_WIDTH = 1.2

# The most points plotted. A longer series is binned, each bin holding the same number of
# consecutive samples, so that there are at most this many; at HSP_BROWSE_DPI it is
# about one point per pixel across the plot.
HSP_MAX_POINTS = 1000

# The units, in upper case, of raw data accumulated over each sample, such as the photon
# counts of the d0f-d3f files. Binned, they are summed and divided by the bin's duration,
# so they are plotted as a rate; any other unit, such as the counts/s of the c0f-c3f
# files, is averaged.
HSP_ACCUMULATED_UNITS = {'COUNTS', 'CT', 'DN'}

# The unit names that BUNIT abbreviates, keyed by the abbreviation in upper case. A name
# in the numerator is used as is; one in the denominator is renamed by HSP_DIVISOR_UNITS,
# which makes it singular, or for seconds, "s".
HSP_UNIT_NAMES = {
    'ARCSEC': 'arcsec',
    'COUNTS': 'counts',
    'CT'    : 'counts',
    'DN'    : 'DN',
    'S'     : 'seconds',
    'SEC'   : 'seconds',
}
HSP_DIVISOR_UNITS = {
    'counts' : 'count',
    'seconds': 's',
}


def unit_label(bunit):
    """Spell out a FITS BUNIT value in lower case, with exponents.

    Each factor of the unit is named by HSP_UNIT_NAMES, e.g., "CT" as "counts", and
    each divisor follows a slash, renamed by HSP_DIVISOR_UNITS, e.g., "S" as "s". An
    exponent other than one is written as a superscript in matplotlib mathtext. An
    abbreviation not in HSP_UNIT_NAMES is kept, in lower case.

    Input:
        bunit       the unit, e.g., "CT/S/ARCSEC**2" or "DN".

    Returns:    the label, e.g., "counts/s/arcsec$^{2}$" or "DN".
    """

    factors = []
    for k, factor in enumerate(bunit.strip().split('/')):
        name, _, power = factor.strip().partition('**')
        if not power:
            name, _, power = name.partition('^')
        exponent = int(power) if power else 1

        name = name.strip()
        name = HSP_UNIT_NAMES.get(name.upper(), name.lower())
        if k > 0:
            name = HSP_DIVISOR_UNITS.get(name, name)

        factors.append(name if exponent == 1 else f'{name}$^{{{exponent}}}$')

    return '/'.join(factors)


def sample_times(header, count):
    """Return the time of each sample of an HSP science file, from the start.

    The time axis is the file's first WCS axis when CTYPE1 is "TIME": sample k (from 0)
    is at (k + 1 - CRPIX1) * CD1_1 seconds. Otherwise, if SAMPTIME is given, the samples
    are SAMPTIME seconds apart, starting at zero.

    Inputs:
        header      the header of the file's first HDU.
        count       the number of samples.

    Returns:    a tuple (times, step): a float array of the times in seconds and the
                sample interval in seconds; (None, None) if the header gives neither.
    """

    if str(header.get('CTYPE1', '')).strip().upper() == 'TIME':
        step = float(header.get('CD1_1', 0) or 0)
        if step > 0:
            crpix = float(header.get('CRPIX1', 1))
            return ((np.arange(count) + 1 - crpix) * step, step)

    step = float(header.get('SAMPTIME', 0) or 0)
    if step > 0:
        return (np.arange(count) * step, step)

    return (None, None)


def is_accumulated_unit(bunit):
    """True if a BUNIT is that of data accumulated over each sample, e.g., "COUNTS" or
    "DN", rather than a rate such as "CT/S".

    Input:
        bunit       the unit, e.g., "COUNTS".

    Returns:    True if the unit, ignoring case and blanks, is in HSP_ACCUMULATED_UNITS.
    """

    return bunit.strip().upper() in HSP_ACCUMULATED_UNITS


def bin_series(values, bin_size):
    """Group a series into bins of consecutive samples, ignoring NaNs.

    Inputs:
        values      a float array.
        bin_size    the number of samples in each bin; the last bin holds the rest.

    Returns:    a tuple (sums, counts) of arrays, one value per bin: the sum of the
                finite values in the bin, and how many there are.
    """

    nbins = math.ceil(values.size / bin_size)
    padded = np.full(nbins * bin_size, np.nan)
    padded[:values.size] = values
    padded = padded.reshape(nbins, bin_size)
    finite = np.isfinite(padded)
    return (np.where(finite, padded, 0.).sum(axis=1), finite.sum(axis=1))


def hsp_browse(filepath, output_dir=None):
    """Plot the data of an HSP science file against time and save it as a PNG.

    Times are in seconds from the start, from the header (see sample_times()); a file
    whose header gives no sample interval is plotted against sample index. A series
    longer than HSP_MAX_POINTS is binned (see bin_series()), with the bin size in the
    title, and each point is plotted at the mean time of its bin. Raw data accumulated
    over each sample, in counts or DN (see is_accumulated_unit()), are summed in each bin
    and divided by its duration, so they are plotted as a rate, e.g., in counts/s, even
    when they are not binned; other data, such as calibrated count rates, are averaged.
    The y-axis is labeled with the unit in BUNIT, spelled out by unit_label(). Bins
    without finite values are left out, as gaps.

    Input:
        filepath    the path of the FITS file, e.g., ".../v0qj0401t_c0f.fits", as a
                    string, Path, or FCPath; it may be remote, in which case it is
                    retrieved into the file cache first.
        output_dir  optional path of the directory to write the PNG in; if None, it is
                    written in the directory of the FITS file. It is created if needed.

    Returns:    the FCPath of the PNG, which has the root name of the FITS file, e.g.,
                ".../v0qj0401t_c0f.png".

    Raises:     ValueError if the first HDU holds no data or its data is not
                one-dimensional.
    """

    fits_path = FCPath(filepath)
    local_fits = fits_path.retrieve()

    with fits.open(local_fits) as hdulist:
        header = hdulist[0].header
        data = hdulist[0].data

        if data is None:
            raise ValueError(f'{fits_path.name} has no data in its first HDU')
        if data.ndim != 1:
            raise ValueError(f'{fits_path.name} data is not one-dimensional: '
                             f'shape {data.shape}')
        values = data.astype('float64')
        bunit = header.get('BUNIT', '').strip()
        (times, step) = sample_times(header, values.size)

    bin_size = max(1, math.ceil(values.size / HSP_MAX_POINTS))
    (sums, counts) = bin_series(values, bin_size)
    with np.errstate(invalid='ignore', divide='ignore'):
        if step is not None and is_accumulated_unit(bunit):
            y = sums / (counts * step)
            ylabel = f'Rate ({unit_label(bunit + "/S")})'
        else:
            y = sums / counts
            ylabel = f'Value ({unit_label(bunit)})' if bunit else 'Value'
    y[counts == 0] = np.nan

    if times is None:
        positions = np.arange(values.size, dtype='float64')
        xlabel = 'Index'
    else:
        positions = times
        xlabel = 'Time since start (s)'
    (position_sums, _) = bin_series(positions, bin_size)
    sizes = np.minimum(bin_size, values.size - np.arange(y.size) * bin_size)
    x = position_sums / sizes       # the middle of each bin
    xlim = (positions[0], max(positions[-1], positions[0] + (step or 1)))

    title = fits_path.name
    if bin_size > 1:
        title += f'   ({bin_size}-sample bins'
        title += f', {bin_size * step:.4g} s)' if step is not None else ')'

    figure = Figure(figsize=HSP_BROWSE_FIGSIZE, dpi=HSP_BROWSE_DPI)
    axes = figure.add_subplot()
    axes.plot(x, y, linewidth=HSP_LINE_WIDTH)
    axes.set_xlim(*xlim)
    axes.set_title(title)
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.grid(True, alpha=0.3)
    figure.tight_layout()

    return save_browse_plot(figure, fits_path, output_dir)
