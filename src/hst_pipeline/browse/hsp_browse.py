##########################################################################################
# browse/hsp_browse.py
#
# Plots the data of an HSP science file (c0f-c3f, d0f-d3f) against time, sample by
# sample, as a PNG browse product.
##########################################################################################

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

# The smallest range of the y-axis, as a fraction of the largest absolute value plotted.
# A series that hardly varies, such as the c2f of v1jy0103t (program 05079), which is
# -1114.181 counts/s but for float32 rounding, is drawn as the flat line it is, rather
# than with its rounding magnified into spikes.
HSP_MIN_RELATIVE_RANGE = 1.e-3

# The units, in upper case, of raw data accumulated over each sample, such as the photon
# counts of the d0f-d3f files. They are divided by the sample interval, so they are
# plotted as a rate; any other unit, such as the counts/s of the c0f-c3f files, is
# plotted as is.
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


def y_limits(values):
    """The limits of the y-axis for a series, at least HSP_MIN_RELATIVE_RANGE wide.

    Input:
        values      a float array, which may hold NaNs.

    Returns:    a tuple (low, high) centered on the series' range, if that range is
                narrower than HSP_MIN_RELATIVE_RANGE times the largest absolute value;
                otherwise None, leaving the limits to matplotlib.
    """

    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None

    (low, high) = (float(finite.min()), float(finite.max()))
    span = HSP_MIN_RELATIVE_RANGE * max(abs(low), abs(high))
    if span == 0. or high - low >= span:
        return None

    middle = (low + high) / 2.
    return (middle - span / 2., middle + span / 2.)


def hsp_browse(filepath, output_dir=None):
    """Plot the data of an HSP science file against time and save it as a PNG.

    Times are in seconds from the start, from the header (see sample_times()); a file
    whose header gives no sample interval is plotted against sample index. Every sample
    is plotted, none averaged. Raw data accumulated over each sample, in counts or DN
    (see is_accumulated_unit()), are divided by the sample interval, so they are plotted
    as a rate, e.g., in counts/s; other data, such as calibrated count rates, are
    plotted as they are. The y-axis is labeled with the unit in BUNIT, spelled out by
    unit_label(), and its values are written in full, never as an offset; it is at
    least as wide as y_limits() gives. Samples that are not finite are left out, as
    gaps.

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

    if step is not None and is_accumulated_unit(bunit):
        y = values / step
        ylabel = f'Rate ({unit_label(bunit + "/S")})'
    else:
        y = values
        ylabel = f'Value ({unit_label(bunit)})' if bunit else 'Value'

    if times is None:
        x = np.arange(values.size, dtype='float64')
        xlabel = 'Index'
    else:
        x = times
        xlabel = 'Time since start (s)'
    xlim = (x[0], max(x[-1], x[0] + (step or 1)))

    figure = Figure(figsize=HSP_BROWSE_FIGSIZE, dpi=HSP_BROWSE_DPI)
    axes = figure.add_subplot()
    axes.plot(x, y, linewidth=HSP_LINE_WIDTH)
    axes.set_xlim(*xlim)
    ylim = y_limits(y)
    if ylim is not None:
        axes.set_ylim(*ylim)
    axes.ticklabel_format(axis='y', useOffset=False)
    axes.set_title(fits_path.name)
    axes.set_xlabel(xlabel)
    axes.set_ylabel(ylabel)
    axes.grid(True, alpha=0.3)
    figure.tight_layout()

    return save_browse_plot(figure, fits_path, output_dir)
