##########################################################################################
# browse/hsp_browse.py
#
# Plots the data of an HSP science file (c0f-c3f, d0f-d3f) as a PNG browse product.
##########################################################################################

from astropy.io import fits
from filecache import FCPath
from matplotlib.figure import Figure

from hst_pipeline.browse.browse_utils import save_browse_plot

# Size of the plots in inches, and their resolution.
HSP_BROWSE_FIGSIZE = (10, 6)
HSP_BROWSE_DPI = 100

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


def hsp_browse(filepath, output_dir=None):
    """Plot the data of an HSP science file as value vs. index and save it as a PNG.

    The y-axis is labeled with the unit in BUNIT, spelled out by unit_label().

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

    figure = Figure(figsize=HSP_BROWSE_FIGSIZE, dpi=HSP_BROWSE_DPI)
    axes = figure.add_subplot()
    axes.plot(values, linewidth=0.5)
    axes.set_xlim(0, max(len(values) - 1, 1))
    axes.set_title(fits_path.name)
    axes.set_xlabel('Index')
    axes.set_ylabel(f'Value ({unit_label(bunit)})' if bunit else 'Value')
    axes.grid(True, alpha=0.3)
    figure.tight_layout()

    return save_browse_plot(figure, fits_path, output_dir)
