##########################################################################################
# browse/fgs_browse.py
#
# Plots the photomultiplier counts and star selector positions of an FGS science file
# (a1f, a2f, a3f) against time as a PNG browse product.
##########################################################################################

import numpy as np

from astropy.io import fits
from filecache import FCPath
from matplotlib.figure import Figure

from hst_pipeline.browse.browse_utils import save_browse_plot

# The panels of the plot, top to bottom: the y-axis label and the groups plotted, named
# by the GTYPEn keywords of the file. The FLAGS group, a bit field, is not plotted.
FGS_BROWSE_PANELS = (('PMT X (counts)',  ('PMTXA', 'PMTXB')),
                     ('PMT Y (counts)',  ('PMTYA', 'PMTYB')),
                     ('Star selector A', ('SSENCA',)),
                     ('Star selector B', ('SSENCB',)))

# Fill values, used if the header lacks FILL1 (end of array) or FILL2 (bad data).
FGS_DEFAULT_FILL_VALUES = (99999998, 99999999)

# Size of the plots in inches, and their resolution.
FGS_BROWSE_FIGSIZE = (10, 9)
FGS_BROWSE_DPI = 100


def read_fgs_groups(filepath):
    """Read the groups of an FGS science file as time series.

    Input:
        filepath    the local path of the FITS file.

    Returns:    a tuple (header, series): the header of the first HDU, and a dictionary
                keyed by group name (the GTYPEn value, e.g., "PMTXA") whose values are
                tuples (times, values) of float arrays. Times are in seconds from the
                start, from each group's CRPIX1 and CD1_1 in the table of the second HDU;
                fill values are NaN.

    Raises:     ValueError if the first HDU's data is not two-dimensional, or the second
                HDU does not give the time step of every group.
    """

    with fits.open(filepath) as hdulist:
        header = hdulist[0].header
        data = hdulist[0].data
        name = hdulist.filename()

        if data is None or data.ndim != 2:
            shape = None if data is None else data.shape
            raise ValueError(f'{name} data is not two-dimensional: shape {shape}')

        if (len(hdulist) < 2 or hdulist[1].data is None
                or len(hdulist[1].data) != data.shape[0]):
            raise ValueError(f'{name} lacks a table of the time step of each group')
        groups = hdulist[1].data

        fill_values = (header.get('FILL1', FGS_DEFAULT_FILL_VALUES[0]),
                       header.get('FILL2', FGS_DEFAULT_FILL_VALUES[1]))

        series = {}
        for k in range(data.shape[0]):
            group = header.get(f'GTYPE{k+1}', '').strip()
            values = data[k].astype('float64')
            values[np.isin(data[k], fill_values)] = np.nan
            times = ((np.arange(values.size) + 1 - groups['CRPIX1'][k])
                     * groups['CD1_1'][k])
            series[group] = (times, values)

    return header, series


def constant_value(values):
    """Return the value of a series if it is constant, else None.

    Input:
        values      an array, in which NaNs are fill values and ignored.

    Returns:    the value as a string, "no data" if every value is NaN, or None if the
                series takes more than one value.
    """

    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return 'no data'
    if np.all(valid == valid[0]):
        value = float(valid[0])
        return str(int(value)) if value.is_integer() else f'{value:.7g}'
    return None


def fgs_browse(filepath, output_dir=None):
    """Plot an FGS science file against time and save it as a PNG.

    The plot has four panels sharing a time axis: the X photomultiplier counts (PMTs A
    and B), the Y counts, and the positions of star selectors A and B, in encoder
    counts. Fill values are left out, as gaps. A panel whose groups are all constant,
    e.g., in an FGS that took no data, is labeled with their values.

    Input:
        filepath    the path of the FITS file, e.g., ".../f5br0101m_a3f.fits", as a
                    string, Path, or FCPath; it may be remote, in which case it is
                    retrieved into the file cache first.
        output_dir  optional path of the directory to write the PNG in; if None, it is
                    written in the directory of the FITS file. It is created if needed.

    Returns:    the FCPath of the PNG, which has the root name of the FITS file, e.g.,
                ".../f5br0101m_a3f.png".

    Raises:     ValueError if the file's data is not two-dimensional, the time step of
                each group is missing, or a group in FGS_BROWSE_PANELS is not named by a
                GTYPEn keyword.
    """

    fits_path = FCPath(filepath)
    header, series = read_fgs_groups(fits_path.retrieve())

    missing = [group for (_, groups) in FGS_BROWSE_PANELS for group in groups
               if group not in series]
    if missing:
        raise ValueError(f'{fits_path.name} lacks groups {", ".join(missing)}')

    title = fits_path.name
    if 'FGSNO' in header:
        title += f'   FGS{header["FGSNO"]}'
    if header.get('PASTMODE', '').strip():
        title += f'  {header["PASTMODE"].strip()}'

    figure = Figure(figsize=FGS_BROWSE_FIGSIZE, dpi=FGS_BROWSE_DPI)
    all_axes = figure.subplots(len(FGS_BROWSE_PANELS), 1, sharex=True, squeeze=False)
    for axes, (label, groups) in zip(all_axes[:, 0], FGS_BROWSE_PANELS):
        constants = []
        for group in groups:
            axes.plot(*series[group], linewidth=0.5, label=group)
            constants.append(constant_value(series[group][1]))

        if all(value is not None for value in constants):
            text = ', '.join(f'{group}: no data' if value == 'no data'
                             else f'{group} = {value} (constant)'
                             for (group, value) in zip(groups, constants))
            axes.text(0.5, 0.5, text, transform=axes.transAxes,
                      ha='center', va='center',
                      bbox={'facecolor': 'white', 'edgecolor': '0.6'})

        axes.set_ylabel(label)
        axes.ticklabel_format(axis='y', useOffset=False, style='plain')
        axes.grid(True, alpha=0.3)
        if len(groups) > 1:
            axes.legend(loc='upper right', fontsize='small')

    all_axes[0, 0].set_title(title)
    all_axes[-1, 0].set_xlabel('Time since start (s)')
    figure.tight_layout()

    return save_browse_plot(figure, fits_path, output_dir)
