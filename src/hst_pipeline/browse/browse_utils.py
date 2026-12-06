##########################################################################################
# browse/browse_utils.py
#
# Helpers shared by the browse product plotters in this package.
##########################################################################################

from filecache import FCPath

# Format of the plots.
BROWSE_PLOT_EXTENSION = '.png'


def save_browse_plot(figure, fits_path, output_dir=None):
    """Save a matplotlib figure as the PNG browse plot of a FITS file.

    Input:
        figure      the matplotlib Figure to save.
        fits_path   the FCPath of the FITS file plotted; the PNG takes its root name.
        output_dir  optional path of the directory to write the PNG in; if None, it is
                    written in the directory of the FITS file. It is created if needed,
                    and a remote directory is uploaded to.

    Returns:    the FCPath of the PNG, e.g., ".../v0qj0401t_c0f.png".
    """

    out_dir = fits_path.parent if output_dir is None else FCPath(output_dir)
    png_path = out_dir / (fits_path.stem + BROWSE_PLOT_EXTENSION)
    local_png = png_path.get_local_path()
    local_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(local_png, format='png')
    png_path.upload()

    return png_path
