Figure 32.2: Family labels and sequence length
Each column shows one set of held-out coordinates. Marker shapes indicate family in both rows. The lower row changes only the color scale.

Extract the entire archive. From this directory, use Python 3.12 with the
packages in requirements.txt. Execute figure_32_2.ipynb or run:
    python figure_32_2.py
The outputs directory receives an RGB PNG and a PDF. To convert the PDF
to CMYK, install Ghostscript and pass --cmyk. No network access is needed
to draw the figure. The notebook contains the executed output.

This is an offline redraw of archived results, not a training or prediction
package. Table 32.1 describes the fixed splits. Table 32.2 gives the four
held-out scores to three decimal places. overlap_counts.csv gives query
counts by list overlap; its columns run from zero to ten shared neighbors.
The two maps use saved plotting layers with no identifiers. The GB1 color
layer contains rendered colors, not a table of assay records.
See DATA_SOURCE.txt and FLIP_LICENSE.txt for attribution.
