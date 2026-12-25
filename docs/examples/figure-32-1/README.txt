Figure 32.1: What does a sequence representation retain?
The highlighted residues exchange positions. Four of the five overlapping triplets change. The final row illustrates averaging contextual vectors.

Extract the entire archive. From this directory, use Python 3.12 with the
packages in requirements.txt. Execute figure_32_1.ipynb or run:
    python figure_32_1.py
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
