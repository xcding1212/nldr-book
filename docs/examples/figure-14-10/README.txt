Figure 14.10 | PBMC gene expression and five maps

Unzip the example, open its directory and use Python 3.12:
  python -m pip install -r requirements.txt
  python figure_14_10.py --rgb --output-dir outputs

Or run figure_14_10.ipynb in this folder. The supplied coordinates
and derived measurements reproduce the reviewed panels without a download.
To repeat the fits from the 30 principal components:
  python figure_14_10.py --recompute --rgb --output-dir outputs/refit

To start from the original count data, extract the 10x filtered archive
linked in DATA_SOURCE.txt and point --counts-dir to the hg19 directory
containing matrix.mtx and genes.tsv:
  python figure_14_10.py --counts-dir PATH_TO_HG19 --output-dir outputs/from_counts

Refits may differ numerically across platforms. Magnified views use windows
specified in the reviewed coordinates. If a window contains no points after
a refit, the full map is shown alone. Each full map uses all 1,200 cells.
The square locates a region; its minimum size for visibility is not the
size of the magnified window. See the JSON for exact centers and widths.
The numbers above and below each detail are magnification and cell count.

PNG and PDF files are written to the selected folder. A data/ subfolder
contains coordinates, score summaries, counts and zoom specifications.
Install Ghostscript on PATH or set GHOSTSCRIPT_BIN for --cmyk in place of
--rgb. The PNG remains RGB in both modes.
