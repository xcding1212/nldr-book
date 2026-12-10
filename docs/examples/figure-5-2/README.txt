Figure 5.2: Local tangent approximation and manifold distance

This folder contains the approved conceptual illustration, not simulation
data or an algorithm that reconstructs its geometry. The original PNG is
artwork/figure_5_2_source.png. PROMPT.txt records the image-generation brief;
DATA_SOURCE.txt and artwork/asset_manifest.json record provenance.

figure_5_2.py and figure_5_2.ipynb are small offline display/export helpers.
They do not simulate points, fit a manifold, redraw the illustration, call
an AI service, or use an API key. Exact reproduction uses the saved image.
Re-running its generation prompt would not guarantee an identical image.

Install dependencies with Python 3.12:
  python -m pip install -r requirements.txt

Export the original screen image and an RGB PDF:
  python figure_5_2.py --rgb --output-dir outputs

Export a CMYK PDF for print preparation:
  python figure_5_2.py --cmyk --output-dir outputs

The exported PNG is a byte-identical copy of the approved source. The PDF
embeds the raster losslessly, in RGB or CMYK. CMYK uses Pillow and ReportLab;
Ghostscript is not required. No press-specific ICC profile is supplied.

The image is 1774 by 887 pixels, not vector artwork. At the nominal 300 ppi
export size its page is approximately 5.91 by 2.96 inches. Placing it at a
different size changes effective resolution. No upsampling is used, and
assigning a larger DPI value would not create additional source detail.

When inside the publisher project, artwork defaults to bookpub/figures.
Elsewhere it defaults to outputs/ beside the script. --output-dir overrides
this location. Export metadata defaults to outputs/export_manifest.json
beside the script; --metadata-dir overrides its destination.

The author notebook defaults to CMYK. The public notebook uses RGB and
local outputs/. The approved source and generation prompt are not edited.
No LaTeX, Word document, or website is changed by running these helpers.
Software licensing and publication permissions are not specified here.
