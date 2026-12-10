"""Display or export the approved Figure 5.2 schematic; no simulation is run."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

from PIL import Image
import PIL
import reportlab
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

HERE = Path(__file__).resolve().parent
PUBLISHER_DIR = next((parent for parent in HERE.parents
                      if (parent / "main.tex").is_file() and (parent / "figures").is_dir()), None)
FIGURE_DIR = PUBLISHER_DIR / "figures" if PUBLISHER_DIR else HERE / "outputs"
SOURCE_IMAGE = HERE / "artwork/figure_5_2_source.png"
SOURCE_SHA256 = "89d98a3e1846dba63cf370fcd8819ea1eb58654fa497c4fcc5ec6810c4e1f2f5"
NATIVE_SIZE = (1774, 887)
NOMINAL_DPI = 300


def verify_source(path=None):
    """Verify the approved original, without regenerating or redrawing it."""
    source = SOURCE_IMAGE if path is None else Path(path)
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("The source image does not match the approved schematic.")
    with Image.open(source) as image:
        if image.size != NATIVE_SIZE or image.mode != "RGB" or image.format != "PNG":
            raise ValueError("Unexpected source image format, mode, or native dimensions.")
    return source


def main(output_dir=None, *, cmyk=True, metadata_dir=None):
    """Copy the original PNG and export a losslessly embedded raster PDF."""
    source = verify_source()
    directory = FIGURE_DIR if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "manifold_local_global_geometry.pdf"
    page_size = tuple(value * 72.0 / NOMINAL_DPI for value in NATIVE_SIZE)
    with Image.open(source) as image:
        raster = image.convert("CMYK" if cmyk else "RGB")
        document = canvas.Canvas(str(output), pagesize=page_size, pageCompression=1,
                                 invariant=1, pdfVersion=(1, 3))
        document.setTitle("Figure 5.2: Local tangent approximation and manifold distance")
        document.setAuthor("Xiucai Ding")
        document.setSubject("Approved conceptual schematic; not a numerical simulation.")
        document.drawImage(ImageReader(raster), 0, 0, width=page_size[0], height=page_size[1])
        document.showPage()
        document.save()
    preview = output.with_suffix(".png")
    shutil.copyfile(source, preview)
    metadata = HERE / "outputs" if metadata_dir is None else Path(metadata_dir)
    metadata.mkdir(parents=True, exist_ok=True)
    record = {
        "figure": "5.2", "asset_type": "conceptual_schematic", "simulated_data": False,
        "operation": "Copy/export the approved stored image, not AI regeneration or geometry simulation.",
        "source_sha256": SOURCE_SHA256, "native_size_pixels": list(NATIVE_SIZE),
        "nominal_export_ppi": NOMINAL_DPI,
        "page_size_inches": [value / NOMINAL_DPI for value in NATIVE_SIZE],
        "pdf_color_space": "DeviceCMYK" if cmyk else "DeviceRGB",
        "color_conversion": "Pillow RGB-to-CMYK conversion without a press-specific ICC profile." if cmyk else "Original RGB artwork.",
        "pdf_image_embedding": "Lossless Flate compression of the original-size raster; no vector reconstruction or upsampling.",
        "resolution_note": "1774 by 887 source pixels. A DPI setting does not add detail; effective print resolution depends on placed size.",
        "png_sha256": sha256(preview.read_bytes()).hexdigest(),
        "pdf_sha256": sha256(output.read_bytes()).hexdigest(),
        "software": {"Pillow": PIL.__version__, "reportlab": reportlab.Version},
    }
    (metadata / "export_manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--metadata-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rgb", dest="cmyk", action="store_false")
    mode.add_argument("--cmyk", dest="cmyk", action="store_true")
    parser.set_defaults(cmyk=True)
    args = parser.parse_args()
    main(args.output_dir, cmyk=args.cmyk, metadata_dir=args.metadata_dir)
