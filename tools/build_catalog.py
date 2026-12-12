"""Generate the compact chapter catalog and individual figure pages."""

import argparse
from collections import defaultdict
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

from version_assets import asset_version

DOCS = Path(__file__).resolve().parents[1] / "docs"
START = "<!-- FIGURE_CATALOG_START -->"
END = "<!-- FIGURE_CATALOG_END -->"


def validate_figures(figures, directory=DOCS):
    slugs, numbers = set(), set()
    chapters = {}
    for figure in figures:
        slug = figure["slug"]
        if not re.fullmatch(r"figure-[a-z0-9]+-\d+", slug) or slug in slugs:
            raise ValueError("Invalid or duplicate figure slug: " + slug)
        if figure["number"] in numbers:
            raise ValueError("Duplicate figure number: " + figure["number"])
        if not isinstance(figure["chapter"], int) or figure["chapter"] < 1:
            raise ValueError("Chapter numbers must be positive integers")
        if not re.fullmatch(r"[A-Za-z_]\w*", figure["stem"]):
            raise ValueError("Invalid script filename")
        resources = [figure["image"], f"downloads/{slug}.zip", f"examples/{slug}/{figure['stem']}.py"]
        resources.extend(link["path"] for link in figure.get("resource_links", []))
        for name in resources:
            target = (directory / name).resolve()
            if not target.is_relative_to(directory.resolve()) or not target.is_file():
                raise ValueError("Missing or unsafe resource: " + name)
        for link in figure["data_links"]:
            if urlsplit(link["url"]).scheme != "https":
                raise ValueError("Data-source links must use HTTPS")
        chapter = figure["chapter"]
        if chapter in chapters and chapters[chapter] != figure["chapter_title"]:
            raise ValueError("Inconsistent chapter title")
        chapters[chapter] = figure["chapter_title"]
        slugs.add(slug)
        numbers.add(figure["number"])


def load_figures(directory=DOCS):
    figures = json.loads((directory / "data/figures.json").read_text(encoding="utf-8"))["figures"]
    validate_figures(figures, directory)
    return sorted(figures, key=lambda item: (item["chapter"], int(item["number"].split(".")[-1])))


def render_catalog(figures):
    groups = defaultdict(list)
    for figure in figures:
        groups[figure["chapter"]].append(figure)
    options = ''.join(f'<option value="{chapter}">Chapter {chapter}: {escape(items[0]["chapter_title"])}</option>'
                      for chapter, items in sorted(groups.items()))
    result = [START, '<div data-figure-catalog>',
              '<div class="catalog-controls" data-catalog-controls hidden role="search" aria-label="Find figures">',
              '<label>Find a figure<input type="search" data-figure-search placeholder="Figure number, method, or topic" autocomplete="off"></label>',
              '<label>Chapter<select data-chapter-filter><option value="">All chapters</option>' + options + '</select></label>',
              '<button class="button button-secondary catalog-reset" type="button" data-catalog-reset>Clear filters</button></div>',
              f'<p class="catalog-count" data-catalog-count role="status" aria-live="polite">{len(figures)} reviewed figures in {len(groups)} chapter' + ('s' if len(groups) != 1 else '') + '.</p>']
    for index, (chapter, items) in enumerate(sorted(groups.items())):
        result.append(f'<details class="chapter-group" id="chapter-{chapter}" data-chapter-group data-chapter="{chapter}"' + (' open' if index == 0 else '') + '>')
        count_label = "figure" if len(items) == 1 else "figures"
        result.append(f'<summary><span class="chapter-heading"><span class="chapter-number">Chapter {chapter}</span><span>{escape(items[0]["chapter_title"])}</span></span><span class="chapter-count" data-chapter-count>{len(items)} {count_label}</span></summary><ul class="figure-list">')
        for figure in items:
            search = ' '.join([f'Figure {figure["number"]} Chapter {chapter}', figure["chapter_title"], figure["title"], figure["summary"], *figure["tags"]])
            result.append(f'<li class="catalog-row" id="{figure["slug"]}" data-figure-row data-search="{escape(search, quote=True)}"><span class="catalog-number">Figure {escape(figure["number"])}</span><div class="catalog-copy"><h3>{escape(figure["title"])}</h3><p>{escape(figure["summary"])}</p></div><a class="button button-secondary" href="figures/{figure["slug"]}.html" aria-label="View Figure {escape(figure["number"], quote=True)}">View Figure</a></li>')
        result.append('</ul></details>')
    result.extend(['<p class="catalog-empty" data-catalog-empty hidden>No figures match your search. Try another term or clear the filters.</p>', '</div>', END])
    return '\n'.join(result)


def command_block(label, command):
    return f'<div class="command-block"><div><span class="command-label">{escape(label)}</span><button type="button" class="copy-button" data-copy="{escape(command, quote=True)}" aria-label="Copy {escape(label.lower(), quote=True)} command">Copy</button></div><pre><code>{escape(command)}</code></pre></div>'


def render_figure(figure, header, footer, previous=None, following=None, directory=DOCS):
    number, slug, stem = figure["number"], figure["slug"], figure["stem"]
    header = re.sub(r'href="#([^\"]+)"', r'href="../index.html#\1"', header)
    facts = ''.join(f'<li>{escape(item)}</li>' for item in figure["facts"])
    notes = ''.join(f'<p>{escape(item)}</p>' for item in figure["notes"])
    links = ''.join(f'<a class="text-link" href="{escape(link["url"], quote=True)}">{escape(link["label"])}</a>' for link in figure["data_links"])
    data_link = f'<a class="text-link" href="../examples/{slug}/DATA_SOURCE.txt">Data source and license</a>' if figure["data_links"] else ''
    resource_links = ''.join(f'<a class="text-link" href="../{escape(link["path"], quote=True)}">{escape(link["label"])}</a>' for link in figure.get("resource_links", []))
    screen_label = figure.get("screen_command_label", "Generate the screen artwork")
    cmyk_note = ("Install Ghostscript on PATH or set <code>GHOSTSCRIPT_BIN</code>, then use <code>--cmyk</code> instead of <code>--rgb</code>. RGB export does not require Ghostscript."
                 if figure.get("cmyk_requires_ghostscript", True) else
                 "Use <code>--cmyk</code> instead of <code>--rgb</code>. This schematic exporter uses Pillow and ReportLab; Ghostscript is not required. It embeds the original-size raster without upsampling.")
    refit_heading = escape(figure.get("recompute_heading", "Refit from the original data"))
    refit_note = escape(figure.get("recompute_note", "This downloads the original counts when needed. A refitted t-SNE configuration may differ slightly from the reviewed display."))
    refit_label = figure.get("recompute_command_label", "Recompute the embedding")
    recompute = (f'<details><summary>{refit_heading}</summary><p>{refit_note}</p>' + command_block(refit_label, f'python {stem}.py --recompute --rgb --output-dir outputs') + '</details>') if figure["recompute"] else ''
    recompute_row = f"        {recompute}\n" if recompute else ""
    previous_link = f'<a href="{previous["slug"]}.html">Previous: Figure {escape(previous["number"])}</a>' if previous else '<a href="../index.html#code">All figures</a>'
    next_link = f'<a href="{following["slug"]}.html">Next: Figure {escape(following["number"])}</a>' if following else '<a href="../index.html#code">All figures</a>'
    css = asset_version(directory / "styles.css")
    javascript = asset_version(directory / "site.js")
    return f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Figure {escape(number, quote=True)}: {escape(figure['summary'], quote=True)} Code, notebook, data notes, and reproduction instructions.">
  <meta name="theme-color" content="#102d3d">
  <title>Figure {escape(number)} | {escape(figure['title'])}</title>
  <link rel="icon" href="../assets/favicon.svg" type="image/svg+xml">
  <link rel="stylesheet" href="../styles.css?v={css}">
  <script src="../site.js?v={javascript}" defer></script>
</head>
<body class="figure-page">
  <a class="skip-link" href="#main">Skip to content</a>
  {header}
  <main id="main" class="section-width figure-page-main">
    <div class="figure-page-heading">
      <p class="figure-breadcrumb"><a href="../index.html#code">Code &amp; figures</a><span aria-hidden="true"> / </span><a href="../index.html#chapter-{figure['chapter']}">Chapter {figure['chapter']}</a></p>
      <p class="eyebrow">{escape(figure['chapter_title'])} <span class="dot-separator">/</span> Figure {escape(number)}</p>
      <h1>{escape(figure['title'])}</h1>
      <ul class="figure-facts" aria-label="Example details">{facts}</ul>
    </div>
    <figure class="figure-artwork">
      <img src="../{escape(figure['image'], quote=True)}" width="{figure['width']}" height="{figure['height']}" alt="{escape(figure['alt'], quote=True)}" decoding="async">
      <figcaption><strong>Figure {escape(number)}.</strong> {escape(figure['caption'])}</figcaption>
    </figure>
    <div class="figure-page-resources">
      <section class="figure-context" aria-labelledby="about-figure">
        <p class="eyebrow">About this example</p><h2 id="about-figure">Read the figure.</h2>{notes}
        <div class="resource-downloads"><a class="button button-primary" href="../downloads/{slug}.zip" download>{escape(figure.get('download_label', 'Download complete example'))}</a><a class="text-link" href="../examples/{slug}/{stem}.ipynb" download>Jupyter notebook (.ipynb)</a><a class="text-link" href="../examples/{slug}/{stem}.py" download>Python script (.py)</a><a class="text-link" href="../examples/{slug}/README.txt">Reproduction notes</a>{data_link}{resource_links}</div>
        <p class="download-note">Use the complete package to keep the required files together. Individual script and notebook links are also provided for inspection.</p>
      </section>
      <section class="terminal-guide" aria-label="Reproduction commands">
        <div class="terminal-heading"><span>Figure {escape(number)}</span><span>Python 3.12 recommended</span></div>
        <p>Unzip the example, open a terminal in its folder, then run:</p>
        {command_block('Install dependencies', 'python -m pip install -r requirements.txt')}
        {command_block(screen_label, f'python {stem}.py --rgb --output-dir outputs')}
        <p>The PNG and PDF are saved in <code>outputs/</code>. Open <code>{stem}.ipynb</code> in Jupyter or VS Code using the same Python environment for the notebook version.</p>
        <details><summary>Prepare CMYK artwork</summary><p>{cmyk_note}</p></details>
{recompute_row}      </section>
    </div>
    <section class="figure-data-note" aria-labelledby="data-heading"><p class="eyebrow">{escape(figure.get('provenance_heading', 'Data & provenance'))}</p><h2 id="data-heading">Know the source.</h2><p>{escape(figure['data_note'])}</p><div class="data-source-links">{links}</div></section>
    <nav class="figure-pagination" aria-label="Figure navigation">{previous_link}{next_link}</nav>
    <p class="sr-only" id="copy-status" role="status" aria-live="polite"></p>
  </main>
  {footer}
</body>
</html>
'''


def build_catalog(directory=DOCS, *, check=False):
    figures = load_figures(directory)
    index = directory / "index.html"
    original = index.read_text(encoding="utf-8")
    if original.count(START) != 1 or original.count(END) != 1:
        raise ValueError("The homepage must have one catalog marker pair")
    header = re.search(r'<header class="site-header">.*?</header>', original, re.S).group()
    footer = re.search(r'<footer class="site-footer section-width">.*?</footer>', original, re.S).group()
    updated = original[:original.index(START)] + render_catalog(figures) + original[original.index(END) + len(END):]
    outputs = {index: updated}
    for position, figure in enumerate(figures):
        previous = figures[position - 1] if position else None
        following = figures[position + 1] if position + 1 < len(figures) else None
        outputs[directory / "figures" / (figure["slug"] + ".html")] = render_figure(figure, header, footer, previous, following, directory)
    stale = [path for path, text in outputs.items() if not path.is_file() or path.read_text(encoding="utf-8") != text]
    if check and stale:
        raise ValueError("Generated catalog/pages need rebuilding: " + ', '.join(path.name for path in stale))
    if not check:
        for path in stale:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(outputs[path], encoding="utf-8", newline="\n")
    return list(outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    pages = build_catalog(check=args.check)
    print(f"Catalog and {len(pages) - 1} figure pages {'checked' if args.check else 'built'}.")
