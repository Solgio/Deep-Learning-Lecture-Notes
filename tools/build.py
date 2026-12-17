"""Build study notebooks from notebooks/src/*.md.

    .venv/bin/python tools/build.py lec04          # build and run
    .venv/bin/python tools/build.py lec04 --no-run # build only

Source format: ordinary Markdown, plus
  ```python ... ```                         -> a code cell
  ---                                       -> start a new Markdown cell
  !fig[page x0 y0 x1 y1] caption            -> crop of a slide, embedded in the notebook
                                               (coordinates are fractions of the page)
The first line must be:  <!-- slides: Lec4_FF_NN.pdf -->
"""
import base64, io, re, subprocess, sys, tempfile
from pathlib import Path
import nbformat as nbf
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "notebooks/src", ROOT / "notebooks"

def crop(pdf, page, box, width=760):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["pdftoppm", "-r", "130", "-png", "-singlefile", "-f", str(page), "-l", str(page),
                        str(pdf), f"{d}/p"], check=True, stderr=subprocess.DEVNULL)
        im = Image.open(f"{d}/p.png").convert("RGB")
    w, h = im.size
    im = im.crop((int(box[0]*w), int(box[1]*h), int(box[2]*w), int(box[3]*h)))
    bb = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).convert("L").point(lambda v: 255*(v > 12)).getbbox()
    if bb:
        im = im.crop((max(bb[0]-10, 0), max(bb[1]-10, 0), min(bb[2]+10, im.width), min(bb[3]+10, im.height)))
    buf = io.BytesIO(); im.quantize(128).save(buf, "PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode(), min(width, im.width)

def build(name, run=True):
    text = (SRC / f"{name}.md").read_text()
    pdf = ROOT / re.match(r"<!-- slides: (.+?) -->", text).group(1)
    text = text.split("\n", 1)[1]
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for i, part in enumerate(re.split(r"^```python\n(.*?)^```$", text, flags=re.M | re.S)):
        if i % 2:
            nb.cells.append(nbf.v4.new_code_cell(part.strip()))
            continue
        for md in re.split(r"^---$", part, flags=re.M):
            if not md.strip():
                continue
            def fig(m):
                page, *box = m.group(1).split()
                data, w = crop(pdf, int(page), [float(b) for b in box])
                # data URI: works in Jupyter, VS Code and Colab without extra files
                return (f'<p align="center"><img width="{w}" src="data:image/png;base64,{data}"></p>\n\n'
                        f'<p align="center"><em>Slide {page}. {m.group(2)}</em></p>')
            nb.cells.append(nbf.v4.new_markdown_cell(re.sub(r"^!fig\[(.+?)\] (.+)$", fig, md.strip(), flags=re.M)))
    if run:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=600, kernel_name="python3").execute()
    out = OUT / f"{name}.ipynb"
    nbf.write(nb, out)
    print(out, f"{out.stat().st_size/1e6:.1f} MB", len(nb.cells), "cells")

if __name__ == "__main__":
    for n in [a for a in sys.argv[1:] if not a.startswith("--")]:
        build(n, "--no-run" not in sys.argv)
