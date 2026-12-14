"""Wrap the original PNG diagrams in white SVG canvases for README display.

The embedded PNG bytes are unchanged. A white background keeps transparent
diagrams with dark text readable in both light and dark GitHub themes.
Requires only the Python standard library; no inference or plotting is run.
"""

import base64
from pathlib import Path
import struct
from xml.sax.saxutils import escape


FIGURES = Path(__file__).resolve().parents[1] / "figures"
DIAGRAMS = {
    "denoise": (
        "UTRMAR guided inference",
        "Masked RNA sequence construction, local continuous denoising, and "
        "soft future estimates for sequence-level reward guidance.",
    ),
    "pipeline": (
        "UTRMAR training objective",
        "Context conditioning and local denoising are trained with "
        "cross-entropy and clean-embedding losses.",
    ),
}


def main():
    for stem, (title, description) in DIAGRAMS.items():
        data = (FIGURES / f"{stem}.png").read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{stem}.png is not a PNG file")
        width, height = struct.unpack(">II", data[16:24])
        payload = base64.b64encode(data).decode("ascii")
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            'xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            'role="img" aria-labelledby="title description">\n'
            f'  <title id="title">{escape(title)}</title>\n'
            f'  <desc id="description">{escape(description)}</desc>\n'
            '  <rect width="100%" height="100%" fill="white"/>\n'
            f'  <image width="{width}" height="{height}" '
            f'xlink:href="data:image/png;base64,{payload}"/>\n'
            '</svg>\n'
        )
        target = FIGURES / f"{stem}_readme.svg"
        target.write_text(svg, encoding="utf-8")
        print(f"Prepared {target.name}")


if __name__ == "__main__":
    main()
