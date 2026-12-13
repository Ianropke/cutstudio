#!/usr/bin/env python3
"""Generér CutStudio Mac .icns ikon (1024x1024 + .icns)."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
S = 1024


def lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))  # type: ignore[return-value]


def main() -> None:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    grad = Image.new("RGBA", (S, S))
    gd = ImageDraw.Draw(grad)
    for y in range(S):
        gd.line([(0, y), (S, y)], fill=lerp((28, 30, 38), (15, 16, 21), y / S) + (255,))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle((64, 64, S - 64, S - 64), radius=210, fill=255)
    img.paste(grad, (0, 0), mask)

    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse((230, 230, 794, 794), fill=(140, 106, 148, 120))
    glow = glow.filter(ImageFilter.GaussianBlur(90))
    img = Image.alpha_composite(img, glow)

    d = ImageDraw.Draw(img)
    # Filmramme / postkortramme
    d.rounded_rectangle((176, 236, 848, 788), radius=42, fill=(244, 239, 230, 255), outline=(140, 106, 148, 255), width=12)
    # Filmhuller top og bund
    for i in range(6):
        x = 226 + i * 108
        d.rounded_rectangle((x, 260, x + 56, 294), radius=8, fill=(28, 30, 38, 255))
        d.rounded_rectangle((x, 730, x + 56, 764), radius=8, fill=(28, 30, 38, 255))

    # Indre mørkt lærred + klippetidslinje-ikon + play-trekant
    d.rounded_rectangle((224, 326, 800, 700), radius=24, fill=(19, 21, 28, 255))
    # Klip-blokke i bunden
    d.rounded_rectangle((256, 614, 414, 668), radius=10, fill=(140, 106, 148, 255))
    d.rounded_rectangle((428, 614, 624, 668), radius=10, fill=(217, 119, 87, 255))
    d.rounded_rectangle((638, 614, 768, 668), radius=10, fill=(78, 168, 120, 255))
    # Play-trekant + sakselinje
    d.polygon([(462, 392), (462, 558), (602, 475)], fill=(244, 239, 230, 255))
    d.line([(534, 366), (534, 682)], fill=(217, 119, 87, 255), width=8)

    img.save(HERE / "icon_1024.png")
    img.save(
        HERE / "CutStudio.icns",
        format="ICNS",
        sizes=[(16, 16), (32, 32), (64, 64), (128, 128), (256, 256), (512, 512), (1024, 1024)],
    )
    print("Genererede icon_1024.png og CutStudio.icns")


if __name__ == "__main__":
    main()
