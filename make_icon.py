"""Draws airwriter.ico (the app icon) in the same style as the screen: a glowing cyan letter in a
dark terminal tile with corner brackets."""
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent / "airwriter.ico"
FONTS = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
CYAN = (64, 232, 255)
S = 512                                              # drawn big, scaled down for each icon size


def tile():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((16, 16, S - 16, S - 16), radius=96, fill=(10, 16, 24, 255),
                        outline=(30, 80, 100, 255), width=6)
    for y in range(40, S - 40, 12):                  # scan lines
        d.line((40, y, S - 40, y), fill=(14, 24, 34, 255), width=2)
    # corner brackets
    L, m, w = 80, 70, 14
    for x, y, dx, dy in ((m, m, 1, 1), (S - m, m, -1, 1), (m, S - m, 1, -1), (S - m, S - m, -1, -1)):
        d.line((x, y, x + dx * L, y), fill=CYAN + (255,), width=w)
        d.line((x, y, x, y + dy * L), fill=CYAN + (255,), width=w)

    # glowing letter A + block cursor
    try:
        font = ImageFont.truetype(str(FONTS / "consolab.ttf"), 330)
    except OSError:
        font = ImageFont.load_default(330)
    glyph = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    g = ImageDraw.Draw(glyph)
    g.text((S * 0.43, S * 0.53), "A", font=font, fill=CYAN + (255,), anchor="mm")
    g.rectangle((S * 0.66, S * 0.66, S * 0.80, S * 0.71), fill=CYAN + (255,))     # "_" cursor
    halo = glyph.filter(ImageFilter.GaussianBlur(18))
    img = Image.alpha_composite(img, halo)
    img = Image.alpha_composite(img, halo)
    core = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(core).text((S * 0.43, S * 0.53), "A", font=font, fill=(200, 250, 255, 255), anchor="mm")
    img = Image.alpha_composite(img, glyph)
    img = Image.alpha_composite(img, Image.blend(glyph, core, 0.5))
    return img


if __name__ == "__main__":
    big = tile()
    big.save(OUT, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    big.resize((256, 256), Image.LANCZOS).save(OUT.with_suffix(".png"))
    print("saved", OUT)
