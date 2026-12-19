"""Generate the profile banner. Requires numpy, Pillow and DejaVu Sans Mono."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1200, 360
CELL_W, CELL_H = 8, 10
FRAMES = 40
ROOT = Path(__file__).resolve().parent.parent
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 10)
GLYPHS = ' .,:;*+ox%#@0'


def main():
    cols, rows = WIDTH // CELL_W, HEIGHT // CELL_H
    y, x = np.mgrid[0:rows, 0:cols]
    u, v = x / (cols - 1), y / (rows - 1)
    rng = np.random.default_rng(2418)
    grain = rng.random((rows, cols))
    grain2 = rng.random((rows, cols))
    # Render glyph masks once, keeping each character within its cell.
    masks = []
    for glyph in GLYPHS:
        mask = Image.new('L', (CELL_W, CELL_H))
        ImageDraw.Draw(mask).text((0, -2), glyph, font=FONT, fill=255)
        masks.append(np.asarray(mask, dtype=float) / 255)
    masks = np.asarray(masks)
    frames = []
    for frame in range(FRAMES):
        t = 2 * math.pi * frame / FRAMES
        edge = .91 - .84*u + .075*np.sin(8*u + t) + .032*np.sin(21*u - t)
        turbulence = (.020*np.sin(57*u + 25*v + 2*t)
                      + .013*np.sin(103*u - 39*v - t)
                      + .009*np.sin(173*u + 77*v + t))
        d = v - edge + turbulence
        foam = np.exp(-(d / .092)**2)
        wash = np.where(d > 0, np.exp(-np.maximum(d, 0)/.24), 0)
        ripples = (np.sin(98*d - 2*t + 2*np.sin(19*u)) + 1) / 2
        lace = np.clip(.48 + .27*np.sin(130*u + 58*v + t)
                       + .25*np.sin(76*u - 110*v - 2*t), 0, 1)
        sea = np.where(d < 0, np.exp(d/.19), 0)
        intensity = np.clip(1.12*foam*(.48 + .52*lace) + .52*wash*lace
                            + .18*sea*ripples + .18*(d > .05)*grain**3, 0, 1)
        intensity = np.clip(intensity * (.65 + .55*grain), 0, 1)
        # Faint warm sand and cool, bright foam follow the moving shoreline.
        warm = np.clip(d/.12, 0, 1) * (1-foam)
        bright = np.clip(.10 + intensity*1.18 + .13*(d > .06)*grain2, 0, 1)
        red = bright * (115 + 108*foam + 48*warm)
        green = bright * (194 + 55*foam - 58*warm)
        blue = bright * (190 + 59*foam - 89*warm)
        colors = np.stack([red, green, blue], axis=-1)
        visible = (grain < np.clip(.045 + 1.7*intensity + .27*(d > .06), 0, 1))
        indices = np.clip((intensity * 12 + grain2 * 4).astype(int), 1, len(GLYPHS)-1)
        indices = np.where(visible, indices, 0)
        pixels = masks[indices][..., None] * colors[:, :, None, None, :]
        pixels = pixels.transpose(0, 2, 1, 3, 4).reshape(HEIGHT, WIDTH, 3)
        bg = np.array([3, 7, 8], dtype=float)
        image = Image.fromarray(np.clip(pixels + bg, 0, 255).astype('uint8'))
        frames.append(image)
    output = ROOT / 'assets'
    output.mkdir(exist_ok=True)
    # One shared palette avoids color shifts between frames.
    palette = frames[0].quantize(colors=128)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(output / 'profile-live-loop.gif', save_all=True, append_images=indexed[1:],
                    duration=90, loop=0, optimize=True, disposal=2)
    frames[0].save(output / 'ascii-wave-preview.png')


if __name__ == '__main__':
    main()
