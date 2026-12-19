"""Generate the profile banner. Requires numpy, Pillow and DejaVu Sans Mono."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1200, 360
CELL_W, CELL_H = 6, 8
FRAMES = 40
ROOT = Path(__file__).resolve().parent.parent
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 9)
GLYPHS = ' .,:;*+ox%#@0'


def main():
    cols, rows = WIDTH // CELL_W, HEIGHT // CELL_H
    y, x = np.mgrid[0:rows, 0:cols]
    u, v = x / (cols - 1), y / (rows - 1)
    rng = np.random.default_rng(2418)
    grain, grain2, grain3 = rng.random((3, rows, cols))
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
        lace = np.clip(.48 + .27*np.sin(130*u + 58*v + t)
                       + .25*np.sin(76*u - 110*v - 2*t), 0, 1)
        sea = np.where(d < 0, np.exp(np.minimum(d, 0)/.19), 0)
        ripples = (np.sin(98*d - 2*t + 2*np.sin(19*u)) + 1) / 2
        water = np.clip((1.12*foam*(.48 + .52*lace) + .52*wash*lace
                         + .18*sea*ripples) * (.65 + .55*grain), 0, 1)

        # Sand stays fixed while the water advances and retreats over it.
        sand = np.clip((d + .015)/.10, 0, 1) * (1 - .90*foam)
        dry = np.clip((d - .06)/.28, 0, 1)
        dunes = (.5 + .22*np.sin(14*u + 9*v) + .16*np.sin(27*u - 17*v)
                 + .12*np.cos(41*u + 22*v))
        ridges = np.sin(53*v + 22*u + 2.8*np.sin(13*u + 6*v)
                        + 1.5*np.sin(24*u - 9*v))
        fine_ridges = np.sin(112*v + 42*u + 2*np.sin(19*u + 11*v))
        relief = np.clip(.28 + .30*dunes + .24*ridges + .08*fine_ridges
                         + .20*(grain2 - .5), 0, 1)
        pebbles = (grain3 > .975) * (.4 + .6*grain)
        sand_light = sand * np.clip(relief + .24*pebbles, 0, 1)
        # Damp sand near the foam is darker than dry sand.
        sand_rgb = np.stack([42 + 139*relief + 26*pebbles,
                             28 + 106*relief + 23*pebbles,
                             17 + 67*relief + 18*pebbles], axis=-1)
        sand_rgb *= (.65 + .35*dry)[..., None]
        water_rgb = np.stack([115 + 108*foam, 194 + 55*foam,
                              190 + 59*foam], axis=-1) * water[..., None]
        colors = np.maximum(water_rgb, sand_rgb * sand[..., None])
        visible = ((grain < np.clip(.045 + 1.7*water, 0, 1)) |
                   ((sand > .03) & (grain < .35 + .65*sand)))
        strength = np.maximum(water, sand_light)
        indices = np.clip((strength*11 + grain2*4).astype(int), 1, len(GLYPHS)-1)
        sand_indices = np.clip((relief*6 + grain2*2).astype(int), 1, 8)
        indices = np.where((sand > .4) & (water < .38), sand_indices, indices)
        indices = np.where(visible, indices, 0)
        pixels = masks[indices][..., None] * colors[:, :, None, None, :]
        pixels = pixels.transpose(0, 2, 1, 3, 4).reshape(HEIGHT, WIDTH, 3)
        bg = np.array([3, 7, 8], dtype=float)
        ground = sand[..., None] * (np.array([16, 9, 2])
                 + relief[..., None] * np.array([28, 19, 10]))
        ground = ground.repeat(CELL_H, axis=0).repeat(CELL_W, axis=1)
        frames.append(Image.fromarray(np.clip(pixels + bg + ground, 0, 255).astype('uint8')))
    output = ROOT / 'assets'
    output.mkdir(exist_ok=True)
    palette = frames[0].quantize(colors=192)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(output / 'profile-live-loop.gif', save_all=True, append_images=indexed[1:],
                    duration=90, loop=0, optimize=True, disposal=2)
    frames[0].save(output / 'ascii-wave-preview.png')


if __name__ == '__main__':
    main()
