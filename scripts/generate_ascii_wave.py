"""Generate the animated profile shoreline. Requires NumPy, Pillow and DejaVu Sans Mono."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1320, 440
CELL_W, CELL_H = 6, 8
FRAMES, DURATION_MS = 48, 150
ROOT = Path(__file__).resolve().parent.parent
FONT = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 9)
GLYPHS = ' .,:;*+ox%#@0'
WATER_MARKS = '-~='


def main():
    cols, rows = WIDTH // CELL_W, HEIGHT // CELL_H
    y, x = np.mgrid[0:rows, 0:cols]
    u, v = x / (cols - 1), y / (rows - 1)
    rng = np.random.default_rng(2418)
    grain, grain2, grain3 = rng.random((3, rows, cols))
    masks = []
    for glyph in GLYPHS + WATER_MARKS:
        mask = Image.new('L', (CELL_W, CELL_H))
        ImageDraw.Draw(mask).text((0, -2), glyph, font=FONT, fill=255)
        masks.append(np.asarray(mask, dtype=float) / 255)
    masks = np.asarray(masks)
    frames = []
    for frame in range(FRAMES):
        t = 2 * math.pi * frame / FRAMES
        # The coast is fixed. A slow swash moves the waterline up and down it.
        coast = .91 - .84*u + .065*np.sin(8*u) + .025*np.sin(21*u)
        swash = .048*np.sin(t - .7*np.sin(5*u)) + .008*np.sin(2*t + 17*u)
        turbulence = (.016*np.sin(57*u + 25*v + 2*t)
                      + .010*np.sin(103*u - 39*v - t)
                      + .006*np.sin(173*u + 77*v + t))
        d = v - coast - swash + turbulence
        foam = np.exp(-(d/.072)**2)
        wash = np.where(d > 0, np.exp(-np.maximum(d, 0)/.22), 0)
        lace = np.clip(.48 + .27*np.sin(130*u + 58*v + t)
                       + .25*np.sin(76*u - 110*v - 2*t), 0, 1)
        # Short wave trains travel toward increasing d, toward the beach.
        # Higher spatial frequencies move at higher angular frequencies.
        offshore = v - coast
        phase = 2.5*np.sin(12*u + 5*v) + 1.4*np.sin(21*u - 8*v)
        wave1 = np.sin(33*offshore - 2*t + 5*u + phase)
        wave2 = np.sin(73*offshore - 3*t - 12*u + 1.3*np.sin(16*u + 7*v))
        wave3 = np.sin(127*offshore - 4*t + 21*u + np.sin(24*u - 9*v))
        waves = np.clip(.44 + .22*wave1 + .17*wave2 + .11*wave3, 0, 1)
        ocean = 1 - np.clip((d + .012)/.055, 0, 1)
        glints = np.clip((waves - .51)*2.4, 0, 1) * ocean
        surf = np.clip(1.12*foam*(.48 + .52*lace) + .45*wash*lace, 0, 1)

        # Sand relief and grain remain fixed as the swash crosses them.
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
        sand_rgb = np.stack([42 + 139*relief + 26*pebbles,
                             28 + 106*relief + 23*pebbles,
                             17 + 67*relief + 18*pebbles], axis=-1)
        sand_rgb *= (.65 + .35*dry)[..., None]
        blue_rgb = np.stack([18 + 27*glints, 53 + 54*glints,
                             91 + 74*glints], axis=-1) * ocean[..., None]
        foam_rgb = np.stack([223*surf, 249*surf, 249*surf], axis=-1)
        colors = np.maximum(np.maximum(blue_rgb, foam_rgb), sand_rgb * sand[..., None])
        visible = ((ocean > .1) & (grain < .20 + .65*glints) |
                   (grain < np.clip(1.7*surf, 0, 1)) |
                   ((sand > .03) & (grain < .35 + .65*sand)))
        indices = np.clip((surf*11 + grain2*4).astype(int), 1, len(GLYPHS)-1)
        sand_indices = np.clip((relief*6 + grain2*2).astype(int), 1, 8)
        indices = np.where((sand > .4) & (surf < .38), sand_indices, indices)
        marks = len(GLYPHS) + np.minimum((grain2*3).astype(int), 2)
        indices = np.where((ocean > .6) & (surf < .12), marks, indices)
        indices = np.where(visible, indices, 0)
        pixels = masks[indices][..., None] * colors[:, :, None, None, :]
        pixels = pixels.transpose(0, 2, 1, 3, 4).reshape(HEIGHT, WIDTH, 3)
        deep = np.stack([3 + 2*waves, 13 + 10*waves, 30 + 19*waves], axis=-1)
        ground = (ocean[..., None]*deep + sand[..., None] *
                  (np.array([19, 12, 5]) + relief[..., None]*np.array([28, 19, 10])))
        ground = ground.repeat(CELL_H, axis=0).repeat(CELL_W, axis=1)
        frames.append(Image.fromarray(np.clip(pixels + ground, 0, 255).astype('uint8')))
    output = ROOT / 'assets'
    output.mkdir(exist_ok=True)
    # Use a palette sampled across the animation for consistent colors.
    samples = Image.new('RGB', (WIDTH, HEIGHT*3))
    for i, frame in enumerate((frames[0], frames[16], frames[32])):
        samples.paste(frame, (0, i*HEIGHT))
    palette = samples.quantize(colors=128)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(output / 'profile-live-loop.gif', save_all=True, append_images=indexed[1:],
                    duration=DURATION_MS, loop=0, optimize=True, disposal=1)
    frames[0].save(output / 'ascii-wave-preview.png')


if __name__ == '__main__':
    main()
