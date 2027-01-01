"""Create a small camera-only illustration from repository example art; no model or Blender."""
from pathlib import Path
import math
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parents[1]
frames = []
for number in range(1, 4):
    image = Image.open(root / f'examples/art/scene{number}.png').convert('RGB')
    width, height = image.size
    for frame in range(16):
        u = .5 - .5 * math.cos(math.pi * frame / 15)
        scale = 1 - .035 * u
        half_w, half_h = width * scale / 2, height * scale / 2
        view = image.crop((width / 2 - half_w, height / 2 - half_h,
                           width / 2 + half_w, height / 2 + half_h)).resize((320, 180))
        draw = ImageDraw.Draw(view)
        draw.rectangle((0, 0, 320, 18), fill=(24, 30, 45))
        draw.text((6, 3), f'Scene {number} - camera-only illustration', fill='white')
        frames.append(view)
frames[0].save(root / 'docs/tutorial-preview.gif', save_all=True,
               append_images=frames[1:], duration=120, loop=0, optimize=True)
