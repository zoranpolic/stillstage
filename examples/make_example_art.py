"""Draws the example stills with Pillow, so the example has no third-party or personal artwork.
python examples/make_example_art.py  ->  examples/art/scene1.png .. scene3.png"""
import math, os, random
from PIL import Image, ImageDraw, ImageFilter

W, H = 1920, 1080
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'art')


def background(d, rnd):
    for y in range(H):  # sky gradient
        t = y / (H * 0.62)
        d.line([(0, y), (W, y)], fill=(int(120 + 100 * t), int(180 + 50 * t), 245) if t < 1 else (0, 0, 0))
    d.rectangle([0, int(H * 0.62), W, H], fill=(112, 178, 86))
    for _ in range(140):  # grass tufts
        x, y = rnd.randrange(W), rnd.randrange(int(H * 0.64), H)
        d.line([(x, y), (x + rnd.randint(-6, 6), y - rnd.randint(8, 20))], fill=(80, 145, 60), width=3)
    for cx, r, col in ((300, 520, (150, 196, 120)), (1500, 640, (140, 188, 112)), (950, 420, (160, 204, 130))):  # distant hills
        d.ellipse([cx - r * 1.6, int(H * 0.62) - r * 0.45, cx + r * 1.6, int(H * 0.62) + r * 0.45], fill=col)
    d.rectangle([0, int(H * 0.62), W, H], fill=(112, 178, 86))
    d.ellipse([1650, 150, 1790, 290], fill=(255, 226, 120))  # sun
    for x in range(0, W, 60):  # bunting
        y = 60 + 25 * math.sin(x / 300)
        d.polygon([(x, y), (x + 50, y + 4), (x + 25, y + 45)], fill=[(230, 80, 80), (250, 200, 60), (80, 140, 230)][x // 60 % 3], outline=(60, 60, 60))


def person(d, x, base, h, shirt, hair, arm_up=False):
    head = h * 0.16
    hy = base - h + head
    d.rounded_rectangle([x - h * .07, base - h * .45, x - h * .02, base], radius=10, fill=(60, 80, 140), outline=(30, 30, 40), width=4)
    d.rounded_rectangle([x + h * .02, base - h * .45, x + h * .07, base], radius=10, fill=(60, 80, 140), outline=(30, 30, 40), width=4)
    d.rounded_rectangle([x - h * .14, base - h * .80, x + h * .14, base - h * .40], radius=30, fill=shirt, outline=(30, 30, 40), width=4)
    ay = base - h * (1.0 if arm_up else .55)
    d.line([(x - h * .13, base - h * .76), (x - h * .24, ay)], fill=(235, 190, 160), width=int(h * .045))
    d.line([(x + h * .13, base - h * .76), (x + h * .22, base - h * .52)], fill=(235, 190, 160), width=int(h * .045))
    d.ellipse([x - head, hy - head, x + head, hy + head], fill=(240, 200, 170), outline=(30, 30, 40), width=4)
    d.chord([x - head * 1.05, hy - head * 1.15, x + head * 1.05, hy + head * .4], 180, 360, fill=hair, outline=(30, 30, 40), width=3)
    for ex in (-.4, .4):
        d.ellipse([x + ex * head - 7, hy - 6, x + ex * head + 7, hy + 8], fill=(40, 60, 110))
    d.arc([x - head * .4, hy + head * .2, x + head * .4, hy + head * .6], 20, 160, fill=(120, 40, 40), width=4)
    d.ellipse([x - h * .16, base - 8, x + h * .16, base + 14], fill=(80, 120, 60))  # shadow


def dog(d, x, base, s):
    d.ellipse([x - s, base - s * .9, x + s, base - s * .1], fill=(200, 150, 90), outline=(60, 40, 20), width=4)
    d.ellipse([x + s * .6, base - s * 1.5, x + s * 1.4, base - s * .7], fill=(200, 150, 90), outline=(60, 40, 20), width=4)
    d.ellipse([x + s * 1.05, base - s * 1.25, x + s * 1.17, base - s * 1.13], fill=(30, 30, 30))
    for lx in (-.6, -.2, .3, .7):
        d.rectangle([x + lx * s - 8, base - s * .3, x + lx * s + 8, base], fill=(180, 130, 75), outline=(60, 40, 20), width=3)
    d.line([(x - s, base - s * .6), (x - s * 1.5, base - s * 1.1)], fill=(180, 130, 75), width=12)


def make(name, seed, figures):
    rnd = random.Random(seed)
    im = Image.new('RGB', (W, H))
    d = ImageDraw.Draw(im)
    background(d, rnd)
    for f in figures:
        f(d)
    im = im.filter(ImageFilter.SMOOTH)
    os.makedirs(OUT, exist_ok=True)
    im.save(os.path.join(OUT, name), optimize=True)


if __name__ == '__main__':
    make('scene1.png', 1, [lambda d: person(d, 700, 930, 560, (240, 240, 235), (90, 60, 40)),
                           lambda d: person(d, 1120, 950, 470, (90, 160, 110), (200, 120, 60), arm_up=True)])
    make('scene2.png', 2, [lambda d: person(d, 620, 960, 600, (230, 110, 90), (40, 30, 30)),
                           lambda d: dog(d, 1250, 960, 120)])
    make('scene3.png', 3, [lambda d: dog(d, 820, 980, 150),
                           lambda d: person(d, 1350, 940, 520, (240, 240, 235), (90, 60, 40), arm_up=True)])
    print('wrote', sorted(os.listdir(OUT)))
