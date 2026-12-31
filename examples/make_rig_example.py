# SPDX-License-Identifier: GPL-3.0-or-later
"""Create original geometric demo assets; no photographs, models or downloads.
Usage: python examples/make_rig_example.py --out examples/assets/shape
Generated images and data are offered under CC0-1.0.
"""

import argparse, hashlib, json
from pathlib import Path
from PIL import Image, ImageDraw

SIZE = (512, 512)
FACE = (250, 207, 85, 255)
INK = (35, 45, 58, 255)


def create(out):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new or empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    assets = []

    def save(name, image):
        p = out / (name + '.png')
        image.save(p)
        assets.append(
            {
                'id': name,
                'path': p.name,
                'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                'image_size': list(SIZE),
                'provenance': 'Original procedural geometric example',
                'license': 'CC0-1.0',
            }
        )
        return image

    def layer():
        return Image.new('RGBA', SIZE, (0, 0, 0, 0))

    im = layer()
    d = ImageDraw.Draw(im)
    d.line([(178, 295), (105, 348)], fill=INK, width=22)
    d.line([(334, 295), (407, 348)], fill=INK, width=22)
    d.ellipse((91, 334, 119, 362), fill=(78, 153, 191, 255), outline=INK, width=3)
    d.ellipse((393, 334, 421, 362), fill=(78, 153, 191, 255), outline=INK, width=3)
    d.rounded_rectangle(
        (170, 262, 342, 447), radius=36, fill=(78, 153, 191, 255), outline=INK, width=4
    )
    d.rounded_rectangle((187, 433, 242, 470), radius=9, fill=INK)
    d.rounded_rectangle((270, 433, 325, 470), radius=9, fill=INK)
    save('body', im)
    im = layer()
    d = ImageDraw.Draw(im)
    d.ellipse((150, 50, 362, 262), fill=FACE, outline=INK, width=4)
    for x in [222, 290]:
        d.ellipse(
            (x - 17, 135, x + 17, 183), fill=(255, 255, 248, 255), outline=INK, width=3
        )
        d.ellipse((x - 7, 149, x + 7, 170), fill=INK)
        d.line((x - 17, 126, x + 17, 123), fill=INK, width=3)
    d.polygon([(256, 182), (246, 199), (266, 199)], fill=(218, 143, 57, 255))
    save('head', im)
    for name in ['rest', 'mbp', 'e', 'ai', 'o']:
        im = layer()
        d = ImageDraw.Draw(im)
        if name == 'rest':
            d.arc((232, 205, 280, 232), 0, 180, fill=INK, width=4)
        elif name == 'mbp':
            d.line((230, 220, 282, 220), fill=INK, width=5)
            d.line((237, 225, 275, 225), fill=(169, 88, 68, 255), width=2)
        else:
            box = {
                'e': (227, 211, 285, 227),
                'ai': (217, 202, 295, 245),
                'o': (237, 202, 275, 245),
            }[name]
            d.ellipse(box, fill=(67, 28, 43, 255), outline=INK, width=2)
            if name == 'ai':
                d.ellipse((235, 232, 279, 243), fill=(219, 105, 119, 255))
        save('mouth_' + name, im)
    im = Image.new('RGBA', SIZE, (*FACE[:3], 0))
    d = ImageDraw.Draw(im)
    for x in [222, 290]:
        d.ellipse((x - 22, 130, x + 22, 189), fill=FACE)
        d.arc((x - 18, 154, x + 18, 178), 0, 180, fill=INK, width=4)
    save('blink', im)
    parts = [
        {
            'id': a['id'],
            'asset': a['id'],
            'node': 'body' if a['id'] == 'body' else 'head',
            'rect': [0, 0, 512, 512],
            'z': (
                0.01
                if a['id'] == 'body'
                else 0.02 if a['id'] == 'head' else 0.11 if a['id'] == 'blink' else 0.1
            ),
        }
        for a in assets
    ]
    rig = {
        'schema': 'stillstage-rig/v1',
        'character_id': 'shape',
        'status': 'ORIGINAL_NEUTRAL_EXAMPLE',
        'source_canvas': [512, 512],
        'orientation': 'front',
        'existing_pixel_likeness_only': False,
        'assets': assets,
        'nodes': [
            {'id': 'body', 'pivot': [256, 450]},
            {'id': 'head', 'pivot': [256, 264], 'parent': 'body'},
        ],
        'parts': parts,
        'mouth_states': {
            p: ['mouth_' + p.lower()] for p in ['REST', 'MBP', 'E', 'AI', 'O']
        },
        'blink': {'part': 'blink'},
        'limitations': [
            'Original geometric example, not a real-person likeness',
            'Pose track exercises states; no speech or phoneme claim',
        ],
    }
    (out / 'rig.json').write_text(json.dumps(rig, indent=2) + '\n')
    plate = Image.new('RGB', (1920, 1080), (222, 237, 242))
    d = ImageDraw.Draw(plate)
    d.rectangle((0, 755, 1920, 1080), fill=(214, 201, 181))
    d.rectangle((100, 120, 220, 755), fill=(141, 186, 192))
    d.rectangle((1700, 120, 1820, 755), fill=(141, 186, 192))
    d.ellipse((830, 744, 1060, 775), fill=(165, 157, 146))
    plate.save(out / 'plate.png')
    poses = [s for s in ['REST', 'E', 'AI', 'O', 'MBP', 'REST'] for _ in range(12)]
    blinks = [i in list(range(8, 11)) + list(range(44, 47)) for i in range(72)]
    (out / 'poses.json').write_text(
        json.dumps({'fps': 24, 'poses': poses, 'blink': blinks}, indent=2) + '\n'
    )
    (out / 'placement.json').write_text(
        json.dumps(
            {
                'plate': 'plate.png',
                'origin': [560, 50],
                'scale': 1.5,
                'seconds': 3,
                'canvas': [1920, 1080],
                'plate_fit': 'contain',
                'idle': {'head_degrees': 1, 'tail_degrees': 0, 'period_s': 3},
            },
            indent=2,
        )
        + '\n'
    )
    (out / 'LICENSE.txt').write_text(
        'Original geometric demo assets and data: CC0-1.0.\nhttps://creativecommons.org/publicdomain/zero/1.0/\nNo photographs, likenesses, film frames, model weights or music are included.\n'
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        '--out', type=Path, default=Path(__file__).parent / 'assets' / 'shape'
    )
    a = p.parse_args()
    print(create(a.out))


if __name__ == '__main__':
    main()
