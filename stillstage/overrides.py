"""Offline contact sheet for reviewing existing cutout overrides (no inference)."""
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _asset(value, layers):
    if not isinstance(value, str) or not value:
        raise ValueError('declared image asset must be a non-empty path')
    path = Path(value)
    if not path.is_absolute():
        # prep historically saves either layers-relative or working-directory-relative paths.
        path = layers / path if (layers / path).is_file() else path
    return path.resolve(strict=True)


def build_override_helper(layers_dir, out_dir):
    """Read only scene.source and actors[].png; write a fresh, portable local helper.

    Number badges are 1-based for reading; override indexes remain 0-based.
    Alpha boundaries and fallback boxes are cutout estimates, never ground truth.
    """
    layers, output = Path(layers_dir), Path(out_dir)
    if output.exists():
        raise FileExistsError('output already exists; choose a fresh directory')
    scene = json.loads((layers / 'scene.json').read_text())
    with Image.open(_asset(scene['source'], layers)) as image:
        source = image.convert('RGB')
    W, H = source.size
    actors = scene.get('actors', [])
    if not isinstance(actors, list):
        raise ValueError('actors must be a list')
    contact = source.copy()
    cards, assets = [], []
    palette = ['#ff4060', '#00aaff', '#ffe000', '#00de80', '#bc70ff']
    for i, actor in enumerate(actors):
        if not isinstance(actor, dict):
            raise ValueError('each actor must be an object')
        bbox = actor.get('bbox')
        if (not isinstance(bbox, list) or len(bbox) != 4 or
                any(not isinstance(v, int) or isinstance(v, bool) for v in bbox)):
            raise ValueError('actor bbox must contain four integers')
        x, y, w, h = bbox
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > W or y + h > H:
            raise ValueError('actor bbox must have positive size and lie within the source image')
        cutout = None
        if actor.get('png'):
            with Image.open(_asset(actor['png'], layers)) as image:
                cutout = image.convert('RGBA')
        mask = Image.new('L', (W, H))
        if cutout is not None and cutout.size == (W, H):
            mask = cutout.getchannel('A').point(lambda a: 255 if a > 8 else 0)
            estimate = 'alpha cutout estimate'
        else:
            ImageDraw.Draw(mask).rectangle((x, y, x+w-1, y+h-1), fill=255)
            estimate = 'bounding-box cutout estimate'
        edge = np.asarray(mask.filter(ImageFilter.MaxFilter(5))) > np.asarray(mask.filter(ImageFilter.MinFilter(5)))
        color = palette[i % len(palette)]
        contact.paste(color, mask=Image.fromarray(edge.astype('uint8') * 255))
        draw = ImageDraw.Draw(contact)
        bx, by = max(0, min(W-1, x)), max(0, min(H-1, y))
        draw.rectangle((bx, by, bx+30, by+17), fill=color)
        draw.text((bx+3, by+2), str(i+1), fill='black')
        label = html.escape(str(actor.get('label', actor.get('name', f'Actor {i}'))))
        asset = f'actor-{i}.png'
        preview = cutout if cutout is not None else source.crop((x, y, x+w, y+h))
        assets.append((asset, preview))
        cards.append(f'<article><h2>{i+1}. {label}</h2><p>Override index {i} · {estimate}</p>'
                     f'<p>Prepared motion: {"prop (fixed)" if actor.get("prop") else "moving actor"}</p>'
                     f'<img src="{asset}" alt="Cutout estimate {i+1}"><label>Motion <select data-index="{i}">'
                     '<option value="auto">Automatic</option><option value="props">Prop (fixed)</option>'
                     '<option value="move">Force move</option></select></label>'
                     f'<label><input type="checkbox" data-box="{html.escape(json.dumps(bbox), quote=True)}">'
                     ' Exclude this estimated bounding box</label></article>')
    document = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'">
<title>Cutout override review</title><style>
body{font:16px system-ui,sans-serif;margin:24px;background:#20232a;color:#fff} img{max-width:100%}
#cards{display:flex;flex-wrap:wrap;gap:16px}article{background:#303641;padding:16px;width:280px}article img{height:180px;object-fit:contain;width:100%}label{display:block;margin:12px 0}textarea{width:95%;height:180px}button{padding:10px}
</style><h1>Cutout override review</h1>
<p>Numbered outlines are cutout estimates, not ground truth. Badges start at 1; JSON actor indexes start at 0.
Review source pixels and overlapping figures before choosing overrides. Excluding a box keeps its pixels in the background;
it can affect other actors in that box. Actor indexes may change after exclusions and a new preparation.</p>
<img src="contact.png" alt="Source annotated with numbered cutout estimates">
<details><summary>Unannotated source</summary><img src="source.png" alt="Unannotated source"></details>
<div id="cards">''' + ''.join(cards) + '''</div>
<h2>Overrides JSON</h2><p>Copy this object into the still shot's <code>overrides</code>. No source files are changed.
Selections are temporary; copy before closing. Add or adjust exclusion coordinates in the JSON as needed.</p>
<textarea id="json" aria-label="Overrides JSON" spellcheck="false"></textarea><br>
<button id="copy">Copy JSON</button><span id="status" role="status"></span>
<script>
const result=document.getElementById('json');
function update(){const o={props:[],move:[],exclude_boxes:[]};
document.querySelectorAll('select[data-index]').forEach(s=>{if(s.value!=='auto')o[s.value].push(Number(s.dataset.index));});
document.querySelectorAll('input[data-box]:checked').forEach(c=>o.exclude_boxes.push(JSON.parse(c.dataset.box)));
result.value=JSON.stringify(o,null,2);}
document.querySelectorAll('select,input').forEach(e=>e.addEventListener('change',update));
document.getElementById('copy').addEventListener('click',async()=>{result.select();try{await navigator.clipboard.writeText(result.value);document.getElementById('status').textContent=' Copied';}catch(e){document.getElementById('status').textContent=' Press Ctrl+C or Command+C to copy the selected JSON';}});update();
</script></html>'''
    output.mkdir(parents=True, exist_ok=False)
    source.save(output / 'source.png')
    contact.save(output / 'contact.png')
    for name, image in assets:
        image.save(output / name)
    page = output / 'index.html'
    page.write_text(document, encoding='utf-8')
    return {'html': str(page), 'contact': str(output / 'contact.png'), 'actors': len(actors)}
