# Example preview

`preview.gif` is an actual silent stillstage 0.2 pipeline output, made only from
the existing procedural example art. The shot list includes captions and two
eight-frame incoming dissolves, with a frame-exact 312-frame / 13-second result
at 24 fps. The GIF is a 480×270, 10 fps derivative, below 2 MB; it is not a
demonstration of full character animation or accurate speech.

From a checkout with the rendering dependencies installed:

```bash
stillstage cut docs/preview-shots.json out-preview --workers 2 --res 360
ffmpeg -n -i out-preview/first-cut.mp4 -filter_complex 'fps=10,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3' -loop 0 out-preview/preview.gif
```

Use a fresh output directory. Cutout models may download on first use.
Inspect the result and `report.json` before replacing a documentation asset.
Automatic source-plate fallbacks can trade figure motion for intact artwork.
