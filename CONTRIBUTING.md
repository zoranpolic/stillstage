# Testing

Install the development dependencies with `python -m pip install -e '.[dev]'`.
The ordinary suite needs no cutout models or model downloads:

```sh
python -m pytest -m 'not blender' --strict-markers -rs
```

Tests that really encode or probe media must skip when either `shutil.which('ffmpeg')`
or `shutil.which('ffprobe')` is absent. Mocked command-construction tests should still run.
Check this explicitly before submitting a change:

```sh
python tools/no_media_tests.py -m 'not blender' --strict-markers -rs
```

That runner hides command-line tools with an empty temporary PATH before collection.
A runtime audit hook rejects direct FFmpeg/FFprobe launches, including absolute paths,
and reports a failure even if a test catches the exception. It checks actual process
launches, so harmless command strings and mocked subprocess calls are not rejected.
The hook also recognizes literal shell command positions; it is a regression aid,
not a security sandbox for arbitrary scripts or descendant processes.

The dedicated no-media CI job runs this check. It deliberately skips media integration
fixtures; its passing result is **not** media-enabled coverage. The ordinary CI job does
not install FFmpeg either, so use the skip summary rather than assuming those fixtures ran.
For a media-enabled local or Linux run, verify both `ffmpeg -version` and `ffprobe -version`
first, then run the ordinary suite above and retain its skip summary. Optional Blender
coverage remains a separate manual workflow. Do not replace existing media-enabled
results with a no-media run when reporting coverage.
