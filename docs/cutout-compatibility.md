# Cutout compatibility

The `cutout` and `all` extras accept `rembg` from 2.0.61 to 2.0.91. The two ends of that range are the
versions it has been run with (2.0.61 with ONNX Runtime 1.19.2, and 2.0.91 with ONNX Runtime 1.32). Versions
in between are not all tested. Some tested environments produced softer matte edges; the model,
libraries and host can all affect the result. Framing therefore follows faint hair-like regions
connected to a confident one.

The small synthetic fixtures in `tests/fixtures/matting/` test that policy through the real `prepare` path
with mocked model sessions. They are not model-inference comparisons between versions.

For repeatable comparisons, use the CPU execution provider (stillstage's default) and keep the matting
provenance that every scene and cut report records: model names and library versions.
