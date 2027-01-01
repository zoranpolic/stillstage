# Render backends

Commands below run from the repository root. [Documentation index](../README.md#documentation).

## Render farms

`--backend package.module:factory` swaps the local renderer for your own. The factory returns an object with
`render_stills(shots, out_dir, fps, res) -> list[str | None]`, one clip path per shot or `None` to fall back.

