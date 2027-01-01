# Export rendered clips for editors

After rendering, supply the actual clips explicitly:

```sh
stillstage export shots.json clips.json editor-export
```

`clips.json` is a JSON list of video paths in shot-list order. Paths resolve relative
to this manifest, not the shot list. Include the rendered title clip first when
there is a title. The tool never guesses clip names or locations. It checks every
clip with ffprobe: decoded frame count and average video rate must match the shot
exactly. Missing clips, mismatched rates/counts and fractional/drop-frame rates are
rejected. Current support is integer 24 or 25 fps, NDF, at most 999 events and a
timeline shorter than 24 hours. Use constant-frame-rate source clips.

The new output directory contains `timeline.edl`, `captions.srt` and a timeline.
With OpenTimelineIO already installed, the timeline is `timeline.otio`; otherwise
it is `timeline.json`, a documented stillstage interchange record, **not** a fake
OTIO file or a file an editor can directly import. No dependency is downloaded.
The JSON records fps, total frames, clip URLs, lengths and half-open record ranges.
The Python API is `export_editor(spec, clip_paths, output_dir)` in
`stillstage.editor_export`.

CMX3600 EDL uses sequential eight-character reel names, zero-based record timecode
and source-in zero with source-out equal to the clip length. Actual rendered media basenames appear in `FROM CLIP NAME`; logical shot names
and file URLs are carried as separate comments; editors may require manual media relinking. Keep
the clips in place. These local exports intentionally contain your clip URLs;
check them before sharing. Shot names must be printable ASCII for EDL comments. Media basenames must not
contain control characters.
No claim of a tested DaVinci or Premiere import is made.

Exports contain a **video-only straight-cut timeline**. Non-cut incoming
transitions are rejected because final blends are not baked into the per-shot
clips. Add score/audio separately in your editor; SRT captions are separate, not
burned in. Existing half-open caption boundaries are converted to nearest
milliseconds, without subtracting a frame from end times. Multiline cue text is
preserved except blank lines (which would split an SRT cue). Caption windows must
be ordered and within the timeline. Existing export directories are refused.
No original clip, score or source image is modified.
