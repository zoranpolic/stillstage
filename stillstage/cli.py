"""stillstage command line."""
import argparse, json, sys


def _resolution(value):
    from .util import validate_resolution
    try:
        return validate_resolution(int(value))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(f'invalid resolution: {error}') from None


def _mouth_patch_box(value):
    try:
        parts = [int(v.strip()) for v in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("box must be four comma-separated integers: x,y,w,h")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("box must be four comma-separated integers: x,y,w,h")
    return parts


def main(argv=None):
    ap = argparse.ArgumentParser(prog='stillstage', description='Turn still pictures and a shot list into a moving first cut.')
    from . import __version__
    ap.add_argument('--version', action='version', version=f'stillstage {__version__}')
    sub = ap.add_subparsers(dest='cmd', required=True)

    mp = sub.add_parser('mouth-patch', help='make a model-free clean patch from a binary mouth mask')
    mp.add_argument('still')
    mp.add_argument('--box', required=True, type=_mouth_patch_box)
    mp.add_argument('--mask', required=True)
    mp.add_argument('--out', help='new PNG path; default: source stem + -mouth-patch.png')
    mp.add_argument('--fill', choices=('ring-median', 'strokes'), default='ring-median',
                    help='ring-median: one flat colour over the mask; strokes: inpaint only the dark lines inside the mask, keep other pixels')

    doctor = sub.add_parser('doctor', help='check dependencies and existing weights without downloading or running models')
    doctor.add_argument('--json', action='store_true', help='print a machine-readable report')

    w = sub.add_parser('watch', help='rebuild serial draft previews when input content changes')
    w.add_argument('shots'); w.add_argument('--out')
    w.add_argument('--font', help='explicit font file, watched by content for captions and titles')
    w.add_argument('--res', type=_resolution, default=540); w.add_argument('--backend', default='local')
    w.add_argument('--storyboard', action='store_true', help='publish a model-free layout storyboard before each real preview')
    w.add_argument('--camera-hints', action='store_true', help='label each storyboard frame with its requested or automatic camera (not evaluated framing)')
    w.add_argument('--poll', type=float, default=1.); w.add_argument('--debounce', type=float, default=1.)

    plan = sub.add_parser('plan', help='CSV shot timings, or a folder of stills -> shots.json (no rendering)')
    plan.add_argument('csv', help='CSV plan, or a folder of still images (name order)'); plan.add_argument('out')
    plan.add_argument('--seconds', type=float, default=4.0, help='folder input: seconds per still')
    plan.add_argument('--total', type=float, default=None, help='folder input: total seconds, split evenly')
    plan.add_argument('--fps', type=int, default=24)
    plan.add_argument('--music', help='supplied PCM WAV for optional onset-aligned boundaries')
    plan.add_argument('--snap-frames', type=int, default=None, help='maximum boundary shift (default: 3 with --music)')
    plan.add_argument('--overwrite', action='store_true', help='replace an existing output JSON')

    q = sub.add_parser('quick', help='folder of stills [+ song WAV] -> planned and cut first-cut.mp4 in one step')
    q.add_argument('folder'); q.add_argument('out')
    q.add_argument('--music', help='PCM WAV: soundtrack, total length, and cuts nudged to nearby loudness rises')
    q.add_argument('--seconds', type=float, default=4.0, help='seconds per still without music')
    q.add_argument('--total', type=float, default=None, help='total seconds, split evenly')
    q.add_argument('--fps', type=int, default=24)
    q.add_argument('--font', help='chosen font file for captions and titles; forwarded to cut')
    q.add_argument('--draft', action='store_true', help='540p ultrafast preview (see cut --draft)')
    q.add_argument('--storyboard', action='store_true',
                   help='model-free layout/timing preview in out/storyboard (see cut --storyboard)')
    q.add_argument('--camera-hints', action='store_true', help='label each storyboard frame with its requested or automatic camera (not evaluated framing)')
    q.add_argument('--overwrite', action='store_true', help='replace an existing out/shots.json')
    e = sub.add_parser('export', help='explicit rendered clips -> editor timeline, EDL and SRT')
    e.add_argument('shots'); e.add_argument('clips', help='JSON list of rendered clip paths, relative to this file')
    e.add_argument('out')

    c = sub.add_parser('cut', help='shot list -> first-cut.mp4 with captions and a QA report')
    c.add_argument('shots'); c.add_argument('out')
    c.add_argument('--backend', default='local', help="'local' or package.module:factory")
    c.add_argument('--renderer', default=None, choices=['fast2d', 'blender'],
                   help='still-shot renderer: fast2d (2D compositing, no Blender needed) or blender')
    c.add_argument('--workers', type=int, default=None, help='prep/render threads (default: 6, or fewer on smaller machines)'); c.add_argument('--res', type=_resolution, default=None)
    c.add_argument('--limit', type=int, default=0, help='only the first N shots')
    c.add_argument('--changed', action='store_true', help='reuse verified unchanged local still and imported clips; report reused/rendered indexes')
    c.add_argument('--draft', action='store_true', help='540p fast2d ultrafast preview; skips post-render smear only')
    c.add_argument('--storyboard', action='store_true',
                   help='model-free 540p preview of order, timing and captions: each still shown whole, no actor '
                        'motion, no cutouts; not release-quality')
    c.add_argument('--camera-hints', action='store_true', help='label each storyboard frame with its requested or automatic camera (not evaluated framing)')
    c.add_argument('--font'); c.add_argument('--no-smear', action='store_true')

    p = sub.add_parser('prep', help='still -> actor layers + clean plate')
    p.add_argument('image'); p.add_argument('out'); p.add_argument('--model', default='isnet-general-use,u2net', help='rembg model, or a comma-separated list (best cutout wins)')
    p.add_argument('--overwrite', action='store_true', help='replace the contents of a non-empty output folder')

    m = sub.add_parser('motion', help='prepared layers -> one moving shot')
    m.add_argument('layers'); m.add_argument('out'); m.add_argument('--seconds', type=float, default=5)
    m.add_argument('--preset', help='camera preset (default: composition auto-choice)'); m.add_argument('--fps', type=int, default=24); m.add_argument('--res', type=_resolution, default=1080)
    m.add_argument('--renderer', default='fast2d', choices=['fast2d', 'blender'])

    v = sub.add_parser('visemes', help='vocal stem -> mouth poses + blinks for a rig')
    v.add_argument('wav'); v.add_argument('out'); v.add_argument('--fps', type=int, default=24); v.add_argument('--seed', type=int, default=7)

    t = sub.add_parser('talking', help='plain still + poses -> bounded mouth-warp PNG frames')
    t.add_argument('image'); t.add_argument('track'); t.add_argument('out')
    region = t.add_mutually_exclusive_group(required=True)
    region.add_argument('--mouth-box', nargs=4, type=int, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    region.add_argument('--estimate-mouth', action='store_true', help='unverified single-frontal-face estimate')
    t.add_argument('--strength', type=float, default=1.)

    s = sub.add_parser('smearscan', help='flag cutout smears in rendered still shots')
    s.add_argument('shots'); s.add_argument('run_dir'); s.add_argument('--threshold', type=float, default=0.6)

    o = sub.add_parser('overrides', help='prepared layers -> offline numbered override helper')
    o.add_argument('layers'); o.add_argument('out')

    reveal = sub.add_parser('reveal-map', help='candidate source-grid guide and critical-region measurements from explicit layers')
    reveal.add_argument('spec')
    reveal.add_argument('--shot', required=True)
    reveal.add_argument('--layers', required=True)
    reveal.add_argument('--scale', type=float, help='one candidate scale in [0,1]; default: 1,.6,.35')
    reveal.add_argument('--out', required=True, help='fresh PNG path; companion PNG.json is also created')

    sync = sub.add_parser('talking-sync', help='advisory pose-window activity versus explicitly supplied film-aligned vocals')
    sync.add_argument('cut_dir')
    sync.add_argument('--spec', required=True, help='exact original shot-list bytes matching report provenance')
    sync.add_argument('--vocals', required=True, help='explicit WAV; sample zero is assumed film zero, including title')

    zones = sub.add_parser('caption-zones', help='inspect explicit prepared layers; owner candidates require author acceptance')
    zones.add_argument('spec')
    zones.add_argument('--shot', required=True, help='exact unique still-shot name')
    zones.add_argument('--layers', required=True, help='explicit existing prepared directory; not a verified final-cut selection')
    zones.add_argument('--regions', help='proposed region JSON; conflicts with inline caption_protection')

    sub.add_parser('presets', help='list camera presets with what each does')
    a = ap.parse_args(argv)

    if a.cmd == 'reveal-map':
        import math
        if a.scale is not None and (not math.isfinite(a.scale) or not 0 <= a.scale <= 1):
            ap.error('scale must be finite in [0,1]')
        from .reveal_map_io import capture_reveal_inputs, reveal_map_diagnostic
        from .helper_publication import publish_reveal_map
        try:
            capsule = capture_reveal_inputs(a.spec, a.shot, layers=a.layers)
            png, report = reveal_map_diagnostic(capsule, scale=a.scale)
            receipt = publish_reveal_map(png, report, a.out, protected_inputs=capsule.protected_paths)
            payload = json.dumps(dict(receipt, diagnostics=report), indent=2, allow_nan=False)
        except (OSError, ValueError) as exc:
            faults = getattr(exc, 'cleanup_faults', None)
            if faults:
                try:
                    details = json.dumps(faults, allow_nan=False)
                except (TypeError, ValueError, OverflowError, RecursionError):
                    details = 'unavailable'
                print('cleanup/recovery details: ' + details, file=sys.stderr)
            ap.error(str(exc))
        print(payload)
        return 0

    if a.cmd == 'talking-sync':
        from .talking_sync_command import analyze_cut_timing
        try:
            report = analyze_cut_timing(a.cut_dir, spec_path=a.spec, vocals_path=a.vocals)
            payload = json.dumps(report, indent=2, allow_nan=False)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        print(payload)
        print('advisory: %d talking windows; supplied vocal sample0 assumed film0; '
              'historical vocal binding and picture scoring unavailable' % len(report.get('shots', [])), file=sys.stderr)
        return 0

    if a.cmd == 'caption-zones':
        from .caption_zone_io import analyze_caption_zones
        try:
            report = analyze_caption_zones(a.spec, a.shot, layers=a.layers, regions_path=a.regions)
            payload = json.dumps(report, indent=2, allow_nan=False)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        print(payload)
        return 0

    if a.cmd == 'mouth-patch':
        from .mouth_patch import create_patch
        try:
            report = create_patch(a.still, a.box, a.mask, a.out, **({'fill': a.fill} if a.fill != 'ring-median' else {}))
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        print(json.dumps(report, indent=2))
        return 0

    if a.cmd == 'doctor':
        from .doctor import inspect_environment, format_text
        report = inspect_environment()
        print(json.dumps(report) if a.json else format_text(report))
        return 0 if report['ok'] else 1
    if a.cmd == 'export':
        from pathlib import Path
        from .editor_export import export_editor
        try:
            manifest = Path(a.clips).resolve()
            paths = json.loads(manifest.read_text(encoding='utf-8'))
            if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
                raise ValueError('clips JSON must be a list of paths')
            paths = [manifest.parent / p for p in paths]
            spec = json.loads(Path(a.shots).read_text(encoding='utf-8'))
            print(json.dumps(export_editor(spec, paths, a.out)))
        except (OSError, ValueError, KeyError) as exc:
            ap.error(str(exc))
        return 0
    if a.cmd == 'watch':
        from .watch import watch
        options = dict(res=a.res, backend=a.backend, poll=a.poll, debounce=a.debounce)
        if a.camera_hints and not a.storyboard:
            print('watch: --camera-hints needs --storyboard', file=sys.stderr)
            return 2
        if a.storyboard:
            options['storyboard'] = True
        if a.camera_hints:
            options['camera_hints'] = True
        if a.font is not None:
            options['font_path'] = a.font
        watch(a.shots, a.out, **options)
        return 0
    if a.cmd == 'quick':
        if a.draft and a.storyboard:
            print('quick: choose --draft or --storyboard, not both', file=sys.stderr)
            return 2
        if a.camera_hints and not a.storyboard:
            print('quick: --camera-hints needs --storyboard', file=sys.stderr)
            return 2
        from pathlib import Path
        from .plan import plan_dir
        from .cut import cut
        folder, out = Path(a.folder).resolve(), Path(a.out).resolve()
        if out == folder or folder in out.parents or out in folder.parents:
            print('quick: the output folder must be outside the stills folder (and not contain it)', file=sys.stderr)
            return 2
        if out.exists() and not out.is_dir():
            print(f'quick: output is not a directory: {out}', file=sys.stderr)
            return 2
        try:
            font_path = str(Path(a.font).expanduser().resolve()) if a.font is not None else None
        except (OSError, RuntimeError, TypeError) as exc:
            print(f'quick: cannot resolve font path: {exc}', file=sys.stderr)
            return 2
        shots = out / 'shots.json'
        from .plan import IMAGE_SUFFIXES
        inputs = {'folder': str(folder), 'fps': a.fps, 'seconds': a.seconds, 'total': a.total,
                  'music': str(Path(a.music).resolve()) if a.music else None,
                  'stills': sorted((p.name for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES),
                                   key=str.casefold) if folder.is_dir() else None}
        if font_path is not None:
            inputs['font'] = font_path
        if a.camera_hints:
            inputs['camera_hints'] = True   # recorded only when set, so older quick.json files still match
        # A folder holding only an earlier quick draft (its plan, draft/ and the shared matting/) is ours:
        # cut again from that plan, so a normal cut after a draft reuses the draft's model mattes.
        follow_on = (not a.overwrite and out.is_dir()
                     and any((out / d / 'report.json').is_file() for d in ('draft', 'storyboard'))
                     and shots.is_file()
                     and {p.name for p in out.iterdir()} <= {'shots.json', 'draft', 'storyboard', 'matting', 'quick.json'})
        if follow_on:
            try:
                before = json.loads((out / 'quick.json').read_text())
            except (OSError, ValueError):
                before = None
            if isinstance(before, dict) and not a.storyboard:
                before = {k: v for k, v in before.items() if k != 'camera_hints'}   # a storyboard-only label
            if before != inputs:
                print(f'quick: the stills folder or options differ from the earlier preview in {out}; '
                      'pass --overwrite to plan again', file=sys.stderr)
                return 2
        elif shots.exists() and not a.overwrite:
            print(f'quick: {shots} exists (maybe edited); refine with `stillstage cut {shots} {out} --changed` '
                  '(re-renders only the shots you changed) or pass --overwrite to plan again', file=sys.stderr)
            return 2
        elif out.is_dir() and any(out.iterdir()) and not a.overwrite:
            print(f'quick: output directory is not empty: {out}; pass --overwrite explicitly', file=sys.stderr)
            return 2
        out.mkdir(parents=True, exist_ok=True)
        try:
            if follow_on:
                spec = json.load(open(shots))
                print(f'quick: cutting again from {shots} (kept from the earlier preview)', file=sys.stderr)
            else:
                spec = plan_dir(folder, shots, a.fps, seconds=a.seconds, total=a.total, overwrite=a.overwrite,
                                music=a.music)
                (out / 'quick.json').write_text(json.dumps(inputs, indent=1))
        except (OSError, ValueError) as exc:
            print(f'quick: {exc}', file=sys.stderr)
            return 2
        target = out / 'storyboard' if a.storyboard else (out / 'draft' if a.draft else out)
        target.mkdir(exist_ok=True)
        import os
        saved = os.environ.get('STILLSTAGE_ALPHA_CACHE_DIR')
        if not saved:   # draft and normal share out/matting (an empty value counts as unset)
            os.environ['STILLSTAGE_ALPHA_CACHE_DIR'] = str(out / 'matting')
        try:
            font_options = {'font_path': font_path} if font_path is not None else {}
            hint_options = {'camera_hints': True} if a.camera_hints else {}
            report = cut(str(shots), str(target), draft=a.draft, storyboard=a.storyboard, **font_options, **hint_options)
        finally:
            if saved is None:
                os.environ.pop('STILLSTAGE_ALPHA_CACHE_DIR', None)
            elif not saved:
                os.environ['STILLSTAGE_ALPHA_CACHE_DIR'] = saved
        ok = report['clock_ok'] and not report['dark_top_frames'] and not report['dark_bottom_frames']
        print(f"{len(spec['shots'])} shots, {report['frames']} frames, clock {'ok' if report['clock_ok'] else 'FAILED'}, "
              f"edges {'ok' if not (report['dark_top_frames'] or report['dark_bottom_frames']) else 'FAILED'}, "
              f"{report['total_s']:.1f} s -> {target / 'first-cut.mp4'}")
        if report.get('review_sheet'):
            print(f"review first: {report['review_sheet']}")
        return 0 if ok else 1
    if a.cmd == 'plan':
        from .plan import plan_csv
        try:
            if a.snap_frames is not None and not a.music:
                raise ValueError('--snap-frames requires --music')
            snap = 3 if a.snap_frames is None else a.snap_frames
            if __import__("pathlib").Path(a.csv).is_dir():
                from .plan import plan_dir
                spec = plan_dir(a.csv, a.out, a.fps, seconds=a.seconds, total=a.total, overwrite=a.overwrite,
                                music=a.music, snap_frames=snap)
            else:
                spec = plan_csv(a.csv, a.out, a.fps, overwrite=a.overwrite, music=a.music, snap_frames=snap)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        print(f"{len(spec['shots'])} shots, {sum(s['frames'] for s in spec['shots'])} frames")
        if 'music_timing' in spec:
            print(json.dumps(spec['music_timing']))
    elif a.cmd == 'cut':
        from .cut import cut
        rep = cut(a.shots, a.out, a.backend, a.workers, a.res, a.limit, a.font, not a.no_smear, a.renderer, changed=a.changed, draft=a.draft,
                  storyboard=a.storyboard, camera_hints=a.camera_hints)
        print(json.dumps(rep, indent=1))
        edges_ok = not (rep['dark_top_frames'] or rep['dark_bottom_frames'])
        # The full report stays on stdout (and in out/report.json); a person at the terminal gets quick's summary.
        print(f"{rep['shots']} shots, {rep['frames']} frames, clock {'ok' if rep['clock_ok'] else 'FAILED'}, "
              f"edges {'ok' if edges_ok else 'FAILED'}, {rep['total_s']:.1f} s -> {rep['out']}", file=sys.stderr)
        if rep.get('review_sheet'):
            print(f"review first: {rep['review_sheet']}", file=sys.stderr)
        return 0 if rep['clock_ok'] and edges_ok else 1
    if a.cmd == 'prep':
        from . import prep
        sc = prep.prepare(a.image, a.out, prep._session(a.model), overwrite=a.overwrite)
        print(len(sc['actors']), 'actors')
    elif a.cmd == 'motion':
        from .motion import render_shot
        render_shot(a.layers, int(round(a.seconds * a.fps)), a.out, a.preset, a.fps, a.res, renderer=a.renderer)
    elif a.cmd == 'visemes':
        from . import visemes
        track = visemes.poses_from_states(visemes.states_from_wav(a.wav, a.fps), a.fps, a.seed)
        with open(a.out, 'w') as f:
            json.dump(track, f)
        print(len(track['poses']), 'frames')
    elif a.cmd == 'talking':
        from .talking import render_talking
        with open(a.track) as f:
            track = json.load(f)
        print(json.dumps(render_talking(a.image, track, a.out, a.mouth_box, a.estimate_mouth, a.strength), indent=2))
    elif a.cmd == 'smearscan':
        import glob, os
        from .cut import load_spec
        from .qa import smearscan
        spec = load_spec(a.shots)
        clips = [(glob.glob(os.path.join(a.run_dir, 'clips', f'{i:03d}-*.mp4')) or [None])[0] for i in range(len(spec['shots']))]
        rep = smearscan(spec['shots'], clips, os.path.join(a.run_dir, 'smear'), a.threshold)
        print(json.dumps({'flagged': rep['flagged']}))
    elif a.cmd == 'overrides':
        from .overrides import build_override_helper
        print(json.dumps(build_override_helper(a.layers, a.out), indent=1))
    elif a.cmd == 'presets':
        from .presets import PRESETS
        notes = {'full': 'widest still camera', 'push': 'slow zoom in', 'pull': 'slow zoom out',
                 'panL': 'camera moves left', 'panR': 'camera moves right', 'hold': 'almost still, slight drift',
                 'pushL': 'zoom in, camera moves left', 'pushR': 'zoom in, camera moves right'}
        for k, v in PRESETS.items():
            print(f'{k:6s} {notes.get(k, ""):28s} scale {v[0]:.2f}->{v[1]:.2f}  x {v[2]:+.3f}->{v[3]:+.3f}')
        print('scale: nominal visible width as a fraction of the picture width (framing and the 16:9 frame may '
              'limit it); x: nominal horizontal offset from centre, as a fraction of the width. Set "preset" per shot '
              'in shots.json, or omit it (or use null) to choose from the picture; in a CSV plan, leave the preset '
              'cell empty.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
