"""stillstage command line."""
import argparse, json, sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog='stillstage', description='Turn still pictures and a shot list into a moving first cut.')
    sub = ap.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('cut', help='shot list -> first-cut.mp4 with captions and a QA report')
    c.add_argument('shots'); c.add_argument('out')
    c.add_argument('--backend', default='local', help="'local' or package.module:factory")
    c.add_argument('--workers', type=int, default=3); c.add_argument('--res', type=int, default=1080)
    c.add_argument('--limit', type=int, default=0, help='only the first N shots')
    c.add_argument('--font'); c.add_argument('--no-smear', action='store_true')

    p = sub.add_parser('prep', help='still -> actor layers + clean plate')
    p.add_argument('image'); p.add_argument('out'); p.add_argument('--model', default='u2net')
    p.add_argument('--overwrite', action='store_true', help='replace the contents of a non-empty output folder')

    m = sub.add_parser('motion', help='prepared layers -> one moving shot')
    m.add_argument('layers'); m.add_argument('out'); m.add_argument('--seconds', type=float, default=5)
    m.add_argument('--preset', default='push'); m.add_argument('--fps', type=int, default=24); m.add_argument('--res', type=int, default=1080)

    v = sub.add_parser('visemes', help='vocal stem -> mouth poses + blinks for a rig')
    v.add_argument('wav'); v.add_argument('out'); v.add_argument('--fps', type=int, default=24); v.add_argument('--seed', type=int, default=7)

    s = sub.add_parser('smearscan', help='flag cutout smears in rendered still shots')
    s.add_argument('shots'); s.add_argument('run_dir'); s.add_argument('--threshold', type=float, default=0.6)

    sub.add_parser('presets', help='list camera presets')
    a = ap.parse_args(argv)

    if a.cmd == 'cut':
        from .cut import cut
        rep = cut(a.shots, a.out, a.backend, a.workers, a.res, a.limit, a.font, not a.no_smear)
        print(json.dumps(rep, indent=1))
        return 0 if rep['clock_ok'] and not rep['dark_top_frames'] and not rep['dark_bottom_frames'] else 1
    if a.cmd == 'prep':
        from . import prep
        sc = prep.prepare(a.image, a.out, prep._session(a.model), overwrite=a.overwrite)
        print(len(sc['actors']), 'actors')
    elif a.cmd == 'motion':
        from .motion import render_shot
        render_shot(a.layers, int(round(a.seconds * a.fps)), a.out, a.preset, a.fps, a.res)
    elif a.cmd == 'visemes':
        from . import visemes
        track = visemes.poses_from_states(visemes.states_from_wav(a.wav, a.fps), a.fps, a.seed)
        with open(a.out, 'w') as f:
            json.dump(track, f)
        print(len(track['poses']), 'frames')
    elif a.cmd == 'smearscan':
        import glob, os
        from .cut import load_spec
        from .qa import smearscan
        spec = load_spec(a.shots)
        clips = [(glob.glob(os.path.join(a.run_dir, 'clips', f'{i:03d}-*.mp4')) or [None])[0] for i in range(len(spec['shots']))]
        rep = smearscan(spec['shots'], clips, os.path.join(a.run_dir, 'smear'), a.threshold)
        print(json.dumps({'flagged': rep['flagged']}))
    elif a.cmd == 'presets':
        from .presets import PRESETS
        for k, v in PRESETS.items():
            print(f'{k:6s} scale {v[0]:.2f}->{v[1]:.2f}  x {v[2]:+.3f}->{v[3]:+.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
