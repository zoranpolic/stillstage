"""Square-pixel encoder contracts; unittest-compatible and model/media-free."""
import ast
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock
ROOT = Path(__file__).resolve().parents[1] / 'stillstage'

class SquarePixelCommands(unittest.TestCase):
    def test_every_ffmpeg_encoder_declares_coded_display_aspect(self):
        expected = {'assemble.py': ('title_card', 'join_exact', 'finish_command'),
                    'fast2d.py': ('render_plan',), 'clips.py': ('render_clip',),
                    'talking.py': ('render_shot',),
                    'storyboard.py': ('render_clip', 'render_one'),
                    'rig/render.py': ('render_shot',)}
        count = 0
        for filename, names in expected.items():
            tree = ast.parse((ROOT / filename).read_text())
            functions = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
            for name in names:
                strings = [n.value for n in ast.walk(functions[name])
                           if isinstance(n, ast.Constant) and isinstance(n.value, str)]
                self.assertEqual(strings.count('libx264'), 1, (filename, name))
                self.assertNotIn('-aspect:v', strings)
                self.assertTrue(any('setsar=1' in value for value in strings), (filename, name))
                count += 1
        self.assertEqual(count, 9)

    def test_blender_renderers_explicitly_use_square_pixels(self):
        for filename in ('blender/motion_scene.py', 'rig/blender_renderer.py'):
            tree = ast.parse((ROOT / filename).read_text()); values = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                    for target in node.targets:
                        if isinstance(target, ast.Attribute) and target.attr in ('pixel_aspect_x', 'pixel_aspect_y'):
                            values[target.attr] = node.value.value
            self.assertEqual(values, {'pixel_aspect_x': 1.0, 'pixel_aspect_y': 1.0})

    def test_finish_does_not_guess_file_dimensions_from_res(self):
        from stillstage import assemble
        with tempfile.TemporaryDirectory() as directory:
            for res in (1080, 540, 104):
                args = assemble.finish_command(['-i', 'arbitrary-size.mp4'], 'output.mp4', 2, [], directory, res=res)
                self.assertEqual(args[args.index('-vf') + 1], 'setsar=1')
                self.assertNotIn('-aspect:v', args)
                self.assertEqual(args[-1], 'output.mp4')

    def test_finish_final_node_covers_caption_gutter_and_mixed(self):
        from stillstage import assemble
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(assemble, 'caption_png', return_value='captured.png'), \
             mock.patch.object(assemble, 'gutter_geometry', return_value={'picture': [0, 0, 184, 80]}):
            for layout, windows, gutter in (('overlay', (), False), ('gutter', (), False), ('overlay', ((0, 2),), True)):
                caps = [{'text': 'neutral', 'start': 0, 'end': 2, 'gutter': gutter}]
                args = assemble.finish_command(['-i', 'arbitrary-size.mp4'], 'output.mp4', 2, caps, directory, res=104, caption_layout=layout, gutter_windows=windows)
                graph = args[args.index('-filter_complex') + 1]
                self.assertTrue(graph.endswith('[v0]setsar=1[square_pixels]'))
                self.assertEqual(args[args.index('-map') + 1], '[square_pixels]')
                self.assertNotIn('-aspect:v', args)

    def test_imported_clip_preserves_existing_filter(self):
        from stillstage import clips
        calls = []
        with mock.patch.object(clips.subprocess, 'run', side_effect=lambda command, **kw: calls.append(command)):
            clips.render_clip({'src': 'input.mp4', 'frames': 2}, 'output.mp4', res=104)
        args = calls[0]
        self.assertNotIn('-aspect:v', args)
        self.assertIn('setsar=1', args[args.index('-vf') + 1])
        self.assertEqual(args[-1], 'output.mp4')

    def test_fast2d_keeps_raw_input_and_quality(self):
        from stillstage import fast2d
        commands = []
        class Encoder:
            def __init__(self, args, **kw):
                commands.append(args)
                self.stdin = io.BytesIO()
            def wait(self): return 0
        with mock.patch.object(fast2d, 'frames', return_value=iter(())), \
             mock.patch.object(fast2d.subprocess, 'Popen', side_effect=Encoder):
            fast2d.render_plan({'fps': 24, 'res': 104, 'out': 'output.mp4'})
        args = commands[0]
        self.assertEqual(args[args.index('-s') + 1], '184x104')
        self.assertNotIn('-aspect:v', args)
        self.assertEqual(args[args.index('-crf') + 1], '16')
        self.assertEqual(args[args.index('-vf') + 1], 'setsar=1')

    def test_odd_clip_dimensions_never_override_filter_sar(self):
        from stillstage import clips
        for tail in (False, True):
            calls = []
            shot = {'src': 'input.mp4', 'frames': 2, 'clip_seconds': 1/24}
            if tail: shot['after_still'] = 'tail.png'
            with mock.patch.object(clips.subprocess, 'run', side_effect=lambda command, **kw: calls.append(command)):
                clips.render_clip(shot, 'output.mp4', res=721)
            args = calls[0]
            self.assertNotIn('-aspect:v', args)
            graph = args[args.index('-filter_complex' if tail else '-vf') + 1]
            self.assertTrue(graph.endswith('setsar=1[o]') if tail else graph.endswith('setsar=1'))

    def test_rounded_storyboard_dimensions_keep_final_square_pixels(self):
        from stillstage import storyboard
        calls = []
        with mock.patch.object(storyboard.subprocess, 'run', side_effect=lambda command, **kw: calls.append(command)):
            storyboard.render_clip({'src': 'input.mp4', 'frames': 2}, 'output.mp4', res=721)
        args = calls[0]
        self.assertNotIn('-aspect:v', args)
        self.assertTrue(args[args.index('-filter_complex') + 1].endswith('setsar=1[o]'))

if __name__ == '__main__':
    unittest.main()
