"""Resolution preflight: no encoder, model or output required."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

class ResolutionPreflight(unittest.TestCase):
    def test_supported_dimensions_preserved(self):
        from stillstage.util import validate_resolution
        for height,width in ((104,184),(108,192),(500,888),(540,960),(720,1280),(1080,1920)):
            self.assertEqual(validate_resolution(height),height)
            self.assertEqual(height*16//9,width)

    def test_invalid_types_and_dimensions(self):
        from stillstage.util import validate_resolution
        for value in (True,False,None,0,-2,1,721,10,540.0,'540',float('inf')):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,'resolution'):
                validate_resolution(value)

    def test_cli_refuses_before_outputs(self):
        from stillstage.cli import main
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'never-created'
            for command in (['cut','missing.json',str(output)],['watch','missing.json','--out',str(output)],['motion','missing-layers',str(output)]):
                for value in ('721','0','-2','10','abc'):
                    errors=io.StringIO()
                    with contextlib.redirect_stderr(errors),self.assertRaises(SystemExit) as error:
                        main(command+['--res',value])
                    self.assertEqual(error.exception.code,2)
                    self.assertIn('resolution',errors.getvalue())
                    self.assertFalse(output.exists())

    def test_cut_api_rejects_before_spec_or_output(self):
        from stillstage.cut import cut
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'never-created'
            with self.assertRaisesRegex(ValueError,'resolution'):
                cut('missing.json',str(output),res=721)
            self.assertFalse(output.exists())

    def test_motion_api_rejects_before_source_or_output(self):
        from stillstage.motion import render_shot
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'never-created.mp4'
            with self.assertRaisesRegex(ValueError,'resolution'):
                render_shot('missing-layers',2,str(output),res=721)
            self.assertFalse(output.exists())

    def test_watch_api_rejects_before_source_or_output(self):
        from stillstage.watch import watch
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/'never-created'
            with self.assertRaisesRegex(ValueError,'resolution'):
                watch('missing.json',str(output),res=10)
            self.assertFalse(output.exists())

if __name__=='__main__': unittest.main()
