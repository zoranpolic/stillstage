from stillstage.cli import main
from stillstage.presets import PRESETS


def test_presets_lists_every_preset_with_a_description_and_usage(capsys):
    assert main(['presets']) == 0
    lines = capsys.readouterr().out.splitlines()
    for name in PRESETS:
        row = next(line for line in lines if line.split()[0] == name)
        assert row.split()[1] != 'scale'          # a plain-language description precedes the numbers
    assert any('shots.json' in line for line in lines)
