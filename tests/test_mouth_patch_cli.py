import json
import pytest
from stillstage.cli import main


def test_forward_and_json(monkeypatch, capsys):
    from stillstage import mouth_patch
    calls = []
    def create(*args):
        calls.append(args)
        return {'manual_verification_required': True}
    monkeypatch.setattr(mouth_patch, 'create_patch', create)
    assert main(['mouth-patch', 'face.png', '--box', '1, 2,30,40', '--mask', 'mask.png', '--out', 'new.png']) == 0
    assert calls == [('face.png', [1, 2, 30, 40], 'mask.png', 'new.png')]
    assert json.loads(capsys.readouterr().out)['manual_verification_required'] is True


@pytest.mark.parametrize('box', ['1,2,3', '1,2,3,4,5', '1,2,3.5,4', 'a,2,3,4'])
def test_bad_box(box):
    with pytest.raises(SystemExit) as exc:
        main(['mouth-patch', 'face.png', '--box', box, '--mask', 'mask.png'])
    assert exc.value.code == 2


def test_friendly_core_error(monkeypatch, capsys):
    from stillstage import mouth_patch
    def fail(*args):
        raise ValueError('mask must be binary')
    monkeypatch.setattr(mouth_patch, 'create_patch', fail)
    with pytest.raises(SystemExit) as exc:
        main(['mouth-patch', 'face.png', '--box', '1,2,30,40', '--mask', 'mask.png'])
    assert exc.value.code == 2
    assert 'mask must be binary' in capsys.readouterr().err
