import json
import pytest
from stillstage import cli, talking_sync_command


def test_dispatch_json_and_advisory_summary(monkeypatch,capsys):
    calls=[]
    def inspect(*args,**kwargs):
        calls.append((args,kwargs))
        return {'status':'measured','shots':[{'timing':{'status':'unknown'}}],
                'vocal_binding':'user_supplied_vocal_unbound_to_historical_cut','picture_scoring':'unavailable'}
    monkeypatch.setattr(talking_sync_command,'analyze_cut_timing',inspect)
    assert cli.main(['talking-sync','cut','--spec','spec.json','--vocals','voice.wav'])==0
    output=capsys.readouterr()
    assert calls==[(('cut',),{'spec_path':'spec.json','vocals_path':'voice.wav'})]
    assert json.loads(output.out)['picture_scoring']=='unavailable'
    assert 'advisory' in output.err and 'film0' in output.err


@pytest.mark.parametrize('args',[[],['--spec','spec.json'],['--vocals','voice.wav']])
def test_required_bindings_before_helper(monkeypatch,args):
    monkeypatch.setattr(talking_sync_command,'analyze_cut_timing',lambda *a,**k:pytest.fail('helper called'))
    with pytest.raises(SystemExit) as error:cli.main(['talking-sync','cut']+args)
    assert error.value.code==2


def test_failure_leaves_stdout_empty(monkeypatch,capsys):
    def reject(*args,**kwargs):raise ValueError('track identity mismatch')
    monkeypatch.setattr(talking_sync_command,'analyze_cut_timing',reject)
    with pytest.raises(SystemExit):cli.main(['talking-sync','cut','--spec','spec.json','--vocals','voice.wav'])
    output=capsys.readouterr()
    assert output.out=='' and 'track identity mismatch' in output.err


def test_nonfinite_json_not_published(monkeypatch,capsys):
    monkeypatch.setattr(talking_sync_command,'analyze_cut_timing',lambda *a,**k:{'bad':float('nan')})
    with pytest.raises(SystemExit):cli.main(['talking-sync','cut','--spec','spec.json','--vocals','voice.wav'])
    assert capsys.readouterr().out==''
