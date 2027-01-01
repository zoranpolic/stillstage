"""Deterministic advisory cmap checks; no raster/media/model/network work."""
import json
import pytest
from stillstage import doctor,util,cli

def fonts(monkeypatch,coverage,existing=('latin.ttf','serbian.ttf')):
    monkeypatch.delenv('STILLSTAGE_FONT',raising=False)
    monkeypatch.setattr(util,'FONT_CANDIDATES',list(existing))
    real_isfile=util.os.path.isfile
    fake=set(existing)|{'latin.ttf','serbian.ttf'}
    # fake only the fixture font names: on Python 3.14+ Path.is_file() also calls os.path.isfile
    monkeypatch.setattr(util.os.path,'isfile',lambda path:path in existing if path in fake else real_isfile(path))
    monkeypatch.setattr(util,'_cmap',lambda path:[])
    monkeypatch.setattr(util,'covers',coverage)
    monkeypatch.setattr(doctor.platform,'node',lambda:'test-host')

def test_automatic_coverage_selects_by_sample(monkeypatch):
    fonts(monkeypatch,lambda path,text:path=='serbian.ttf' or text.isascii())
    result=doctor._font_coverage();rows={r['name']:r for r in result['samples']}
    assert result['host']=='test-host' and result['advisory'] is True
    assert rows['latin']['selected_font']=='latin.ttf'
    assert rows['serbian-latin']['selected_font']==rows['serbian-cyrillic']['selected_font']=='serbian.ttf'
    assert all(r['covers_sample'] is True and r['selection']=='automatic' and 'warning' not in r for r in rows.values())

def test_environment_choice_is_not_overridden(monkeypatch):
    fonts(monkeypatch,lambda path,text:path=='serbian.ttf')
    monkeypatch.setenv('STILLSTAGE_FONT','latin.ttf')
    result=doctor._font_coverage();assert result['environment_font']=='latin.ttf'
    for row in result['samples']:
        assert row['selection']=='environment' and row['selected_font']=='latin.ttf' and row['covers_sample'] is False
        assert 'warning' in row and 'candidate_warning' not in row
        assert any(c['path']=='serbian.ttf' and c['covers_sample'] is True for c in row['checked_fonts'])

def test_invalid_environment_falls_back(monkeypatch):
    fonts(monkeypatch,lambda *a:True);monkeypatch.setenv('STILLSTAGE_FONT','missing.ttf')
    assert all(r['selection']=='automatic' and r['selected_font']=='latin.ttf' for r in doctor._font_coverage()['samples'])

def test_builtin_and_unreadable_cmap_unknown(monkeypatch):
    fonts(monkeypatch,lambda *a:False,existing=())
    for row in doctor._font_coverage()['samples']:
        assert row['selected_font'] is None and row['covers_sample'] is None and row['selection']=='pillow-default'
        assert 'warning' in row and 'candidate_warning' in row
    fonts(monkeypatch,lambda *a:False)
    monkeypatch.setattr(util,'_cmap',lambda path:None)
    assert all(r['covers_sample'] is None for r in doctor._font_coverage()['samples'])

def test_no_covering_file_warns(monkeypatch):
    fonts(monkeypatch,lambda *a:False)
    assert all(r['covers_sample'] is False and 'candidate_warning' in r for r in doctor._font_coverage()['samples'])

def test_error_is_unknown_and_message_is_not_exposed(monkeypatch):
    fonts(monkeypatch,lambda *a:False);monkeypatch.setenv('STILLSTAGE_FONT','latin.ttf')
    def broken(*args):raise OSError('/private/fixture-not-for-report')
    monkeypatch.setattr(util,'_cmap',broken)
    result=doctor._font_coverage()
    assert all(r['covers_sample'] is None and r['checked_fonts'][0]['error_type']=='OSError' for r in result['samples'])
    assert 'fixture-not-for-report' not in json.dumps(result)

def test_advisory_preserves_ready_json_text_and_exit(tmp_path,monkeypatch,capsys):
    path=tmp_path/'existing.onnx';path.write_bytes(b'not a model')
    monkeypatch.setattr(doctor,'_version',lambda *a:'fixture')
    monkeypatch.setattr(doctor.shutil,'which',lambda name:'/tools/'+name)
    monkeypatch.setattr(doctor,'_providers',lambda:['CPUExecutionProvider'])
    monkeypatch.setattr(doctor,'_weight',lambda *a:path)
    fonts(monkeypatch,lambda *a:False,existing=())
    report=doctor.inspect_environment();assert report['ok'] is True
    monkeypatch.setattr(doctor,'inspect_environment',lambda:report)
    assert cli.main(['doctor','--json'])==0
    assert json.loads(capsys.readouterr().out)['font_coverage']['samples'][0]['warning']
    assert cli.main(['doctor'])==0
    text=capsys.readouterr().out;assert 'WARNING font:serbian-latin' in text and 'test-host' in text and 'exit status' in text

def test_environment_label_requires_actual_selected_path(monkeypatch):
    fonts(monkeypatch,lambda *a:True);monkeypatch.setenv('STILLSTAGE_FONT','latin.ttf')
    monkeypatch.setattr(util,'font_path_for',lambda text:'serbian.ttf')
    assert all(r['selection']=='automatic' for r in doctor._font_coverage()['samples'])


@pytest.mark.parametrize('failure', ['import', 'collector', 'host'])
@pytest.mark.parametrize('ready', [False, True])
def test_collector_failure_preserves_core_policy_and_redacts(tmp_path, monkeypatch, capsys, failure, ready):
    import builtins
    path = tmp_path / 'existing.onnx'; path.write_bytes(b'not a model')
    monkeypatch.setattr(doctor, '_version', lambda *a: 'fixture' if ready else None)
    monkeypatch.setattr(doctor.shutil, 'which', lambda name: '/tools/' + name)
    monkeypatch.setattr(doctor, '_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(doctor, '_weight', lambda *a: path)
    monkeypatch.setattr(util, 'FONT_CANDIDATES', [])
    monkeypatch.setattr(util, 'font_path_for', lambda text: None)
    private = 'private-diagnostic-body-not-for-output'
    if failure == 'import':
        original = builtins.__import__
        def importing(name, globals=None, locals=None, fromlist=(), level=0):
            if level == 1 and 'util' in (fromlist or ()):
                raise ImportError(private)
            return original(name, globals, locals, fromlist, level)
        monkeypatch.setattr(builtins, '__import__', importing)
    elif failure == 'host':
        monkeypatch.setattr(doctor.platform, 'node', lambda: (_ for _ in ()).throw(OSError(private)))
    else:
        monkeypatch.setattr(doctor, '_font_coverage', lambda: (_ for _ in ()).throw(RuntimeError(private)))
    report = doctor.inspect_environment()
    assert report['ok'] is ready and report['font_coverage']['advisory'] is True
    assert report['font_coverage']['error_type'] == {'import': 'ImportError', 'collector': 'RuntimeError', 'host': 'OSError'}[failure]
    assert all(row['covers_sample'] is None for row in report['font_coverage']['samples'])
    monkeypatch.setattr(doctor, 'inspect_environment', lambda: report)
    assert cli.main(['doctor', '--json']) == (0 if ready else 1)
    assert private not in capsys.readouterr().out
    assert cli.main(['doctor']) == (0 if ready else 1)
    text = capsys.readouterr().out
    assert private not in text and 'coverage unknown' in text
