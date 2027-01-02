import json
from types import SimpleNamespace
import pytest
from stillstage import cut, review
from test_safe_backend import setup_backend, low_stats


@pytest.mark.parametrize('sheet_failure',[False,True])
def test_total_includes_sheets_metadata_but_explicitly_excludes_report_write(tmp_path,monkeypatch,sheet_failure):
 source,_=setup_backend(tmp_path,monkeypatch,low_stats())
 tick=[0.0];qa_calls=[]
 monkeypatch.setattr(cut,'time',SimpleNamespace(perf_counter=lambda:tick[0]))
 def caption(*args):
  tick[0]+=7
  if sheet_failure:raise OSError('caption unavailable')
 def review_build(*args):
  tick[0]+=5
  if sheet_failure:raise OSError('review unavailable')
 def summary(*args):tick[0]+=2;return {}
 monkeypatch.setattr(review,'caption_sheet',caption);monkeypatch.setattr(review,'review_sheet',review_build)
 monkeypatch.setattr(cut.alpha_cache,'summary',summary)
 monkeypatch.setattr(cut.assemble,'join_exact',lambda parts,out,*a,**k:out)
 monkeypatch.setattr(cut.assemble,'finish_command',lambda *a,**k:['ffmpeg'])
 monkeypatch.setattr(cut,'layout_captions',lambda caps,*a:(caps,{}))
 def clock(path,expected):qa_calls.append('clock');return {'clock_ok':True,'checked_frames':expected}
 def edges(*a):qa_calls.append('edges');return {'dark_top_frames':0,'dark_bottom_frames':0}
 monkeypatch.setattr(cut.qa,'clock',clock);monkeypatch.setattr(cut.qa,'dark_edge_frames',edges)
 original_dump=json.dump
 def dump(*a,**k):
  result=original_dump(*a,**k)
  if str(getattr(a[1],'name','')).endswith('/report.json'):tick[0]+=3
  return result
 monkeypatch.setattr(cut.json,'dump',dump)
 spec=tmp_path/'shots.json';spec.write_text(json.dumps({'fps':24,'shots':[{'name':'one','src':str(source),'frames':24}]}))
 report=cut.cut(str(spec),str(tmp_path/'out'),workers=1,smear=False)
 saved=json.loads((tmp_path/'out/report.json').read_text())
 assert report['total_s']==saved['total_s']==14
 assert report['minutes_per_film_minute']==14
 assert {k:report['stage_timings'][k] for k in ('caption_sheet_s','matting_metadata_s','review_sheet_s')}=={'caption_sheet_s':7,'matting_metadata_s':2,'review_sheet_s':0}
 assert report['stage_timings']['review_sheet_build_s']==5   # built while the join ran, still inside total_s
 assert 'excludes final report JSON' in report['timing_scope']['total_s']
 assert qa_calls==['clock','edges']
 if sheet_failure:assert report['caption_sheet'] is report['review_sheet'] is None
