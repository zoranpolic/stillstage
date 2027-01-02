"""Tests-first neutral action-zone acceptance; no media or production implementation."""
import copy,importlib
import pytest
from stillstage.captions import layout_captions
from test_caption_layout import context,cap
SHA='a'*64

def core():return importlib.import_module('stillstage.caption_protection')
def record(owner='plate',coverage='complete'):
 return {'source_size':[1600,900],'source_sha256':SHA,'coverage':coverage,
         'regions':[{'id':'hands','owner':owner,'rect':[300,50,700,200],'frames':'all','kind':'hand',
                     'provenance':{'kind':'manual','basis':'neutral rectangle'}}]}
def validate(value=None):return core().validate(value or record(),[1600,900],SHA)
def protected(value=None):
 ctx=context('neutral',0,4);ctx['caption_protection']=validate(value);return ctx


def test_no_optin_geometry_and_report_unchanged():
 cue=cap();ctx=context('neutral',0,4)
 assert layout_captions([cue],[ctx],900)==layout_captions([copy.deepcopy(cue)],[copy.deepcopy(ctx)],900)
 assert 'action_status' not in layout_captions([cue],[ctx],900)[1][0]


@pytest.mark.parametrize('change',[{'source_sha256':'b'*64},{'source_size':[800,450]}])
def test_source_binding_mismatch_refused(change):
 value=record();value.update(change)
 with pytest.raises(ValueError):validate(value)


@pytest.mark.parametrize('rect',[[0,0,1601,100],[10,20,5,30],[0,0,float('nan'),20]])
def test_invalid_source_pixel_rectangles_refused(rect):
 value=record();value['regions'][0]['rect']=rect
 with pytest.raises(ValueError):validate(value)


def test_half_open_window_and_unresolved_owner_are_not_guessed():
 value=record('actor:missing');value['regions'][0]['frames']=[1,3];value=validate(value)
 plan=context('neutral',0,4)['plan']
 assert core().mapped_regions(value,plan,0,900)==([],[])
 boxes,unknown=core().mapped_regions(value,plan,1,900)
 assert not boxes and 'hands' in unknown
 assert core().mapped_regions(value,plan,3,900)==([],[])


def test_static_plate_zone_tracks_final_camera_every_frame():
 value=validate();plan=context('moving',0,4)['plan'];plan['camera']=[(800,450,1),(800,100,.5),(800,450,1),(800,450,1)]
 mapped=[core().mapped_regions(value,plan,f,900) for f in range(4)]
 assert mapped[0]!=mapped[1] and mapped[0]==mapped[3] and all(not unknown for _,unknown in mapped)


def test_explicit_held_prop_owner_stays_protected():
 value=record('actor:held');value['regions'][0]['kind']='held_prop';value=validate(value)
 plan=context('held',0,4,prop=True)['plan'];plan['framing_actors'][0]['name']='held'
 boxes,unknown=core().mapped_regions(value,plan,0,900)
 assert boxes and not unknown


def test_complete_top_action_keeps_clear_bottom_and_override_warns():
 ctx=protected();rows,diag=layout_captions([cap()],[ctx],900)
 assert rows[0]['caption_pos']=='bottom' and diag[0]['action_status']=='clear'
 rows,diag=layout_captions([cap(caption_pos='top')],[ctx],900)
 assert rows[0]['caption_pos']=='top' and diag[0]['unresolved'] and diag[0]['action_status']!='clear'


def test_partial_metadata_is_unknown_not_clear():
 ctx=protected(record(coverage='partial'));_,diag=layout_captions([cap()],[ctx],900)
 assert diag[0]['unresolved'] and diag[0]['action_status']=='unknown'


def test_multishot_cue_union_and_long_side_never_shrinks_to_force_clear():
 first=protected();first['out_end']=2
 second=protected();second['name']='other';second['out_start']=2;second['out_end']=4
 second['caption_protection']['regions'][0]['rect']=[300,750,700,890]
 cue=cap();cue['text']='A deliberately long caption with enough words to exceed a narrow side panel at the minimum readable size. '*3
 original=copy.deepcopy(cue);rows,diag=layout_captions([cue],[first,second],900)
 assert cue==original and diag[0]['unresolved'] and diag[0]['action_status']!='clear'
 assert rows[0]['caption_pos'] in ('top','bottom')


def tiny_annotation(tmp_path):
 import hashlib
 from PIL import Image
 source=tmp_path/'neutral.png';Image.new('RGB',(32,24),(120,160,200)).save(source)
 value={'source_size':[32,24],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'coverage':'complete',
        'regions':[{'id':'object','owner':'plate','rect':[4,2,12,7],'frames':[0,4],
                    'kind':'held_prop','provenance':{'kind':'manual','basis':'neutral fixture'}}]}
 return source,value


def test_cut_record_binds_actual_neutral_png_size_and_sha(tmp_path):
 from stillstage import cut
 source,value=tiny_annotation(tmp_path)
 spec={'shots':[{'name':'neutral','kind':'still','src':str(source),'frames':4,'caption_protection':value}]}
 before=source.read_bytes();rows=cut._caption_protection_records(spec)
 assert rows[0]['source_size']==[32,24] and rows[0]['source_sha256']==value['source_sha256'] and source.read_bytes()==before


@pytest.mark.parametrize('fault',['sha','size','clip','window','replaced'])
def test_invalid_bound_annotation_refused_before_backend_or_output(tmp_path,monkeypatch,fault):
 import json
 from PIL import Image
 from stillstage import cut
 source,value=tiny_annotation(tmp_path);shot={'name':'neutral','kind':'still','src':str(source),'frames':4,'caption_protection':value}
 if fault=='sha':value['source_sha256']='b'*64
 elif fault=='size':value['source_size']=[33,24]
 elif fault=='clip':shot['kind']='clip'
 elif fault=='window':value['regions'][0]['frames']=[0,5]
 else:Image.new('RGB',(32,24),(1,2,3)).save(source)
 path=tmp_path/'shots.json';path.write_text(json.dumps({'fps':24,'shots':[shot]}));out=tmp_path/'out'
 monkeypatch.setattr(cut.backends,'load',lambda *a,**k:pytest.fail('invalid annotation reached backend'))
 with pytest.raises(ValueError):cut.cut(str(path),str(out),smear=False)
 assert not out.exists()


def test_readable_inset_geometry_positive():
 from stillstage.assemble import caption_geometry
 geometry=caption_geometry('A cue.',900,position='top',side='left')
 assert geometry['font_size']>=60 and geometry['lines']<=2
 assert geometry['panel'][2]-geometry['panel'][0]<1600


def test_center_head_collisions_can_resolve_to_clear_readable_side():
 ctx=context('center-heads',0,4)
 ctx['plan']['framing_actors'][0]['heads']=[[700,20,200,140],[700,730,200,140]]
 value=record();value['regions'][0]['rect']=[750,350,850,500];ctx['caption_protection']=validate(value)
 rows,diag=layout_captions([dict(text='A cue.',start=0,end=4)],[ctx],900)
 assert rows[0].get('caption_side') in ('left','right')
 assert diag[0]['action_status']=='clear' and not diag[0]['unresolved'] and diag[0]['status']=='clear'
