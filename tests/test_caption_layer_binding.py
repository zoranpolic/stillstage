"""Prepared-layer ownership acceptance. Neutral metadata only, no image/model IO."""
import copy
import pytest
from stillstage.caption_protection import validate,mapped_regions
SOURCE='a'*64
SCENE='b'*64
LAYER='c'*64


def fixture():
 owner={'actor_index':0,'layer_sha256':LAYER,'bbox':[100,100,600,600],'base':[400,700]}
 record={'source_size':[1600,900],'source_sha256':SOURCE,'prepared_scene_sha256':SCENE,'coverage':'complete',
         'regions':[{'id':name,'owner':copy.deepcopy(owner),'rect':rect,'frames':'all','kind':kind,
                     'provenance':{'kind':'manual','basis':'neutral merged actor'}}
                    for name,rect,kind in [('hands',[200,200,300,300],'hand'),('held',[300,300,400,400],'held_prop'),('contact',[400,400,500,500],'contact')]]}
 actor={'bbox':owner['bbox'][:],'base':owner['base'][:],'name':'merged','prop':True}
 plan={'W':1600,'H':900,'camera':[(800,450,1)]*4,'framing_actors':[actor],
       'framing_motion':[[(0,1,1,25)]*4],
       '_caption_prepared_identity':{'status':'verified','scene_sha256':SCENE,'actors':[{'index':0,'layer_sha256':LAYER,'bbox':owner['bbox'][:],'base':owner['base'][:]}]}}
 return record,plan


def test_merged_actor_owns_multiple_regions_without_names():
 record,plan=fixture();plan['framing_actors'][0].pop('name')
 boxes,unknown=mapped_regions(validate(record,[1600,900],SOURCE),plan,1,900)
 assert not unknown and [name for name,_ in boxes]==['hands','held','contact']
 assert boxes[0][1]==[225,200,325,300]


@pytest.mark.parametrize('fault',['scene','layer','index','bbox','base','missing_identity','reordered'])
def test_wrong_binding_unknown_never_name_guessed(fault):
 record,plan=fixture()
 if fault=='scene':plan['_caption_prepared_identity']['scene_sha256']='d'*64
 elif fault=='layer':plan['_caption_prepared_identity']['actors'][0]['layer_sha256']='d'*64
 elif fault=='index':
  for row in record['regions']:row['owner']['actor_index']=9
  plan['framing_actors'][0]['name']='9'
 elif fault=='bbox':plan['framing_actors'][0]['bbox']=[101,100,600,600]
 elif fault=='base':plan['framing_actors'][0]['base']=[401,700]
 elif fault=='missing_identity':plan.pop('_caption_prepared_identity')
 else:
  plan['framing_actors'].insert(0,{'bbox':[900,100,100,100],'base':[950,200],'name':'merged'})
  plan['framing_motion'].insert(0,[(0,1,1,0)]*4)
 boxes,unknown=mapped_regions(validate(record,[1600,900],SOURCE),plan,0,900)
 assert boxes==[] and set(unknown)=={'hands','held','contact'}


def test_plate_mapping_unchanged_without_prepared_identity():
 record,plan=fixture();plan.pop('_caption_prepared_identity');record.pop('prepared_scene_sha256')
 for row in record['regions']:row['owner']='plate'
 boxes,unknown=mapped_regions(validate(record,[1600,900],SOURCE),plan,0,900)
 assert not unknown and boxes[0]==('hands',[200,200,300,300])


@pytest.mark.parametrize('change',[{'actor_index':True},{'actor_index':-1},{'layer_sha256':'bad'},{'bbox':[0,0,-1,2]},{'base':[float('nan'),1]}])
def test_invalid_owner_refused(change):
 record,_=fixture();record['regions'][0]['owner'].update(change)
 with pytest.raises(ValueError):validate(record,[1600,900],SOURCE)


def test_source_mismatch_still_refused():
 record,_=fixture()
 with pytest.raises(ValueError):validate(record,[1600,900],'f'*64)
