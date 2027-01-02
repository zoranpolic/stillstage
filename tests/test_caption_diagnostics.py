from stillstage import captions,assemble
from test_caption_protection import protected,record
from test_caption_layout import cap


def test_head_collision_does_not_make_action_unresolved():
 ctx=protected();ctx['plan']['framing_actors'][0]['heads']=[[0,0,1600,900]]
 value=record();value['regions'][0]['rect']=[750,400,800,450];ctx['caption_protection']=value
 _,diag=captions.layout_captions([cap(caption_pos='bottom')],[ctx],900)
 assert diag[0]['action_status']=='clear'
 assert diag[0]['head_status']=='collision'
 assert diag[0]['status']=='collision'


def test_missing_head_metadata_does_not_hide_known_action_clearance():
 ctx=protected();ctx['plan']['framing_actors'][0]['heads']=[]
 value=record();value['regions'][0]['rect']=[750,400,800,450];ctx['caption_protection']=value
 _,diag=captions.layout_captions([cap(caption_pos='bottom')],[ctx],900)
 assert diag[0]['head_status']=='unknown'
 assert diag[0]['action_status']=='clear'


def test_inset_balances_two_readable_lines_only():
 geometry=assemble.caption_geometry('One spoon. Old habits.',1080,side='right')
 assert geometry['body']=='One spoon.\nOld habits.'
 assert geometry['font_size']==1080//15 and geometry['lines']==2


def test_selected_candidate_has_independent_overlap_provenance():
 ctx=protected();rows,diag=captions.layout_captions([cap()],[ctx],900)
 chosen=next(c for c in diag[0]['action_candidates'] if c['position']==rows[0]['caption_pos'] and c['side']==rows[0].get('caption_side'))
 assert chosen['action_max_overlap']==0 and chosen['head_max_overlap']==0
 assert diag[0]['head_status']==diag[0]['action_status']=='clear'
 assert chosen['action_regions']==chosen['head_regions']==[]
