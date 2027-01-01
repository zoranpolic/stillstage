from stillstage.presets import camera_path,actor_motion

def test_full_is_static_widest_despite_offcenter_figure():
    actor={'bbox':[80,300,1355,590],'base':[700,890],'area':500000,'prop':False}
    camera=camera_path(1678,937,[actor],'full',72)
    expected=min(1.,937*(16/9)/1678)
    assert all(abs(c[2]-expected)<1e-9 for c in camera)
    assert len(set(camera))==1
    assert abs(camera[0][1]-937/2)<1e-8
    assert actor_motion(actor,1678,937,72,24,'full',1.7)==[(0,1,1,0)]*72
