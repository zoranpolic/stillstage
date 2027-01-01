import pytest
from stillstage import cut,review,shared_review
from test_shared_cut import fixture


def failure(*,cleanup=True,readers=True,members=None):
    receipt={'owned_cleanup_pass':cleanup,'remaining_members':{} if members is None else members} if cleanup is not None else None
    return shared_review.SharedDecodeFailure('shared stream failed',cleanup=receipt,readers_joined=readers,primary_type='RuntimeError')


def configure(monkeypatch,fixture,error):
    _,calls,_,_,_=fixture
    def decode(path,caps,total,**kwargs):calls.append(('shared',total));raise error
    def strict(path,total,**kwargs):
        calls.append(('strict_edge',total));return {'dark_top_frames':5,'dark_bottom_frames':6,'edge_bytes':2*total,'owned_cleanup':{'owned_cleanup_pass':True,'remaining_members':{}}}
    monkeypatch.setattr(shared_review,'decode_final_samples',decode);monkeypatch.setattr(shared_review,'strict_edge_only',strict)
    return strict


def test_clean_failure_recovers_once_with_fresh_clock_and_public_caption(fixture,monkeypatch):
    run,calls,_,_,_=fixture;configure(monkeypatch,fixture,failure())
    report=run()
    assert calls==[('clock',24),('shared',24),('strict_edge',24),('clock',24),('legacy_caption',)]
    assert report['clock_ok'] and report['dark_top_frames']==5
    assert report['final_decode']['mode']=='strict_recovery' and report['final_decode']['recovery_attempts']==1
    assert report['final_decode']['shared_failure']['recovery_safe'] is True


@pytest.mark.parametrize('error',[failure(cleanup=None),failure(cleanup=False),failure(members={999:{'start':'live'}}),failure(readers=False)])
def test_unknown_cleanup_or_live_ownership_never_recovers(fixture,monkeypatch,error):
    run,calls,_,_,root=fixture;configure(monkeypatch,fixture,error)
    with pytest.raises(shared_review.SharedDecodeFailure):run()
    assert calls==[('clock',24),('shared',24)] and not(root/'out/report.json').exists()


def test_source_change_after_failed_shared_attempt_refuses_recovery(fixture,monkeypatch):
    run,calls,_,_,root=fixture
    def decode(path,caps,total,**kwargs):calls.append(('shared',total));(root/'out/first-cut.mp4').write_bytes(b'changed');raise failure()
    monkeypatch.setattr(shared_review,'decode_final_samples',decode)
    monkeypatch.setattr(shared_review,'strict_edge_only',lambda *a,**k:pytest.fail('must not recover changed source'))
    with pytest.raises(RuntimeError,match='changed after failed'):run()
    assert calls==[('clock',24),('shared',24)]


def test_strict_recovery_failure_is_fatal_without_another_attempt(fixture,monkeypatch):
    run,calls,_,_,root=fixture;configure(monkeypatch,fixture,failure())
    def strict(*a,**k):calls.append(('strict_failed',));raise failure()
    monkeypatch.setattr(shared_review,'strict_edge_only',strict)
    with pytest.raises(shared_review.SharedRecoveryFailure) as error:run()
    assert error.value.diagnostic()['strict_failure']['recovery_safe'] is True
    assert calls==[('clock',24),('shared',24),('strict_failed',)] and not(root/'out/report.json').exists()


def test_recovery_clock_does_not_clear_original_mismatch(fixture,monkeypatch):
    run,calls,_,spec,_=fixture;spec['expected_frames']=25;configure(monkeypatch,fixture,failure())
    count=[0]
    def clock(path,expected):
        count[0]+=1;calls.append(('clock',expected));return {'encoded_frames':24 if count[0]==1 else 25,'expected_frames':expected,'clock_ok':count[0]>1}
    monkeypatch.setattr(cut.qa,'clock',clock)
    report=run()
    assert report['clock_ok'] is False and report['expected_frames']==25
    assert report['final_decode']['original_clock']['clock_ok'] is False
    assert report['final_decode']['fresh_clock']['clock_ok'] is True
    assert ('strict_edge',24) in calls


def test_recovery_caption_write_failure_remains_advisory(fixture,monkeypatch):
    run,calls,_,_,_=fixture;configure(monkeypatch,fixture,failure())
    def caption(*a):calls.append(('legacy_caption_failed',));raise OSError('caption write failed')
    monkeypatch.setattr(review,'caption_sheet',caption)
    report=run()
    assert report['clock_ok'] and report['dark_top_frames']==5 and report['caption_sheet'] is None
    assert 'caption write failed' in report['caption_sheet_error']
    assert sum(c[0]=='strict_edge' for c in calls)==1


def test_source_change_during_strict_attempt_is_fatal(fixture,monkeypatch):
    run,calls,_,_,root=fixture;configure(monkeypatch,fixture,failure())
    def strict(path,total,**k):
        calls.append(('strict_edge',total));(root/'out/first-cut.mp4').write_bytes(b'changed again')
        return {'dark_top_frames':0,'dark_bottom_frames':0}
    monkeypatch.setattr(shared_review,'strict_edge_only',strict)
    with pytest.raises(RuntimeError,match='changed during strict'):run()
    assert calls==[('clock',24),('shared',24),('strict_edge',24)]
