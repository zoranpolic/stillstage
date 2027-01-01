import io
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from stillstage import shared_review as shared, review, qa


@pytest.fixture(autouse=True)
def no_real_process_inventory(monkeypatch):
    monkeypatch.setattr(shared, '_members', lambda pgid: {})


def fake_process(monkeypatch, edge, pixels=b'', code=0):
    calls=[]
    class Process:
        pid=123456789
        def __init__(self, command, **kwargs):
            calls.append((command,kwargs));self.stdout=io.BytesIO(edge)
            if kwargs['pass_fds']:
                os.write(kwargs['pass_fds'][0],pixels)
        def poll(self):return code
        def wait(self,timeout):return code
    monkeypatch.setattr(shared.subprocess,'Popen',Process)
    return calls


def test_shared_pixels_match_public_caption_jpeg_with_duplicate_out_of_order_cues(tmp_path,monkeypatch):
    frames={1:np.full((18,32,3),71,np.uint8),2:np.full((18,32,3),182,np.uint8)}
    caps=[{'start':2,'end':3},{'start':1,'end':2,'gutter':True},{'start':2,'end':3}]
    calls=fake_process(monkeypatch,bytes([0,255,255,0,0,0,255,255,255,255,255,255]),b''.join(frames[f].tobytes() for f in (1,2)))
    result=shared.shared_final_review('bound.mp4',caps,tmp_path/'shared.jpg',6,res=18)
    monkeypatch.setattr(qa,'_frames',lambda path,ns:frames)
    review.caption_sheet('bound.mp4',caps,str(tmp_path/'public.jpg'))
    assert (tmp_path/'shared.jpg').read_bytes()==(tmp_path/'public.jpg').read_bytes()
    assert result['dark_top_frames']==result['dark_bottom_frames']==2
    assert result['caption_unique_frames']==[1,2] and result['caption_count']==3 and not result['clock_checked']
    assert calls[0][1]['start_new_session'] is True and len(calls[0][1]['pass_fds'])==1
    assert calls[0][0].count('-i')==1 and 'libx264' not in calls[0][0]


@pytest.mark.parametrize('edge,pixels',[(b'\xff',bytes(18*32*3)),(b'\xff\xffx',bytes(18*32*3)),(b'\xff\xff',b'partial'),(b'\xff\xff',bytes(18*32*3)+b'extra')])
def test_incomplete_or_excess_either_stream_cannot_return_edges(tmp_path,monkeypatch,edge,pixels):
    fake_process(monkeypatch,edge,pixels)
    with pytest.raises(shared.SharedDecodeFailure) as error:shared.shared_final_review('bound',[{'start':0,'end':1}],tmp_path/'out.jpg',1,res=18)
    assert error.value.recovery_safe and error.value.cleanup['remaining_members']=={}
    assert not (tmp_path/'out.jpg').exists()


def test_nonzero_decoder_cannot_pass_even_with_complete_bytes(tmp_path,monkeypatch):
    fake_process(monkeypatch,b'\xff\xff',code=1)
    with pytest.raises(RuntimeError,match='decoder failed'):shared.shared_final_review('bound',[],tmp_path/'out.jpg',1,res=18)


def test_no_caption_does_not_create_second_pipe_or_sheet(tmp_path,monkeypatch):
    calls=fake_process(monkeypatch,b'\xff\xff')
    result=shared.shared_final_review('bound',[],tmp_path/'out.jpg',1,res=18)
    assert result['caption_sheet'] is None and calls[0][1]['pass_fds']==()


def test_deadline_terminates_only_new_owned_group(tmp_path,monkeypatch):
    calls=[];instances=[]
    class Process:
        pid=987654321
        def __init__(self,*a,**kw):self.stdout=io.BytesIO(b'\xff\xff');self.done=False;instances.append(self)
        def poll(self):return 0 if self.done else None
        def wait(self,timeout):self.done=True;return 0
    monkeypatch.setattr(shared.subprocess,'Popen',Process)
    monkeypatch.setattr(shared,'_members',lambda pgid: {} if instances[0].done else {pgid:{'start':'owned-start','command':'decoder'}})
    def signal(pid,sig):calls.append((pid,sig));instances[0].done=True
    monkeypatch.setattr(shared.os,'killpg',signal)
    tick=[0]
    def clock():tick[0]+=1;return tick[0]
    monkeypatch.setattr(shared.time,'monotonic',clock)
    with pytest.raises(shared.SharedDecodeFailure,match='deadline'):shared.shared_final_review('bound',[],tmp_path/'out.jpg',1,res=18,timeout=.1)
    assert calls==[(987654321,shared.signal.SIGTERM)]


def test_exited_leader_term_ignoring_child_is_killed_by_surviving_anchor(monkeypatch):
    calls=[];state={'leader':True,'child':True}
    class Process:
        pid=10101
        def poll(self):return None if state['leader'] else 0
        def wait(self,timeout):return 0
    leader={'start':'leader-start','command':'decoder'};child={'start':'child-start','command':'child'}
    def members(pgid):
        return {**({10101:leader} if state['leader'] else {}),**({10102:child} if state['child'] else {})}
    monkeypatch.setattr(shared,'_members',members)
    group=shared._OwnedGroup(Process())
    state['leader']=False
    def signal(pid,sig):
        calls.append((pid,sig))
        if sig==shared.signal.SIGKILL:state['child']=False
    monkeypatch.setattr(shared.os,'killpg',signal)
    tick=[0]
    def clock():tick[0]+=1;return tick[0]
    monkeypatch.setattr(shared.time,'monotonic',clock)
    receipt=shared._stop_owned(Process(),group)
    assert calls==[(10101,shared.signal.SIGTERM),(10101,shared.signal.SIGKILL)]
    assert receipt['owned_cleanup_pass'] and receipt['remaining_members']=={}


def test_reused_group_without_surviving_pid_start_anchor_is_not_signalled(monkeypatch):
    class Process:
        pid=10101
        def poll(self):return None
    monkeypatch.setattr(shared,'_members',lambda pgid:{10101:{'start':'original','command':'decoder'}})
    group=shared._OwnedGroup(Process())
    monkeypatch.setattr(shared,'_members',lambda pgid:{10101:{'start':'reused','command':'other'}})
    monkeypatch.setattr(shared.os,'killpg',lambda *a:pytest.fail('must not signal recycled group'))
    with pytest.raises(RuntimeError,match='identity changed'):group.signal(shared.signal.SIGTERM)


def test_caption_pipe_larger_than_pipe_buffer_is_drained_without_deadlock(tmp_path,monkeypatch):
    import threading
    payload=bytes(180*320*3)
    class Process:
        pid=123456789
        def __init__(self,command,**kwargs):
            self.stdout=io.BytesIO(b'\xff\xff');self.done=False
            owned=os.dup(kwargs['pass_fds'][0])
            def write():
                try:
                    offset=0
                    while offset<len(payload):offset+=os.write(owned,payload[offset:])
                finally:os.close(owned);self.done=True
            self.writer=threading.Thread(target=write,daemon=True);self.writer.start()
        def poll(self):return 0 if self.done else None
        def wait(self,timeout):self.writer.join(timeout);return 0
    monkeypatch.setattr(shared.subprocess,'Popen',Process)
    result=shared.shared_final_review('bound',[{'start':0,'end':1}],tmp_path/'out.jpg',1,res=180,timeout=2)
    assert result['caption_count']==1 and result['edge_bytes']==2


def test_exact_reader_handles_short_nonempty_reads():
    class Partial(io.BytesIO):
        def read(self,count=-1):return super().read(min(count,3))
    assert shared._exact(Partial(b'abcdefgh'),8)==b'abcdefgh'


def test_live_reader_after_cleanup_is_explicit_failure(tmp_path,monkeypatch):
    fake_process(monkeypatch,b'\xff\xff')
    class StuckThread:
        def __init__(self,*a,**k):pass
        def start(self):pass
        def is_alive(self):return True
        def join(self,timeout):pass
    monkeypatch.setattr(shared.threading,'Thread',StuckThread)
    tick=[0]
    def clock():tick[0]+=1;return tick[0]
    monkeypatch.setattr(shared.time,'monotonic',clock)
    with pytest.raises(RuntimeError,match='live reader threads'):
        shared.shared_final_review('bound',[],tmp_path/'out.jpg',1,res=18,timeout=.1)
    assert not (tmp_path/'out.jpg').exists()


def test_unanchored_survivor_failure_has_no_recovery_certificate(tmp_path,monkeypatch):
    fake_process(monkeypatch,b'\xff\xff')
    monkeypatch.setattr(shared,'_members',lambda pgid:{999:{'start':'unproved','command':'unknown'}})
    monkeypatch.setattr(shared.os,'killpg',lambda *a:pytest.fail('must not signal unanchored survivors'))
    with pytest.raises(shared.SharedDecodeFailure) as error:
        shared.shared_final_review('bound',[],tmp_path/'out.jpg',1,res=18)
    assert error.value.recovery_safe is False and error.value.cleanup is None
    assert 'no surviving owned anchor' in str(error.value)
