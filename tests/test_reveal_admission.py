"""Admission arithmetic only; no large arrays, plan or native work."""
import pytest
from stillstage import reveal_map_io as m


def scene(w,h,actors):
 return {'W':w,'H':h,'actors':[{'bbox':[0,0,w,h],'base':[w/2,h],'area':w*h} for _ in range(actors)]}


@pytest.mark.parametrize('w,h,frames,actors,regions',[(1752,897,96,3,2),(2752,1536,48,1,1),(2752,1536,192,2,0)])
def test_full_resolution_ordinary_metadata_admitted(w,h,frames,actors,regions):
 s=scene(w,h,actors);shot={'frames':frames}
 m._admit(s,shot,3,16*1024**2)
 assert m._qa_admit(s,shot,(1.,.6,.35),1080,regions,16*1024**2)==[1920,1080]


def test_helper_and_capture_budgets_are_distinct():
 from stillstage import caption_zone_io
 assert m.WORKING_BYTES==2*1024**3
 assert caption_zone_io.WORKING_BYTES==512*1024**2
 assert m.MAX_SECONDS==60


def test_excess_work_and_memory_refuse():
 s=scene(2752,1536,32)
 with pytest.raises(ValueError):m._admit(s,{'frames':240},3,0)
 with pytest.raises(ValueError):m._qa_admit(s,{'frames':240},(1.,.6,.35),1080,16,0)
 assert m._working_estimate(2752,1536,32,0)>m.WORKING_BYTES
