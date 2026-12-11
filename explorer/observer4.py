"""Same observation semantics; parallel exact run histogram instead of serial axial scans."""
from pathlib import Path
import numpy as np
from .observer3 import Observer as Previous


class Observer(Previous):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.line_module=self.cp.RawModule(code=Path(__file__).with_name('lines4.cu').read_text(),options=('--std=c++11',))
        self.parallel_runs=self.line_module.get_function('parallel_runs')
    def call(self,name,n,args):
        if name!='line_distribution':return super().call(name,n,args)
        image,status,h,w,t=args
        for vertical in (0,1):self.parallel_runs(((self.n+255)//256,),(256,),(image,status,h,w,t,np.int32(vertical)))
    def close(self):
        self.parallel_runs=None;self.line_module=None;super().close()
