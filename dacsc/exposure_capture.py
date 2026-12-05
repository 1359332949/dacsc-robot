"""Source-only native RGB exposure sidecar; never advances or forwards physics."""
from collections import deque
import hashlib
import pickle
import random
import numpy as np
import torch

CAMERAS=('agentview','robot0_eye_in_hand')
MODES=('identity','vertical','horizontal','both')


def orient(x,mode):
    if mode=='identity':return x
    if mode=='vertical':return x[::-1]
    if mode=='horizontal':return x[:,::-1]
    if mode=='both':return x[::-1,::-1]
    raise ValueError(mode)


def array_digest(x):
    a=np.ascontiguousarray(x)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def rng_digest():
    h=hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state()),protocol=4))
    h.update(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_initialized():
        for state in torch.cuda.get_rng_state_all():h.update(state.cpu().numpy().tobytes())
    return h.hexdigest()


def snapshot(sim):
    result={'integration_state':np.array(sim.get_state().flatten()).copy()}
    # Actual cached poses used by this exposure, without calling sim.forward().
    for name in ('qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart',
                 'body_xpos','body_xquat','geom_xpos','geom_xmat','cam_xpos','cam_xmat',
                 'site_xpos','site_xmat','light_xpos','light_xdir'):
        if hasattr(sim.data,name):result[name]=np.array(getattr(sim.data,name)).copy()
    return result


def same_snapshot(a,b):
    return a.keys()==b.keys() and all(np.array_equal(a[k],b[k]) for k in a)


def foreground_from_segmentation(seg,geom_names,geom_type):
    if seg.ndim!=3 or seg.shape[-1]!=2:raise ValueError('expected objtype/objid segmentation')
    protected=[i for i,name in enumerate(geom_names) if not (name=='floor' or name.startswith(('wall_','table_')))]
    ids=seg[...,1][seg[...,0]==geom_type]
    if np.any(ids<0) or np.any(ids>=len(geom_names)):raise ValueError('invalid model geometry ID')
    mask=(seg[...,0]==geom_type)&np.isin(seg[...,1],protected)
    # A real view can legitimately be all FG/BG; record it, never silently drop it.
    return np.ascontiguousarray(mask)


class NativeExposureCapture:
    """Patch the pinned MjSim.render only inside a source capture scope.

    Each native RGB call returns an exact copy of its original pixels. SEG is
    drawn in an isolated GL context from a copy of the exposure's cached data.
    No second draw touches the native framebuffer. Physics/RNG/flags stay exact.
    """
    def __init__(self,sim_class=None,geom_type=None,capacity=128,segmenter_factory=None):
        self.sim_class=sim_class;self.geom_type=geom_type
        self.records=deque(maxlen=capacity);self.calls=0;self.verified=0
        self.segmenter_factory=segmenter_factory;self.segmenters={}

    def __enter__(self):
        if self.sim_class is None:
            from robosuite.utils.binding_utils import MjSim
            self.sim_class=MjSim
        if self.geom_type is None:
            import mujoco
            self.geom_type=int(mujoco.mjtObj.mjOBJ_GEOM)
        self.original=self.sim_class.render
        scope=self
        def render(sim,width=None,height=None,*,camera_name=None,depth=False,
                   mode='offscreen',device_id=-1,segmentation=False):
            kw=dict(width=width,height=height,camera_name=camera_name,depth=depth,
                    mode=mode,device_id=device_id,segmentation=segmentation)
            original=scope.original(sim,**kw)
            if segmentation or camera_name not in CAMERAS or (width,height)!=(256,256):return original
            if depth:raise ValueError('native source capture contract requires RGB-only cameras')
            rgb=np.asarray(original).copy()
            if rgb.shape!=(256,256,3) or rgb.dtype!=np.uint8:raise ValueError('native uint8 RGB contract')
            before=snapshot(sim);rng=rng_digest()
            flags=np.array(sim._render_context_offscreen.scn.flags).copy()
            if id(sim) not in scope.segmenters:
                if scope.segmenter_factory is None:
                    from dacsc.isolated_segmentation import IsolatedSegmentation
                    scope.segmenters[id(sim)]=IsolatedSegmentation(sim)
                else:scope.segmenters[id(sim)]=scope.segmenter_factory(sim)
            seg=scope.segmenters[id(sim)].capture(sim,sim._render_context_offscreen)
            if not np.array_equal(rgb,np.asarray(original)):raise RuntimeError('exposure sidecar changed original RGB payload')
            if not np.array_equal(flags,sim._render_context_offscreen.scn.flags):raise RuntimeError('render flags changed')
            if not same_snapshot(before,snapshot(sim)):raise RuntimeError('exposure sidecar changed physics/derived state')
            if rng_digest()!=rng:raise RuntimeError('exposure sidecar advanced Python/NumPy/Torch RNG')
            names=[sim.model.geom_id2name(i) or '' for i in range(sim.model.ngeom)]
            fg=foreground_from_segmentation(seg,names,scope.geom_type)
            scope.calls+=1;scope.verified+=1
            scope.records.append(dict(index=scope.calls,sim_id=id(sim),camera=camera_name,rgb=rgb,
                seg=np.asarray(seg).copy(),foreground=fg,state=before,
                rgb_sha256=array_digest(rgb),seg_sha256=array_digest(seg),rng_sha256=rng))
            return rgb
        self.sim_class.render=render
        return self

    def __exit__(self,*exc):
        self.sim_class.render=self.original
        for key in list(self.segmenters):self.segmenters.pop(key).close()

    def release_sim(self,sim):
        if id(sim) in self.segmenters:self.segmenters.pop(id(sim)).close()

    def match(self,sim,camera,observation_rgb):
        matches=[]
        for r in reversed(self.records):
            if r['sim_id']!=id(sim) or r['camera']!=camera:continue
            modes=[m for m in MODES if np.array_equal(orient(r['rgb'],m),observation_rgb)]
            if len(modes)>1:raise RuntimeError('ambiguous RGB orientation')
            if modes:matches.append((r,modes[0]))
        if not matches:raise RuntimeError('observation has no exact native exposure record')
        latest,mode=matches[0]
        mask=orient(latest['foreground'],mode)
        # Identical RGB from repeated exposures must not hide different FG labels.
        if any(not np.array_equal(mask,orient(r['foreground'],m)) for r,m in matches):
            raise RuntimeError('same RGB maps to ambiguous foreground labels')
        return latest,mode,np.ascontiguousarray(mask)
