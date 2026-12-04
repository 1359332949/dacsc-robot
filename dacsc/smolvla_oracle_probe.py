"""Privileged source-simulator oracle tools; never an online adaptation rule."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from dacsc.smolvla_causal_probe import ScopedMethods

CAMERAS=('agentview','robot0_eye_in_hand')
KEYS=('agentview_image','robot0_eye_in_hand_image')

def is_arena(name):return name=='floor' or name.startswith(('wall_','table_'))

def orient(a,mode):
    if mode=='identity':return a
    if mode=='vertical':return a[::-1]
    if mode=='horizontal':return a[:,::-1]
    if mode=='both':return a[::-1,::-1]
    raise ValueError(mode)

def render_pair_base(suite,obs):
    sim=suite._env.sim;images={};masks=[];audit=[]
    names=[sim.model.geom_id2name(i) or '' for i in range(sim.model.ngeom)]
    foreground_ids=np.array([i for i,n in enumerate(names) if not is_arena(n)])
    import mujoco
    geom_type=int(mujoco.mjtObj.mjOBJ_GEOM)
    for camera,key in zip(CAMERAS,KEYS):
        rgb=sim.render(width=256,height=256,camera_name=camera)
        costs={mode:np.abs(orient(rgb,mode).astype(int)-obs[key].astype(int)).mean() for mode in ('identity','vertical','horizontal','both')}
        order=sorted(costs,key=costs.get);mode=order[0]
        assert costs[mode]<costs[order[1]],'render orientation ambiguous'
        diff=np.abs(orient(rgb,mode).astype(int)-obs[key].astype(int))
        assert diff.max()<=1 and np.count_nonzero(diff.max(-1))<=64,'render-to-observation mismatch'
        seg=orient(sim.render(width=256,height=256,camera_name=camera,segmentation=True),mode)
        assert seg.shape==(256,256,2)
        fg=(seg[...,0]==geom_type)&np.isin(seg[...,1],foreground_ids)
        assert 0<fg.mean()<1,'degenerate semantic mask'
        # Native observation preprocessing is a180-degree rotation.
        masks.append(np.ascontiguousarray(fg[::-1,::-1]))
        images[key]=np.ascontiguousarray(orient(rgb,mode))
        audit.append(dict(camera=camera,orientation=mode,mean_abs_error=float(costs[mode]),max_channel_error=int(diff.max()),
                          differing_pixels=int(np.count_nonzero(diff.max(-1))),foreground_fraction=float(fg.mean())))
    return dict(obs,**images),masks,audit

def rendered_observation(suite,obs,orientations):
    return dict(obs,**{key:np.ascontiguousarray(orient(suite._env.sim.render(width=256,height=256,camera_name=camera),a['orientation']))
                      for camera,key,a in zip(CAMERAS,KEYS,orientations)})

class TextureChange:
    def __init__(self,suite,kind,table_file,scene_file):
        self.sim=suite._env.sim;self.kind=kind;self.table_file=table_file;self.scene_file=scene_file;self.saved={};self.audit=[]
        self.texture_field='tex_data' if hasattr(self.sim.model,'tex_data') else 'tex_rgb'
        self.texture_data=getattr(self.sim.model,self.texture_field)
    def _upload(self,tid):
        # Legacy robosuite upload_texture passes its wrapper to a native API.
        # This runtime requires the underlying mujoco.MjModel explicitly.
        import mujoco
        context=self.sim._render_context_offscreen
        context.gl_ctx.make_current()
        native=getattr(self.sim.model,'_model',self.sim.model)
        mujoco.mjr_uploadTexture(native,context.con,int(tid))
    def __enter__(self):
        m=self.sim.model;uses={};selected=set()
        for i in range(m.ngeom):
            name=m.geom_id2name(i) or '';mat=int(m.geom_matid[i])
            if mat<0:continue
            ids=np.asarray(m.mat_texid[mat]).reshape(-1)
            for tid in ids[ids>=0]:
                tid=int(tid);uses.setdefault(tid,[]).append(name)
                if name.startswith('table_') or (self.kind=='scene' and (name=='floor' or name.startswith('wall_'))):selected.add(tid)
        assert selected,'no arena texture selected'
        prepared=[]
        for tid in sorted(selected):
            assert all(is_arena(n) for n in uses[tid]),('texture shared with foreground',uses[tid])
            w,h=int(m.tex_width[tid]),int(m.tex_height[tid]);addr=int(m.tex_adr[tid]);size=w*h*3
            assert not hasattr(m,'tex_nchannel') or int(m.tex_nchannel[tid])==3,'RGB texture contract'
            self.saved[tid]=np.array(self.texture_data[addr:addr+size]).copy()
            path=self.table_file if any(n.startswith('table_') for n in uses[tid]) else self.scene_file
            img=np.asarray(Image.open(path).convert('RGB').resize((w,h),Image.Resampling.BILINEAR),dtype=np.uint8)
            prepared.append((tid,addr,size,img))
            self.audit.append(dict(texture_id=tid,width=w,height=h,geom_names=uses[tid],asset=str(path),texture_buffer_field=self.texture_field))
        try:
            for tid,addr,size,img in prepared:
                self.texture_data[addr:addr+size]=img.reshape(-1)
                self._upload(tid)
        except BaseException:
            self.__exit__()
            raise
        return self
    def __exit__(self,*exc):
        m=self.sim.model
        for tid,data in self.saved.items():
            a=int(m.tex_adr[tid]);self.texture_data[a:a+len(data)]=data
            self._upload(tid)


def occupancy(mask,connector):
    x=torch.as_tensor(np.array(mask),device='cuda',dtype=torch.float32)[None,None]
    fine=F.adaptive_avg_pool2d(x,(32,32)).reshape(1,1024)
    coarse=connector.pixel_shuffle(fine[...,None],connector.scale_factor).mean(-1)
    return fine>=.5,coarse>=.5


class FeatureCapture(ScopedMethods):
    def __init__(self,policy):
        super().__init__();self.vision=policy.model.vlm_with_expert.get_vlm_model().vision_model;self.values={'L0':[],'L3':[]}
    def __enter__(self):
        for name,module in [('L0',self.vision.embeddings),('L3',self.vision.encoder.layers[2])]:
            def hook(mod,args,output,key=name):
                x=output[0] if isinstance(output,tuple) else output
                assert x.ndim==3 and x.shape[1]==1024
                self.values[key].append(x.detach().clone())
            self.handles.append(module.register_forward_hook(hook))
        return self


class FeatureSwap(ScopedMethods):
    def __init__(self,policy,layer,clean,masks):
        super().__init__();self.vision=policy.model.vlm_with_expert.get_vlm_model().vision_model
        self.layer=layer;self.clean=clean;self.masks=masks;self.calls=0
    def __enter__(self):
        module=self.vision.embeddings if self.layer=='L0' else self.vision.encoder.layers[2]
        def hook(mod,args,output):
            i=self.calls;self.calls+=1;x=output[0] if isinstance(output,tuple) else output
            assert x.shape==self.clean[i].shape
            y=torch.where(self.masks[i][...,None],self.clean[i],x)
            return (y,*output[1:]) if isinstance(output,tuple) else y
        self.handles.append(module.register_forward_hook(hook));return self
