"""Source-only analytic background recipes. Shading guidance is a2D approximation."""
from dataclasses import dataclass
import hashlib
import json
import cv2
import numpy as np

TRAIN_FAMILIES=('fourier','stripes','checker','gradient','fractal','wood')
HELDOUT_FAMILIES=('voronoi','weave')
RECIPES=('hard','shade_mix')


@dataclass
class BackgroundSpec:
    family:str
    recipe:str
    seed:int
    values:dict
    strength:float=1.

    def digest(self):
        h=hashlib.sha256(json.dumps([self.family,self.recipe,self.seed,self.strength]).encode())
        for key,v in sorted(self.values.items()):
            h.update(key.encode())
            if isinstance(v,np.ndarray):
                h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
            else:h.update(json.dumps(v).encode())
        return h.hexdigest()


def sample_spec(seed,family,recipe):
    if family not in TRAIN_FAMILIES+HELDOUT_FAMILIES or recipe not in RECIPES:raise ValueError('unknown analytic recipe')
    g=np.random.default_rng(seed)
    values=dict(low=g.uniform(.05,.4,3).astype(np.float32),high=g.uniform(.6,.95,3).astype(np.float32),
        angle=float(g.uniform(-np.pi,np.pi)),freq=float(g.uniform(3,24)),phase=g.uniform(0,2*np.pi,4).astype(np.float32),
        cells=int(g.integers(4,25)),gradient=g.uniform(-1.1,1.1,2).astype(np.float32),
        temperature=g.uniform(.9,1.1,3).astype(np.float32),gain=float(g.uniform(.9,1.1)),
        alpha=1. if recipe=='hard' else float(g.uniform(.4,.75)),feather_pixels=4.,shade_sigma=2.)
    if family=='fourier':
        values.update(frequencies=g.uniform(-20,20,(4,2)).astype(np.float32),amplitudes=g.uniform(.2,1.,4).astype(np.float32))
    if family=='fractal':
        for n in (4,8,16,32,64):values[f'noise{n}']=g.random((n,n),dtype=np.float32)
    if family=='wood':values.update(noise32=g.random((32,32),dtype=np.float32),warp=float(g.uniform(.02,.08)))
    if family=='voronoi':
        n=int(g.integers(12,33));values.update(sites=g.random((n,2),dtype=np.float32),site_values=g.random(n,dtype=np.float32))
    return BackgroundSpec(family,recipe,int(seed),values)


def training_spec(seed,index):
    # Each12-case block contains every family x recipe exactly once. Views use independent seeds.
    combinations=[(f,r) for f in TRAIN_FAMILIES for r in RECIPES]
    order=np.random.default_rng(seed+index//len(combinations)).permutation(len(combinations))
    f,r=combinations[int(order[index%len(combinations)])]
    return sample_spec(seed+100000+index,f,r)


def texture(spec,h,w):
    p=spec.values
    y,x=np.meshgrid(np.linspace(0,1,h,dtype=np.float32),np.linspace(0,1,w,dtype=np.float32),indexing='ij')
    u=x*np.cos(p['angle'])+y*np.sin(p['angle']);v=-x*np.sin(p['angle'])+y*np.cos(p['angle'])
    if spec.family=='fourier':
        z=sum(a*np.sin(2*np.pi*(fx*x+fy*y)+phase) for (fx,fy),a,phase in zip(p['frequencies'],p['amplitudes'],p['phase']))
        z=.5+.5*z/float(np.sum(p['amplitudes']))
    elif spec.family=='stripes':z=.5+.5*np.sin(2*np.pi*p['freq']*u+p['phase'][0])
    elif spec.family=='checker':z=(np.floor(u*p['cells'])+np.floor(v*p['cells']))%2
    elif spec.family=='gradient':z=np.clip(.5+p['gradient'][0]*(x-.5)+p['gradient'][1]*(y-.5),0,1)
    elif spec.family=='fractal':
        sizes=(4,8,16,32,64);weights=np.array([.5**i for i in range(len(sizes))])
        z=sum(float(a)*cv2.resize(p[f'noise{n}'],(w,h),interpolation=cv2.INTER_LINEAR) for n,a in zip(sizes,weights))/float(weights.sum())
    elif spec.family=='wood':
        noise=cv2.resize(p['noise32'],(w,h),interpolation=cv2.INTER_LINEAR)-.5
        z=.5+.5*np.sin(2*np.pi*p['freq']*(u+p['warp']*noise)+p['phase'][0])
    elif spec.family=='voronoi':
        distances=(x[...,None]-p['sites'][:,0])**2+(y[...,None]-p['sites'][:,1])**2
        z=p['site_values'][np.argmin(distances,axis=-1)]
    elif spec.family=='weave':
        a=np.sin(2*np.pi*p['freq']*u+p['phase'][0]);b=np.sin(2*np.pi*(p['freq']*.73)*v+p['phase'][1])
        z=.5+.5*np.tanh(2*a*b)
    else:raise ValueError(spec.family)
    return np.clip(p['low']+(p['high']-p['low'])*z[...,None],0,1).astype(np.float32)


def apply_background(image,foreground,spec):
    if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3:raise ValueError('uint8 HWC RGB required')
    if foreground.dtype!=np.bool_ or foreground.shape!=image.shape[:2]:raise ValueError('aligned Boolean mask required')
    if not 0<=spec.strength<=1:raise ValueError('strength outside[0,1]')
    bg=~foreground;x=image.astype(np.float32)/255
    if not np.any(bg) or spec.strength==0:
        return image.copy(),dict(foreground_bit_exact=True,background_changed_fraction=0.,no_effect=True,alpha_foreground_max=0.)
    p=spec.values;target=texture(spec,*foreground.shape)
    shade=np.ones(foreground.shape,np.float32)
    if spec.recipe=='shade_mix':
        # RGB-luma proxy, NOT a physical illumination/shadow decomposition.
        luma=x@np.array([.2126,.7152,.0722],dtype=np.float32)
        low=cv2.GaussianBlur(luma,(0,0),p['shade_sigma'],borderType=cv2.BORDER_REFLECT_101)
        reference=max(float(np.median(low[bg])),1e-3)
        shade=np.clip(low/reference,.4,1.6)
        target=target*shade[...,None]
    target=np.clip(target*p['temperature']*p['gain'],0,1)
    distance=cv2.distanceTransform(bg.astype(np.uint8),cv2.DIST_L2,5)
    feather=np.clip(distance/p['feather_pixels'],0,1)
    alpha=(spec.strength*p['alpha']*feather*bg).astype(np.float32)
    assert not np.any(alpha[foreground])
    y=x*(1-alpha[...,None])+target*alpha[...,None]
    result=np.clip(np.rint(y*255),0,255).astype(np.uint8)
    result[foreground]=image[foreground]
    assert np.array_equal(result[foreground],image[foreground]) and np.isfinite(y).all()
    return result,dict(foreground_bit_exact=True,alpha_foreground_max=0.,no_effect=False,
        background_changed_fraction=float(np.any(result!=image,axis=-1)[bg].mean()),
        alpha_background_mean=float(alpha[bg].mean()),shade_min=float(shade[bg].min()),shade_max=float(shade[bg].max()),
        approximation='source RGB-luma guidance plus blending;not exact preservation of physical shadows')
