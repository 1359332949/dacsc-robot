"""Explicit observation-perturbation specs and source state-pair loss algebra."""
from dataclasses import dataclass
import hashlib
import torch
import torch.nn.functional as F

COUNTS=(15,19,32,15,22,32,22,19,17,21)

@dataclass
class PerturbSpec:
    mode:int
    values:dict
    def digest(self):
        h=hashlib.sha256(str(self.mode).encode())
        for k,v in sorted(self.values.items()):
            h.update(k.encode())
            if torch.is_tensor(v):
                h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.contiguous().view(torch.uint8).numpy().tobytes())
            else:h.update(repr(v).encode())
        return h.hexdigest()


def partner(index,n):
    if n<2 or not 0<=index<n:raise ValueError('pair requires >=2 frames and valid index')
    return (index+n//2)%n


def sample_spec(gen,mode=None,h=256,w=256):
    mode=int(torch.randint(0,5,(1,),generator=gen)) if mode is None else int(mode)
    def uniform(a,b):return float(torch.empty(1).uniform_(a,b,generator=gen))
    if mode==0:values=dict(radius=uniform(.25,.85))
    elif mode==1:values=dict(kernel_size=int(torch.randint(3,15,(1,),generator=gen))|1,sigma=uniform(.5,4.))
    elif mode==2:values=dict(gain=uniform(.55,1.45),bias=uniform(-.15,.15),color_mat=torch.eye(3)+.08*torch.randn(3,3,generator=gen))
    elif mode==3:values=dict(low_grid_8x8=torch.rand(1,3,8,8,generator=gen),alpha=uniform(.05,.35))
    elif mode==4:
        amp=uniform(.01,.06);disp=torch.randn(1,h,w,2,generator=gen)
        disp=F.avg_pool2d(disp.permute(0,3,1,2),5,1,2).permute(0,2,3,1).contiguous()
        values=dict(amp=amp,disp_field=disp)
    else:raise ValueError('five modes only')
    return PerturbSpec(mode,values)


def apply_perturb(images,spec):
    x=images.float();v=spec.values;b,c,h,w=x.shape
    if spec.mode==0:
        f=torch.fft.fftshift(torch.fft.fft2(x,dim=(-2,-1)))
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
        mask=(yy.square()+xx.square()<=v['radius']**2).float()[None,None]
        x=torch.fft.ifft2(torch.fft.ifftshift(f*mask,dim=(-2,-1)),dim=(-2,-1)).real
    elif spec.mode==1:
        size=v['kernel_size'];axis=torch.arange(size,device=x.device,dtype=x.dtype)-(size-1)/2
        k=torch.exp(-axis.square()/(2*v['sigma']**2));k=k/k.sum();k=(k[:,None]*k[None,:])[None,None]
        x=F.conv2d(x,k.expand(c,1,size,size),padding=size//2,groups=c)
    elif spec.mode==2:
        mean=x.mean((-2,-1),keepdim=True);x=(x-mean)*v['gain']+mean+v['bias']
        x=torch.einsum('ij,bjhw->bihw',v['color_mat'].to(x.device),x)
    elif spec.mode==3:
        low=F.interpolate(v['low_grid_8x8'].to(x.device),size=(h,w),mode='bilinear',align_corners=False)
        x=(1-v['alpha'])*x+v['alpha']*low
    elif spec.mode==4:
        yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
        grid=torch.stack([xx,yy],-1)[None];disp=v['disp_field'].to(x.device)
        if disp.shape!=(1,h,w,2):raise ValueError('saved displacement shape mismatch')
        x=F.grid_sample(x,(grid+v['amp']*disp).clamp(-1,1),align_corners=True,mode='bilinear')
    else:raise ValueError(spec.mode)
    return x.clamp(0,1)


def pair_loss(student_i,student_j,teacher_i,teacher_j):
    a,b,y,z=[x.float() for x in (student_i,student_j,teacher_i.detach(),teacher_j.detach())]
    scale=(.5*(y.square().mean()+z.square().mean())+1e-6).detach()
    return ((a-y)-(b-z)).square().mean()/scale


def combine(base_i,base_j,pair,weight):return .5*(base_i+base_j)+float(weight)*pair
