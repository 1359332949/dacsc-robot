"""Shared train/validation acquisition. Strict state; bounded raw RGB; no pixel substitution."""
import hashlib
import numpy as np
from dacsc.exposure_capture import snapshot,same_snapshot,rng_digest
from dacsc.isolated_segmentation import IsolatedSegmentation
from dacsc.procedural_background import sample_spec,texture
from dacsc.egl_readback_guard import check_clean,rgb_stats,visible_effect


def byte_hash(a):return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast('B')).hexdigest()


class SurfaceRenderer:
    def __init__(self,sim):
        self.sim=sim;self.m=sim.model;self.ctx=sim._render_context_offscreen
        self.segmenter=IsolatedSegmentation(sim);self.events=[]
        self.names=[self.m.geom_id2name(i) or '' for i in range(self.m.ngeom)]
        self.ids=dict(table=[i for i,n in enumerate(self.names) if n=='table_visual'],wall=[i for i,n in enumerate(self.names) if n.startswith('wall_')])
        self.materials={s:sorted({int(self.m.geom_matid[i]) for i in ids}) for s,ids in self.ids.items()}
        self.tex=getattr(self.m,'tex_data' if hasattr(self.m,'tex_data') else 'tex_rgb')
        self.original_texture_hash=byte_hash(self.tex)
        self.original_bindings={k:np.asarray(getattr(self.m,k)).copy() for k in ('geom_matid','mat_texid','mat_rgba','mat_texrepeat')}
        for surface,mats in self.materials.items():
            if -1 in mats:raise RuntimeError('missing target material')
            for mat in mats:
                assert set(np.flatnonzero(self.m.geom_matid==mat))<=set(self.ids[surface])
                ids=[int(x) for x in self.m.mat_texid[mat] if x>=0];assert ids
                for tid in ids:assert set(np.flatnonzero(np.any(self.m.mat_texid==tid,axis=1)))<=set(mats)

    def pair(self):
        import mujoco
        from dacsc.exposure_capture import CAMERAS
        before=snapshot(self.sim);rng=rng_digest();flags=self.ctx.scn.flags.copy()
        self.ctx.gl_ctx.make_current();mujoco.mjr_finish();rgbs=[];segs=[]
        for camera in CAMERAS:
            rgbs.append(np.asarray(self.sim.render(256,256,camera_name=camera)).copy())
            segs.append(self.segmenter.capture(self.sim,self.ctx).copy())
        self.ctx.gl_ctx.make_current();mujoco.mjr_finish()
        assert same_snapshot(before,snapshot(self.sim)) and rng==rng_digest()
        assert np.array_equal(flags,self.ctx.scn.flags)
        return rgbs,segs

    def anchor(self):
        self.frame_state=snapshot(self.sim);self.frame_rng=rng_digest()
        self.clean,self.clean_seg=self.pair();return self.clean

    def prepared(self,family,seeds):
        values={}
        for surface,mats in self.materials.items():
            spec=sample_spec(seeds[surface],family,'hard')
            for mat in mats:
                for tid in (int(x) for x in self.m.mat_texid[mat] if x>=0):
                    n=int(self.m.tex_nchannel[tid]) if hasattr(self.m,'tex_nchannel') else 3;assert n==3
                    values[surface,tid]=np.rint(texture(spec,int(self.m.tex_height[tid]),int(self.m.tex_width[tid]))*255).astype(np.uint8).reshape(-1)
        return values

    def perturb(self,prepared,scope,meta):
        import mujoco
        surfaces={'table-only':('table',),'wall-only':('wall',),'table+wall':('table','wall')}[scope]
        cb,sg=self.pair()
        checks=check_clean(self.clean,cb,dict(**meta,comparison='clean_vs_cb'),self.events)
        assert all(np.array_equal(a,b) for a,b in zip(self.clean_seg,sg)),'anchor segmentation changed'
        backup={}
        try:
            for (surface,tid),value in prepared.items():
                if surface not in surfaces:continue
                adr=int(self.m.tex_adr[tid]);backup[tid]=(adr,self.tex[adr:adr+len(value)].copy())
                self.tex[adr:adr+len(value)]=value;self.ctx.gl_ctx.make_current()
                mujoco.mjr_uploadTexture(self.m._model,self.ctx.con,tid);mujoco.mjr_finish()
            shifted,shiftseg=self.pair()
        finally:
            for tid,(adr,value) in backup.items():
                self.tex[adr:adr+len(value)]=value;self.ctx.gl_ctx.make_current()
                mujoco.mjr_uploadTexture(self.m._model,self.ctx.con,tid);mujoco.mjr_finish()
        after,afterseg=self.pair()
        restore=check_clean(cb,after,dict(**meta,comparison='cb_vs_after'),self.events)
        assert all(np.array_equal(a,b) and np.array_equal(a,c) for a,b,c in zip(sg,shiftseg,afterseg))
        assert same_snapshot(self.frame_state,snapshot(self.sim)) and self.frame_rng==rng_digest()
        for k,v in self.original_bindings.items():np.testing.assert_array_equal(getattr(self.m,k),v)
        assert byte_hash(self.tex)==self.original_texture_hash,'whole CPU texture changed'
        flags=[visible_effect(a,b) for a,b in zip(shifted,cb)]
        import mujoco
        gids=[g for s in surfaces for g in self.ids[s]]
        visible=[int(((g[...,0]==int(mujoco.mjtObj.mjOBJ_GEOM))&np.isin(g[...,1],gids)).sum()) for g in sg]
        return shifted,dict(visible_effect=flags,target_surface_pixels=visible,
            clean_comparison=checks,restore_comparison=restore,material_effect=[rgb_stats(a,b) for a,b in zip(shifted,cb)],
            strict_state_rng_segmentation_material_cpu_texture=True,rgb_bit_exact_all=all(r['exact'] for r in checks+restore))

    def close(self):self.segmenter.close()
