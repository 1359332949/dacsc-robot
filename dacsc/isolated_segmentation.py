"""Dedicated GL framebuffer for exposure segmentation; native renderer is untouched."""
import copy
import numpy as np


def scene_geometry_signature(scene):
    rows=[]
    for g in scene.geoms[:scene.ngeom]:
        rows.append((int(g.objtype),int(g.objid),int(g.type),
                     np.array(g.pos).copy(),np.array(g.mat).copy(),np.array(g.size).copy(),np.array(g.rgba).copy()))
    cameras=[]
    for camera in scene.camera:
        fields={}
        for name in ('pos','forward','up','frustum_center','frustum_width','frustum_bottom','frustum_top','frustum_near','frustum_far','orthographic'):
            if hasattr(camera,name):fields[name]=np.asarray(getattr(camera,name)).copy()
        cameras.append(fields)
    return rows,cameras


def same_scene_geometry(a,b):
    if len(a[0])!=len(b[0]) or len(a[1])!=len(b[1]):return False
    for x,y in zip(a[0],b[0]):
        if x[:3]!=y[:3] or any(not np.array_equal(u,v) for u,v in zip(x[3:],y[3:])):return False
    for x,y in zip(a[1],b[1]):
        if x.keys()!=y.keys() or any(not np.array_equal(x[k],y[k]) for k in x):return False
    return True


class IsolatedSegmentation:
    def __init__(self,sim):
        import mujoco
        self.model=getattr(sim.model,'_model',sim.model)
        self.renderer=mujoco.Renderer(self.model,height=256,width=256,max_geom=10000)
        self.native_context=sim._render_context_offscreen

    def capture(self,sim,native_context):
        try:
            live_data=getattr(sim.data,'_data',sim.data)
            data=copy.copy(live_data) # includes current cached/derived poses; no mj_forward
            assert not np.shares_memory(data.qpos,live_data.qpos)
            expected=scene_geometry_signature(native_context.scn)
            self.renderer.update_scene(data,camera=copy.copy(native_context.cam),
                                       scene_option=copy.copy(native_context.vopt))
            self.renderer.scene.flags[:]=native_context.scn.flags
            self.renderer.enable_segmentation_rendering()
            seg=self.renderer.render()
            if not same_scene_geometry(expected,scene_geometry_signature(self.renderer.scene)):
                raise RuntimeError('isolated segmentation scene/camera differs from native exposure')
            # Official Renderer: top-down (objid,objtype). Pinned robosuite: bottom-up (objtype,objid).
            return np.ascontiguousarray(seg[::-1,:,::-1])
        finally:native_context.gl_ctx.make_current()

    def close(self):
        try:self.renderer.close()
        finally:self.native_context.gl_ctx.make_current()
