"""Require a real NVIDIA EGL context before any scored campaign run."""
import json,os
from pathlib import Path
import torch
from phase3_smolvla_common import setup_case
from OpenGL.GL import glGetString,GL_RENDERER,GL_VENDOR,GL_VERSION
out=Path('/hy-tmp/patch-diag/runs/phase4_closeout_20261201');out.mkdir(parents=True,exist_ok=True)
suite,_,obs=setup_case(0,2)
try:
    r=dict(torch=torch.__version__,cuda=torch.version.cuda,egl_device=os.environ.get('MUJOCO_EGL_DEVICE_ID'),
        renderer=glGetString(GL_RENDERER).decode(),vendor=glGetString(GL_VENDOR).decode(),gl_version=glGetString(GL_VERSION).decode(),
        agent_shape=list(obs['agentview_image'].shape),wrist_shape=list(obs['robot0_eye_in_hand_image'].shape),noise=suite._env.noise)
    (out/'runtime_render_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
    assert r['vendor']=='NVIDIA Corporation' and 'RTX 3090' in r['renderer'],r
    assert r['agent_shape']==r['wrist_shape']==[256,256,3] and r['noise']==0
    print('NVIDIA_EGL_PASS',json.dumps(r))
finally:suite.close()
