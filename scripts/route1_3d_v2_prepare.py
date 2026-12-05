"""Immutable v2 inheritance seal; never opens simulator or policy weights."""
import json
from pathlib import Path
import shutil
from preflight_dacsc_v3_c0 import ROOT,sha,write

OUT=ROOT/'runs/dacsc_route1_3d_v2';OLD=ROOT/'runs/dacsc_route1_3d_v1'
EXPECTED='46374174bfc62d9c5e2a47a5df39a766e0269fe6e28ac6821bcbef17b1315976'
CODE=('dacsc/dacsc_channel_bridge.py','dacsc/route1_priors.py','dacsc/post_bridge.py','dacsc/egl_readback_guard.py','dacsc/route1_rendering_v2.py',
      'scripts/route1_3d_v2_prepare.py','scripts/route1_3d_v2_render.py','scripts/route1_3d_plan.py','docs/DACSC_ROUTE1_3D_V2_PROTOCOL.md')


def main():
    assert not OUT.exists(),'preserve all existing v2 attempts'
    assert sha(OLD/'validation_seal.json')==EXPECTED
    assert json.loads((OLD/'c0_summary.json').read_text())['status']=='PASS_C0_PHYSICS_ONLY'
    assert json.loads((OLD/'status.json').read_text())['status']=='STOP_RENDER_GUARD'
    oldseal=json.loads((OLD/'render_seal.json').read_text())
    assert sha(ROOT/'dacsc/dacsc_channel_bridge.py')==oldseal['channel_module_sha256']
    assert sha(ROOT/'dacsc/route1_priors.py')==oldseal['source_prior_code_sha256']
    draw=ROOT/'docs/data/dacsc_route1_3d_v1/planned_draws.json'
    assert sha(draw)=='1cd2fbc9d1312ef1f54b3e48a3a26d2d23621f4a8799dc920b6ae27b7c301f3e'
    OUT.mkdir(parents=True);shutil.copyfile(OLD/'validation_seal.json',OUT/'validation_seal.json');shutil.copyfile(draw,OUT/'planned_draws.json')
    write(OUT/'inheritance_seal.json',dict(status='V2_ACQUISITION_SEALED',validation_sha256=EXPECTED,draw_sha256=sha(draw),
        inherited_v1_stop_sha256=sha(OLD/'status.json'),code_sha256={p:sha(ROOT/p) for p in CODE},
        raw_rgb_tolerance=dict(max_abs_diff=1,changed_pixels=16),no_pixel_substitution=True,
        geometry_family='wood',expected_training_inputs=2280,expected_validation_inputs=337,
        actual_training_updates=0,model_weights_loaded=False))
    print('V2_INHERITANCE_PASS',sha(OUT/'inheritance_seal.json'),flush=True)

if __name__=='__main__':main()
