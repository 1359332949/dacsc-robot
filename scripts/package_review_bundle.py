"""Small, exact-commit code/reports ZIPs; no raw evidence, weights or nested ZIPs.

Usage: python3 scripts/package_review_bundle.py --profile review --ref HEAD --out /path/review.zip
The source revision is immutable; working-tree files and incomplete run outputs
are never picked up. Per-file SHA256 manifest and archive CRC are verified.
"""
import argparse,hashlib,json,subprocess,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORTS={
 'docs/CORP_MAIN_TABLE_V2.md','docs/PHASE4_CLOSEOUT.md','docs/PHASE4_CLOSEOUT_CAMPAIGN_20261201.md',
 'docs/PHASE4_SOH_SPATIAL_COMPLETE.md','docs/PHASE4_SOH_BETA_CLOSEDLOOP.md','docs/PHASE4_SOH_OBJECT_TRANSFER.md',
 'docs/SMOLVLA_ACTMAD_PROTOCOL_V1.md','docs/SMOLVLA_ACTMAD_BASELINE_V1.md','docs/DELIVERY_GUIDE.md',
 'docs/LEGACY_EVIDENCE_STORAGE.md','docs/SOH_TEMPORAL_GATE_V1.md','docs/SOH_TEMPORAL_GATE_PROTOCOL_V1.md','docs/SOH_STATEFIX_V1.md','docs/SOH_STATEFIX_PROTOCOL_V1.md','docs/SOH_STATEFIX_STAGE_REVIEW.md','docs/SOH_SUBSPACE_CONTRACT_V1.md','docs/SOH_SUBSPACE_CONTRACT_PROTOCOL_V1.md','docs/SOH_SPATIAL_HELDOUT_STAGE0_V1.md','docs/SOH_OBJECT_HELDOUT_STAGE0_V1.md','docs/SOH_SPATIAL9_CONFIRMATION_PROTOCOL_V1.md','docs/SOH_SPATIAL9_CONFIRMATION_V1.md','docs/SOH_SPATIAL9_ADMISSION_V1.md','docs/SOH_SPATIAL9_CONFIRMATION_V2.md','docs/SOH_SPATIAL9_CONFIRMATION_V3.md'}
DATA=('docs/data/phase4_closeout_20261201/','docs/data/smolvla_actmad_v1/','docs/data/soh_temporal_gate_v1/','docs/data/soh_statefix_v1/','docs/data/soh_subspace_contract_v1/','docs/data/soh_spatial_heldout_v1/','docs/data/soh_object_heldout_v1/','docs/data/soh_spatial9_heldout_v1/','docs/data/soh_spatial9_confirmation_v1/','docs/data/soh_spatial9_confirmation_v2/','docs/data/soh_spatial9_confirmation_v3/')

def choose(path,profile,focus='all'):
 if focus=='b0-gate':
  reports=path in ('docs/DACSC_B0_GATE_LR_PROTOCOL.md','docs/DACSC_B0_GATE_LR_FINDINGS.md','docs/DACSC_B0_GATE_STRATEGY_REVIEW.md') or (path.startswith('docs/data/dacsc_b0_gate_lr_v1/') and path.endswith(('.json','.jsonl','.log','.md')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','scripts/run_b0_gate_lr.py','dacsc/b0_gate_optimizer.py','tests/test_b0_gate_optimizer.py','tests/test_b0_proposed_gate_math.py','scripts/audit_b0_strategy_numbers.py',
   'scripts/train_dacsc_b0.py','scripts/train_dacsc_b0_batched.py','scripts/benchmark_dacsc_b0_batches.py','dacsc/post_bridge.py','dacsc/post_action_tape.py','dacsc/native_action_tape.py','dacsc/procedural_background.py','dacsc/smolvla_causal_probe.py','scripts/audit_smolvla_causal_source.py','scripts/phase3_smolvla_common.py')
  return reports or (profile=='review' and code)
 if focus=='b0-run':
  reports=path in ('docs/DACSC_B0_TRAINING_STATUS.md','docs/DACSC_B0_RUN_PROTOCOL.md') or (path.startswith('docs/data/dacsc_b0_training_v1/') and path.endswith(('.json','.log','.md')))
  code=path in ('scripts/train_dacsc_b0.py','scripts/run_dacsc_b0.py','dacsc/b0_training_plan.py','tests/test_b0_training_plan.py')
  return reports or choose(path,profile,'b0-prep') or (profile=='review' and code)
 if focus=='b0-prep':
  reports=path in ('docs/DACSC_B0_PREPARATION_FINDINGS.md','docs/DACSC_B0_FINAL_PROTOCOL.md','docs/DACSC_B0_PREFLIGHT_PROTOCOL.md','docs/DACSC_SOURCE_V2_PROTOCOL.md') or (path.startswith('docs/data/dacsc_b0_preparation_v1/') and path.endswith(('.json','.png','.log','.md')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','dacsc/exposure_capture.py','dacsc/isolated_segmentation.py','dacsc/post_bridge.py','dacsc/post_action_tape.py','dacsc/procedural_background.py','dacsc/native_action_tape.py','dacsc/smolvla_causal_probe.py','scripts/phase3_smolvla_common.py','scripts/audit_smolvla_causal_source.py','scripts/capture_bridge_source_v2.py','scripts/run_source_v2_capture.py','scripts/preflight_b0_losses.py','scripts/audit_source_v2_native_sequence.py','scripts/audit_source_v2_repeatability.py','scripts/preview_b0_augmentation.py','scripts/export_b0_preparation.py','tests/test_exposure_capture.py','tests/test_procedural_background.py','tests/test_post_action_tape.py','tests/test_post_bridge.py')
  return reports or (profile=='review' and code)
 if focus=='bridge-stage1-design':
  reports=path in ('docs/DACSC_BRIDGE_STAGE1_MINIMAL_PROTOCOL_DRAFT.md','docs/DACSC_BRIDGE_STAGE1_DESIGN_REVIEW.md') or (path.startswith('docs/data/dacsc_bridge_stage1_design_v1/') and path.endswith(('.json','.json.gz','.log','.md')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','dacsc/post_bridge.py','tests/test_post_bridge.py',
   'scripts/audit_bridge_stage1_inventory.py','scripts/preflight_post_bridge.py','scripts/audit_bridge_source_prefix.py','scripts/diagnose_bridge_source_sync.py',
   'scripts/preflight_native_pullback.py','dacsc/native_action_tape.py','dacsc/smolvla_causal_probe.py','dacsc/smolvla_oracle_probe.py',
   'scripts/audit_smolvla_causal_source.py','scripts/phase3_smolvla_common.py','scripts/phase4_soh_train.py','scripts/phase4_soh_statefix.py')
  return reports or (profile=='review' and code)
 if focus=='bridge-stage0':
  reports=path in ('docs/DACSC_BRIDGE_STAGE0_PROTOCOL.md','docs/DACSC_BRIDGE_STAGE0_LITERATURE.md','docs/DACSC_BRIDGE_STAGE0_STATUS.md','docs/DACSC_BRIDGE_STAGE0_FINDINGS.md') or (path.startswith('docs/data/dacsc_bridge_stage0_v1/') and path.endswith(('.json','.json.gz','.png','.log','.md')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','dacsc/bridge_stage0.py','tests/test_bridge_stage0.py',
   'scripts/probe_bridge_stage0.py','scripts/report_bridge_stage0.py','scripts/run_bridge_stage0.py','scripts/audit_bridge_stage0_inputs.py','scripts/export_bridge_stage0.py','scripts/describe_bridge_stage0_gripper.py',
   'scripts/audit_smolvla_causal_source.py','scripts/phase3_smolvla_common.py','dacsc/smolvla_causal_probe.py')
  return reports or (profile=='review' and code)
 if focus=='soh-pair':
  reports=path in ('docs/SOH_PAIR_ABLATION_V1_PROTOCOL.md','docs/SOH_PAIR_ABLATION_V1_STATUS.md','docs/SOH_PAIR_ABLATION_V1_FINDINGS.md') or (path.startswith('docs/data/soh_pair_ablation_v1/') and path.endswith(('.json','.json.gz','.png','.log','.md')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','dacsc/soh_pair_protocol.py','scripts/soh_pair_ablation_v1.py',
   'scripts/audit_soh_pair_fingerprints.py','scripts/run_soh_pair_training.sh','scripts/run_soh_pair_campaign.py','scripts/export_soh_pair_ablation_v1.py','scripts/eval_soh_pair_ablation_v1.py',
   'tests/test_soh_pair_protocol.py','tests/test_soh_pair_metrics.py','scripts/phase4_soh_train.py','scripts/phase4_soh_statefix.py',
   'scripts/phase4_soh_clean5_eval.py','scripts/phase3_smolvla_common.py','scripts/audit_smolvla_causal_source.py','scripts/audit_smolvla_source_oracle.py',
   'dacsc/smolvla_soh.py','dacsc/smolvla_v1_hook.py','dacsc/smolvla_causal_probe.py','dacsc/smolvla_oracle_probe.py')
  return reports or (profile=='review' and code)
 if focus=='pixel-canon':
  reports=path in ('docs/PIXEL_CANON_STAGE1_PROTOCOL.md','docs/PIXEL_CANON_STAGE1_FINDINGS.md') or (path.startswith('docs/data/pixel_canon_stage1_v1/') and path.endswith(('.json','.json.gz','.png','.log')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','dacsc/pixel_canon_probe.py','scripts/probe_pixel_canon_stage1.py',
   'tests/test_pixel_canon_probe.py','scripts/audit_pixel_canon_stage1.py','scripts/describe_pixel_fg_residual.py','scripts/audit_smolvla_causal_source.py','scripts/audit_smolvla_source_oracle.py',
   'scripts/phase3_smolvla_common.py','dacsc/smolvla_causal_probe.py','dacsc/smolvla_oracle_probe.py','dacsc/smolvla_v1_hook.py')
  return reports or (profile=='review' and code)
 if focus=='source-contraction':
  reports=path in ('docs/SOURCE_CONTRACTION_PROTOCOL.md','docs/SOURCE_CONTRACTION_FINDINGS.md','docs/NATIVE_PULLBACK_CENSUS_PROTOCOL.md') or (path.startswith('docs/data/source_contraction_v1/') and path.endswith(('.json','.json.gz','.png','.log')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','dacsc/source_contraction.py','dacsc/pullback_moments.py',
   'scripts/probe_source_contraction.py','scripts/report_source_contraction.py','scripts/preflight_source_contraction.py','scripts/describe_source_metric_overlap.py','scripts/diagnose_source_geometry.py','scripts/evaluate_source_contraction_v2.py','scripts/audit_source_contraction_capture.py','scripts/audit_source_geometry_activity.py',
   'scripts/audit_smolvla_causal_source.py','scripts/audit_smolvla_source_oracle.py','scripts/phase3_smolvla_common.py','dacsc/smolvla_v1_hook.py',
   'dacsc/smolvla_causal_probe.py','dacsc/smolvla_oracle_probe.py','tests/test_source_contraction.py','tests/test_source_contraction_properties.py')
  return reports or (profile=='review' and code)
 if focus=='native-census':
  reports=path in ('docs/NATIVE_PULLBACK_CENSUS_PROTOCOL.md','docs/NATIVE_PULLBACK_CENSUS_FINDINGS.md') or (path.startswith('docs/data/native_pullback_v1/') and path.endswith(('.json','.json.gz','.bin.gz','.png')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','dacsc/native_action_tape.py','dacsc/pullback_moments.py',
   'scripts/measure_native_pullback.py','scripts/preflight_native_pullback.py','scripts/analyze_native_pullback.py','scripts/validate_native_pullback.py',
   'scripts/audit_smolvla_causal_source.py','scripts/phase3_smolvla_common.py','dacsc/smolvla_causal_probe.py','dacsc/smolvla_v1_hook.py',
   'tests/test_native_action_tape.py','tests/test_pullback_moments.py')
  return reports or (profile=='review' and code)
 if focus=='ameb-spec':
  reports=path=='docs/AMEB_SPEC_AUDIT_V1.md' or (path.startswith('docs/data/ameb_spec_audit_v1/') and path.endswith('.json'))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','scripts/audit_ameb_spec.py','scripts/validate_ameb_lw_reference.py','tests/test_ameb_spec_audit.py','dacsc/action_metrics.py','scripts/phase4_soh_subspace.py')
  return reports or (profile=='review' and code)
 if focus=='source-audit':
  reports=path in ('docs/SMOLVLA_CAUSAL_SOURCE_PROTOCOL.md','docs/SMOLVLA_CAUSAL_SOURCE_FINDINGS.md','docs/SMOLVLA_BORDER_LITERATURE_NOTES.md') or (path.startswith(('docs/data/smolvla_causal_source_v1/','docs/data/smolvla_source_oracle_v1/')) and path.endswith(('.json','.md','.png','.json.gz')))
  code=path in ('AGENTS.md','scripts/package_review_bundle.py','scripts/phase3_smolvla_common.py','dacsc/smolvla_v1_hook.py',
   'dacsc/smolvla_causal_probe.py','dacsc/smolvla_oracle_probe.py','scripts/audit_smolvla_causal_source.py',
   'scripts/audit_smolvla_source_oracle.py','scripts/report_smolvla_causal_source.py',
   'tests/test_smolvla_causal_probe.py','tests/test_smolvla_oracle_probe.py','tests/test_smolvla_causal_report.py')
  return reports or (profile=='review' and code)
 report=path in REPORTS or (path.startswith(DATA) and path.endswith('.json'))
 report=report or path in ('docs/data/corp_main_table_v2/spatial_5arm.json','docs/data/corp_main_table_v2/object_5arm.json','docs/PRISM_STAGE1_PROTOCOL.md','docs/PRISM_STAGE1_FINDINGS.md','docs/SOH_COMPETENCE_AUDIT_PROTOCOL.md','docs/SOH_COMPETENCE_AUDIT_FINDINGS.md','docs/SOH_LIGHTING_SHADOW30_PROTOCOL.md','docs/SOH_LIGHTING_SHADOW30_FINDINGS.md')
 report=report or (path.startswith(('docs/data/prism_stage1_v1/','docs/data/soh_competence_audit_v1/','docs/data/soh_lighting_shadow30_v1/')) and path.endswith(('.json','.md','.png','.json.gz')))
 report=report or path in ('docs/SMOLVLA_BORDER_PROBE_PROTOCOL.md','docs/SMOLVLA_BORDER_PROBE_FINDINGS.md','docs/SMOLVLA_BORDER_LITERATURE_NOTES.md')
 report=report or (path.startswith('docs/data/smolvla_border_probe_v1/') and path.endswith(('.json','.md','.png','.json.gz')))
 report=report or choose(path,'reports','source-audit')
 report=report or choose(path,'reports','ameb-spec')
 report=report or choose(path,'reports','native-census')
 report=report or choose(path,'reports','source-contraction')
 report=report or choose(path,'reports','pixel-canon')
 report=report or choose(path,'reports','soh-pair')
 report=report or choose(path,'reports','bridge-stage0')
 report=report or choose(path,'reports','bridge-stage1-design')
 report=report or choose(path,'reports','b0-prep')
 report=report or choose(path,'reports','b0-run')
 report=report or choose(path,'reports','b0-gate')
 if profile=='reports':return report
 code=path=='AGENTS.md' or path in ('.gitattributes','.gitignore') or (path.startswith(('dacsc/','scripts/','tests/','experiments/','.github/')) and path.endswith(('.py','.sh','.toml','.yaml','.yml','.txt')))
 return code or report

def main():
 p=argparse.ArgumentParser();p.add_argument('--profile',choices=('review','reports'),default='review');p.add_argument('--focus',choices=('all','source-audit','ameb-spec','native-census','source-contraction','pixel-canon','soh-pair','bridge-stage0','bridge-stage1-design','b0-prep','b0-run','b0-gate'),default='all');p.add_argument('--ref',default='HEAD');p.add_argument('--out',type=Path,required=True);p.add_argument('--max-mib',type=float,default=5.);a=p.parse_args()
 rev=subprocess.check_output(['git','rev-parse',a.ref+'^{commit}'],cwd=ROOT,text=True).strip()
 tree=subprocess.check_output(['git','ls-tree','-rz',rev],cwd=ROOT).split(b'\0');chosen=[]
 for entry in tree:
  if not entry:continue
  header,name=entry.split(b'\t',1);mode,kind,oid=header.decode().split();name=name.decode()
  if kind=='blob' and mode=='100644' and choose(name,a.profile,a.focus):chosen.append((name,oid))
  elif kind=='blob' and mode=='100755' and choose(name,a.profile,a.focus):chosen.append((name,oid))
 assert chosen,'Empty bundle'
 out=a.out.expanduser().resolve();out.parent.mkdir(parents=True,exist_ok=True);tmp=out.with_suffix(out.suffix+'.pending');records=[]
 cat=subprocess.Popen(['git','cat-file','--batch'],cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 try:
  with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
   for name,oid in sorted(chosen):
    cat.stdin.write((oid+'\n').encode());cat.stdin.flush();header=cat.stdout.readline().decode().strip().split();assert header[:2]==[oid,'blob']
    content=cat.stdout.read(int(header[2]));assert cat.stdout.read(1)==b'\n'
    z.writestr(name,content)
    records.append(dict(path=name,git_blob=oid,bytes=len(content),sha256=hashlib.sha256(content).hexdigest()))
   manifest=dict(source_commit=rev,profile=a.profile,focus=a.focus,files=records,scope='Exact committed source/reports only; no weights, raw trajectories, .git or nested archives. Not a standalone model/environment distribution.')
   z.writestr('BUNDLE_MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
   latest = ('Read docs/DACSC_B0_GATE_LR_FINDINGS.md: both matched108-step source arms are complete. Lower gate LR changes source dynamics;no full training,geometry,target evaluation or method admission.\n' if a.focus=='b0-gate' else '')
   latest += ('Read docs/DACSC_B0_TRAINING_STATUS.md for a dated B0 pipeline snapshot. Completion of source/cache preparation does not mean training or acceptance has passed.\n' if a.focus=='b0-run' else '')
   latest += ('Read docs/DACSC_B0_PREPARATION_FINDINGS.md: preparation only; zero training updates. Source v2 ready, native replay has disclosed limitations. Final protocol is design-frozen; training code/RNG tape still require sealing before training.\n' if a.focus=='b0-prep' else '')
   latest += ('Read docs/DACSC_BRIDGE_STAGE1_DESIGN_REVIEW.md and the explicitly DRAFT protocol. The bridge is untrained; source-data mask alignment is NOT ready; preflight PASS is not training or method success.\n' if any(r['path']=='docs/DACSC_BRIDGE_STAGE1_DESIGN_REVIEW.md' for r in records) else '')
   latest += ('Read docs/DACSC_BRIDGE_STAGE0_FINDINGS.md for finite source-only subspace and action probes. Oracle references are privileged; audit PASS is not deployment safety and a failed probe does not prove LoRA necessary.\n' if any(r['path']=='docs/DACSC_BRIDGE_STAGE0_FINDINGS.md' for r in records) else '')
   latest += ('Read docs/SOH_PAIR_ABLATION_V1_FINDINGS.md for the completed source-only NO-GO result; data audits PASS does not mean candidate acceptance.\n' if any(r['path']=='docs/SOH_PAIR_ABLATION_V1_FINDINGS.md' for r in records) else '')
   latest += ('Read docs/SOH_PAIR_ABLATION_V1_STATUS.md for a dated progress snapshot and docs/SOH_PAIR_ABLATION_V1_PROTOCOL.md for the fixed experiment. Preflight PASS is not final training/evaluation evidence.\n' if any(r['path']=='docs/SOH_PAIR_ABLATION_V1_STATUS.md' for r in records) else '')
   latest += ('Read docs/PIXEL_CANON_STAGE1_FINDINGS.md: all pixel arms still use privileged geometry masks; screen results are not task success.\n' if any(r['path']=='docs/PIXEL_CANON_STAGE1_FINDINGS.md' for r in records) else '')
   latest += ('Read docs/SOURCE_CONTRACTION_FINDINGS.md for the source-only finite-intervention gate; audit PASS is not candidate admission.\n' if any(r['path']=='docs/SOURCE_CONTRACTION_FINDINGS.md' for r in records) else '')
   latest += ('Start with docs/NATIVE_PULLBACK_CENSUS_FINDINGS.md for the214-source-frame native executed-action spectral census;no repair policy or success-rate experiment.\n' if any(r['path']=='docs/NATIVE_PULLBACK_CENSUS_FINDINGS.md' for r in records) else '')
   latest += ('Read docs/AMEB_SPEC_AUDIT_V1.md. The earlier pre-model mathematical gate is BLOCKED;tests PASS means that counterexample audit ran correctly,not that AMEB passed.\n' if any(r['path']=='docs/AMEB_SPEC_AUDIT_V1.md' for r in records) else '')
   latest += ('Read docs/SMOLVLA_CAUSAL_SOURCE_FINDINGS.md for source-init0 token dependence, language sensitivity and privileged source-render mediator controls;not task correctness or policy success.\n' if any(r['path']=='docs/SMOLVLA_CAUSAL_SOURCE_FINDINGS.md' for r in records) else '')
   latest += ('Read docs/SMOLVLA_BORDER_PROBE_FINDINGS.md for the controlled same50 first-frame spatial probe;not a closed-loop success experiment.\n' if any(r['path']=='docs/SMOLVLA_BORDER_PROBE_FINDINGS.md' for r in records) else '')
   latest += ('Read docs/SOH_LIGHTING_SHADOW30_FINDINGS.md for completed native Frozen30 shadow audit;Weber qualifies for later validation,not a new policy success result.\n' if any(r['path']=='docs/SOH_LIGHTING_SHADOW30_FINDINGS.md' for r in records) else '')
   latest += ('Start with docs/SOH_COMPETENCE_AUDIT_FINDINGS.md for the read-only optical gate audit: first-frame counts pass, full-trajectory Lighting safety remains untested.\n' if any(r['path']=='docs/SOH_COMPETENCE_AUDIT_FINDINGS.md' for r in records) else ('Start with docs/PRISM_STAGE1_FINDINGS.md for the completed forward-only negative probe; docs/PRISM_STAGE1_PROTOCOL.md records scope and literature boundaries.\n' if any(r['path']=='docs/PRISM_STAGE1_FINDINGS.md' for r in records) else ''))
   guide=('This focused bundle covers literal AMEB mathematical counterexamples and historical-source attribution only. It contains no new covariance/native-action G,adapter or policy result.\n' if a.focus=='ameb-spec' else ('This focused bundle covers source-init0 token dependence, text sensitivity and privileged known-style oracle controls only. No task-correctness labels or new policy-success claim.\n' if a.focus=='source-audit' else 'For Spatial9 confirmation read docs/SOH_SPATIAL9_CONFIRMATION_PROTOCOL_V1.md; prior failed admission qualifications remain in the bundle.\nRead docs/SMOLVLA_ACTMAD_PROTOCOL_V1.md for variant definitions and limitations.\n'))
   if a.focus=='native-census':guide='Source-only descriptive measurement:214frames,three cuts,two views,two physical command components,two aggregation definitions,ten task-LOTO folds. No trained adapter or Blind/Dev evaluation.\n'
   if a.focus=='source-contraction':guide='Source-only fixed contraction candidate, nested LOTO calibration and known-style finite diagnostics. No Dev, Blind, new training or policy-success result.\n'
   if a.focus=='pixel-canon':guide='Source-only uint8 RGB diagnostic with true simulator masks, source-task LOTO donor-free references and explicit privileged Clean-donor positive control. No depth model,training,Dev/Blind or closed-loop success result.\n'
   if a.focus=='soh-pair':guide='Paired-state Flow-surrogate loss ablation. Source-only two matched training arms and always-on native diagnostic pipeline;check STATUS before interpreting results. No weights/tensor tapes/raw images or closed-loop success claims.\n'
   if a.focus=='bridge-stage0':guide='Zero-training source-only LOTO subspace/finite-action screen. Fixed-bias oracle and K1 source-mean diagnostic are distinct; no new environment steps, Dev/Blind or automatic LoRA training.\n'
   if a.focus=='bridge-stage1-design':guide='Design/data-readiness audit and untrained nonlinear post-Connector prototype only. No optimizer steps, trained checkpoints, new target trials or Blind access. Do not relabel the single synchronized new RGB/mask demo as recovery of the old214 frames.\n'
   if a.focus=='b0-prep':guide='Source v2 and five-case native no-update preflight only. No trained B0, target trials, Dev/Blind or policy success results.\n'
   if a.focus=='b0-run':guide='B0 execution protocol and dated source-only run snapshot. No completed training/evaluation claim unless explicitly backed by the run evidence. No weights, random tensor tape or full cached tensors.\n'
   if a.focus=='b0-gate':guide='Complete short source-only gate-LR experiment and separate evidence/strategy review. Both arms B8,108 updates,856 source draws. No automatic810-step continuation. Math counterexamples are not tests of Flamingo/DiT.\n'
   z.writestr('START_HERE.txt',f'Source commit: {rev}\nProfile: {a.profile}\nFocus: {a.focus}\n{latest}{guide}Use BUNDLE_MANIFEST.json for exact included files. Model weights, simulator assets and raw evidence are separate. Reports reflect only this commit.\n')
 finally:
  cat.stdin.close();cat.wait()
 with zipfile.ZipFile(tmp) as z:
  assert z.testzip() is None
  for r in records:assert hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256']
 if tmp.stat().st_size>a.max_mib*1048576:
  tmp.unlink();raise ValueError('Bundle exceeds configured size limit')
 tmp.replace(out)
 receipt=dict(file=out.name,source_commit=rev,profile=a.profile,focus=a.focus,files=len(records),bytes=out.stat().st_size,sha256=hashlib.sha256(out.read_bytes()).hexdigest())
 out.with_suffix(out.suffix+'.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
