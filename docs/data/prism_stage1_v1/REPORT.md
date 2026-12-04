# PRISM Stage-1 forward-only Dev probe

No training, no rollout, no P1/init10..19 access. No SOH historical result was replaced.
Gate+LightCheck and Sensor4a are the same gate_l3 arm. Both Full variants retained, no best-of Full selection.
New geometry fits use the214 cached init0 frames; original source moments/LOTO references and nested per-view gates retain their original full init0 pool.
Pooled reduction is100*(1-sum(adapted action errors)/sum(Frozen action errors)); not mean per-case percentages.

| Group | Arm | n | XYZ reduction % | Rotation reduction % | max drift from Frozen |
|---|---|---:|---:|---:|---:|
| Clean | Frozen | 10 | NA | NA | 0 |
| Clean | DeepGate | 10 | NA | NA | 0 |
| Clean | SOH | 10 | NA | NA | 0 |
| Clean | gate_l3 | 10 | NA | NA | 0 |
| Clean | bg_l0 | 10 | NA | NA | 0 |
| Clean | sensor_l0_l3 | 10 | NA | NA | 0 |
| Clean | sensor_l0_l3_fft | 10 | NA | NA | 0 |
| Clean | full_nofft | 10 | NA | NA | 0 |
| Clean | full_fft | 10 | NA | NA | 0 |
| Lighting | Frozen | 10 | +0.00 | +0.00 | 0 |
| Lighting | DeepGate | 10 | +0.00 | +0.00 | 0 |
| Lighting | SOH | 10 | +0.00 | +0.00 | 0 |
| Lighting | gate_l3 | 10 | -0.31 | -1.21 | 0.00790307857 |
| Lighting | bg_l0 | 10 | +0.00 | +0.00 | 0 |
| Lighting | sensor_l0_l3 | 10 | -1.06 | -1.16 | 0.00846892688 |
| Lighting | sensor_l0_l3_fft | 10 | -1.06 | -1.16 | 0.00846892688 |
| Lighting | full_nofft | 10 | -1.06 | -1.16 | 0.00846892688 |
| Lighting | full_fft | 10 | -1.06 | -1.16 | 0.00846892688 |
| Background | Frozen | 10 | +0.00 | +0.00 | 0 |
| Background | DeepGate | 10 | +5.17 | +5.57 | 0.131142795 |
| Background | SOH | 10 | -5.27 | +14.45 | 0.0580839105 |
| Background | gate_l3 | 10 | +1.30 | +5.46 | 0.0377165005 |
| Background | bg_l0 | 10 | -0.89 | +2.67 | 0.00758120697 |
| Background | sensor_l0_l3 | 10 | -3.28 | -1.83 | 0.0374972783 |
| Background | sensor_l0_l3_fft | 10 | -2.22 | -2.43 | 0.0357775167 |
| Background | full_nofft | 10 | -0.95 | -1.39 | 0.0374972783 |
| Background | full_fft | 10 | +0.12 | -1.98 | 0.0357775167 |
| Sensor | Frozen | 20 | +0.00 | +0.00 | 0 |
| Sensor | DeepGate | 20 | +12.05 | +2.13 | 0.0805300847 |
| Sensor | SOH | 20 | +52.02 | +27.68 | 0.346294612 |
| Sensor | gate_l3 | 20 | +14.33 | -8.78 | 0.120365009 |
| Sensor | bg_l0 | 20 | +0.00 | +0.00 | 0 |
| Sensor | sensor_l0_l3 | 20 | +25.18 | -5.79 | 0.142345145 |
| Sensor | sensor_l0_l3_fft | 20 | +25.39 | -1.03 | 0.153043538 |
| Sensor | full_nofft | 20 | +25.18 | -5.79 | 0.142345145 |
| Sensor | full_fft | 20 | +25.39 | -1.03 | 0.153043538 |
| table_texture | Frozen | 5 | +0.00 | +0.00 | 0 |
| table_texture | DeepGate | 5 | +2.91 | -0.41 | 0.045836024 |
| table_texture | SOH | 5 | +3.32 | +12.81 | 0.0163571183 |
| table_texture | gate_l3 | 5 | +10.59 | -2.50 | 0.0377165005 |
| table_texture | bg_l0 | 5 | +0.00 | +0.00 | 0 |
| table_texture | sensor_l0_l3 | 5 | +9.24 | -27.52 | 0.0374972783 |
| table_texture | sensor_l0_l3_fft | 5 | +9.16 | -30.30 | 0.0357775167 |
| table_texture | full_nofft | 5 | +9.24 | -27.52 | 0.0374972783 |
| table_texture | full_fft | 5 | +9.16 | -30.30 | 0.0357775167 |
| scene_texture | Frozen | 5 | +0.00 | +0.00 | 0 |
| scene_texture | DeepGate | 5 | +8.19 | +7.89 | 0.131142795 |
| scene_texture | SOH | 5 | -16.74 | +15.09 | 0.0580839105 |
| scene_texture | gate_l3 | 5 | -11.10 | +8.55 | 0.0368834697 |
| scene_texture | bg_l0 | 5 | -2.07 | +3.70 | 0.00758120697 |
| scene_texture | sensor_l0_l3 | 5 | -20.01 | +8.12 | 0.0291425548 |
| scene_texture | sensor_l0_l3_fft | 5 | -17.40 | +8.38 | 0.0291425548 |
| scene_texture | full_nofft | 5 | -14.56 | +8.74 | 0.027584672 |
| scene_texture | full_fft | 5 | -11.96 | +9.00 | 0.027584672 |
| motion_blur | Frozen | 4 | +0.00 | +0.00 | 0 |
| motion_blur | DeepGate | 4 | +27.00 | -4.48 | 0.0719274431 |
| motion_blur | SOH | 4 | +52.94 | +7.47 | 0.142730474 |
| motion_blur | gate_l3 | 4 | +18.35 | -22.09 | 0.0694182441 |
| motion_blur | bg_l0 | 4 | +0.00 | +0.00 | 0 |
| motion_blur | sensor_l0_l3 | 4 | +52.11 | -12.36 | 0.131581068 |
| motion_blur | sensor_l0_l3_fft | 4 | +52.55 | +3.03 | 0.128769174 |
| motion_blur | full_nofft | 4 | +52.11 | -12.36 | 0.131581068 |
| motion_blur | full_fft | 4 | +52.55 | +3.03 | 0.128769174 |
| gaussian_blur | Frozen | 4 | +0.00 | +0.00 | 0 |
| gaussian_blur | DeepGate | 4 | -2.65 | +12.82 | 0.0720514804 |
| gaussian_blur | SOH | 4 | +43.15 | +42.65 | 0.218345687 |
| gaussian_blur | gate_l3 | 4 | +9.27 | +3.63 | 0.0455009304 |
| gaussian_blur | bg_l0 | 4 | +0.00 | +0.00 | 0 |
| gaussian_blur | sensor_l0_l3 | 4 | +28.25 | +32.02 | 0.125565767 |
| gaussian_blur | sensor_l0_l3_fft | 4 | +29.98 | +32.36 | 0.112349696 |
| gaussian_blur | full_nofft | 4 | +28.25 | +32.02 | 0.125565767 |
| gaussian_blur | full_fft | 4 | +29.98 | +32.36 | 0.112349696 |
| zoom_blur | Frozen | 4 | +0.00 | +0.00 | 0 |
| zoom_blur | DeepGate | 4 | +5.94 | -32.01 | 0.0470624901 |
| zoom_blur | SOH | 4 | +47.81 | +9.35 | 0.196028054 |
| zoom_blur | gate_l3 | 4 | +1.05 | -71.09 | 0.0923374146 |
| zoom_blur | bg_l0 | 4 | +0.00 | +0.00 | 0 |
| zoom_blur | sensor_l0_l3 | 4 | +16.48 | -87.61 | 0.142345145 |
| zoom_blur | sensor_l0_l3_fft | 4 | +16.26 | -68.57 | 0.153043538 |
| zoom_blur | full_nofft | 4 | +16.48 | -87.61 | 0.142345145 |
| zoom_blur | full_fft | 4 | +16.26 | -68.57 | 0.153043538 |
| fog | Frozen | 4 | +0.00 | +0.00 | 0 |
| fog | DeepGate | 4 | +4.49 | +8.06 | 0.0637754649 |
| fog | SOH | 4 | +5.27 | -4.09 | 0.0677846596 |
| fog | gate_l3 | 4 | +2.95 | +2.17 | 0.0202812441 |
| fog | bg_l0 | 4 | +0.00 | +0.00 | 0 |
| fog | sensor_l0_l3 | 4 | -8.28 | +0.20 | 0.0600781068 |
| fog | sensor_l0_l3_fft | 4 | -10.49 | -3.46 | 0.05581332 |
| fog | full_nofft | 4 | -8.28 | +0.20 | 0.0600781068 |
| fog | full_fft | 4 | -10.49 | -3.46 | 0.05581332 |
| glass_blur | Frozen | 4 | +0.00 | +0.00 | 0 |
| glass_blur | DeepGate | 4 | +17.89 | +12.97 | 0.0805300847 |
| glass_blur | SOH | 4 | +71.73 | +50.32 | 0.346294612 |
| glass_blur | gate_l3 | 4 | +27.05 | +17.58 | 0.120365009 |
| glass_blur | bg_l0 | 4 | +0.00 | +0.00 | 0 |
| glass_blur | sensor_l0_l3 | 4 | +20.22 | +10.20 | 0.103506811 |
| glass_blur | sensor_l0_l3_fft | 4 | +20.22 | +10.20 | 0.103506811 |
| glass_blur | full_nofft | 4 | +20.22 | +10.20 | 0.103506811 |
| glass_blur | full_fft | 4 | +20.22 | +10.20 | 0.103506811 |

## Locked go/no-go diagnostics

```json
{
  "clean": {
    "full_nofft": true,
    "full_fft": true
  },
  "lighting": {
    "full_nofft": false,
    "full_fft": false
  },
  "background": false,
  "sensor_bg_false_trigger_episodes": 0,
  "sensor": {
    "sensor_l0_l3": "inconclusive",
    "sensor_l0_l3_fft": "inconclusive"
  },
  "fft_increment_pp": 0.2120966226503036,
  "fft_keep": false
}
```

No green light here starts a closed-loop run. Fixed thresholds are Dev-informed design, not target-free hyperparameter selection.
Background occupancy/omega is not foreground segmentation truth. Fixed .1 shrinkage is not Ledoit-Wolf estimation.
L3 complement uses old bounded active-channel scale with alpha=.75, orthogonally projected; no source-mean translation; per-frame means preserved in FP32.
Exact Gaussian covariance transport applies to the regularized surrogate; patch alignment/photometric recovery/action safety are not guaranteed.
Collection B: NA; no preserved first-trigger pixel frames available. Timing includes diagnostics, actual reruns and single native Flow.

## Group/view diagnostics

| Group | View | R3 | R12 | kappa | eta | psi | alpha | pi_ood | pi_fg | bg applied |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | agentview | 0.39800 | 0.30333 | 0.78630 | 0.00000 | 1.00000 | 0.00000 | 0.02979 | 0.95371 | 0.00000 |
| Clean | wrist | 0.20482 | 0.33865 | 1.67383 | 0.00000 | 1.00000 | 0.00000 | 0.03496 | 0.93809 | 0.00000 |
| Lighting | agentview | 3.68925 | 0.44726 | 0.18398 | 0.01924 | 0.11684 | 0.00259 | 0.00605 | 0.98975 | 0.00000 |
| Lighting | wrist | 0.71553 | 0.34039 | 0.56434 | 0.00000 | 0.98682 | 0.00000 | 0.00420 | 0.98779 | 0.00000 |
| Background | agentview | 6.53748 | 0.82648 | 0.13585 | 0.59481 | 0.09310 | 0.09245 | 0.08438 | 0.89355 | 0.10000 |
| Background | wrist | 1.35555 | 0.53187 | 0.40112 | 0.10200 | 0.88944 | 0.10200 | 0.06357 | 0.90576 | 0.00000 |
| Sensor | agentview | 5.67568 | 2.11606 | 0.41249 | 0.92105 | 0.73703 | 0.72796 | 0.00044 | 0.99839 | 0.00000 |
| Sensor | wrist | 0.81557 | 0.71211 | 1.05002 | 0.26350 | 0.99686 | 0.26350 | 0.00015 | 0.99951 | 0.00000 |
| table_texture | agentview | 7.68142 | 0.66230 | 0.09057 | 0.38321 | 0.00000 | 0.00000 | 0.03320 | 0.95352 | 0.00000 |
| table_texture | wrist | 1.62231 | 0.66803 | 0.43967 | 0.20399 | 0.86351 | 0.20399 | 0.03457 | 0.94512 | 0.00000 |
| scene_texture | agentview | 5.39353 | 0.99066 | 0.18112 | 0.80640 | 0.18620 | 0.18489 | 0.13555 | 0.83359 | 0.20000 |
| scene_texture | wrist | 1.08879 | 0.39570 | 0.36257 | 0.00000 | 0.91538 | 0.00000 | 0.09258 | 0.86641 | 0.00000 |
| motion_blur | agentview | 3.49703 | 1.14462 | 0.33262 | 1.00000 | 0.97592 | 0.97592 | 0.00171 | 0.99487 | 0.00000 |
| motion_blur | wrist | 0.60079 | 0.56012 | 0.92049 | 0.12692 | 1.00000 | 0.12692 | 0.00073 | 0.99780 | 0.00000 |
| gaussian_blur | agentview | 11.61766 | 2.60012 | 0.22383 | 1.00000 | 0.45593 | 0.45593 | 0.00000 | 1.00000 | 0.00000 |
| gaussian_blur | wrist | 1.52580 | 0.59701 | 0.40104 | 0.06945 | 0.98432 | 0.06944 | 0.00000 | 1.00000 | 0.00000 |
| zoom_blur | agentview | 4.23866 | 2.61033 | 0.61600 | 1.00000 | 1.00000 | 1.00000 | 0.00000 | 1.00000 | 0.00000 |
| zoom_blur | wrist | 0.55907 | 1.16502 | 2.09898 | 0.85314 | 1.00000 | 0.85314 | 0.00000 | 1.00000 | 0.00000 |
| fog | agentview | 4.08938 | 0.79517 | 0.19418 | 0.60526 | 0.25329 | 0.20793 | 0.00049 | 0.99707 | 0.00000 |
| fog | wrist | 0.65321 | 0.72344 | 1.13245 | 0.26802 | 1.00000 | 0.26802 | 0.00000 | 0.99976 | 0.00000 |
| glass_blur | agentview | 4.93568 | 3.43004 | 0.69584 | 1.00000 | 1.00000 | 1.00000 | 0.00000 | 1.00000 | 0.00000 |
| glass_blur | wrist | 0.73898 | 0.51493 | 0.69714 | 0.00000 | 1.00000 | 0.00000 | 0.00000 | 1.00000 | 0.00000 |

## Synchronized end-to-end timing

```json
{
  "Clean": {
    "raw_ms": {
      "Frozen": [
        649.8646079562604,
        647.6734660100192,
        650.007224176079,
        651.633441913873,
        649.9010561965406
      ],
      "full_nofft": [
        657.483363058418,
        652.0040240138769,
        654.5972318854183,
        650.6972848437726,
        650.6385570392013
      ],
      "full_fft": [
        651.4714050572366,
        651.3654319569468,
        649.7741101775318,
        651.7893190030009,
        654.109779978171
      ]
    },
    "median_ms": {
      "Frozen": 649.9010561965406,
      "full_nofft": 652.0040240138769,
      "full_fft": 651.4714050572366
    },
    "extra_ms": {
      "Frozen": 0.0,
      "full_nofft": 2.102967817336321,
      "full_fft": 1.5703488606959581
    },
    "relative": {
      "Frozen": 1.0,
      "full_nofft": 1.0032358276652813,
      "full_fft": 1.0024162891346664
    },
    "peak_allocated_mib": {
      "Frozen": 1217.078125,
      "full_nofft": 1228.2109375,
      "full_fft": 1228.2109375
    }
  },
  "Sensor": {
    "raw_ms": {
      "Frozen": [
        657.709423918277,
        652.1092869807035,
        655.4057789035141,
        652.4639979470521,
        654.706008033827
      ],
      "full_nofft": [
        676.6292720567435,
        677.250738022849,
        679.7677360009402,
        675.8633919525892,
        674.8064940329641
      ],
      "full_fft": [
        674.3825150188059,
        675.9113820735365,
        676.711292937398,
        675.1327759120613,
        673.5348689835519
      ]
    },
    "median_ms": {
      "Frozen": 654.706008033827,
      "full_nofft": 676.6292720567435,
      "full_fft": 675.1327759120613
    },
    "extra_ms": {
      "Frozen": 0.0,
      "full_nofft": 21.923264022916555,
      "full_fft": 20.426767878234386
    },
    "relative": {
      "Frozen": 1.0,
      "full_nofft": 1.0334856618908312,
      "full_fft": 1.0311999090088981
    },
    "peak_allocated_mib": {
      "Frozen": 1217.107421875,
      "full_nofft": 1245.0087890625,
      "full_fft": 1244.9794921875
    }
  },
  "Background": {
    "raw_ms": {
      "Frozen": [
        650.9886970743537,
        648.5372958704829,
        649.8479070141912,
        652.6454591657966,
        650.2558609936386
      ],
      "full_nofft": [
        670.2246461063623,
        676.9111619796604,
        668.3663781732321,
        671.4021780062467,
        669.2325160838664
      ],
      "full_fft": [
        670.7948730327189,
        668.0520731024444,
        671.0916999727488,
        671.027289936319,
        678.4145890269428
      ]
    },
    "median_ms": {
      "Frozen": 650.2558609936386,
      "full_nofft": 670.2246461063623,
      "full_fft": 671.027289936319
    },
    "extra_ms": {
      "Frozen": 0.0,
      "full_nofft": 19.968785112723708,
      "full_fft": 20.77142894268036
    },
    "relative": {
      "Frozen": 1.0,
      "full_nofft": 1.0307091197643492,
      "full_fft": 1.0319434705454866
    },
    "peak_allocated_mib": {
      "Frozen": 1217.078125,
      "full_nofft": 1244.2294921875,
      "full_fft": 1244.2294921875
    }
  }
}
```
