# AMEB / DACSC-Bayes: pre-model specification gate

2026-12-04. **Gate: BLOCKED before the214-frame native-action spectrum study.**
The mathematical audit implementation and its three regression tests PASS.
This is a distinction between correctly executing an audit and approving the
scientific proposal. No AMEB adapter was installed, model forward/backward run,
source trajectory collected, training started, or Dev/Blind observation read.
Only two historical source-basis assets were inventoried without modification.

The proposal's useful idea—combining source covariance and action sensitivity—
survives. Its current identity, identifiability and invariance claims do not
hold simultaneously. The words 'unique', 'Bayes-optimal for unknown shifts',
'pure nuisance nullspace', '<1ms', and 'only golden layer' are not established.

## Literal formula versus its promised properties

### 1. Positive noise floor contradicts exact Clean identity

For a source-compatible direction with pi=1, a=1, b=0 and zero excess residual,
the stated variance formula still gives v=epsilon_min=1/16. Consequently

    gain = 1 / (1 + 1/16) = 16/17 = 0.941176...

The nonzero centered feature shrinks5.882%; this is a feature counterexample,
not a measured5.882% policy or success loss. The text separately proposes a
dead-zone in which v→0. That can be a new explicit identity rule, but it cannot
simultaneously retain a strictly positive noise floor on the same inputs.
Zero posterior variance also makes literal log-precision infinite; its Clean
behavior needs a specified bypass/regularization. No such branch was silently
added to make the original formula pass.

### 2. Variance does not identify attenuation and noise

Even granting the scalar Gaussian model, both admissible parameter sets below
produce exactly y~N(0,0.5), meet0<a<=1 and v>=1/16, but imply different posteriors:

| a | v | a²+v | posterior gain a/(a²+v) |
|---:|---:|---:|---:|
| sqrt(7/16)=0.661438 |0.0625|0.5|1.322876|
|0.5|0.25|0.5|1.0|

Thus neither the variance nor the full marginal Gaussian observations uniquely
select a decomposition. Choosing a=min(1,s) is an assumption. For s²=0.5,
adding the proposed causal floor afterward predicts a²+v=0.5625 rather than
0.5. Natural support thresholds do not provide an additional independent
measurement of the latent noise. A robust mixture/identification assumption
could be proposed, but it must be explicit and empirically falsifiable.

The known-parameter Gaussian conditional mean itself is correct: the audit's
analytic gain1.111111 agrees with Monte Carlo regression1.111985. Its validity
does not transfer automatically to unknown, observation-dependent a/v/b or
unspecified heavy-tailed noise.

### 3. Correct metric congruence is narrower than the LW claim

With exact consistently transformed tensors C'=A C A^T and G'=A^-T G A^-1,
the spectrum of C^(1/2) G C^(1/2) is invariant. The fixed test reproduces this
to relative error6.4e-15. This is a sound part of the proposal.

However Ledoit-Wolf uses (1-rho)S + rho trace(S)/D I. Refitting that isotropic
target after a general nonorthogonal A is not congruence transformation of the
old estimate. The fixed test's refitted generalized spectra have relative
L2 difference1.0015, while orthogonal-rotation invariance passes1.44e-15.
This counterexample does not say every reparameterization causes a large
error or every covariance estimator fails; it rejects the general exact claim
for the specified estimator. General neural-network normalization also does
not imply an arbitrary hidden-coordinate change is a native architectural
symmetry unless the downstream function is transformed consistently.

Whitening the shrinkage estimate gives I for that estimated covariance.
It does not make the empirical source covariance exactly I: the fixed test's
empirical whitened eigenvalues range0.1558–1.0428. Treat a chosen Gaussian
prior as a modeling choice, not a proven distribution of real Clean patches.
Zero correlation is also insufficient to establish independence outside a
jointly Gaussian model.

### 4. The hoped-for low-rank case makes median normalization undefined

For lambda=[10,1,0,0,0,0,0,0], median(lambda)=0 and six pi entries become0/0.
A similar undefined case occurs at G=0. Adding a floor or defining a null
case is possible, but is an explicit algorithm decision with numerical units,
not an already valid parameter-free expression.

### 5. Seven action components do not guarantee a low-rank channel metric

The full flattened spatial pullback J_flat^T W J_flat has rank bounded by
the output dimension. The proposal instead sums its diagonal token blocks
into a D×D channel metric. That sum need not have rank<=7: eight patches can
each affect a different channel of one scalar action, yielding an identity
8×8 channel Gram while the full spatial metric has rank1.

Cross-token terms are dropped by this reduction. It is a channel-sensitivity
summary; interpreting its eigenvalues as full finite-intervention action
energy requires additional assumptions about spatial perturbation covariance.
Low source derivative is not pure nuisance either: f(x)=x² has zero derivative
at0 but a finite shift to1 changes the action by1.

### 6. The remaining gain/optical guarantees are conditional

The scalar maximum1/(2sqrt(v)) is valid at fixed v>0 when the maximizing a is
admissible. A global gain<=2 requires every effective v>=1/16, including
epsilon0, which the proposal leaves unspecified. With pi=0, epsilon0=.01 and
a=.1, the literal gain is5. The words 'no clamp' do not remove this condition.

Even with v=1/16, gain>1 occurs only for a between about0.06699 and0.93301,
not for every a<1. The formula intentionally shrinks severe low-SNR cases.

Passive image dimming does not establish passive variance transfer after a
nonlinear encoder. In the fixed sigmoid encoder example, multiplying pixels
by0.6 moves them out of saturation and increases hidden standard deviation by
about680×. This is a counterexample to a universal physical implication, not a
claim about a measured SigLIP corruption. Global contrast recovery cannot
restore information that was lost, and Gaussian variance is not a definition
of semantic nuisance.

## Repository evidence corrections

1. The cited Lighting+31.07% and97/97 geometry rows in
   INVARIANCE_SENSITIVITY_V1.md explicitly concern **CoRP/DINOv2**, not
   SmolVLA/SigLIP. They preserve a Frozen response on finite position pairs;
   the same report notes only38/97 directions agree with physical translation.
   Neither the backbone identity nor expert geometric correctness transfers.
2. In a dense-attention ViT, Layer3 already can mix all patches. The previous
   source oracle found L0's matched-random selectivity advantage+33.42pp with
   interval[12.32,49.84]; L3's was-7.98pp with interval[-27.45,6.14]. This does
   not establish L0 as universally best, but it rules out calling L3 the unique
   supported cut on the current evidence. Post-Clean replacement recovers
   behavior, so deep correction is not proved physically impossible.
3. The old0/10 Lighting gate count is a first-frame observation. Full Frozen
   Lighting shadow auditing recorded deep-gate707/4215 triggers,25/30 episodes.
   These are different conditions/trajectories, but show that 'Lighting is
   always blocked' is not the recorded conclusion. LayerNorm as the specific
   cause is untested, and activation is not proof correction would help.
4. action_metrics.py provides NumPy CoRP controller conversions and SO(3)
   diagnostics. It does not implement a differentiable fixed7D W_a or its
   SmolVLA pullback. Metres, radians and a gripper command do not define a
   unique common weight by themselves.
5. Historical normalized_basis.npz uses random projections of one Flow
   velocity at t=.25/.75 with Gaussian initial states and averages camera
   channel Gramians. Its top10% channel energy is48.16%, not the proposed
   >85%; this is **not** a test of the new covariance-weighted native-action
   spectrum. No new generalized spectrum or cross-fold angles were computed.
   The file contains no per-task/per-view G needed for the proposed strict
   LOTO construction. It cannot be silently substituted for it.
6. The214-frame cache belongs to SmolVLA and does not establish the CoRP
   feature/input/action contract. Claims of cross-backbone compatibility,
   native gradient runtimes or<1ms inference have not been measured here.

## Concrete amended execution contract

The audit does not replace AMEB with a collection of tuned variants. Before
the full source computation, the single candidate needs these definitions:

1. Separate known-parameter Gaussian identity from an empirical repair
   hypothesis. Fix an identifiable observation model or acknowledge a/v are
   heuristic estimates; no 'unique physical decomposition' claim.
2. Define one Clean identity/abstention rule, all noise floors including
   epsilon0, finite precision weights, degeneracy cases and a residual
   implementation that returns native features exactly when correction is0.
   Positive Gaussian noise with a nontrivial prior does not yield identity
   automatically. A token99% calibration quantile also is not a whole-frame
   Clean safety guarantee across1024 correlated patches.
3. Fix the action output and physical weighting. Differentiate the native
   first executed clipped action through H50/E1/Euler10 for SmolVLA; verify
   the differentiable implementation's forward against native before G.
   Flow-velocity, unnormalized-state or feature-projection substitutes must
   fail closed. A separate verified H=E12 path is needed for CoRP.
4. Only then collect per-task/per-view source moments and native-output
   sensitivities. LOTO excludes the target task from Sigma, G and thresholds,
   not merely from the last threshold. Patches within frames are correlated;
   ~220k tokens do not mean~220k independent trajectories. No style/outcome
   label is used. Declare source task/frame weighting before accumulation.
5. Report the entire spectrum as descriptive evidence, plus support,
   eigenvalue gaps and task-cluster uncertainty. For cross-fold angles,
   transport subspaces back to a common original-feature metric before
   comparing: independently whitened U matrices are not a common coordinate
   system. Do not infer u!=v or semantic nullspaces from a top-rank fraction.
6. Clean/near-grasp and source-position controls then validate the ONE frozen
   candidate. Only if these pass can mean-only versus mean+precision be
   evaluated under a new sealed protocol. Do not resume Dev50 tuning or Blind.

This packet fully completes the pre-model mathematical gate. Full214-frame
Sigma/native G, CoRP spectrum, fresh LOTO Clean actions and geometry tests are
**not run**, because the literal candidate does not yet pass its own required
properties. No new model or source-dependent numerical specification was
invented to conceal this failure.

## Reproducibility and primary references

Run audit_ameb_spec.py and its three tests in the existing server environment.
The runtime lacked sklearn; no package was installed. The NumPy Ledoit-Wolf
formula was independently compared to the official pinned1.5.2 scalar
function on three datasets; maximum covariance difference1.78e-15. Original
server HTTPS fetch timed out; the same primary file was fetched over verified
TLS on the local host and transferred with its SHA256. The reference source
is not included as a dependency or executed against any model data.

- Official Ledoit-Wolf formula: https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html
- Pinned reference source: https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.5.2/sklearn/covariance/_shrunk_covariance.py
- Gaussian conditioning background, Rasmussen/Williams: https://gaussianprocess.org/gpml/chapters/RW2.pdf

math_audit.json distinguishes supported conditional identities from explicit
counterexamples. The14 checks are mathematical claims/premises, not14 bugs in
an existing implemented method. reference_validation.json, source-document
hashes and historical_asset_inventory.json are included. No exhaustive new
2026 novelty review was completed; 'no prior work' is not endorsed.
