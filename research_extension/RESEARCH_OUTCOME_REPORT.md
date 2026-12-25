# FIGRET extension search: outcome and strongest scenario

15 December 2026. **Search closed under the user's best-scenario stopping option; the positive hypothesis is unconfirmed.** All launched jobs are terminal. The16-control conditional uncertainty calculations, exact primary replay and independent skeptical review are complete. The last bounded baseline attempt certified no new policy; optimal fixed-mean controls for Abilene/GEANT remain unresolved and are not counted as beaten. This is a research outcome report, not a manuscript claiming a successful new algorithm. All results below are exploratory unless specifically described as mathematical or numerical verification.

## Decision being assessed

The user sought a FIGRET extension with better tail congestion, no worse average congestion than strong baselines, and statistically and economically/practically meaningful improvement. The user accepted capacity/headroom as the practical proxy and later explicitly permitted stopping after examining the major approaches if no qualifying outcome emerged, reporting the best scenario instead.

**No qualifying joint result has been established.** The strongest transferred mean-and-CVaR scenario is an Abilene ensemble of frozen FIGRET and classical policies. It improves mean and both CVaR measures in the inspected development comparison, but worsens the practical capacity endpoint. Generic convex mixtures, constraints, gates and oracle distillation are already established; a publication-ready method contribution has not been demonstrated.

Stopping this campaign invokes the user's best-scenario option. It does not assert that the original positive hypothesis was confirmed, that all future research is impossible, or that every conceivable architecture has been exhausted. The remaining speculative questions have occupied prior art and lack a verified mechanism or appropriate operational evidence; see the [independent next-method review](reviews/NEXT_METHOD_GAPS.md).

## What the strongest scenario actually does

Start with five frozen seed21 FIGRET-family experts: continued mean training, two normalized-CVaR weights and two pair-penalty weights. Add nine complete causal classical controllers: Jupiter, persistence TE, rolling mean, rolling absolute-CVaR, clipped-zero OLS, uniform, capacity-proportional, oblivious and COPE. All use exactly aligned source identities, capacities, directed edges, candidate paths and optimum denominators. Unclipped OLS failed on some frames and is excluded as a whole method; its clipped-zero variant is a different comparator.

Fit one global nonnegative weight per expert, summing to one, on all4,798 Abilene TUNE targets. Minimize normalized CVaR0.9 under an empirical normalized-mean budget equal to the best expert's TUNE mean. A second prespecified formulation adds the best expert absolute-CVaR budget; that constraint was nonbinding. Freeze the weights before applying them to all4,797 CAL targets. The mixture combines routing shares, equivalently edge utilizations **before** the link maximum. It does not average already-maximized congestion values.

| CAL endpoint | TUNE-fitted mixture | Change vs strongest in original14-expert pool | Change after adding frozen mean seeds22/23 |
|---|---:|---:|---:|
| Mean normalized MLU | 1.050109 | −1.74% | −1.45% |
| Normalized CVaR0.9 | 1.168494 | −2.13% | −1.89% |
| Absolute CVaR0.9 | 0.089265 | −1.64% | −1.64% |
| Absolute MLU q99 / capacity proxy | 0.199479 | **+4.46% worse** | **+4.46% worse** |

Different experts are strongest for different endpoints. These percentages must not be relabeled as a comparison with one single baseline or with every comparator ever studied. In the wider16-control pool, seed23 mean1.065516820 and normalized CVaR1.190987660 are stronger than the corresponding original14-pool controls. The conditional inference comparison is complete and retains each named control and all endpoints. A terminal availability audit found no additional certified fixed policy; unresolved controls remain explicitly untested.

CAL was already inspected during the development campaign, so even the TUNE-to-CAL transfer is exploratory. It is stronger evidence than fitting and scoring the same rows, but is not untouched confirmation. Separate CAL-fitted mixtures are explicitly in-sample and worsen capacity still further. No final Abilene dynamic matrices were read.

The four ensemble LPs passed direct primal/dual checks; the maximum recorded certificate discrepancy was approximately1.44e−10. Root-level arithmetic regenerated the reported mean and q99 from saved mixed edge arrays, and all recorded artifact hashes matched. See the [complete experiment](results/expert_mixture_diagnostic_20261215/SUMMARY.md), [raw records](results/expert_mixture_diagnostic_20261215/results.json) and [independent verification](results/expert_mixture_diagnostic_20261215/independent_verification.json). This verifies saved-policy arithmetic and certificates; the complete neural training pipeline was not rerun from scratch for closeout.

### Exploratory conditional uncertainty

The fixed selected mixture was compared with all16 complete controls on exactly4,797 aligned five-minute CAL frames. A paired moving-block bootstrap used day-length blocks288,5,000 resamples and seed20261215. The same time blocks were resampled for every policy; nonlinear CVaR and q99 were recomputed in each resample. Max-standardized-error intervals cover the64 endpoint/comparator comparisons simultaneously under this resampling approximation. Each policy is one frozen realization; initialization/training uncertainty is not estimated.

| Endpoint | Change vs lowest observed baseline value | Conditional simultaneous95% interval |
|---|---:|---:|
| Mean normalized MLU | −1.45% | [−2.24%, −0.65%] |
| Normalized CVaR0.9 | −1.89% | [−7.48%, +3.70%] |
| Absolute CVaR0.9 | −1.64% | [−2.70%, −0.58%] |
| Capacity-q99 | +4.46% | [−25.52%, +34.44%] |

The mean non-worsening interval gate passes against16/16 controls, normalized-tail superiority against9/16, absolute-tail superiority against9/16, and5% capacity saving against1/16. None of these conditional gate counts establishes the original joint all-baseline outcome. A comparator with a worse point estimate can still have a wider interval, so the four selected rows are not a substitute for all64 intervals.

The normalized-tail interval includes zero; capacity uncertainty spans substantial improvement and worsening. The absolute-tail interval against the strongest point comparator also crosses zero in the four-hour-block sensitivity analysis. One-hour and four-hour sensitivities retain the same unsuccessful joint decision. No p-values or confirmatory-significance labels are supplied. The sample spans only approximately16.7 nominal days, stationarity is not established, and these intervals omit selection across the inspected campaign, workload choice, checkpoint choice and training. They cannot retrospectively make CAL untouched.

See [all primary intervals](results/best_scenario_exploratory_inference_20261215/initial_pool/block288_rounds5000.json), [frozen reporting protocol](results/best_scenario_exploratory_inference_20261215/FROZEN_PROTOCOL.md), and the [figure with source table and caption](verification/best_scenario_figure_20261215/CAPTION.md).

An exact independent invocation replayed all5,000 primary resamples with zero difference in every compared scalar and identical gates: [replay record](verification/best_scenario_inference_replay.json). A separate sorted-tail point recomputation differed by at most3.38e−14 percentage points. These are computational consistency checks, not validation of the resampling assumptions or correction for prior selection.

![Exploratory conditional estimates and simultaneous intervals; no joint success](verification/best_scenario_figure_20261215/best_scenario.png)

Executing the ensemble requires its nonzero-weight experts, including optimization controllers. No online speedup, route-installation cost, packet-loss reduction, monetary saving or energy benefit was measured. A small training-time improvement does not establish any of those outcomes.

At the represented capacities, none of these4,797 CAL frames exceeds absolute MLU1 for the mixture or any of the16 controls. The mixture's maximum is approximately0.5354; the maximum across the controls is approximately0.8267. Thus these results do not demonstrate reduced observed overload. The capacity proxy concerns hypothetical proportional rescaling, with the limitations above. [Saved-array load check](verification/best_scenario_practical_load_check.json).

## Why the capacity result matters

For a fixed routing policy and proportional scaling of all represented link capacities, q99 of absolute MLU gives the uniform capacity multiplier corresponding to the empirical q99 criterion. Values use NumPy's linearly interpolated quantile convention. This is an empirical headroom proxy, not an exact finite-sample99% nonoverload guarantee or a detailed operator investment model; interpolation and equality at1 matter. The study used a prospectively recorded5% reduction as its engineering target. **The user did not supply that numerical threshold.** It was not lowered after observing results.

On this Abilene CAL trace, the strongest original capacity expert needs approximately0.190964, while the freshly computed candidate-path oracle has q99 approximately0.189084. Even an omniscient future-demand-aware policy therefore has at most approximately0.9846% further capacity saving on these paths, relative to that expert. This trace-specific necessary-condition ceiling is already below the study's5% target. The ensemble worsens capacity rather than approaching the ceiling.

This is not evidence that normalized CVaR and capacity q99 are interchangeable. One measures the worst10% of relative routing inefficiency; the other is an absolute99th percentile. Their rankings can differ, as the actual ensemble shows. Changing the practical endpoint after seeing that difference would require a new explicit research question and fresh confirmation, rather than converting this result into success.

## Major approaches examined

| Angle | Authoritative evidence | What was learned |
|---|---|---|
| Reconcile original code and historical claims | [Original audit](../project_audit/AUDIT_REPORT.md) |418 historical runs and48 common-base jobs are distinct evidence. Legacy congestion gradients differed across loss branches; the old comparison was confounded. Controlled evidence showed a mean-tail trade-off. |
| Fair common-base neural comparisons | [v2 grid](results/development_v2_20261215_cuda/COMPLETE.json), [independent checks](verification/research_state_verification.json) |165 fits, three seeds, five workloads;4,950 epoch records and330 selected endpoint rows checked. No joint winner established. |
| Hard empirical mean constraints and fallback | Same grid; [design review](reviews/DESIGN_REVIEW.md) | Constraints, dual updates and feasible fallback were implemented; many actors selected the mean teacher. A fitted mean constraint does not guarantee future mean non-worsening. |
| Global/history gates and privileged opportunity | `results/oracle_gate_development_20261215`, `results/pairwise_opportunity_20261215_cuda` | Gate distillation failed the joint criterion. Future-aware opportunity is an upper bound, not deployable performance or evidence of predictability. |
| Independent numerical recalibration | [Numerical anomaly](reviews/CALIBRATION_NUMERICAL_ANOMALY.md), `results/robust_recalibration_v2_20261215` |135 frozen risk endpoints calibrated without mean violation. Retained original solver failures; numerical repair did not create a positive scientific result. |
| Strong classical/fixed/rolling controls | [Classical run](reviews/CLASSICAL_DEVELOPMENT_RUN.md), `results/fixed_ipm_probe_20261215` | Complete aligned comparisons are stronger than the historical baselines. Failed forecasts and fixed-LP timeouts remain explicit; no failed rows silently removed. |
| Conditional future scenarios and full-route optimization | [Calibration diagnosis](reviews/SCENARIO_CALIBRATION_DIAGNOSIS.md), `results/conditional_diagnostic_20261215`, `results/additive_conditional_diagnostic_20261215` | Raw nearest neighbors had poor demand/bottleneck calibration. Additive innovations were more stable, but resulting policies did not beat the required global outcomes. Students were not trained on poor teachers. |
| Complementary learned/classical expert policies | [Abilene ensemble](results/expert_mixture_diagnostic_20261215/SUMMARY.md) | Best transferred mean/CVaR lead; capacity worsened and novelty remains unestablished. |
| Direct capacity-aligned objective with all safety budgets | [Corrected canonical run](results/capacity_aligned_expert_diagnostic_inputrepair_20261215/SUMMARY.md) |Absolute CVaR0.99 with strict mean, normalized-CVaR90 and absolute-CVaR90 budgets: Meta DB/WEB solver-infeasible in the tested14-action hull; pFabric feasible fit but all CAL outcomes worsened. This does not prove infeasibility for every policy. |
| Independent optimal-denominator checks | [Datacenter fresh LPs](results/datacenter_oracle_verification_20261215/summary.json) |All3,303 TUNE/CAL targets solved and primal/dual verified, no failures; stored labels agree within float32 precision. These are path-restricted oracles, not deployable gains. |
| Physical network limits | [GEANT certificate](reviews/GEANT_HEADROOM_VERIFICATION.md), [BRAIN certificate](reviews/BRAIN_HEADROOM.md) |Routing-independent cuts cap possible total-congestion improvement. Both predefined modeled BRAIN cases have zero q99 headroom against uniform routing. |
| Predictability and unnecessary policy variation | [IID reasoning](reviews/NEXT_METHOD_GAPS.md), `results/iid_figret_average_20261215` |The pFabric generator has independent snapshots. Averaging training-history FIGRET decisions improves finite mean/CVaR versus the same-seed policy, but does not beat all strong controls or meet capacity target. There is no general q99 Jensen guarantee. |
| New loss/prior-art alternatives | [Cut-excess review](reviews/AVOIDABLE_CONGESTION_DESIGN.md), [remaining gaps](reviews/NEXT_METHOD_GAPS.md) |CVaR of regret, uncertainty ranges, optimizer imitation, predictable/unpredictable routing and runtime-aware routing have close primary prior art. No verified new mechanism is established by renaming these ingredients. |

The final [persistent fixed-control attempt](reviews/PERSISTENT_BASELINE_CLOSEOUT.md) used all training targets and one native HiGHS object with retained basis and lazy constraints. Abilene timed out at900.348s without a certified policy. GEANT stopped during model loading, before any optimization, because native HiGHS would discard three positive coefficients below its default1e−9 threshold; the strict guard rejected that alteration. This is an engineering limitation, not solver-proved infeasibility or a failed routing policy. Six synthetic test methods passed, including nine full-LP equivalences, but those tests do not establish a real-data optimum. All attempts and warnings remain preserved. The [terminal availability audit](verification/final_baseline_availability.json) found no new verified aligned Abilene control, so the original16-control inference family remains final; none of the unresolved fixed optima is counted as beaten.

## Scope limits, inference and unused data

The fresh data safeguards were preserved:9,620 final Abilene and1,799 final BRAIN dynamic payloads remain unread. Archive names/identities and static topology metadata are known; protected dynamic values were not extracted. No new confirmatory experiment was justified by a qualifying development candidate. Official GEANT data reconcile exactly to the existing local series, so redownloading the archive did not create an independent validation sample.

BRAIN's provider supplied no installed capacities. Both modeled module-size capacity cases were fixed before traffic inspection and both are reported. No leaves/commodities were removed, and capacities were not altered after negative outcomes. A routing-independent outgoing cut at leaf ZIB21 witnesses the all-development q99 bound. CaseB is pointwise cut-optimal; caseA has small non-tail gaps, so the q99 result must not be generalized into universal pointwise optimality.

On Meta/pFabric, hindsight capacity gaps remain, but may reflect unavailable future information. In particular, pFabric's independent next-frame draws do not provide an omitted temporal regime for a larger history model to learn. The IID averaging argument assumes fixed/exogenous capacities; the generator's whole-trace capacity-scale calibration is a separate disclosed provenance limitation. No performance claim transfers automatically to a production network.

The [independent skeptical review](reviews/FINAL_RED_TEAM.md) supports a qualified best-scenario closeout and identified stronger seed23 comparators, the limits of conditional inference, and the need for an exact empirical-quantile description. Those points are incorporated above. Conditional intervals cannot remove prior model/data-selection exposure, demonstrate monetary economics or repair a failed capacity endpoint. No confirmatory significance claim is made. The reviewer did not independently reproduce raw training or authenticate journal facts.

## Journal fit and merit

**Do not submit the present work as a demonstrated economically beneficial CVaR-FIGRET method.** A modest exploratory ensemble benefit plus a failed practical endpoint does not establish that claim.

A more defensible possible paper direction is a reproducible study of when mean-preserving tail routing is feasible, combining corrected FIGRET comparisons, strong controls, physical headroom certificates, information limits and transparent negative results. That remains a manuscript proposal, not a publication-ready contribution or promised acceptance. Its distinction from existing risk-aware TE and benchmark literature still needs a focused contribution argument.

For that evidence-led network-management study, the **International Journal of Network Management** is a conditional Q2 scope candidate: [SCImago2025, Computer Networks and Communications](https://www.scimagojr.com/journalsearch.php?clean=0&q=19513&tip=sid). The [publisher's scope](https://onlinelibrary.wiley.com/page/journal/10991190/homepage/productinformation.html) includes network performance management, mathematical optimization, machine learning and simulation experiments. The quartile here is SJR2025, not a verified JCR claim. Neither scope nor quartile establishes that this particular result is sufficient.

**Computer Networks**, [Q1 in the same SJR2025 category](https://www.scimagojr.com/journalsearch.php?q=26811&tip=sid), remains the higher-bar conditional venue previously discussed. A stronger distinct method or broad generalizable evaluation contribution, independent validation and clear practical relevance would be needed before recommending submission there. No journal has reviewed or accepted this work; no acceptance probability is inferred. [Verification sources and access limits](reviews/JOURNAL_VERIFICATION_20261215.md) distinguish retrieved primary-profile content from unsuccessful direct page openings.

## Reproduction, simplification and preservation

Use `STATUS.md`, the exact `jobs/*/launch.json` argument vectors, frozen run configurations/source snapshots and the CPU/CUDA environment lock/runtime records. Root reran the named-file/metric verifier:9 checks pass, covering3,512 originals,4,950 epoch records,330 selected endpoint metric rows and11 historical report sources. Checkpoint preservation for large originals is metadata-only; see the original inventory. It is not a full training rerun or a final scientific-success verifier.

Current organization is in the [Graphify guide](maps/README.md), [code map](maps/code/graphify-out/graph.html) and [curated evidence map](maps/research/graphify-out/graph.html); the original audit preserves its code, project and research-relation graphs. [Extension cleanup flags](CLEANUP_FLAGS.md) distinguish shared modules, superseded exploratory runners and rebuildable caches. The original44-item cleanup register remains. All removals are flags only, as requested; failures and negative results remain evidence.

No further model search, outcome-driven threshold change or final-data evaluation is launched. The authorized closeout reports the strongest explored scenario and the negative findings, preserves all originals and reserved data, and leaves a conditional paper direction rather than claiming a successful Q1/Q2-ready extension. The [completion audit](verification/completion_audit.json) records this stopping path and the unresolved scientific requirements explicitly.
