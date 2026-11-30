# Biomedical RAG implementation checklist

Working basis: Clinical_RAG_Proposal_Revised_v2.docx, revised 15 November 2026, at `/Users/sai/Downloads/Clinical_RAG_Proposal_Revised_v2.docx`.

Purpose: complete the proposed study with traceable evidence, prioritising the data audit and pilot before the main experiment. This checklist implements the proposal; it does not replace the protocol or preregistration. The protocol clarifications below remain open until documented. Recommendations from the review are not automatically adopted protocol changes.

## Progress through 30 November 2026

- [x] Map the supplied H1/H2/H3 statements into candidate paired-AUROC component tests, intersection–union families and Holm gates; pass synthetic checks with 2,000 question-cluster bootstrap replicates. CI/test calibration, power selection and preregistration remain pending.

- [x] Set up the standalone Desktop repository and verify its GitHub connection.
- [x] Complete the corpus prep and BioASQ eligibility audit. The BioASQ pool contains 2,918 eligible questions with 100 reserved for pilot work. The PubMedQA corpus contains 62,243 unique contexts. The split reserves 100 labelled and 100 unlabelled pilot questions.
- [x] Verify C1–C3, R0–R2 input construction and both retrieval sensitivity rules on small fixtures. R0–R2 generation coverage is tracked separately.
- [x] Calibrate C3 on 962 pilot-linked documents. The 95th percentile gave a 127-token median.
- [x] Run local Mistral generation and check the last ANSWER line parser on the first four reserved questions in C1, R1 and R2.
- [x] Compare the original and label-only prompts on the first fixture. The label-only prompt had fewer malformed outputs overall and more malformed outputs with evidence.
- [x] Compare both prompts on four additional reserved questions in R1 and R2. Malformed outputs fell from 2/8 to 0/8. R2 exact abstentions rose from 2/4 to 4/4.
- [x] Compare both prompts on four fresh full-corpus C1 contexts. Select label-only for the full pilot: 4/4 valid outputs and 3/4 exact benchmark matches, versus 2/4 valid and 1/4 exact for the original. Neither prompt abstained on these C1 inputs. Formal protocol freeze remains pending.
- [x] Retrieve and save full-corpus C1 contexts for all 300 reserved pilot questions. Verified all contexts fit the budget and the four prompt-comparison contexts are identical.
- [x] Build C2 and C3 at full corpus scale and retrieve the same 300 reserved pilot contexts. Verified paired IDs and corpus checksums.
- [x] Prepare and validate R1 oracle and R2 question-only inputs for all 300 reserved pilot questions.
- [x] Prepare fixed top-5 contexts for C1–C3 for the same 300 questions, preserving the first five saved ranks without a context token cap.
- [x] Complete R0 full-corpus indexing and retrieve all 300 paired pilot contexts under the 1,024-token cap.
- [x] Complete C1 16-token-overlap indexing and pilot retrieval for all 300 reserved questions. Verify rank traces, paired IDs, token budgets and merged delivered spans.
- [x] Reconcile all ten prepared pilot settings (3,000 inputs), record file checksums and descriptive evidence coverage in outputs/retrieval/pilot_input_reconciliation.json.
- [x] Implement the resumable Mistral pilot runner with per-attempt raw outputs, configuration checksums, locking and explicit failed-item retries. Preflight all 3,000 prompts and validate two real generations plus synthetic recovery checks.
- [x] Recheck both prompts with corrected Ollama BOS handling on the same four full-corpus C1 pilot contexts. Original: 2/4 valid answers and 1/4 exact matches. Label-only: 4/4 valid answers and 2/4 exact matches. Neither abstained. Retain label-only for the full pilot; formal freeze remains pending.
- [x] Complete and reconcile all 3,000 Mistral pilot generations across ten settings. Verified exact prompts, input checksums, unique completion, model identity, response limits and saved parsing. Zero failed attempts.
- [x] Score all 200 labelled pilot questions per setting and summarise parsing and abstention in outputs/generation/pilot_benchmark_scores_flat_synonyms.json. Corrected four flat factoid synonym lists using the official BioASQ training format. This supersedes the earlier 196-question scoring report. PQA-U correctness remains unavailable.
- [x] Prepare and verify 2,700 judge input records for nine context-bearing settings, linked to original generation hashes, delivered contexts and BioASQ ideal answers or PubMedQA LONG_ANSWER references. R2 is excluded. Inputs are at outputs/judging/pilot_inputs.
- [x] Prepare the six-item judge fixture with RAGAS 0.4.2, compatible pinned LangChain dependencies, prompt hashes, temperature 0 and seed 13. Verify model access by read-only lookup. Save exact selected payloads and environment at outputs/judging/fixture_v1.
- [x] Pass offline mocked judge checks for faithfulness, context recall, claim construction, support, resume and HTTP-failure missingness. These are software checks; live scores remain unavailable.
- [x] Obtain explicit authorization to transmit the six selected benchmark records to OpenAI. User approved the live fixture after reviewing the transmission request.
- [x] Record the user-approved 20 November judge-role change in JUDGE_SCOPE_DECISION.json: Qwen2.5-14B primary, OpenAI on a prespecified stratified comparison subset.
- [x] Complete the local Qwen six-item technical fixture. Recover four 120-second timeouts using a recorded 600-second limit, preserve all 16 initial completed stages and original errors, verify 20 completed stages and 2 inapplicable support checks, and recompute metric values from saved binary judgments. Results are at outputs/judging/qwen_fixture_v1.
- [x] Freeze a broader Qwen diagnostic plan of 30 fresh pilot question-setting records, balanced across the three dataset groups and covering all nine context-bearing settings. Three records are each rescored twice, giving 36 evaluations. Selection uses seed 13 and ignores correctness/judge outcomes. This is an implementation choice recorded in outputs/judging/qwen_validation_plan.json.
- [x] Complete the 36-evaluation Qwen diagnostic run: 120 completed stages, 12 inapplicable support checks and no failed stages. Three repeated records had identical faithfulness and context-recall scores. Total runtime was 9,337.5 seconds; mean base-record stage time was 258.95 seconds. Full reliability sampling and independent validity review remain pending. Reports are at outputs/judging/qwen_validation_v1.
- [x] Complete an assistant diagnostic quality review of the saved Qwen validation: 36 paired evaluations, 72 score recomputations, 121 faithfulness and 92 reference judgments checked structurally. Document eight semantic issue categories and ten regression candidates, including two positive controls, at outputs/judging/qwen_quality_review. This is not independent expert annotation or an estimated judge error rate.
- [x] Implement the optional grounding_v2 pilot prompt candidate for negation, numerical/source entailment, cohort/comparison scope and Boolean/rationale consistency. Retain original prompt mode, pass instance-isolation and mocked recovery checks, and freeze ten regression records with two positive controls.
- [x] Complete the ten-case grounding_v2 technical regression and assistant inspection: 40 completed stages and zero failures. Compound-negation handling improved on the documented case, both positive controls were preserved, and survey-attribution/uncertainty-support issues persist. Review is at outputs/judging/qwen_grounding_v2/regression_review.json. Independent adjudication and fresh holdout validation remain pending.
- [x] Freeze a fresh 30-record pilot holdout excluding all 36 development questions. Preserve dataset/task/arm balance and prepare a paired original-versus-grounding_v2 plan (60 evaluations) at outputs/judging/qwen_holdout_v1/plan.json. Selection is reproducible and does not use judge outcomes.
- [x] Prepare score- and arm-masked review inputs: 30 faithfulness records, 30 context-recall records and 26 eligible decisive-support records. Annotation fields remain empty; mappings are kept in review_key.json.
- [x] Complete paired holdout scoring for 30 fresh records per prompt version (60 evaluations). Original: 112 completed stages and 4 inapplicable support checks. grounding_v2: 110 completed stages, 4 inapplicable checks and 2 missing support measurements because claims could not be constructed. Recover the comparison reporter for malformed responses without new inference. Reports and raw outputs are saved at outputs/judging/qwen_holdout_v1.
- [x] Complete assistant paired-holdout analysis and targeted source review. Verify 60 paired evaluations and 120 score recomputations; flag one original NLI statement-wording change. Document eight faithfulness changes, four context-recall changes, three support-verdict changes among 24 available pairs and two unconstructed claims. Semantic review found mixed results and establishes no overall prompt winner. Reports are at outputs/judging/qwen_holdout_v1/paired_audit.json and assistant_review.json.
- [x] Prepare the independent-judge Batch comparison locally for the frozen 30-record holdout under both prompt variants: 172 first-stage requests and up to 112 dependent requests. Preserve source hashes and use fresh independent-judge statements/claims for stage two. Files: outputs/judging/independent_batch_v1. Estimated Batch cost is USD 0.104 using saved Qwen text lengths as a proxy, not actual billed usage. Live execution and score reconciliation remain pending.
- [x] Add a receipt-based independent Batch submission/status runner with input-hash validation and duplicate-submission protection. Mock submission/status checks pass. The live upload was blocked by automatic approval review on 2026-11-21 pending explicit authorization for the 30-record external comparison; no upload occurred.
- [x] Record explicit approval for the 30-record independent comparison under both prompts and both Batch stages, capped at USD 1. On 2026-11-21 the stage-one file uploaded, but Batch creation returned HTTP 400 billing_hard_limit_reached. No batch ID or judge scores were produced; stage two is pending. Preserve the submission receipt in durable runtime storage and resolve billing before retry.
- [x] Submit the approved first-stage independent-judge Batch after billing resolution on 2026-11-21. Job batch_6b01d88139ec8190a6b3ba4e20a933e9 was accepted in validating status. Results, stage-two execution, actual usage and score reconciliation remain pending under the USD 1 total authorization.
- [x] Complete independent Batch stage one (172/172 successful requests), preserve raw outputs and prepare 112 stage-two requests from fresh OpenAI statements/claims with zero missing dependencies. Submit stage two as batch_6b01d9eee4dc819095f7ec3636b4f375. Estimated stage-one cost ignoring cache discounts is USD 0.05846; combined conservative cost with maximum stage-two output is USD 0.46644, below the USD 1 authorization. Stage-two results and full score reconciliation remain pending. Evidence: outputs/judging/independent_batch_v1/execution.
- [x] Complete and download independent Batch stage two: 112/112 successful requests, zero API failures. Both stages total 284 successful requests. Preserve usage_summary.json in outputs/judging/independent_batch_v1/execution; semantic/schema validation and paired-score reconciliation remain pending.
- [x] Validate all 284 independent-judge responses and recompute 120 faithfulness/recall scores plus 52 support verdicts. Verify frozen Qwen source summaries and identical inputs. No structural issues or OpenAI statement-wording changes found. Original-prompt support agreement is 18/26; grounding_v2 agreement is 19/24, with two Qwen support measurements still missing. Save descriptive agreement and provenance at outputs/judging/independent_batch_v1/reconciled_v2. Source-bound disagreement review and scoring decision remain pending.
- [x] Complete assistant source-bound diagnostic triage of all 22 holdout cases with cross-judge score/status disagreement. Preserve full inputs, Qwen/OpenAI calls, hashes and case-specific observations at outputs/judging/independent_batch_v1/source_review_v1/review.json. Document shared objective-as-evidence errors, Maybe/claim-construction ambiguity, quantifier/association scope, reference granularity and species/source mixing. Raw scores and missingness are unchanged; independent expert labels remain empty. No model/prompt winner established.
- [x] Implement outcome-independent pilot reliability sampling and point-estimate analysis in scripts/judge_reliability.py. Save a 270/2700 response-record sample stratified by dataset/task/arm using deterministic largest-remainder allocation and hash ranking, with 540 repeat evaluations. Analyse the existing three-target diagnostic: identical faithfulness/recall scores across three occasions, ICC(2,1)=1 and MAD=0; only one applicable support target, so kappa is undefined. Numerical edge-case checks pass. Plans/reports: outputs/judging/reliability_pilot_v1 and reliability_diagnostic_v2. Final configuration, full repeat execution, uncertainty intervals and main-study sampling remain pending.
- [x] Pin PILOT_SCORING_CONFIG_v1.json as the original-prompt baseline for pilot reliability only, preserving previously executed inference settings and explicit metric/missingness rules. Bind the 270-record, 810-evaluation plan by configuration hash at outputs/judging/reliability_pilot_original_v1. All 19 offline runner/input/package/RAGAS checks pass. This does not establish prompt superiority or freeze main-study scoring; live model compatibility and inference remain pending.
- [x] Verify live Qwen digest, Ollama version, template, parameters and quantisation against PILOT_SCORING_CONFIG_v1.json, then launch the local 810-evaluation reliability run from a frozen durable source snapshot on 2026-11-21. Verify its actual runner manifest matches the pinned judge settings. Persistent log: /Users/sai/Library/Application Support/faithful-rag/logs/reliability_original_v1.log. Execution and final analysis remain in progress; no paid API calls.
- [x] Complete and audit all 810 pilot reliability evaluations: 3657 separately recorded HTTP calls, 1620 recomputed continuous scores and 1219 identical request/response-text triplets across passes. The 270 response records span 194 question clusters. Preserve three entity-wording drift flags on one target, three missing support measurements on one target, and 195 inapplicable checks. Explore 2000 stratified question-cluster bootstrap replicates, all boundary-degenerate at one; do not claim zero population uncertainty. Reports: outputs/judging/reliability_original_v1_audit/audit.json and completion_review.json. Main-study inference and scoring decisions remain pending.
- [x] Implement candidate scoring-policy helpers and edge-case checks for Maybe versus abstention, malformed/parsed-answer separation, R2 applicability, ordered statement-wording drift and fixed-denominator missingness bounds. Record SCORING_POLICY_CANDIDATE_v1.json and an offline impact check on the 270 baseline records. Preserve historical scores. Exact M1-M4 definitions need recovery from proposal text; candidate rules, substantive-answer annotation and any modified judging procedure are not main-study frozen.
- [x] Recover M1-M4 and abstention definitions from user-supplied Section 5.2 text and explicit clarifications. Implement raw arm/dataset rates, stratum/task breakdowns, inclusive 0.8 threshold (0.7/0.9/1.0 sensitivities), missing-score low/high recoding and explicit unavailable/zero denominators in scripts/masking_metrics.py. Tests cover evidence-hit M4 events, parsed-answer eligibility, missing labels, R1/R2, duplicates and fixed denominators. Synthetic CLI fixture passes at outputs/validation/masking_metrics_v1; no empirical full-pilot rates claimed. Specification: MEASUREMENT_DEFINITIONS_v1.json. Complete-ledger integration and GEE-standardised H2 remain pending.
- [x] Join all 3000 pilot records into a provenance-linked measurement ledger and independently recompute source-span BEC for every record. Separate 270 completed baseline faithfulness scores, 2430 not-yet-judged context records and 300 structurally inapplicable R2 records. Benchmark correctness exists for 2000 records. Compute raw M1-M4/abstention rates only on the prespecified 270-record sample, with null zero denominators and unavailable PQA-U correctness. Record 9 zero-coverage/gold-document-hit cases. Outputs: outputs/analysis/pilot_measurement_ledger_v1. Full-pilot judging and GEE-standardised H2 remain pending.
- [x] Prepare and launch remaining original-prompt pilot judging on 2026-11-23: 2430 context-bearing records, excluding the authoritative 270 completed baselines and all R2 records. Verify live model/package/input compatibility and actual manifest equality to pinned judge settings. Save frozen source/plan and persistent log at /Users/sai/Library/Application Support/faithful-rag/logs/pilot_completion_original_v1.log. Scope remains pilot measurement completion; full scoring, audit and merged rates are pending. Plan/receipt: outputs/judging/pilot_completion_original_v1.
- [x] Resume pilot completion after laptop shutdown on 2026-11-24: 306 full evaluations retained; restart interrupted context recall for record 307. Verify all 1092 existing measurement files are byte-identical after restart. Preserve interrupted call 1400 and new attempt 1401. Add scripts/control_pilot_judging.py with pause/resume/status controls; pausing retains completed checkpoints, and an unfinished call may be repeated.
- [x] Start analysis preparation alongside pilot judging: save ANALYSIS_REQUIREMENTS_v1.json and POWER_SIMULATION_PLAN_DRAFT_v1.json with exact Section 5.9/5.10 choices explicitly unset pending source text. Implement and synthetic-test AUROC ties/direction, shared complete-case eligibility, within-dataset checks, paired score differences and question-cluster bootstrap with failed-replicate accounting. Save an entirely synthetic 2000-replicate demonstration at outputs/validation/analysis_primitives_v1. No empirical hypothesis testing, power claim, main-sample selection or judge-configuration change.
- [x] Map user-supplied Sections 5.9/5.10 in PROPOSAL_STATISTICAL_SECTIONS_v1.json. Implement and synthetic-test primary H2 logistic GEE with exchangeable question correlation, robust covariance, observed dataset/type strata, study-composition standardisation, omnibus Wald test, pairwise risk differences/Holm, family Holm/IUT gate helpers and shared-failure selection. Detect separation and return explicit Firth-fallback-required status; Firth/model-bootstrap intervals and secondary interactions remain unfinished. Use isolated pinned analysis environment in requirements-analysis.txt. Record .80 power target and .10 M1 effect, and exclude auxiliary PQA-U from main-study weights/power calibration. No empirical hypothesis test or sample-size recommendation. Exact H1/H3 statements still pending.
- [x] Complete full-pilot judging reconciliation on 2026-11-29. Audit 2430 completion records, recompute 4859 available continuous scores, verify 8620 prior completed measurement files unchanged, and prove runtime-setting equivalence across parameter-display order changes. Explicitly retry two technical timeouts once with frozen settings; both persist and remain unavailable. Merge with 270 baseline records into the 3000-record ledger: 2700 faithfulness scores, 2699 context-recall scores, 2081 support scores, 9 missing support measurements and 300 no-context R2 records. Compute all raw pilot M1-M4/abstention and sensitivity rates with labelled/auxiliary strata separated. Labelled primary H2 eligible counts are C1=13, C2=9, C3=13; no ranking or power claim. Reports: outputs/analysis/pilot_measurement_ledger_full_v1 and pilot_completion_final_audit. Main-study validity, inference, power and preregistration gates remain open.
- [x] Implement Firth fallback and stratified question-cluster bootstrap in scripts/h2_fallback.py, sharing exact H2 eligibility with the GEE. Verify analytical corrected-proportion solutions, adjusted-score gradients, separated data, row/scale invariance, full-rank checks, cluster integrity, failed-fit accounting and degenerate covariance. A 2000-replicate synthetic fixture has 2000 valid fits; a sparse 50-replicate fixture has 16 explicitly recorded failures. Existing GEE checks still pass. Document percentile intervals, fixed chosen estimator, bootstrap-covariance fallback Wald tests and numerical tolerances as candidate implementation choices in H2_INFERENCE_IMPLEMENTATION_v1.json; no empirical inference or confirmatory readiness claimed.
- [x] Implement and synthetic-test secondary Failure x Arm, hierarchical Failure x Arm x Dataset and RQ3 arm-by-dataset/nested-type models, plus gold-document connected-component bootstrap. Verify GEE/Firth paths, no phantom type cells, transitive cross-stratum links and composition-preserving component resampling. A 2000-replicate synthetic H2 component fixture has 2000 valid fits; a secondary component fixture retains 27/30 valid fits with failures reported. Annotation-only inventory finds 200 singleton components among 200 main-relevant pilot questions; main components must be rebuilt after sample selection. Preserve all original measurements. Specification: SECONDARY_SENSITIVITY_IMPLEMENTATION_v1.json; component blocking and binary secondary outcome/scope are explicit implementation choices to record before preregistration. GLMM, exact H1/H3 tests and power simulation remain pending.
- [x] Implement the marginalised question-random-intercept binomial GLMM sensitivity in scripts/h2_glmm.py. Match primary H2 eligibility and target weights; integrate over normal intercepts rather than setting them to zero. Validate direct numerical integrals, analytic gradients, ordinary-logistic zero-variance limit, separated/rank-deficient/no-repeat cases, higher-resolution refitting and rejection of inadequate quadrature. A 50-replicate synthetic bootstrap smoke test has 48 valid fits and 2 explicit convergence failures; this is not the full 2000-replicate study analysis. Save GLMM_SENSITIVITY_IMPLEMENTATION_v1.json and outputs/validation/h2_glmm_v2. No empirical fits or judge-score changes. Numerical controls and inference choices remain to be recorded before preregistration; H1/H3 tests and pilot-calibrated power remain pending.
- [ ] Complete the planned independent-judge comparison and final reliability assessment; consider blinded source-bound reviewer labels as additional validation. Independent annotation fields remain empty. Decide and record the scoring configuration with its observed limitations.
- [x] Restore the saved judge package versions and original Qwen model digest/engine version in /Users/sai/Library/Application Support/faithful-rag. Runtime, weights, tokenizer cache and active working results use durable local storage.
- [ ] Freeze the Maybe-to-uncertainty claim rule and OpenAI comparison design before main judging.
- [ ] Set and freeze the OpenAI comparison subset and spending limit before main execution. The original OpenAI fixture remains blocked by exhausted credit; its errors are preserved at outputs/judging/fixture_v1/calls.
- [ ] Complete the scoring implementation, registered analysis and power simulation, full pilot, and preregistration.

Completed implementation items below describe code and fixture checks where applicable. Full pilot and main-run items are tracked in their own sections.

## Status and working rules

- [x] Review proposal v2 and compare it with the previous proposal.
- [x] Create this implementation checklist.
- [ ] Finish the new project's resource inventory. BioASQ/PubMedQA access, local Mistral/Qwen execution and the funded OpenAI pilot comparison are verified. Main-study compute fallback and resource sizing remain open.
- [ ] Establish a run ledger with task, priority, status, configuration or commit, output path, validation evidence, and any blocker.
- [ ] Use statuses `not started`, `in progress`, `blocked`, and `verified`; check an item only when its stated evidence exists.
- [ ] Record exact counts, measured costs and observed runtime. Label estimates as estimates and unavailable results as unavailable.
- [ ] Trace every confirmatory result to a frozen configuration, input manifest, raw output and analysis command.
- [ ] Keep raw data immutable; store transformations and exclusions with reasons and source identifiers.
- [ ] Maintain a decision log separating proposal requirements, resolved clarifications, exploratory work and deviations.
- [ ] Do not inspect main-run outcomes to tune thresholds, prompts, chunking or sample selection.
- [ ] Do not describe evidence misses as proof of insufficiency, high faithfulness as confidence, or benchmark results as clinical safety.

Priority order: P0 protocol and data blockers; P1 pilot and preregistration; P2 main execution and analysis; P3 manuscript and release. Work within each phase can proceed independently where dependencies allow. Do not expand the study to additional models, datasets or retrieval methods without a recorded scope decision.

## P0 — Resolve protocol details before freezing implementation

Evidence for completion: a versioned decision log, configuration schema and amended protocol that agree. Clarifications may be developed during pilot preparation; all must be fixed before preregistration.

- [x] Resolve the tokenizer/context-reuse conflict: either use identical delivered context across generators under one designated budgeting tokenizer, or recompute evidence coverage and context recall for model-specific contexts. Record which secondary-generator interpretation follows.
- [x] Name the tokenizer and revision defining all chunk-size limits, independently of the context-budget tokenizer.
- [x] Define the semantic chunker's percentile calculation, pilot calibration grid, selection criterion, tie-breaks and no-qualifying-setting fallback.
- [x] Define the short-document semantic cutoff and its relationship to the per-document percentile.
- [x] Specify precedence for minimum length, maximum length, merging, forced boundaries and documents shorter than the minimum.
- [x] Define canonical source text and provenance as document ID, section and character offsets; BEC must use source-span intersections, not lexical similarity.
- [x] Specify BEC's denominator after alignment exclusions, whitespace/Unicode normalisation, ambiguous matches, repeated headers and duplicate spans.
- [ ] Separate formatting validity, parsed final answer, substantive answering and abstention; define the registered handling of unparseable substantive answers.
- [ ] Define missing-score handling for every M1–M4 numerator and denominator, including bounds/sensitivity results.
- [ ] Specify BioASQ yes/no versus factoid sampling proportions and the dataset–task standardisation weights, including after sample expansion.
- [ ] Resolve dataset/type coding using observed strata or an equivalent identifiable model; avoid nonexistent dataset–task combinations.
- [ ] Define H1/H3 component tests, intersection–union family p-values, family-level Holm correction and the gate for H2 pairwise tests.
- [ ] Specify robust GEE covariance, standardisation, omnibus contrast computation and the complete Firth fallback inference procedure.
- [ ] Define power alternatives across all three arms and simulate the actual confirmatory testing procedure; assess equivalence precision/power separately.
- [ ] Define factoid normalisation and accepted gold synonyms without an ambiguous 'first-ranked answer' rule.
- [x] Define oracle snippet ordering, deduplication and token/truncation rules; define R0 truncation against remaining context capacity.
- [ ] Clarify that H1 evaluates the prespecified score direction; report ties and any reversed discrimination without post hoc redefinition of H1.
- [ ] Confirm the 1,900-question cost model is a baseline; define cost scaling for an expanded BioASQ sample and the no-context GPU workload.
- [ ] Verify model/data licences, access conditions and primary judge snapshot availability; record a contingency rather than silently substituting unavailable components.

## P0 — Repository and reproducible environment

Proposal links: Sections 5.1, 5.5–5.10 and 8–9.

- [x] Inventory the workspace and applicable project instructions before adding implementation code.
- [ ] Establish version control and a simple structure for configuration, source manifests, processing, retrieval, generation, judging, analysis and reports.
- [ ] Keep secrets and restricted/downloaded data out of version control; verify ignore rules.
- [ ] Pin Python packages, model/tokenizer revisions, RAGAS version, prompts, inference backend and analysis libraries.
- [ ] Record hardware, precision, quantisation, seeds and relevant deterministic settings.
- [ ] Build resumable stages with stable item IDs, configuration hashes and explicit retry policies.
- [ ] Distinguish failed calls, missing inputs and excluded items from valid zero-valued measurements.
- [ ] Establish a small end-to-end fixture run before spending on large generation or judging jobs.

Completion evidence: environment lock, configuration manifest and a reproducible fixture command with saved outputs.

## P0 — Phase 0 data access and evidence audit

Proposal link: Section 5.3. This phase determines the eligible pool; do not assume the proposed counts are achieved.

- [x] Obtain BioASQ 13b training data. Record the source, release, checksum and 15 November 2026 local intake date.
- [ ] Confirm the original BioASQ browser download date if it is available. The intake audit records it as unknown.
- [x] Verify the actual training count and exact-answer fields; inventory eligible yes/no and factoid questions.
- [x] Extract and deduplicate all relevant PMIDs across the training set for corpus construction.
- [x] Fetch titles and abstracts with resumable requests, caching and a manifest of unavailable or empty records.
- [x] Audit every candidate gold snippet against its source document and section.
- [x] Re-anchor offsets only under the documented exact-match normalisation policy; flag ambiguous matches.
- [x] Exclude snippets outside indexed title/abstract text and log reasons; merge overlapping gold spans by document and section.
- [x] Retain questions only when at least one gold snippet aligns; report retained evidence and question counts by type.
- [x] Preserve the distinction between unavailable corpus evidence and retriever misses.
- [x] Obtain PQA-L and PQA-U; record releases/checksums and verify actual counts.
- [x] Build PubMedQA retrieval text from contexts only; exclude titles, long answers, decisions and other answer-bearing metadata from indexed/delivered fields.
- [x] Audit duplicate PMIDs, duplicate text and overlap between PQA-L and PQA-U; document deduplication policy.
- [x] Partition pilot and main question IDs reproducibly; exclude pilot questions from main outcome analysis. Pilot source documents may remain in the retrieval corpus according to the fixed corpus policy.
- [x] Reserve 100 PQA-L questions for the pilot and 900 for the baseline main sample; reserve 100 eligible BioASQ questions for the pilot and 100 PQA-U questions for pilot checks.
- [x] Produce an eligibility flow report covering questions, unique articles, aligned/re-anchored/dropped snippets and exclusions.
- [ ] If BioASQ access fails, document the blocker. Treat rag-mini-bioasq as a protocol-changing fallback, not an equivalent replacement.

Gate: validated canonical corpora, gold-span maps, exclusions and pilot/main manifests exist. Sample size is still provisional until the pilot.

## P1 — Chunking and retrieval

Proposal links: Sections 5.4–5.5.

- [x] Implement C1: consecutive 128-token windows, no overlap, with source-span provenance.
- [x] Implement C2: greedy sentence packing to 128 tokens, no overlap; record long-sentence fragmentation.
- [x] Implement C3: MedCPT article-encoder sentence embeddings, calibrated semantic breakpoints and resolved 64–192-token rules.
- [x] Pin a common sentence splitter and define title/body segmentation for all arms.
- [x] Implement R0 whole-document retrieval units with the resolved truncation policy.
- [x] Implement R1 direct gold snippets/source context and R2 question-only generation.
- [x] Implement MedCPT CLS embeddings in fp32; pin 512-token article and 64-token query truncation, raw inner product and exact FAISS IndexFlatIP search.
- [x] Encode/deliver BioASQ titles as specified and exclude PubMedQA titles in every applicable arm.
- [x] Assemble contexts in rank order, skipping non-fitting units through rank 50 under the 1,024-token budget including headers/separators.
- [ ] Save ranked candidates separately from the exact context delivered to the generator.
- [ ] Save all delivered source spans, chunk IDs, ranks, budget decisions and actual lengths in both tokenizers.
- [x] Implement fixed-top-k = 5 sensitivity for C1–C3.
- [x] Implement C1 16-token-overlap sensitivity with the specified span-merging/context-assembly policy.
- [ ] Report per-arm chunk lengths, chunks per article, fragmentation, title contribution and C3 forced-boundary rates.

Validation evidence: fixtures establish correct offsets, no unintended overlap, expected raw-inner-product ranking, budget compliance and exact agreement between recorded context and generator input.

## P1 — Generation and measurement

Proposal links: Sections 5.2 and 5.6–5.8.

- [x] Configure Mistral-7B-Instruct-v0.3, official chat template, greedy decoding and 256-token generation limit.
- [ ] Configure Llama-3.1-8B-Instruct for the registered stratified 500-question subsample.
- [ ] Freeze the prompt requesting a short explanation and final `ANSWER:` line with task-appropriate labels or `INSUFFICIENT EVIDENCE`.
- [ ] Save full prompts, raw responses, finish reasons, timing, model revision and generation metadata.
- [ ] Implement last-ANSWER-line parsing, abstention, malformed-output and contradiction flags under the resolved policy.
- [x] Implement exact label correctness and factoid synonym matching; keep the contains-synonym rule as sensitivity only.
- [x] Calculate gold-document hits and BEC from actual delivered spans; independently verify all 3000 pilot records and retain zero, partial and higher coverage.
- [x] Implement M1–M4 with explicit counts and denominators; verify full reserved-pilot rates and sensitivities. M4 does not require an evidence miss. Main-study execution remains pending.
- [ ] Report abstention under evidence misses and gold-document hits, without labelling all such abstentions correct or incorrect.
- [ ] Implement full-response RAGAS faithfulness and reference-based context recall with pinned judge prompts/version/snapshot.
- [ ] Implement the separate decisive-answer support check; freeze how the question and label become a declarative claim.
- [ ] Exclude R2 from faithfulness scoring; retain correctness and abstention results.
- [ ] Cache context recall only when its complete inputs are identical.
- [ ] Save raw judge calls, extracted claims, judgements, parse failures, retries, token usage and cost.
- [ ] Implement the 10% twice-rescored reliability sample using the revised Qwen primary judge. Define the stratified OpenAI comparison subset under JUDGE_SCOPE_DECISION.json; the original 20% Qwen secondary role is superseded by the user-approved role change.
- [x] Implement ICC(2,1), threshold agreement/kappa and mean absolute differences with fixed pilot sampling rules. Validate numerical edge cases and report undefined statistics explicitly. Full repeat execution, question-cluster uncertainty intervals and final main-study sampling remain pending.
- [ ] Apply the Joren sufficient-context prompt to evidence misses only as the registered sensitivity analysis; save raw and adjusted results separately.

Validation evidence: meaningful fixtures cover missing/partial/complete gold coverage, duplicate spans, headers, invalid labels, abstentions, synonyms, contradictory responses and judge failures. No benchmark score is fabricated or substituted for a failed measurement.

## P1 — Pilot and preregistration

Proposal link: Section 5.10.

- [ ] Run the held-out 300-question pilot with all checks needed to validate the planned pipeline. Computational execution and technical reconciliation are complete; final validity/scoring decisions and power assessment remain open.
- [ ] Calibrate C3 using only the designated pilot documents and record the selected configuration.
- [ ] Measure miss rates, answered/scored misses, missingness, parsing errors and within-question overlap/correlation across arms.
- [ ] Inspect failures through logged examples; distinguish pipeline defects from legitimate benchmark events.
- [ ] Measure generation throughput, embedding time, memory, judge calls/tokens per item and actual expenditure.
- [ ] Simulate registered analysis and power for sample sizes from 1,000 BioASQ questions to the eligible non-pilot pool, keeping the PQA-L main sample fixed.
- [ ] Select the smallest permitted sample meeting the registered power rule; if none does, use the eligible maximum and report prospective achieved power under the stated assumptions.
- [ ] Assess whether the ±10-point equivalence conclusion is realistically supported by expected precision.
- [ ] Recalculate full workload and budget, including sensitivity runs, rescoring, secondary models, retries and sample expansion.
- [ ] Check feasibility against the proposed USD 150 judge budget and USD 50 paid-GPU fallback; record a scope decision if measured needs exceed them.
- [ ] Finalise all exclusions, prompts, thresholds, model versions, contrasts, multiplicity, missingness, fallback and stopping rules.
- [ ] Freeze main question IDs, secondary-model IDs, configurations, code and analysis scripts.
- [ ] Register the protocol and analysis plan on OSF before any main outcome run; save the registration link, timestamp and code commit.

Gate: pilot validation passes, scope is feasible, protocol ambiguities are resolved, and preregistration exists. Only then start the main experiment.

## P2 — Main experiment

- [ ] Generate primary-model outputs for every registered question across C1–C3 and R0–R2.
- [ ] Run the second generator on the registered 500-question subsample across registered arms.
- [ ] Run fixed-top-k and overlap sensitivities under frozen settings.
- [ ] Reconcile expected versus completed item counts for every dataset, task, arm and generator.
- [ ] Score the five context-bearing arms and planned sensitivities; perform registered reliability, second-judge and sufficiency checks.
- [ ] Monitor only completion, technical failures, token use and costs; do not tune the study from emerging effects.
- [ ] Retry only under the frozen policy; retain original failures and every attempt in the ledger.
- [ ] Record any unavoidable deviation with date, reason and affected items; separate amended/exploratory results from confirmatory results.
- [ ] Freeze the final analysis dataset with hashes and an exclusion/missingness reconciliation.

Gate: complete and reconciled run ledger, immutable raw outputs and a validated analysis dataset.

## P2 — Analysis and interpretation

Proposal link: Section 5.9.

- [ ] Report evidence coverage, source hits, parsing, missingness, abstention, correctness and raw M1–M4 counts before modelling.
- [ ] Fit the registered H2 GEE and compute standardised rates, omnibus test and pairwise risk differences under the multiplicity plan.
- [ ] Compute H1/H3 within-dataset AUROCs on the same eligible answered/scored cases, with explicit eligibility counts and paired uncertainty estimates.
- [ ] Run the registered stratified question bootstrap with 2,000 replicates and report unsuccessful fits/replicates.
- [ ] Estimate dataset/task contrasts and the secondary Failure × Arm and Failure × Arm × Dataset relationships.
- [ ] Run shared-failure, document-component clustering, GLMM, missing-score, thresholds, partial-coverage, top-k, overlap, second-generator/judge and sufficient-context sensitivities.
- [ ] Distinguish joint masked-and-incorrect events from M4, which includes high-faithfulness incorrect answers with evidence hits too.
- [ ] Apply the registered equivalence criterion; call imprecise null findings inconclusive.
- [ ] Keep length-adjusted models and unregistered analyses explicitly exploratory.
- [ ] Check whether conclusions change across datasets, judges, generators or eligibility definitions; report disagreement rather than choosing the favourable result.

Completion evidence: reproducible tables/figures, analysis logs and a claim-to-result map with intervals, denominators and limitations.

## P3 — Manuscript and reproducibility release

Proposal links: Sections 6–11.

- [ ] Update the targeted literature search and preserve a dated search log; verify citations against primary sources.
- [ ] Write methods from the executed registered protocol and clearly disclose deviations.
- [ ] Report audit attrition, final sample sizes, actual resource use, all confirmatory outcomes and material missingness.
- [ ] Describe the study as biomedical literature QA evaluation, not clinical validation or a universal chunker ranking.
- [ ] Release permitted code, configurations, manifests, audit outputs, generations, judge outputs and reproduction commands under applicable terms.
- [ ] Check release files for secrets and redistribution restrictions; do not assume public abstracts have unrestricted redistribution rights.
- [ ] Obtain the planned supervisor/peer read and address substantive feedback.
- [ ] Select the venue and verify its current submission requirements, deadlines and any publication fees.
- [ ] Prepare the submission and preprint; complete any required author/institution decisions before external submission.

## Immediate priority queue

1. Continue and audit the remaining original-prompt pilot judging; preserve checkpoints after interruptions.
2. Implement the proposal-specified statistical analysis and power simulation while local judging runs.
3. Resolve judge-validity and final scoring-policy decisions using the recorded pilot limitations.
4. Freeze sample size, configurations, comparison/sensitivity allocations and measured compute budget.
5. Preregister before main-study outcome execution, then run the registered experiment and analyses.

Alignment audit dated 25 November 2026: PROJECT_ALIGNMENT_AUDIT_2026-11-25.json. Implementation progress is not the same as confirmatory readiness.

The study is complete when the registered experiment and required analyses are reconciled, conclusions are supported by saved evidence, the reproducibility package is ready, and the proposed manuscript/submission milestones have been addressed. Passing a smoke test or obtaining a favourable result is not completion.
