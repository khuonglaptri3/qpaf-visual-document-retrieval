# Whole-branch independent review

Reviewer adaptive_final_review (gpt-6.2-astra high),001175ac..c4f475b. No Critical findings,4Important reproduced with temporary synthetic inputs. Ready to publish after fixes, not yet approved.

1. scoring.py:216 and runbook:131: import ignored a producer pairs_sha256 from old inputs and stamped new input hash after query text changed. Runbook overwrote scorer scoring-spec digest after execution. Require producer-side pair/spec digests and verify; never rebind.
2. evaluation.py:84: document-mapped rankings accept known page-only qrels, yielding false zero nDCG/recall and bad router targets. Reject known page IDs outside mapped-unit namespace while retaining valid outside-pool units.
3. training.py:138/183: gold with singleton judged support has zero ranking gradient but AdamW weight decay counts it as trained. Skip singleton gold support and single-candidate KD, report skips, fail if no informative groups remain.
4. evaluation.py:221/255: aggregation lost device/timing scope. Same-student10msCPU versus1msGPU could appear a policy comparison despite different contexts. Preserve context and explicitly prevent interpreting mismatched/unknown context costs as speedup.

Strengths: observable/train-cost router, exact replay action/ranking/tie/cache checks, all-positive metric denominators, direct/cascade cost distinction, measured/assumed label already propagated. Reviewed recorded64adaptive/31Jev/three offline demos.

Minor: preserve disclosed historical PowerShell/model diagnostics.

Declined: pretrained quality/real-data gains/live GPU/VLM measurement (outside kit), conformal certification (separate calibration study), owner refs/exports (root finishing), identical pre-existing repository errors (outside code scope). Root accepts these scope boundaries; they remain future experiments/finishing steps, not successful results.

Root dispatches one consolidated final fix wave for all4Important findings, followed by one scoped re-review. Public branch creation remains pending until corrected code is verified.

Scoped re-reviewc4f475b..b602254: all4Important ADDRESSED. Reviewer checked producer pair/spec verification and runbook preserving original output, bidirectional mapped-label guards, support filtering before model load with actual-step/skip accounting, and explicit device/hardware/scope plus replay-cost comparison statuses in JSON/CSV/Markdown. Recorded68adaptive tests/zero skips and three site-disabled demo cache roundtrips reviewed. No new breakage or out-of-scope observations. Final code gate APPROVED atb602254; only disclosed historical console-noise Minor remains. Root finishing continues with owner refs, exports, portable hashes and remote-SHA verification.
