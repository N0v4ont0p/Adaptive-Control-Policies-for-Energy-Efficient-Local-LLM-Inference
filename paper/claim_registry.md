# Claim Registry

Use this file to ensure every claim in the paper is evidence-grounded.

Rules:
- Every quantitative claim must point to one or more exact artifacts in the repository.
- If evidence is missing, write TODO and do not publish the claim.
- If evidence is mixed or negative, report it explicitly.

| Claim ID | Section | Claim text | Claim type | Evidence file | Exact value(s) | Statistical support | Status | Notes |
|---|---|---|---|---|---|---|---|---|
| C-001 | Results | Unified adaptive improves chat task_success_per_joule vs static baseline. | Quantitative | evidence/pilot_analysis.md | +14.43%; bootstrap95 [0.010763, 0.012659]; p=0.004666 | bootstrap CI, paired permutation p-value, Cohen d=7.4865 | Supported | Use as strongest primary result. |
| C-002 | Results | Unified adaptive improves agent task_success_per_joule vs static baseline. | Quantitative | evidence/pilot_analysis.md | +2.66%; bootstrap95 [0.000944, 0.001729]; p=0.004666 | bootstrap CI, paired permutation p-value, Cohen d=2.0455 | Supported | Secondary positive result. |
| C-003 | Results | Unified adaptive improves rag task_success_per_joule vs static baseline. | Quantitative | evidence/pilot_analysis.md | +0.44%; bootstrap95 [-0.000067, 0.000561]; p=0.208465 | bootstrap CI crosses 0 and p>0.05 | Mixed/weak | Keep as non-significant trend only. |
| C-004 | Robustness | Unified adaptive improves long-context stress efficiency. | Quantitative | evidence/stress_suite_summary.json | static 0.0279 vs unified 0.0308; delta +10.47% | stress scenario summary | Supported | Include alongside negative stress outcomes. |
| C-005 | Robustness | Unified adaptive degrades in thermal spike stress. | Quantitative | evidence/stress_suite_summary.json | static 0.0534 vs unified 0.0500; delta -6.36%; success 0.9967 -> 0.8900 | stress scenario summary | Supported (negative finding) | Must remain explicit in final manuscript. |
| C-006 | Robustness | Retrieval-heavy stress is near parity. | Quantitative | evidence/stress_suite_summary.json | static 0.0557 vs unified 0.0552; delta -0.99% | stress scenario summary | Supported | Present as mixed result. |
| C-007 | Reproducibility | Fixed-seed policy summaries match golden manifest. | Quantitative | evidence/repro_manifest.json | seed=101; simulator; all policy metric maps exact | tests/test_reproducibility_manifest.py | Supported | Deterministic reproducibility check. |
| C-008 | Methods | Validation pipeline is automated and repeatable. | Methodological | evidence/validate_publication_grade.py | suite execution + artifact checks | tests + validation script execution | Supported | Keep wording procedural, avoid hype. |

Add rows for every new claim before finalizing manuscript.
