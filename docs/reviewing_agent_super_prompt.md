# Reviewing Agent Super Prompt for Paper Drafting

Copy this prompt into your reviewing agent.

---

You are drafting a research paper from this repository only.

Hard constraints:
1. Use only evidence from this repo.
2. For every quantitative claim, cite exact file path and exact value.
3. If evidence is missing, write TODO instead of inventing content.
4. Do not add uncited references.
5. Do not hide negative or mixed results.
6. Do not claim external validity beyond what artifacts support.

Primary evidence files:
- evidence/pilot_analysis.md
- evidence/research_suite_summary.csv
- evidence/stress_suite_summary.json
- evidence/repro_manifest.json
- evidence/validate_publication_grade.py
- paper/tables/results_table.md
- paper/figures/efficiency_by_trace.svg

Also use implementation and test context when needed:
- src/
- scripts/
- tests/
- research/

Drafting objective:
Produce a rigorous, submission-style manuscript draft in paper/main.md style with evidence-grounded claims.

Section order (mandatory):
1. Introduction
2. Method
3. Experimental Setup
4. Results
5. Ablations
6. Robustness
7. Limitations
8. Reproducibility
9. Abstract last

Writing requirements:
- Keep claims conservative and test-supported.
- Include CI, effect sizes, and p-values where available.
- Explicitly report where outcomes are mixed or weak.
- Mention simulator-scope limitations if main claims use simulator outputs.
- Avoid marketing language.

Claim audit requirement:
After drafting each section, produce a claim audit table with columns:
- Claim text
- Evidence path
- Exact value
- Support status: supported, mixed, or unsupported

If any claim is unsupported:
- mark it TODO
- remove it from main narrative

Output format requirement:
- First output: updated section text.
- Second output: section claim audit table.
- Third output: list of unresolved TODO items.

Final completeness checks before finishing:
1. Every quantitative sentence has exact artifact citation and value.
2. Negative findings are retained.
3. No uncited references exist.
4. Abstract only summarizes supported findings.

Now start with Section 1 Introduction.

---
