# VS Code Guide: Create Repo, What to Put, and What Next

## 1. Create the repository (inside VS Code)
1. Open Source Control in VS Code.
2. Select Initialize Repository.
3. Add a remote in Source Control or terminal panel:
   - `git remote add origin <your-repo-url>`
4. Commit all current files with a message like:
   - `chore: freeze evidence and scaffold paper package`
5. Push to remote:
   - `git push -u origin main`

## 2. What to put in the repository now
Keep these as canonical evidence:
- evidence/pilot_analysis.md
- evidence/research_suite_summary.csv
- evidence/stress_suite_summary.json
- evidence/repro_manifest.json
- evidence/validate_publication_grade.py

Keep these as paper package:
- paper/claim_registry.md
- paper/main.md
- paper/repro_checklist.md
- paper/figures/generate_figures.py
- paper/figures/efficiency_by_trace.svg
- paper/tables/build_tables.py
- paper/tables/results_table.md

Keep these as executable validation pipeline:
- scripts/run_research_suite.py
- scripts/analyze_results.py
- scripts/run_stress_suite.py
- scripts/validate_publication_grade.py

Keep these as test evidence:
- tests/test_statistical_effects.py
- tests/test_robustness_stress.py
- tests/test_reproducibility_manifest.py
- tests/test_backend_integration.py
- tests/test_stats.py

## 3. Agent drafting constraints (use exactly)
Use these instructions in each drafting prompt:
- "Use only evidence from this repo."
- "For every quantitative claim, cite exact file and value."
- "If evidence missing, write TODO instead of inventing."
- "Do not add uncited references."

## 4. Section-by-section writing order
Write in this order:
1. Intro
2. Method
3. Experimental Setup
4. Results
5. Ablations
6. Robustness
7. Limitations
8. Reproducibility
9. Abstract (last)

After each section:
1. Add/update rows in paper/claim_registry.md.
2. Verify each claim against files in evidence/.
3. Remove overclaims and keep only statistically supported statements.
4. Keep mixed and negative findings explicitly visible.

## 5. Commands to run before every paper update
From repo root, run:
- `/opt/homebrew/bin/python3 scripts/run_research_suite.py --backend simulator`
- `/opt/homebrew/bin/python3 scripts/analyze_results.py`
- `/opt/homebrew/bin/python3 scripts/run_stress_suite.py`
- `/opt/homebrew/bin/python3 -m unittest discover -s tests -v`
- `/opt/homebrew/bin/python3 scripts/validate_publication_grade.py`
- `/opt/homebrew/bin/python3 paper/tables/build_tables.py`
- `/opt/homebrew/bin/python3 paper/figures/generate_figures.py`

## 6. Submission-ready checklist
- All items in paper/repro_checklist.md checked.
- Every quantitative sentence has an evidence path and exact value.
- Statistical claims include CI/effect size/p-value where applicable.
- Negative or mixed outcomes are retained, not hidden.
- Final manuscript text in paper/main.md is synchronized with claim registry.
