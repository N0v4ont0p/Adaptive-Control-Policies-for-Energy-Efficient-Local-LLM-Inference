# Publish and Agent Handoff Guide

This guide matches your workflow:
- publish the folder to a repo,
- run a reviewing agent to draft the paper,
- edit manually,
- remove guide material,
- push final.

## A. What to keep in the public repo before paper drafting

Keep these folders and files in the repo during drafting:
- README.md
- src/
- scripts/
- tests/
- workloads/
- results/
- evidence/
- paper/
- research/
- docs/project_charter.md

These are your evidence backbone:
- evidence/pilot_analysis.md
- evidence/research_suite_summary.csv
- evidence/stress_suite_summary.json
- evidence/repro_manifest.json
- evidence/validate_publication_grade.py

## B. Quick repo publishing sequence

1. Open folder in VS Code.
2. Initialize repo if needed.
3. Stage all files except local environment files.
4. Commit with a clear message, for example:
   - initial public research package
5. Add remote and push.

## C. Re-run validation right before asking agent to draft

Run from repo root:
- /opt/homebrew/bin/python3 scripts/run_research_suite.py --backend simulator
- /opt/homebrew/bin/python3 scripts/analyze_results.py
- /opt/homebrew/bin/python3 scripts/run_stress_suite.py
- /opt/homebrew/bin/python3 -m unittest discover -s tests -v
- /opt/homebrew/bin/python3 scripts/validate_publication_grade.py
- /opt/homebrew/bin/python3 paper/tables/build_tables.py
- /opt/homebrew/bin/python3 paper/figures/generate_figures.py

Then copy latest results into evidence if needed:
- results/pilot_analysis.md -> evidence/pilot_analysis.md
- results/research_suite_summary.csv -> evidence/research_suite_summary.csv
- results/stress_suite_summary.json -> evidence/stress_suite_summary.json

## D. How to use the reviewing agent for paper drafting

1. Give the agent the super prompt in docs/reviewing_agent_super_prompt.md.
2. Ask it to draft section by section, not one-shot.
3. Require claim citations to exact files and exact values.
4. Reject any statement that has no artifact support.

## E. Section order to request from the agent

Use this exact order:
1. Intro
2. Method
3. Experimental Setup
4. Results
5. Ablations
6. Robustness
7. Limitations
8. Reproducibility
9. Abstract last

After each section:
- update paper/claim_registry.md
- verify each quantitative sentence against evidence files
- keep negative or mixed findings
- replace unsupported lines with TODO

## F. Human editing pass before final push

Do this yourself after agent output:
- remove overclaims
- shorten hype language
- keep only statistically supported conclusions
- preserve contradictory findings
- ensure values in paper text match artifact values exactly

## G. Clean-up step you requested

After you finish manual edits:
1. Delete handoff docs if you do not want them public:
   - docs/publish_and_agent_handoff_guide.md
   - docs/reviewing_agent_super_prompt.md
2. Re-run tests and validation script one final time.
3. Commit and push final.

## H. Suggested commit sequence

1. research package and evidence freeze
2. paper draft from reviewing agent
3. manual edits and claim cleanup
4. remove temporary guide files
5. final submission-ready commit
