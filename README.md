# Final 4: research and manuscript guide

This is the latest working project in the RA folder. This guide was added on 7 November 2026; existing scientific files and manuscript contents were not rewritten during cleanup.

## Manuscripts and evidence

- [Working Draft Reviewed](<The Value of Regime Information - Working Draft Reviewed.docx>): reviewed manuscript.
- [Working Draft Revised](<The Value of Regime Information - Working Draft Revised.docx>): preceding revised manuscript.
- [Working Draft](<The Value of Regime Information - Working Draft.docx>): earlier draft retained for comparison.
- [Current specification sections](<Revised Introduction Literature Review and Methodology - Current Specification.docx>): revised introduction, literature, and methods sections.
- [Complete results for writing, 30 October](outputs/writing_results_handoff_20261030/COMPLETE_RESULTS_FOR_WRITING_CHAT_20261030.md): combined results for the 60 SAC, 20 PPO, and 20 TD3 jobs, with the accompanying evidence archive, source identities, figures, and data inventory in the same folder.

The combined 30 October report is newer than the 28/29 October handoff and state files. Read earlier notes with their dates in mind, particularly descriptions of the appendix as pending.

## Implementation and data

| Location | Contents |
|---|---|
| experiments/final_study_20261028 | Final-study preparation, training/storage, evaluation, inference, and reporting code |
| experiments/final_pre_campaign_20261027 | Pre-campaign work and implementations inherited by the final study |
| experiments/diagnostic_rescue_20261029 | Subsequent diagnostic and appendix work |
| experiments/targeted_bx_retrain_20261030 | Bounded follow-up work, retained separately from main evidence |
| outputs/writing_results_handoff_20261030 | Consolidated evidence for manuscript writing |
| outputs/final_study_20261028 | Main final-study artifacts and result records |
| outputs/final_pre_campaign_20261027 | Development, final HMM, sources, and other inherited dependencies |
| artifacts, data | Frozen materialized inputs and raw source files |
| config, src, scripts | Shared and earlier pipeline configurations, implementations, and entry points |
| revision_roadmap | Scientific decisions, work orders, reviews, literature, and handoffs |
| .tmp_paper_inspect | Manuscript-building scripts, intermediate manuscript revisions, audits, figures, and retained renders |

The name `.tmp_paper_inspect` is misleading: it contains unique source material needed by manuscript-building scripts. It was retained because those scripts refer to its current path. Some first-pass page-preview images were removed, while PDFs, later renders, figures, review records, source text, and scripts were kept.

Several older modules and data manifests describe a different portfolio study. Use the selected experiment's own recorded dependencies; do not substitute a similarly named input from a different generation. Historical environment specifications remain in `../Final 3/requirements.txt` and `../Final 3/environment.yml`; campaign folders retain their own runtime evidence.

## Shared historical output folders

Final 4 contains the retained copies of sixteen identical output directories previously duplicated in Final 3 and Final 2. Their old directory names now point here through Windows junctions. The files are shared, so copy a folder before altering a historical run. Sources, live input datasets, and differing historical outputs remain independent.

See [the project cleanup report](../.maintenance/cleanup-2026-11-07/CLEANUP_REPORT.md) for the exact directory list, deletions, verification, and remaining limitations.
