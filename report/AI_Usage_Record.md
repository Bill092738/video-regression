# Supplementary Material S1: Record of AI Tool Use

This document records how AI tools were used in this work. It supplements the AI statement and the Method section of
the report. All AI outputs were reviewed by the author, and the author takes full responsibility for the final content.

- **Report title:** What Can an Uploader Recover? Closed-Loop Black-Box Pre-Compensation for Platform Video Compression
  (interim report, results on simulated platforms)
- **Author:** Haoran Zhao
- **Record period:** 2026-10-12 to 2026-12-16
- **Last updated:** 2026-12-16

> **Draft note.** This record was drafted from the repository's commit history, plans and `PROGRESS.md`. Entries marked
> *[author to confirm]* cannot be checked from the repository and must be confirmed or completed by the author before
> the record is shared. Remove this note when that is done.

---

## 1. AI Tools Used

| ID | Tool | Model / Version | Developer | Access Method | Period of Use | Main Purpose |
|---|---|---|---|---|---|---|
| T1 | Claude Code | Claude Opus 5.5 (`claude-opus-5-5`) | Anthropic | Claude Code (CLI and cloud sessions) | 2026-10 to 2026-12 | Writing and changing code; writing experiment plans and progress notes; launching and monitoring experiment runs; drafting this report |
| T2 | Claude Code | Claude Fable 5.2 (`claude-fable-5-2`) | Anthropic | Claude Code | 2026-11 | One commit: the E24 plan and code (`15784ba`) |

*[author to confirm]* Add any other AI tools that were used (for example code completion in an editor, or a chat
assistant for reading papers), with their purpose, in the same form.

Key settings:

- T1, T2: commits made with Claude Code carry a `Co-Authored-By: Claude …` line. All 55 non-merge commits of the
  repository up to 2026-11-12 carry such a line (53 name Claude Opus 5.5, 1 names Claude Fable 5.2, 1 names Claude
  without a version).
- *[author to confirm]* Reasoning effort and permission settings during the automated experiment runs.

---

## 2. AI Use in the Research Pipeline (per experiment)

Experiment runs were started through the resumable driver scripts in `scripts/`, which log every step with a timestamp.
The run outputs and logs are kept in `runs/`, which is not part of the public repository (see Section 6). Below, each
run is identified by its driver and stage. *[author to confirm]* which runs T1 launched and monitored, and add the log
file names.

The results of all experiment and analysis runs listed below were checked by the author (see Section 2.5)
*[author to confirm]*.

### 2.1 Experiment runs

AI role: T1 wrote the drivers and the plans, and launched and monitored the runs *[author to confirm]*. All runs use
the simulated platforms; nothing was uploaded to a real platform.

| Run (driver, stage) | Experiment | Platform | Date (from commits) | Notes |
|---|---|---|---|---|
| `scripts/run_experiments.sh` | First demonstration: sampler comparison, transfer, `ugc_av1`, learned `G` with and without trust region | `ugc_strict`, `ugc_av1` | 2026-10-12 | |
| `scripts/run_p0.sh e2 e3 e5 e4 e1` | P0: independent metrics, frozen `eq` knobs, native tier, Goodhart matrix, seeds | `ugc_strict` | 2026-10-13 | Plan `docs/P0-plan.md` |
| `scripts/run_p1.sh e19` | P1 E19: clip set, features, classes, splits (frozen before training) | – | 2026-10-13 | `docs/p1/` committed before E20 |
| `scripts/run_p1.sh e20 e21 e22` | P1 E20–E22: baselines, `G` loss selection, specialist vs global `G` | `ugc_strict` | 2026-10-13 | Plan `docs/P1-plan.md` |
| `scripts/run_p1.sh e23` | P1 E23: confirmation split, evaluated once | `ugc_strict` | 2026-10-14 | After `docs/p1/decisions.json` was committed |
| `scripts/run_p1.sh e14` | E14 addendum: P1 recipe on `ugc_av1` | `ugc_av1` | 2026-10-14 | Exploratory |
| `scripts/run_e7.sh` | E7: real-anchored estimator for `G` | `ugc_strict` | 2026-10-14 | Plan `docs/E7-plan.md` |
| `scripts/run_e9.sh` (incl. `run_p1.sh e14r`) | E9: `G` on top of the class A θ; rest of E14 | `ugc_strict`, `ugc_av1` | 2026-10-14 to 2026-10-15 | Plan `docs/E9-plan.md` |
| `scripts/e11.py run` | E11: creator recipes, upload bitrate | `ugc_strict` | 2026-10-15 | Plan `docs/E11-plan.md` |
| `scripts/run_night_e10_e12.sh` | E10 validation budget; E12 passthrough rule | `ugc_av1`, `ugc_passthrough` | 2026-10-15 | Plans `docs/E10-plan.md`, `docs/E12-plan.md` |
| `scripts/e24.py run` (steps 1–3) | E24: per-clip closed-loop feedback | `ugc_strict` | 2026-11-12 | Plan `docs/E24-plan.md`; logs `runs/p1_logs/run_e24_step{1,2,3}.log` |

### 2.2 Failed or discarded runs

*[author to confirm]* List any run that was stopped, failed or discarded, and what happened. The repository records
two corrections that did not require a re-run, both in `PROGRESS.md` §7: the E21 choice was recomputed once from all
seeds and then fixed to seed 0 as defined in the plan, and the gate check first counted class C (no confirmation
clips) as worse than tier-only before the script marked it "not tested". The confirmation split was not re-run.

### 2.3 Analysis runs

AI role: T1 wrote the analysis scripts and ran them on the experiment outputs *[author to confirm]*.

| Script | Content | Based on |
|---|---|---|
| `scripts/p0_tables.py` | P0 tables and the Goodhart matrix figure | P0 runs |
| `scripts/p1_tables.py` | P1 tables, bootstrap intervals and decision rules | P1 runs, E14 |
| `scripts/e7_tables.py` | E7 tables and figure | E7 runs |
| `scripts/e9_tables.py` | E9 tables and figure | E9 runs |
| `scripts/e11.py tables` | E11 tables and figure | E11 runs |
| `scripts/e10.py` | E10 subset analysis and figure | E11 and E10 runs |
| `scripts/e12.py tables` | E12 tables and figure | E12 runs |
| `scripts/e24.py tables` | E24 tables | E24 runs |
| `scripts/reproduce_tables.sh`, `scripts/check_progress_tables.py` | Regenerates every table and checks it against `PROGRESS.md` | all of the above |

### 2.4 Job queue records

The overnight chains are `scripts/run_night_e10_e12.sh` (E10, then E12) and `scripts/run_e9.sh` (E9, then the rest of
E14). *[author to confirm]* whether T1 scheduled them.

### 2.5 Human oversight of the pipeline

Every experiment had a written plan with its hypotheses and decision rules, committed before the run
(`docs/P0-plan.md` to `docs/E24-plan.md`, and `docs/p1/` for the frozen classes, splits and pre-E23 decisions). The
results were written to `runs/` and summarised in `PROGRESS.md` together with the commands that produced them.
*[author to confirm]* that the author checked these results by hand and made all decisions to stop, pause or re-run
experiments.

| Result | Experiment |
|---|---|
| `PROGRESS.md` §6, `docs/img/p0/` | P0 (E1–E5) |
| `PROGRESS.md` §7, `docs/p1/`, `docs/img/p1/` | P1 (E19–E23) |
| `PROGRESS.md` §8, §8b | E14 |
| `PROGRESS.md` §9, `docs/img/e7/` | E7 |
| `PROGRESS.md` §10, `docs/img/e9/` | E9 |
| `PROGRESS.md` §11, `docs/img/e11/` | E11 |
| `PROGRESS.md` §12, `docs/img/e10/` | E10 |
| `PROGRESS.md` §13, `docs/img/e12/` | E12 |
| `PROGRESS.md` §14 | E24 |

---

## 3. AI Assistance in Writing Experiment Code

All code produced or changed with AI was reviewed by the author before it was used in an experiment
*[author to confirm]*.

| Code module / file | Tool | Type of assistance |
|---|---|---|
| `src/vreg/*.py` (pipeline, platforms, metrics, search, report, CLI) | T1 | Code written and changed through Claude Code |
| `src/vreg/surrogate/` (emulator, generator, training loop) | T1 | Code written and changed through Claude Code |
| `src/vreg/feedback.py`, `scripts/e24.py` | T2, T1 | Written with T2; tables and documentation with T1 |
| `scripts/` (drivers and analysis) | T1 | Code written and changed through Claude Code |
| `tests/`, `.github/workflows/ci.yml` | T1 | Code written and changed through Claude Code |

---

## 4. AI Use in Writing Across Files

| Stage | File | Where shared | Tool | Type of use |
|---|---|---|---|---|
| Idea and direction | `idea.md` | Public repository | T1 | Drafting and revision |
| Prior-work survey | `docs/related-work.md` | Public repository | T1 | Drafting from web searches; *[author to confirm]* that statements were checked against the sources |
| Experiment plans | `docs/P0-plan.md`, `docs/P1-plan.md`, `docs/E*-plan.md`, `docs/E15-protocol.md` | Public repository | T1, T2 | Drafting |
| Progress notes | `PROGRESS.md`, `README.md` | Public repository | T1 | Drafting from the run outputs |
| Interim report | `report/Report.tex`, `report/Report.pdf` | Public repository | T1 | Drafted from `PROGRESS.md` and the plans; no new results |
| This record | `report/AI_Usage_Record.md` | Public repository | T1 | Drafted from the commit history |

Not used for: generating data other than through the experiment code, or creating references that were not found in
the prior-work survey. *[author to confirm]*

---

## 5. Other Uses

*[author to confirm]* Record any other use, for example summaries of papers or preparation of meetings.

---

## 6. Logs and Availability

- **Code repository:** https://github.com/Bill092738/video-regression. The repository contains the code, the plans,
  the progress notes, the figures, the report, and the scripts to reproduce the tables.
- **Experiment outputs and logs:** `runs/` is not included in the public repository. *[author to confirm]* whether it
  is available on request.
- **Data privacy:** The experiments use only licensed test sequences and the repository's own files; nothing was
  uploaded to a real platform. *[author to confirm]* that no personal or confidential data was sent to third-party AI
  services.
