# What Can an Uploader Recover?

Code and results for **"What Can an Uploader Recover? Closed-Loop Black-Box Pre-Compensation for Platform Video
Compression"** ([report/Report.pdf](report/Report.pdf)), an interim report on results from simulated platforms.

Video platforms re-encode every upload with a pipeline the uploader cannot see: the codec, the bit budget and the
ingest filtering depend on the upload's resolution, content and bitrate. We treat the platform as a black-box channel
`f` and optimise a pre-compensation `G`, applied before upload, so that the playback `Y = f(G(X))` stays close to the
source `X`. `G` is either seven interpretable filter parameters θ found by Bayesian optimisation, or a learned residual
network trained through a differentiable emulator of the platform and validated on the black box.

```
 source X ──► G(X; θ) ──► upload ──► [ platform black box ] ──► playback Y ──► metric(Y, X)
                ▲                                                                  │
                └──────────── θ update (BO / TPE / CMA-ES, or learned G) ◄────────┘
```

The optimised objective is `composite = VMAF NEG − 40·LPIPS − 2·CAMBI`. A gain counts only if three metrics that are
never optimised, SSIMULACRA2, DISTS and XPSNR, agree with it.

## Findings

- **Most of the gain is the known tier trick.** Uploading at 1440p selects a better codec and more bits. It is about
  80 % of the objective gain, and every independent metric confirms it. The simulator contains it by construction.
- **The filter gain beyond the tier is metric hacking.** Filters add 2 to 4 points of the objective, but SSIMULACRA2
  and XPSNR are lower than tier-only on every natural clip in all five seeds. Most of it is contrast, saturation and
  grain; optimising any single metric lowers at least one of the others.
- **A learned pre-compensation does not beat sharpening.** In a pre-registered test on 77 licensed clips in four
  content classes, the learned `G` loses to class-tuned sharpening on natural low-motion content: −3.5 SSIMULACRA2 and
  −0.011 DISTS on the confirmation clips, in all three seeds, while it raises the objective.
- **Why it loses: the emulator first, then the metric.** Anchoring `G`'s forward pass on the black box closes about
  80 % of the gap, so the emulator was exploited. The rest is specialisation to LPIPS, its own training loss. The
  learned route also costs 300 to 500 black-box calls.
- **A fixed recipe is enough.** Upload near-lossless at the higher tier and add a mild unsharp (5×5, 0.5) on natural
  low-motion content. This is the only setting that beats tier-only on all three judges, and tuning adds nothing over
  it. Uploading at the commonly recommended 16 Mbps instead costs more than sharpening gains.
- **The recipe depends on the platform's rate headroom.** It harms rate-starved clips on the AV1 platform (up to −25
  SSIMULACRA2), so each platform needs a validation; 8 to 10 well-chosen clips, about 20 uploads, decide it. A per-clip
  closed-loop feedback correction does not beat sharpening either.

The scope is two simulated platforms with invented ladders and three-second 720p clips. The real-platform validation
([protocol](docs/E15-protocol.md)) and the viewer study ([plan](docs/E17-plan.md)) are prepared but not run; see the
limitations section of the report.

## Repository layout

| Path | Contents |
|---|---|
| `src/vreg/` | The library and the `vreg` CLI: clips, content features and classes, simulated and command-driven platforms, the filter chain θ, metrics, search, rescoring, HTML report, online protocol, per-clip feedback |
| `src/vreg/surrogate/` | Residual U-Net emulator `E` and generator `G`, the training loop and the real-anchored estimator |
| `scripts/` | Experiment drivers (`run_*.sh`, `e*.py run`), table and figure scripts (`*_tables.py`, `e*.py tables`), `reproduce_tables.sh` |
| `tests/` | Unit tests on tiny clips (run in GitHub Actions without torch) |
| `docs/P0-plan.md`, `docs/P1-plan.md`, `docs/E*-plan.md` | Plans with hypotheses and decision rules, each committed before its run |
| `docs/p1/` | P1 clip manifest with licenses, features, frozen classes and splits, the decisions made before the confirmation run |
| `docs/E15-protocol.md`, `docs/e15_protocol.json` | The minimal real-platform validation (23 uploads per platform), not run yet |
| `docs/img/` | Figures written by the table scripts |
| `docs/related-work.md`, `docs/CREDITS.md` | Prior work and license notes; third-party test material and its terms |
| `PROGRESS.md` | Every result table with its commands, verdicts and the experiment backlog |
| `idea.md` | The project idea and how its direction changed |
| `report/Report.pdf`, `report/Report.tex` | The report and its source |
| `report/AI_Usage_Record.md` | Record of AI tool use |
| `data/`, `runs/` | Generated clips and experiment outputs (git-ignored) |

## Setup

```bash
scripts/setup_env.sh
```

```bash
uv run vreg doctor
```

The platforms need a system ffmpeg with libx264, libx265 and libsvtav1 (`apt install ffmpeg`). `setup_env.sh` adds
uv, the Python dependencies (CUDA torch for the learned components) and a static ffmpeg build with libvmaf, without
sudo. `vreg doctor` checks ffmpeg, libvmaf, the encoders and the GPU.
The experiments ran on one machine with a 6-core CPU and an 8 GB RTX 4060. The black-box search needs no GPU; the
learned `G`, LPIPS and DISTS do.

Test sequences are fetched from their hosts on first use (`uv run vreg clips all`, and
`uv run vreg clips all --manifest docs/p1/clips.csv` for the P1 set); they are not redistributed here.

## Reproducing the results

**Tables and figures from the cached run outputs** (no platform calls; needs the `runs/` directory of the experiments):

```bash
scripts/reproduce_tables.sh
```

It regenerates every table and figure and checks that the tables copied into `PROGRESS.md` still match.

**The experiments themselves**, each from its driver; every driver is resumable and logs each step:

```bash
scripts/run_experiments.sh
```

```bash
scripts/run_p0.sh
```

```bash
scripts/run_p1.sh e19 e20 e21 tables e22 tables
```

```bash
uv run pytest -q
```

E23 (`scripts/run_p1.sh e23`) needs `docs/p1/decisions.json`, which was written and committed after E22. New results
are written to `runs/` and are reused through the evaluation cache.

| Experiment | Script | Report |
|---|---|---|
| First demonstration: samplers, transfer, `ugc_av1`, learned `G` with and without trust region | `run_experiments.sh` | Sec. 4.1–4.2 |
| P0 E1–E5: seeds, independent metrics, frozen colour knobs, Goodhart matrix, native tier | `run_p0.sh`, `p0_tables.py` | Sec. 4.1–4.2, Tables 1, 9, Figs. 1–2 |
| P1 E19–E23: content classes, baselines, `G` loss, specialist vs global `G`, confirmation | `run_p1.sh`, `p1_tables.py`, `make_screen_clips.py` | Sec. 4.3, Tables 2, 8, 10, 11, Fig. 3 |
| E14: sharpening and full θ moved between platforms | `run_p1.sh e14 e14r`, `p1_tables.py` | Sec. 4.6, Table 13 |
| E7: real-anchored estimator for `G` | `run_e7.sh`, `e7_tables.py` | Sec. 4.4, Tables 3, 12, Fig. 4 |
| E9: `G` on top of the class A sharpening θ | `run_e9.sh`, `e9_tables.py` | Sec. 4.4, Tables 3, 12 |
| E11: creator recipes and upload bitrate | `e11.py` | Sec. 4.5, Table 4, Fig. 5 |
| E10: validation budget for a real platform | `run_night_e10_e12.sh`, `e10.py` | Sec. 4.7, Table 15, Fig. 6 |
| E12: passthrough below a bitrate cap | `run_night_e10_e12.sh`, `e12.py` | Sec. 4.8, Table 14 |
| E24: per-clip closed-loop luma feedback | `e24.py` | Sec. 4.9, Table 5 |
| E15/E16 real-platform validation (not run) | `vreg online` | Sec. 6 |
| E17 viewer study (not run) | `e17_prepare.py`, `e17_page.html`, `e17_analyze.py` | Sec. 6 |

## Reading the result files

- **Runs.** Each run has a directory in `runs/`: `strict_<sampler>` and `strict_<sampler>_s<n>` are the sampler seeds
  on `ugc_strict`, `strict_gp_noeq` and `strict_gp_native` the P0 ablations, `strict_gp_obj_<metric>` the Goodhart rows,
  `surrogate_*` the first learned `G`, `p1_sharp_<class>` the class-tuned sharpening θ, `p1_g_<loss>_s<n>`,
  `p1_specA_*` and `p1_specB_*` the P1 learned `G`s, `e7a_s<n>`, `e7b_s<n>` and `e9_s<n>` the follow-ups, and `e11/`,
  `e12/`, `e24/` the recipe, passthrough and feedback results.
- **Clip selectors.** `@A:train` means the class A training clips; classes are A to D and splits `train`, `dev`,
  `confirm`; `@natural:train` is the training clips of A and B, and `@*:*` every clip.
- **Signs.** Every gain is signed so that positive is better, also for LPIPS and DISTS, where lower raw values are
  better. "Tier-only" is the ×2 upload with no filter; "naive" is the ×1 upload.
- **Plans.** Comments that mention "the plan" refer to the plan file of that experiment in `docs/`, written before its
  run.

## Real platforms

`CommandPlatform` and `vreg online` run only the upload and download commands you give them. Use them only with your
own account and content, with private uploads, rate-limited, and within the platform's terms of service. Several test
sequences are licensed for research only and must never be uploaded; the protocol lists the ones that may be.

## License

- **Code** (`src/`, `scripts/`, `tests/`): [Apache License 2.0](LICENSE), see also [`NOTICE`](NOTICE).
- **Text and figures written for this project** (README, `PROGRESS.md`, `idea.md`, `docs/`, the charts in
  `docs/img/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **The report** (`report/Report.pdf`, `report/Report.tex`) is © 2026 Haoran Zhao, all rights reserved.
- **Third-party video material is not covered by any of these.** Test sequences, and frames or crops taken from them,
  keep their owners' terms; several are for research use only. See [`docs/CREDITS.md`](docs/CREDITS.md) and
  `docs/p1/clips.csv`.
