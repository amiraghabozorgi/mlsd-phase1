# Mini-CTR

**Amir Mohammad Aghabozorgi** · Student ID `401100047`

## How to run

Everything runs in Docker. The host needs Docker with Compose v2, GNU make and git (Linux, macOS, or Windows
through WSL2, with the repository inside the WSL file system). Nothing else is installed on the host. On a full
day, the pipeline container needs about 4 GB of memory and MLflow about 0.5 GB, so give Docker at least 6 GB (Docker
Desktop: Settings > Resources; WSL2: `memory=` in `%UserProfile%\.wslconfig`).

```bash
make download    # the site slice of drop 1 into drops/, one YYYYMMDD.csv.gz per day
make train
```

If the four daily files are already available, run `make train RAW_DIR=/path/to/drops`. After training,
`metrics/p1.json` reports the day-4 NCE, and `models:/ctr-401100047@champion` resolves to the registered
baseline. Use `make test` to run the public tests.

`make download` writes the slice set in `params.yaml` (`site` in Phase 1). It downloads Avazu once
(1.3 GB, about 7 minutes at 3 MB/s, resumed if interrupted) into `.cache/`, then writes the days, which takes a
few more minutes. If Hugging Face is blocked, download from its mirror:

```bash
export AVAZU_URL=https://hf-mirror.com/datasets/reczoo/Avazu_x4/resolve/a436154d73738b1ea35acf3d1cc56f72997266d9/Avazu_x4.zip
make download
```

To keep the drops elsewhere, set `RAW_DIR` for both commands. When Phase 2 opens, `make download DROP=2` adds days
5-7 to the same folder. Delete `.cache/` once you have both drops.

### Drop 1 day split

The default `site` slice contains 10,700,770 impressions across the four files below.

| Day | File | Impressions | Used for |
|---|---|---:|---|
| 1 | `20141021.csv.gz` | 2,590,484 | Historical counts |
| 2 | `20141022.csv.gz` | 3,227,169 | Build day-2 stats from day 1 and use day 2 as later history |
| 3 | `20141023.csv.gz` | 2,644,413 | Tune `k` and `alpha` using history from days 1–2 |
| 4 | `20141024.csv.gz` | 2,238,704 | Final evaluation using history from days 1–3 |

### Make targets

| Target | What it does |
|---|---|
| `make download` | writes the slice of drop `DROP` (1 by default) to `RAW_DIR` (`drops/` by default) |
| `make data` | ingests and validates every day in `RAW_DIR` (`dvc repro ingest`, `RAW_DIR` mounted at `data/raw`) |
| `make train` | `make data`, starts MLflow, `dvc repro`, then `src/train/register.py`, which moves `champion` |
| `make test` | the public tests, on synthetic data (no `RAW_DIR` needed) |
| `make synth` | writes a small synthetic drop of the slice to `synth-raw/` (see below the table) |
| `make shell` | a shell in the pipeline container; `RAW_DIR` is not mounted there, so run stages with `make` |
| `make lock` | re-pins `requirements.txt` after you add a package to `requirements.in` |
| `make push` | `dvc push` to a local remote, `../mini-ctr-dvc-remote` by default (`DVC_REMOTE=...`) |
| `make mlflow` | starts MLflow alone, for the UI |
| `make down` | stops MLflow |
| `make serve`, `make bench` | added in Phase 2 |

`RAW_DIR=synth-raw make train` tries the whole pipeline without the real data, but it rewrites `dvc.lock`,
`metrics/p1.json` and the `champion` alias: run `make train` on your real drops again before you commit.

The MLflow UI is at <http://localhost:5000> while MLflow runs. If port 5000 is taken (macOS uses it for AirPlay),
set another one, such as `export MLFLOW_PORT=5050`.

## Phase 1 results

The day-3 grid search selected `k = 3` and `alpha = 10`. The baseline achieved an NCE of
`0.9293911298270519` on all 2,238,704 day-4 impressions. `metrics/p1.json` records that value under
`baseline_nce_day4`.

After `make train`, open `ctr-401100047` in MLflow and check the version with the `champion` alias.
Its source run in the `mini-ctr` experiment records `k`, `alpha`, `publisher_col`, and the two daily NCE scores.
The `git_commit` tag identifies the source commit. The `data_hash` tag matches the hash of `data/clean`
under the `ingest` stage in `dvc.lock`.

## Design

**Prediction and consumer.** For each mobile-web ad impression, the model estimates the probability of a click
using the publisher and device model available at impression time. The ad server uses the probability to rank
and price ads. A well-calibrated probability of 3% corresponds to about three clicks per 100 comparable impressions.

**Evaluation metric.** Normalized cross-entropy divides the model's log loss by the log loss of predicting the
evaluation day's observed CTR for every row. An NCE of 1 ties that constant predictor. Lower values are better.
Log loss rewards probabilities that agree with the observed outcomes and strongly penalizes confident errors.
AUC measures ranking and gives the same score after any strictly increasing transformation of the predictions.
Accuracy depends on a threshold and can favor predicting no clicks when clicks are infrequent.

**Historical CTR and leakage.** Each `stats/day=d` partition contains integer impression and click counts for
the global key, publisher, device model and hour of day. It reads only clean partitions dated strictly before
`d`. Days 2, 3 and 4 therefore use history from days 1, 1–2 and 1–3, respectively. The shared feature function
looks up counts from the matching partition and smooths each rate toward that partition's global CTR. The model
uses the publisher rate if its count reaches `k`, then the device rate if its count reaches `k`, then the global
CTR. Missing and unseen keys have zero historical impressions. Grid search for `k` and `alpha` uses day 3.
Day-4 clicks enter only the final NCE, and the feature function receives impression fields without `click`.

---

## Setup

Clone the course repository and add the course starter as `upstream` to receive future phase releases.

```bash
git clone https://github.com/amiraghabozorgi/mlsd-phase1.git
cd mlsd-phase1
git remote add upstream https://github.com/AlisaLC/mlsd-phase1.git
make test
```

`make test` builds the `mini-ctr-pipeline:local` image on the first run. Subsequent runs reuse it until
`requirements.txt`, `docker/pipeline.Dockerfile`, or `BASE_IMAGE` changes. Use the mirror settings below if
the image build cannot reach its package sources.

When the course releases the Phase 2 starter, run `git pull --no-rebase upstream master` on your Phase 2
working branch. Review merge conflicts in shared files such as the Makefile and Compose configuration.

If Docker Hub, Debian or PyPI is blocked or slow on your network, configure a registry mirror for Docker
(`registry-mirrors` in `/etc/docker/daemon.json` on Linux, Settings > Docker Engine in Docker Desktop), and export
the mirrors in your shell profile, so that every build uses them, including the automatic rebuild after
`requirements.txt` changes:

```bash
export APT_MIRROR=https://repo.hmirror.ir/debian PIP_INDEX_URL=https://repo.hmirror.ir/python/simple/
export BASE_IMAGE=docker.arvancloud.ir/python:3.11.18-slim
```

These worked from Iran in November 2026; any Debian and PyPI mirror, and any registry with the same Python image,
does.

`APT_MIRROR` replaces Debian's sources with the mirror's main and updates suites, and needs a Debian base image.
Set `BASE_IMAGE` only to pull the same Python image from another registry: the service in Phase 2 runs Python
3.11 and must load your models. Changing a mirror does not rebuild an image that is up to date.

## What you write

The table maps the implementation to the grading areas. Most public tests build a synthetic drop through ingest
and stats before they exercise the other modules.

| Where | What | Graded in |
|---|---|---|
| `src/ingest/schema.py` `check_day` | `hour` is a valid YYMMDDHH on the file's day | Ingestion and validation |
| `src/ingest/run.py` `add_time_columns` | `day` and `hour_of_day` from `hour` | Ingestion and validation |
| `src/stats/build.py` `compute_stats` | the CTR-stats table for one day, from earlier days | Stats table |
| `src/features/build.py` `build_features` | the feature module | Registered baseline, Reproducibility |
| `src/train/baseline.py` `BaselineModel.predict`, `tune` | the baseline | Registered baseline, Reproducibility |
| `src/train/register.py` `read_git_commit`, `read_data_hash` | the lineage of every run | Registered baseline |
| `README.md` | the Design section above | Design section |

Column presence and types, `click` in {0, 1} and non-null fields are already checked by `src/ingest/schema.py`.
The feature tests use `{"publisher_col": ..., "alpha": ...}` as feature parameters, so they run before `tune` is
written.

You may change any given file outside `ta_kit` as long as the commands above and the handout's contracts still
hold. To add a package, add it to `requirements.in`, run `make lock` and commit both files; the next target
rebuilds the image.

## How the pieces fit

```
RAW_DIR ──(mounted at data/raw)──> ingest ──> data/clean/day=*/ ──> stats ──> stats/day=*/
                                                    └──────────────┬─────────────┘
                                                                baseline ──> models/baseline/, metrics/p1.json
                                       make train, after dvc repro: register.py ──> MLflow: ctr-<student_id>@champion
```

- The DVC stages are in `dvc.yaml`; the parameters they read are in `params.yaml`, so changing a parameter reruns
  only the stages that use it.
- Registration is not a DVC stage: `make train` runs `src/train/register.py` after `dvc repro` every time, so each
  run adds new model versions; the service follows the `champion` alias.
- A model directory under `models/` is an MLflow pyfunc model plus `feature_params.json` (the parameters
  `build_features` needs) and `train_info.json` (the parameters and metrics `register.py` logs). Use
  `src/train/model.py` to save one.
- `ta_kit` is the TAs' code: `nce`, the drop reader and downloader, and the synthetic data. Do not change it;
  grading uses ours.
- MLflow keeps its database in `mlflow.db` and its artifacts in `mlartifacts/`, served through the MLflow server,
  so other containers can load models from `models:/ctr-<student_id>@champion`.
- Commit `dvc.lock` and `metrics/p1.json` after `make train` on your real drops, not on `synth-raw`.

## Phase 1 delivery checks

The course grades the `p1` tag in the private repository. The candidate must contain the pipeline,
`dvc.lock`, `metrics/p1.json`, and the `Design` section above. The
[report PDF](reports/phase1_report.pdf) and [LaTeX source](reports/phase1_report.tex) give the full results.

### Before publishing the tag

Push the candidate commit to `master` and run the commands below from the original checkout.
The fresh clone starts without a DVC cache or MLflow database. Use the four real Drop 1 `site` files.

```bash
make down
git clone https://github.com/amiraghabozorgi/mlsd-phase1.git ../mlsd-phase1-delivery-check
cd ../mlsd-phase1-delivery-check
git checkout --detach origin/master
git rev-parse HEAD
make image
make test
time make train RAW_DIR=/absolute/path/to/drops
git show HEAD:metrics/p1.json
cat metrics/p1.json
```

- The grading limit for `make train` is 15 minutes after the separate image build.
- Check that the run scores all 2,238,704 day-4 impressions. Its NCE must be below 1 and within
  `1e-4` of the committed value. Grading also compares it with the course reference score.
- Check that the statistics for days 2, 3 and 4 count only their earlier raw days.
  Resolve `models:/ctr-401100047@champion` in MLflow and score it on day 4.
  The run's `git_commit` must identify the checked commit. Its `data_hash` must match the MD5 directory
  hash of `data/clean` in `dvc.lock`.
- Test the wrong-date `hour` case and the wrong-type case with `make data` in separate clean checkouts.
  Each must fail within five minutes, name the file and column, and leave no partial clean output.

Run `make down` after examining the run. Push `p1` at the reviewed commit by the course deadline,
then repeat the clean-checkout training run with `git clone --branch p1`.
