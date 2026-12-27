# Track Atlas

**Audio feature clusters across held-out artists**

Explore a track map, isolate clusters and switch between pairs of audio features and a two-component projection. Inspect whether a cluster persists across initializations and whether neighboring groups are clearly separated.

[Mobile view](docs/mobile.png) · [Methods and data](docs/methods.md) · [Architecture](ARCHITECTURE.md) · [Service contract](CONTEXT.md)

![Track Atlas dashboard showing track clusters for the default scenario](docs/desktop.png)

## What the default run shows

Two seeds produce similar partitions, while the modest silhouette score indicates overlapping groups. The clusters describe feature geometry. Genre is a separate catalog annotation.

| Measure | Result |
| --- | ---: |
| Silhouette (held-out sample) | 0.1649 |
| Seed stability (ARI) | 0.9907 ARI |
| Largest cluster share | 42.04% |
| Held-out tracks analysed | 5,255 tracks |

`genre=all` · `cluster_count=4` · `x_feature=danceability` · `y_feature=energy`

These values come from the checked-in scenario. Run `uv run --locked python verify_analysis.py` to compare the engine with the service and both downloads.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and Node.js 24 with npm. From a new checkout run the following commands. The dependency lockfiles and included analytical artifacts support a first run without data credentials or retraining.

```sh
git clone https://github.com/sashwattrital01-lgtm/track-atlas.git
cd track-atlas
uv sync --locked --python 3.11
npm --prefix web ci
npm --prefix web run build
uv run --locked uvicorn service:app --host 127.0.0.1 --port 8000
```

On Windows, `.\run.ps1 -Port 8000 -RebuildWeb` handles installation, build and launch from the repository root. Open [the dashboard](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs). Use a different port when running several projects.

### Docker

```sh
docker build -t track-atlas .
docker run --rm -p 127.0.0.1:8000:8000 track-atlas
```

## Method and scope

Standardize numeric features on training artists and minimize within-cluster squared distance with k-means. For a point with mean own-cluster distance a and nearest other-cluster distance b, silhouette is (b − a) / max(a, b). The split groups primary artists. The map and silhouette use bounded samples. No recordings, lyrics or cover art are included.

**Data** · [Maharshi Pandya, Spotify Tracks Dataset on Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

[Methods and provenance](docs/methods.md) describe the inputs, split, model assumptions, validation and limitations. To rebuild the evidence, read the source requirements first and then run `uv run --locked python -m engine.build`. A refresh may require network access and can change the reported results. Keep source licenses and attribution with any derivatives.

The track map is a sampled projection. Genre summaries in the chart use the full test partition, while cluster summaries use the bounded artist holdout sample.
## How the pieces connect

```mermaid
flowchart LR
    A["Spotify · Numeric features"] --> B["Validate and prepare"]
    B --> C["Track clusters"]
    C --> D["Evaluation and evidence"]
    D --> E["FastAPI"]
    E --> F["React dashboard"]
    E --> G["CSV and PDF"]
    F -->|Scenario inputs| E
```

The client reads controls from `GET /api/v1/catalog`. Each `GET /api/v1/analyze` response includes the selected parameters, metrics, chart, evidence, supporting fields and a run ID. The dashboard URL preserves the scenario. `GET /api/v1/report.csv` and `GET /api/v1/report.pdf` accept the same query and return `X-Run-ID`. Use Evidence for sortable records and Method for provenance. The [web source](web/src) and [engine](engine) are independent of any other portfolio repository.

## Verification

The local release passed **42 Python tests** and **5 browser tests**. Stop the running dashboard before the browser suite so Playwright can start its own service.

```sh
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python verify_analysis.py
cd web
npm ci
npm run build
npx playwright install chromium
npm test
```

The [workflow](.github/workflows/verify.yml) also builds the production container and checks the dashboard, health endpoint and analysis response. To refresh the desktop and phone screenshots, set `CAPTURE=1` before `npm test`. This repository provides a local demonstration. Add a hosted demo link here after deploying and verifying the service. Keep the demonstration on a trusted network until access controls and resource limits are configured.
