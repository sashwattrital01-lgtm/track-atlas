# Track Atlas

## Decision and scope

Music pattern analysis. Use ONLY numerical attributes and catalog metadata (no audio, lyrics, playback or music downloads). Public track attributes https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset via Kaggle download ZIP. Use numeric features e.g. acousticness, danceability, energy, valence, tempo to find clusters and cross-genre similarities. Deduplicate track IDs, avoid popularity as input. Fit scaling, PCA and k-means on train, artist-disjoint test or equivalent, silhouette, cluster sizes and seed stability vs a random baseline. Controls pick genre, feature/pair and cluster count or cluster. Return measured 2D point cloud with real labels in extra.points=[{x,y,group,label},...] capped 1500, comparative profiles as series and rows. Attribute dataset, distribute derived numeric aggregates only.

## Engineering contract

The specialist owns the entire functional analytical core. Work exclusively inside this repository on the assigned feature branch. The lead owns all web UI, shared service integration, verification and publishing. Use no other repository for edits. Read this file and ARCHITECTURE.md, check git status, log your handoff here. Exclude credentials, bulk data, private rows, caches and environments. Do not publish or delegate. Run the work and commit only relevant files.

Use Python 3.11 with uv, a root package `engine/` with `__init__.py` exporting `catalog()` and `analyze(params)`, `python -m engine.build` for repeatable data and analysis, `tests/` for pytest. Supply pyproject.toml and uv.lock. Include fastapi, uvicorn, reportlab, httpx, pytest and ruff as dependencies along with what you use. No project installation required. The application must work from its own checkout offline with permitted compact derived results. Cache large raw data in ignored data/raw/. Public ingestion must use timeouts, retry, validation and recovery. Include reproducible scripted EDA, baseline and held-out metrics, trained artifact or deterministic backtest with provenance. Provide docs/methods.md with exact math, data URL, licensing, rebuild instructions and limitations. Test data integrity, timing/leakage, metrics, parameters and deterministic outcomes. No mock, placeholder or hardcoded outputs. Explicit simulations are allowed where specified.

### Interface to the common service

Return plain JSON-safe Python dicts, lists and scalars. Finite numbers only. All listed keys required unless marked optional. Endpoint code is provided separately, so do not edit service.py. If the brief requires extra functionality export `custom_routes(app)` from engine to attach dedicated FastAPI routes. Document and test those endpoints.

- `catalog()` returns `{title, description, source, source_url, snapshot, methods, controls}`. All are strings except methods (list of explanatory strings) and controls (list). Include data time span and source type. Use absolute public source URL.
- Each control is `{key,label,type,default}`. Type `select` adds `options:[{value,label}]` with string values and string default. Type `range` adds numeric `min,max,step` and numeric default, optional string unit. Type `date` adds ISO min,max and default. For date ranges use start and end. Set useful meaningful defaults. Use 3–6 controls. At least one control must change a decision or measured outcome.
- `analyze(params)` receives a dict of normalized values in catalog types, merges any missing defaults itself, and raises ValueError for invalid combinations. Return `{metrics,chart,rows,note,extra}`. Include a useful reason for supported empty results. Provide sensible limits on work and payload. No network or training per request.
- `metrics` is a list of exactly four `{label,value,unit,detail}`. Value is numeric or null for undefined. Unit and detail are strings. Include a meaningful comparison vs baseline or prior period in detail where applicable. Percent values use 0–100 scale.
- `chart` is `{title,unit,a,b,points}`. a and b are short names of TWO directly comparable numeric series in the same units, e.g. measured vs predicted. points is a list of `{x,a,b}` with x being a date, category or label string and a,b finite numbers or null. Optional lo,hi for bands. Aim for 12–500 points. Preserve peaks and correct aggregation. Never invent observations to fill gaps.
- `rows` is a list of flat dicts with consistent human-readable keys, primitives only, e.g. event, score, action and actual outcome. Expose meaningful evidence, not KPI copies. Name exclusions and units in `note`, a short plain text string. `extra` is a dict for project-specific structured data, possibly empty. No HTML.
- Common service will provide GET /healthz, /api/v1/catalog, /api/v1/analyze and /api/v1/report.csv or report.pdf with query controls. It binds evidence, charts, reports and the UI to the same inputs.

### Handoff

Append exact modules and schemas, data dates, refresh commands, actual metrics, test counts, limitations and any extra API contract. Run uv sync --python 3.11, uv run --locked pytest -q, uv run --locked ruff check . and uv run --locked ruff format --check . before returning. Commit and record the commit in .ai/STATE.md. The lead will make the final handoff after integration.

## Module log

The design is approved. The analytical branch owns the next entry.

### Specialist handoff — 2026-12-27 (feat/analytics, Python backend)

**Modules**
- `engine/__init__.py` — exports `catalog()` and `analyze(params)` only. No `custom_routes`, no `service.py`, no web code.
- `engine/ingest.py` — Kaggle ZIP download (optional `KAGGLE_USERNAME`/`KAGGLE_KEY` env auth) with httpx timeouts + 3 retries, fallback to the identical public Hugging Face mirror file (`maharshipandya/spotify-tracks-dataset/dataset.csv`), validate-before-replace cache in ignored `data/raw/`; CSV validation (required columns, track_id dedup, metadata/feature range checks with drop counts); deterministic artist-disjoint split `SHA256(primary artist) mod 100 < 20` (test).
- `engine/train.py` — train-only `StandardScaler` + PCA(2) + KMeans for k=2..8 (seed 0 main, seed 42 for ARI stability, seed 123 random-label baseline); full-test genre profiles/means; EDA aggregates; deterministic held-out sample (≤48/genre, 5,255 tracks) with per-k assignments and PCA scores, written to committed `engine/artifact.json` (1.25 MB, aggregates + compact numeric sample only; raw CSV never committed).
- `engine/core.py` — `catalog()` / `analyze()` over the artifact; no network or training per request; silhouette recomputed on ≤800 filtered sample tracks in scaled space.
- `engine/build.py` — `python -m engine.build [--force-download]`: ingest → validate → split → fit → evaluate → artifact. Rebuild verified byte-identical (artifact SHA-256 `d64752eb…`).
- `docs/methods.md` — exact math, URLs, licence, rebuild commands, limitations, measured table.
- `pyproject.toml` + `uv.lock` — Python ≥3.11,<3.14; runtime fastapi/uvicorn/reportlab/httpx + numpy/pandas/scikit-learn; dev pytest/ruff.
- `tests/` — 29 tests (catalog schema, analyze schema/determinism/controls/invalid params, artifact integrity incl. artist overlap 0 and cluster-size sums, synthetic-CSV ingest validation).

**Schemas (verified by execution)**
- `catalog()` → `{title, description, source, source_url, snapshot, methods[5], controls[4]}`; controls: `genre` select (default `all`, 114 options incl. all), `cluster_count` range 2–8 default 4, `x_feature` select default `danceability`, `y_feature` select default `energy` (9 feature options each). `ValueError` on unknown genre/feature, `x_feature == y_feature`, or non-integer/out-of-range k.
- `analyze(params)` → `{metrics[4]{label,value,unit,detail}, chart{title,unit,a,b,points[30]{x,a,b}}, rows[cluster profiles], note, extra}`. `extra.points` = measured held-out points `[{x,y,group,label}]` capped 1500 (x/y are the selected features' raw values, group `C<n>` for chosen k, label `artists — track (genre)`); `extra.pca_points` same tracks in PCA space; `extra.centroids_pca`; `extra.model{k, features, pca_explained_variance_ratio, silhouette_test_full, silhouette_random_baseline_full, seed_stability_ari, cluster_sizes_test, inertia_train_mean}`; `extra.genre_filter/x_feature/y_feature/sample_tracks`. Chart = per-genre full-test mean of x_feature (a) vs overall test mean (b), 30 genres. All numbers finite; deterministic across calls.

**Data & actual metrics**
- Kaggle snapshot v1 published 2022-10-22; CSV 20,118,244 bytes, payload SHA-256 `b202fa49909b…` (Kaggle endpoint needs credentials, returned 404 unauthenticated, so the identical mirror file was fetched; `fetch_origin` in artifact records this). 114,000 raw rows → 24,259 duplicate track_ids dropped, 243 invalid dropped → 89,498 tracks, 113 genres. Train 72,370 tracks / 14,167 primary artists; artist-disjoint test 17,128 / 3,451 (overlap 0). PCA variance: PC1 0.324, PC2 0.158.
- Held-out silhouette (full test subsample n=3,000) vs random baseline; seed ARI: k2 0.2444 vs 0.0007 (0.9982); k3 0.1597 vs -0.0105 (0.9904); k4 0.1648 vs -0.0128 (0.9907); k5 0.1580 vs -0.0283 (0.9959); k6 0.1789 vs -0.0138 (1.0000); k7 0.1899 vs -0.0392 (0.9997); k8 0.1698 vs -0.0247 (0.9794). Default analyze({}) sample silhouette 0.1649, largest cluster share 42.04%.

**Commands & checks (all run)**
- `uv sync --python 3.11`; `uv run --locked python -m engine.build`; `uv run --locked pytest -q` → 29 passed; `uv run --locked ruff check .` → clean; `uv run --locked ruff format --check .` → clean. Exact `catalog()`/`analyze({})` schema exercised interactively (1500 points, 30 chart points, finite, deterministic).

**Limitations**
- Features are Spotify model estimates; one source genre label per track; primary-artist disjointness does not exclude featured artists; Kaggle direct download needs credentials so the public mirror is the unauthenticated path (same file/owner, recorded in artifact); sample-based metrics are capped (800 silhouette / 1500 points) while chart/model details use full-test aggregates. No audio, lyrics, artwork or popularity used anywhere.

## Service integration

Verified 9f192fa with the FastAPI service on 27 December 2026. The 42 Python tests passed, including evidence checks against the installed engine. The service normalizes query inputs and tags each response with an identifier derived from the inputs and the result. CSV and PDF export routes share the same identifier. Run uv run --locked python -m pytest -q to verify the integration.

## Web release

The React and TypeScript application lives in `web/src`. `Experience.tsx` implements the track clusters view. The dashboard reuses the service parameters in the URL and both downloads. The default response, alternative settings, phone widths, retry behavior and evidence table are exercised in `web/tests`. The release check passed 42 Python tests and 5 browser tests, including all 4 catalog controls. The original brief above records design intent. See [methods](docs/methods.md) for the implemented assumptions.
