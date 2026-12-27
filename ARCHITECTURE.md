# Track Atlas architecture

## Decision

Music pattern analysis. Use ONLY numerical attributes and catalog metadata (no audio, lyrics, playback or music downloads). Public track attributes https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset via Kaggle download ZIP. Use numeric features e.g. acousticness, danceability, energy, valence, tempo to find clusters and cross-genre similarities. Deduplicate track IDs, avoid popularity as input. Fit scaling, PCA and k-means on train, artist-disjoint test or equivalent, silhouette, cluster sizes and seed stability vs a random baseline. Controls pick genre, feature/pair and cluster count or cluster. Return measured 2D point cloud with real labels in extra.points=[{x,y,group,label},...] capped 1500, comparative profiles as series and rows. Attribute dataset, distribute derived numeric aggregates only.

## Data flow

```mermaid
flowchart LR
  A[Source and manifest] --> B[Validated local snapshot]
  B --> C[EDA and checks]
  B --> D[Baseline and evaluation]
  D --> E[Scenario engine]
  E --> F[FastAPI]
  F --> G[Web application]
  F --> H[CSV and PDF]
```

The analytical package owns source validation, transformations, scoring and scenarios. The API normalizes requests, records the run identity and serves outputs. The web client presents the returned evidence. Every specialist records units, state, limitations and tests in [CONTEXT.md](CONTEXT.md). A clean checkout must reproduce the included demonstration without credentials.
