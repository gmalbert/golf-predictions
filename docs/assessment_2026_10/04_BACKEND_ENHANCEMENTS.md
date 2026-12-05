# 16 backend enhancements with implementation sketches

Prefer incremental changes: a single ingestion/prediction worker, immutable Parquet snapshots and a transactional SQLite ledger can support the initial product. PostgreSQL, a queue and an API become appropriate when concurrency or integrations require them. Blocks show core behavior, not complete production services. New optional dependencies are named; existing files remain unchanged.

## B01 — Provider contracts and quarantined bad batches

**Priority: P0 · Effort: M · Integration: scraper boundaries.** Treat empty, missing and failed feeds as distinct states. Validate timestamp, event, uniqueness, status and units before publishing. Existing column-count coverage is insufficient: present columns can be entirely null. S06.

```python
import pandas as pd

def validate_roster(frame, event_id, cutoff):
    required = {'event_id', 'player_id', 'status', 'observed_at'}
    if required - set(frame.columns) or frame.empty:
        raise ValueError('Missing or empty roster')
    if frame[list(required)].isna().any().any():
        raise ValueError('Incomplete roster keys or observations')
    if not frame.event_id.eq(event_id).all():
        raise ValueError('Mixed event batch')
    if frame.duplicated(['event_id', 'player_id']).any():
        raise ValueError('Duplicate entrants')
    if not pd.to_datetime(frame.observed_at, utc=True).le(cutoff).all():
        raise ValueError('Future observation in forecast input')
    return frame
```

**Acceptance:** invalid batch quarantined with reason and raw payload reference; last valid snapshot remains readable with stale status. Missing coordinates/weather cannot become fabricated observations. Dependencies: B02/B14.

## B02 — Canonical event, course and provider identities

**Priority: P0 · Effort: M · Integration: registry, odds, withdrawals, tee times.** Preserve provider namespaces and season/event identity. String substrings and a single overlapping player ID do not prove compatible ID spaces. Event branding and venue are separate entities. S05/S08.

```sql
CREATE TABLE provider_event_ids (
  provider TEXT NOT NULL,
  provider_event_id TEXT NOT NULL,
  event_id TEXT NOT NULL,
  verified_at TEXT NOT NULL,
  PRIMARY KEY (provider, provider_event_id)
);
CREATE TABLE provider_player_ids (
  provider TEXT NOT NULL,
  provider_player_id TEXT NOT NULL,
  player_id TEXT NOT NULL,
  PRIMARY KEY (provider, provider_player_id)
);
```

**Acceptance:** reviewed mappings for aliases and annual majors; unmatched prices/statuses stay unjoined; uniqueness and merge cardinality checks. Add course IDs and event-course-round assignments in a migration, not a tournament-name dictionary.

## B03 — Forecast bundles with real provenance

**Priority: P0 · Effort: M · Integration: model saver/loader and all forecast exports.** Couple model, feature schema, preprocessing, calibrator and evaluation. Avoid a v3 model hidden behind a v2 alias with an unrelated calibrator. S07.

```python
import hashlib, json
from pathlib import Path

def bundle_manifest(model_path, feature_path, calibration_path, cutoff):
    paths = {'model': model_path, 'features': feature_path,
             'calibration': calibration_path}
    hashes = {key: hashlib.sha256(Path(path).read_bytes()).hexdigest()
              for key, path in paths.items()}
    payload = {'schema_version': 1, 'training_cutoff': cutoff,
               'artifacts': hashes}
    payload['bundle_id'] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    return payload
```

**Acceptance:** loader verifies hashes/features before inference; reject incompatible or missing calibrator when bundle declares one; every forecast records bundle and input snapshot hashes. Native-only loading must not require a joblib file first.

## B04 — Atomic snapshot publication

**Priority: P1 · Effort: M · Integration: predictions cache and live trajectories.** Write immutable artifacts under a run ID, validate them, then switch one small latest pointer. A single pointer is not enough if its referenced files are mutable. S06/S07.

```python
import json, os, tempfile
from pathlib import Path

def publish_pointer(directory, pointer):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    # pointer refers only to already durable, validated immutable files.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
          dir=directory, prefix='pointer-', suffix='.tmp', delete=False) as f:
        json.dump(pointer, f, sort_keys=True)
        f.flush(); os.fsync(f.fileno()); temporary = Path(f.name)
    try:
        os.replace(temporary, directory / 'latest.json')
    finally:
        temporary.unlink(missing_ok=True)
```

**Acceptance:** readers see either previous or complete new run after interruption; serialize multiple publishers; on object storage use conditional version/ETag updates. File atomicity does not make concurrent read-modify-write manifests transactional.

## B05 — Transactional picks and settlement ledger

**Priority: P1 · Effort: M · Integration: `utils/performance.py`, `db/schema.py`.** Replace shared Parquet append for user actions. Persist immutable decisions and separately version settlement, enforce keys/foreign keys, and migrate schemas. [SQLite transactions](https://docs.python.org/3/library/sqlite3.html).

```sql
PRAGMA foreign_keys = ON;
CREATE TABLE paper_picks (
  pick_id TEXT PRIMARY KEY,
  event_id TEXT NOT NULL,
  player_id TEXT NOT NULL,
  run_id TEXT NOT NULL,
  offered_decimal REAL NOT NULL CHECK(offered_decimal > 1),
  stake REAL NOT NULL CHECK(stake > 0),
  decided_at TEXT NOT NULL,
  rules_version TEXT NOT NULL
);
CREATE TABLE settlements (
  pick_id TEXT PRIMARY KEY REFERENCES paper_picks(pick_id),
  status TEXT NOT NULL CHECK(status IN ('win','loss','void','dead_heat')),
  net_profit REAL NOT NULL,
  settled_at TEXT NOT NULL
);
```

**Acceptance:** duplicate pick IDs cannot duplicate stakes; settlement correction audit retained; add forecast-run/player/event foreign keys as those tables migrate. Multi-user deployments require owner scoping and concurrency testing; larger writes justify PostgreSQL.

## B06 — One point-in-time feature retrieval path

**Priority: P0 · Effort: L · Integration: all feature builders and prediction paths.** Snapshot complete player state with observation/availability time. Reuse this retrieval for training and serving; rebuilding next-event features must include the just-completed event. S08.

```python
import pandas as pd

def retrieve_features(decisions, snapshots):
    # Complete per-player snapshots; both timestamps timezone-aware UTC.
    if snapshots.duplicated(['player_id', 'available_at']).any():
        raise ValueError('Ambiguous feature snapshots')
    return pd.merge_asof(
        decisions.sort_values('decision_at'),
        snapshots.sort_values('available_at'), by='player_id',
        left_on='decision_at', right_on='available_at', direction='backward',
        allow_exact_matches=True, tolerance=pd.Timedelta('365d'))
```

**Acceptance:** future mutation cannot change an archived forecast; labels enter training only after `result_available_at`; recalculate event context/rest and training-fitted preprocessing. Missing snapshots receive an explicit cold-start path, not arbitrary zeros.

## B07 — Thin UI backed by cached published views

**Priority: P1 · Effort: M · Integration: `predictions.py`.** Move acquisition, model evaluation and inference outside ordinary rendering. Cache models as resources and snapshots as data; invalidate by immutable artifact ID. S11.

```python
import streamlit as st
import pandas as pd

@st.cache_data(ttl=300, max_entries=32)
def read_prediction_view(immutable_path, run_id):
    return pd.read_parquet(immutable_path)

def render_prediction_view(path, run_id):
    frame = read_prediction_view(path, run_id)
    st.dataframe(frame, hide_index=True, width='stretch')
```

**Acceptance:** UI filter changes trigger no network acquisition or fitting; cache never shares private user data unless user scope is part of key. Record baseline/changed cold and warm latency before claiming improvement. Dependency: B03/B04.

## B08 — Timestamped offers and contract-aware de-vigging

**Priority: P0 · Effort: M · Integration: odds scrapers/consensus/export.** Store each book's complete contemporaneous market, not just best prices. Normalize a complete one-winner book; do not de-vig a vector assembled from each player's best price across books. S01/S15.

```python
import numpy as np

def proportional_novig(decimal_odds, complete_one_winner_book):
    odds = np.asarray(decimal_odds, dtype=float)
    if not complete_one_winner_book:
        raise ValueError('Cannot normalize incomplete or placement market')
    if odds.size == 0 or not np.isfinite(odds).all() or (odds <= 1).any():
        raise ValueError('Invalid book prices')
    implied = 1 / odds
    return {'probabilities': implied / implied.sum(),
            'overround': float(implied.sum() - 1)}
```

**Acceptance:** event, market, bookmaker, captured_at, terms and status stored; top-N markets do not assume total probability one; compare alternative de-vig methods in sensitivity analysis. Price executable availability/commission remain distinct from fair-market estimation.

## B09 — Required data and forecast gates in CI

**Priority: P1 · Effort: S · Integration: GitHub Actions.** Stop publishing when identity, event probability or timestamp checks fail. Avoid silently ignored tests. The example references proposed targeted tests to create during implementation. [Workflow concurrency](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency).

```yaml
name: Forecast integrity
on: [push, pull_request, workflow_dispatch]
concurrency:
  group: forecast-integrity-${{ github.ref }}
  cancel-in-progress: true
jobs:
  validate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - run: pip install -r requirements-serve.lock -r requirements-test.lock
      - run: python -m pytest tests/test_forecast_contract.py tests/test_time_cutoffs.py
```

**Acceptance:** a deliberately invalid field fails CI and blocks publication; new tests check outcomes/invariants, not just mirror helper formulas. Publishing workers should serialize rather than cancel an in-progress file transaction. Dependency: B10/M01/M04.

## B10 — Reproducible serving, training and test environments

**Priority: P1 · Effort: S · Integration: dependency management and images.** Separate serving from PyTorch/PyMC/browser training needs. Resolve locks in clean target environments; a broad minimum version file is not reproducible. S06.

```toml
# Proposed pyproject excerpt; resolve exact lockfiles for target Python/platform.
[project]
name = "fairway-oracle"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["streamlit>=1.51", "pandas>=2", "pyarrow>=14",
                "numpy>=1.24", "xgboost>=2", "requests>=2.31"]

[project.optional-dependencies]
train = ["scikit-learn>=1.3", "optuna>=3", "lightgbm>=4"]
deep = ["torch>=2", "pymc>=5"]
test = ["pytest>=7"]
```

**Acceptance:** audit all serving imports and complete dependency groups (joblib/SQLAlchemy/Plotly may be required); locked builds pass model load and UI smoke checks on the deployed Python version. This excerpt is not a complete replacement dependency file.

## B11 — Bounded HTTP acquisition with retry budgets

**Priority: P1 · Effort: S · Integration: scraper HTTP client.** Unify timeout/retry/backoff and source failure logging; avoid indefinite render blocking. [urllib3 Retry](https://urllib3.readthedocs.io/en/stable/reference/urllib3.util.html).

```python
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

def acquisition_session():
    retry = Retry(total=3, connect=2, read=2, backoff_factor=.5,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=frozenset(['GET']), respect_retry_after_header=True)
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=retry))
    return session

def fetch_json(session, url):
    response = session.get(url, timeout=(5, 20))
    response.raise_for_status()
    return response.json()
```

**Acceptance:** total job deadlines bound long Retry-After responses; keys/query credentials redacted; retries never duplicate writes; respect provider terms/rate limits. Return explicit source status after retry exhaustion.

## B12 — Idempotent background runs and alert outbox

**Priority: P1 · Effort: M · Integration: scheduled scripts, live tracker, monitoring.** An identical input snapshot should not recompute unnecessarily or send duplicate alerts. Alert delivery uses an opt-in transactional outbox with retry state; use a single worker first. S06.

```python
import hashlib, json

def job_key(event_id, job_type, bundle_id, input_hashes):
    payload = {'event': event_id, 'job': job_type, 'bundle': bundle_id,
               'inputs': sorted(input_hashes)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

def alert_key(user_id, event_id, player_id, rule_id, threshold_crossing_id):
    return hashlib.sha256(json.dumps(
        [user_id, event_id, player_id, rule_id, threshold_crossing_id]).encode()).hexdigest()
```

**Acceptance:** database uniqueness prevents duplicate jobs/outbox events; running jobs have leases/heartbeats and expired leases recover; only meaningful threshold crossings alert. No messaging integrations are activated by this assessment. Dependency: B04/B05.

## B13 — Small versioned read-only forecast API

**Priority: P2 · Effort: M · Integration: external picks grid/export.** Serve published forecast views through a stable schema if more clients appear. Keep Streamlit as the initial UI. Optional dependencies: FastAPI/Uvicorn. [Official FastAPI documentation](https://fastapi.tiangolo.com/tutorial/first-steps/).

```python
from fastapi import FastAPI, HTTPException

def create_api(snapshot_repository):
    app = FastAPI(title='Fairway Oracle read-only API', version='1.0')
    @app.get('/v1/events/{event_id}/forecast')
    def forecast(event_id: str):
        # Repository maps IDs to trusted paths; no direct filename interpolation.
        result = snapshot_repository.get_published(event_id)
        if result is None:
            raise HTTPException(404, 'No published forecast for this event')
        return result
    return app
```

**Acceptance:** documented response model, run/cutoff metadata, pagination/ETags and rate limits; private user ledgers require authentication/authorization and separate endpoints. Dependency: B03/B04.

## B14 — Data-freshness observability and reasoned abstention

**Priority: P1 · Effort: M · Integration: monitoring and coverage view.** Distinguish valid-but-stale from invalid. Track age, row count, join success, null fraction, duration and error category per source/event. Expose user-facing reason codes. S06/S02.

```python
def quality_gate(age_minutes, matched_fraction, required_null_fraction,
                 max_age_minutes, minimum_match=.98):
    reasons = []
    if age_minutes is None or age_minutes > max_age_minutes:
        reasons.append('STALE_SOURCE')
    if matched_fraction < minimum_match:
        reasons.append('IDENTITY_COVERAGE')
    if required_null_fraction > 0:
        reasons.append('MISSING_REQUIRED_VALUES')
    return {'publishable': not reasons, 'reasons': reasons}
```

**Acceptance:** phase-specific freshness thresholds calibrated to provider cadence; empty feeds cannot pass; a model can support research without executable price recommendations. Threshold .98 is an initial policy parameter, not a learned scientific constant.

## B15 — Safe build context and functioning readiness checks

**Priority: P1 · Effort: S · Integration: Dockerfile/compose.** Exclude secrets from the build context, reduce image size, run as non-root and align image/compose checks. The current curl command is not backed by an explicit curl installation. [Docker build context documentation](https://docs.docker.com/build/concepts/context/#dockerignore-files).

```dockerignore
.env
.env.*
!.env.example
.git
.pytest_cache
__pycache__
data_files/cache
data_files/owgr_pdfs
*.log
```

```dockerfile
# Replace curl healthcheck in both image and compose configuration.
HEALTHCHECK --interval=30s --timeout=10s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=5).read()" || exit 1
```

**Acceptance:** inspect built image for excluded secrets; non-root service can write only approved data directories; startup works with mounted artifacts; HTTP liveness separated from valid-data readiness. Verify scraper profile CLI arguments against actual parsers before using the compose pipeline.

## B16 — Retention, recoverable backups and licensing inventory

**Priority: P1 · Effort: M · Integration: data/artifact storage.** Move frequently changing binary outputs out of Git; retain decision snapshots and settlements for reproducibility. Establish provider-specific retention/export policies and practice restore. [SQLite backup API](https://docs.python.org/3/library/sqlite3.html).

```python
import sqlite3
from pathlib import Path
from contextlib import closing

def backup_ledger(source_path, destination_path):
    if not Path(source_path).is_file():
        raise ValueError('Source ledger does not exist')
    if Path(source_path).resolve() == Path(destination_path).resolve():
        raise ValueError('Backup target must differ from source')
    if Path(destination_path).exists():
        raise ValueError('Choose a new versioned backup path')
    with closing(sqlite3.connect(source_path)) as source:
        with closing(sqlite3.connect(destination_path)) as destination:
            source.backup(destination)
            check = destination.execute('PRAGMA integrity_check').fetchone()[0]
            if check != 'ok':
                raise RuntimeError(check)
```

**Acceptance:** restore a ledger and referenced immutable artifacts into an isolated workspace and reproduce one report; record recovery targets and backup checksums. This sketch backs up only SQLite; model/raw/snapshot artifacts need their own manifest and versioned storage. Dependency: B03/B05.
