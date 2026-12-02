"""AWS Lambda entry point: the same FastAPI app, adapted by Mangum.

Everything heavy (corpus, BM25 index, vectors, embedding model) is built once at import,
during Lambda's init phase, and reused by every request that environment serves.
Configured by environment variables (see deploy/aws/Dockerfile.lambda).
"""

from __future__ import annotations

import os

# The model is baked into the image and the filesystem is read-only: never touch the network for it.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from mangum import Mangum  # noqa: E402

from werkflow.api.app import create_app  # noqa: E402
from werkflow.api.services import build_services  # noqa: E402

services = build_services(os.environ.get("WERKFLOW_EMBEDDING", "bge-small-en"))
app = create_app(services)
app.state.services = services  # lifespan is off under Mangum, so set state directly
handler = Mangum(app, lifespan="off")
