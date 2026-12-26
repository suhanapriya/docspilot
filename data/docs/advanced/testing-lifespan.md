# Testing Lifespan Dependencies
To test a *path operation* that uses a lifespan dependency, make the request inside `with TestClient(app) as client`. Entering the block runs startup. Leaving it runs cleanup.

For example, `/version` and `/release-notes` from Lifespan Dependencies both use GitHub. Override the shared HTTP client once to test both routes offline with a known release.

## Test with a fixed GitHub response
Give the app's HTTP client a `MockTransport` that calls `github_response()` for each outgoing request. The function returns a release with a known version and release notes.

Put an empty `__init__.py` and the following `test_main.py` next to `main.py` so the test can import the app from `.main`.

```python
from fastapi.testclient import TestClient
from httpx2 import AsyncClient, MockTransport, Request, Response

from .main import app, github_client

def github_response(request: Request):
    assert request.url.path == "/repos/fastapi/fastapi/releases/latest"
    return Response(200, json={"tag_name": "1.2.3", "body": "Added CSV export."})

async def override_github_client():
    async with AsyncClient(
        base_url="https://api.github.com", transport=MockTransport(github_response)
    ) as client:
        yield client

def test_release():
    app.dependency_overrides[github_client] = override_github_client
    try:
        with TestClient(app) as client:
            response = client.get("/version")
            assert response.status_code == 200
            assert response.json() == {"version": "1.2.3"}

            notes = client.get("/release-notes")
            assert notes.status_code == 200
            assert notes.text == "Added CSV export."
    finally:
        del app.dependency_overrides[github_client]
```
Run `uv run pytest`. FastAPI looks up lifespan dependencies at startup, so the test sets `app.dependency_overrides[github_client]` **before entering** `with TestClient(app)`. Inside the block, the two requests read the version and notes from the test release. Leaving the block closes the shared HTTP client. Removing the dependency override in `finally` restores the original dependency for later tests.

Apps that pass a lifespan handler to `FastAPI(lifespan=...)` use the same `with TestClient(app)` pattern.
