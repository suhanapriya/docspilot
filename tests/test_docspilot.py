"""Run with:  python -m pytest"""
import pytest
from fastapi.testclient import TestClient

from app import generate
from app.chunking import chunk_page, split_sections
from app.main import app, page_url
from app.search import KeywordSearch, merge, words


def count(text: str) -> int:
    return len(text.split())


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_comment_in_code_is_not_a_heading():
    sections = split_sections("# Page\nHi\n```python\n# a comment\nx = 1\n```\n## Next\nBye")
    assert [h for h, _ in sections] == ["Page", "Next"]


def test_chunks_respect_the_limit_and_lose_nothing():
    body = "\n\n".join(f"paragraph {i} " + "word " * 30 for i in range(20))
    chunks = chunk_page("p.md", "# Title\n\n" + body, count, limit=100)
    assert all(count(c.text) <= 100 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert all(f"paragraph {i} " in joined for i in range(20))


def test_camel_case_is_split():
    assert words("CORSMiddleware") == ["corsmiddleware", "cors", "middleware"]


def test_rare_words_win():
    search = KeywordSearch(["the the gzip", "the the cat", "the dog"])
    assert search.scores("the gzip").argmax() == 0


def test_merge_prefers_items_in_both_lists():
    assert merge([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_fake_citations_are_removed():
    assert generate.remove_fake_citations("Yes [1] no [9].", 5) == "Yes [1] no ."


def test_page_urls():
    assert page_url("tutorial/cors.md") == "https://fastapi.tiangolo.com/tutorial/cors/"
    assert page_url("tutorial/dependencies/index.md").endswith("/tutorial/dependencies/")


def test_works_without_an_api_key(client, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    data = client.post("/ask", json={"question": "How do I set a cookie on the response?"}).json()
    assert data["answer"] is None
    assert any("response-cookies" in s["url"] for s in data["sources"])


def test_off_topic_is_refused_without_calling_the_llm(client, monkeypatch):
    monkeypatch.setattr("app.main.write_answer", lambda *a: pytest.fail("LLM was called"))
    data = client.post("/ask", json={"question": "What is the recipe for masala dosa?"}).json()
    assert data == {"answer": generate.NOT_FOUND, "sources": []}


def test_broken_llm_does_not_break_the_app(client, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "x")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:9")  # nothing listens here
    response = client.post("/ask", json={"question": "How do I read a cookie?"})
    assert response.status_code == 200 and response.json()["sources"]


def test_too_long_question_is_rejected(client):
    assert client.post("/ask", json={"question": "x" * 301}).status_code == 422
