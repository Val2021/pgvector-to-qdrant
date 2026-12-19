from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():

    with TestClient(app) as test_client:
        yield test_client


def test_health_check(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_semantic_search(client):

    response = client.post(
        "/rag",
        json={
            "question": "Find a laptop suitable for remote work.",
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"].strip()
    assert 0 < len(data["sources"]) <= 5

    assert data["metrics"]["retrieved_products"] == len(
        data["sources"]
    )

    assert data["metrics"]["retrieval_time_ms"] > 0
    assert data["metrics"]["generation_time_ms"] > 0

    assert data["metrics"]["total_time_ms"] >= (
        data["metrics"]["retrieval_time_ms"]
        + data["metrics"]["generation_time_ms"]
    )


def test_category_filter(client):

    response = client.post(
        "/rag",
        json={
            "question": "Find a laptop suitable for remote work.",
            "filters": {
                "category": "electronics",
            },
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"].strip()
    assert len(data["sources"]) > 0

    assert all(
        product["category"] == "electronics"
        for product in data["sources"]
    )


def test_combined_filters(client):

    response = client.post(
        "/rag",
        json={
            "question": "Find a laptop suitable for remote work.",
            "top_k": 5,
            "filters": {
                "category": "electronics",
                "min_price": 500,
                "max_price": 1500,
            },
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"].strip()
    assert 0 < len(data["sources"]) <= 5

    assert all(
        product["category"] == "electronics"
        and Decimal("500") <= Decimal(str(product["price"]))
        <= Decimal("1500")
        for product in data["sources"]
    )


def test_no_matching_products(client):

    response = client.post(
        "/rag",
        json={
            "question": "Find a product.",
            "filters": {
                "category": "nonexistent_category",
            },
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"].strip()
    assert data["sources"] == []
    assert data["metrics"]["retrieved_products"] == 0
    assert data["metrics"]["generation_time_ms"] == 0.0


@pytest.mark.parametrize("question", ["", "   "])
def test_invalid_question(client, question):

    response = client.post(
        "/rag",
        json={"question": question},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("top_k", [0, -1, 21])
def test_invalid_top_k(client, top_k):

    response = client.post(
        "/rag",
        json={
            "question": "Find a laptop.",
            "top_k": top_k,
        },
    )

    assert response.status_code == 422


def test_invalid_price_range(client):

    response = client.post(
        "/rag",
        json={
            "question": "Find a laptop.",
            "filters": {
                "min_price": 1500,
                "max_price": 500,
            },
        },
    )

    assert response.status_code == 422
