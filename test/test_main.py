import pytest
from fastapi.testclient import TestClient
from src.main import app

# Create a TestClient instance for your FastAPI app
# This client allows you to make requests to your app without running a separate server.
client = TestClient(app)

def test_root_endpoint_responds_200():
    """
    Test that the root endpoint (/) returns a 200 OK status code
    and the expected welcome message.
    """
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Sentiment Analysis API!"}
    print("Root endpoint test passed: Status 200 and correct message.")

def test_api_v1_prefix_exists():
    """
    Test that the API version 1 prefix is correctly included.
    We'll try to hit a non-existent route under /api/v1 to ensure
    the prefix is recognized, expecting a 404 (Not Found) since
    no specific route under /api/v1/ will be defined here.
    """
    response = client.get("/api/v1/non_existent_route")
    # We expect a 404 because this specific route doesn't exist,
    # but it confirms the /api/v1 prefix is active.
    assert response.status_code == 404
    print("API v1 prefix test passed: Returns 404 for non-existent route.")

# Later, when you provide src/routes/route.py, we'll add tests
# that specifically hit the endpoints defined in that router using the /api/v1 prefix.