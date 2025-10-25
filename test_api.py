import requests

# Local URL for testing
BASE_URL = "http://localhost:8000"

# Test data
test_data = {
    "age": 52,
    "sex": 1,
    "cp": 0,
    "trestbps": 125,
    "chol": 212,
    "fbs": 0,
    "restecg": 1,
    "thalach": 168,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 2,
    "thal": 3
}

def test_endpoints():
    print("Testing Heart Disease Prediction API...")
    
    # Test root endpoint
    try:
        response = requests.get(f"{BASE_URL}/")
        print(f"✓ Root endpoint: {response.status_code}")
        print(f"  Response: {response.json()}")
    except Exception as e:
        print(f"✗ Root endpoint failed: {e}")
    
    # Test health endpoint
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"✓ Health endpoint: {response.status_code}")
        print(f"  Response: {response.json()}")
    except Exception as e:
        print(f"✗ Health endpoint failed: {e}")
    
    # Test info endpoint
    try:
        response = requests.get(f"{BASE_URL}/info")
        print(f"✓ Info endpoint: {response.status_code}")
        print(f"  Response: {response.json()}")
    except Exception as e:
        print(f"✗ Info endpoint failed: {e}")
    
    # Test prediction endpoint
    try:
        response = requests.post(f"{BASE_URL}/predict", json=test_data)
        print(f"✓ Predict endpoint: {response.status_code}")
        print(f"  Response: {response.json()}")
    except Exception as e:
        print(f"✗ Predict endpoint failed: {e}")

if __name__ == "__main__":
    test_endpoints()
