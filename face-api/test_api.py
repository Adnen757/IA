import requests
import sys

print("Testing Python API...")
print("=" * 50)

try:
    # Test root endpoint
    print("\n1. Testing root endpoint...")
    response = requests.get("http://127.0.0.1:8000/")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    # Test test mode
    print("\n2. Testing test mode...")
    response = requests.post("http://127.0.0.1:8000/recognize?test_mode=true")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    print("\n✅ API is working correctly!")
    
except requests.exceptions.ConnectionError:
    print("\n❌ ERROR: Could not connect to Python API!")
    print("   Make sure the API is running at http://127.0.0.1:8000")
    print("   Run: uvicorn main:app --reload --port 8000")
    sys.exit(1)
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    sys.exit(1)
