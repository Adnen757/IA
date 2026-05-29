import requests
import os

def test_api():
    print("=" * 50)
    print("TESTING FACE RECOGNITION API")
    print("=" * 50)
    
    base_path = os.path.dirname(__file__)
    testImagePath = os.path.join(base_path, 'TrainingImage', 'hamed.1.1.jpg')
    
    print(f"\nTesting with image: {testImagePath}")
    
    url = "http://127.0.0.1:8000/recognize"
    
    with open(testImagePath, 'rb') as f:
        files = {'file': f}
        try:
            response = requests.post(url, files=files)
            print(f"\nResponse status: {response.status_code}")
            print(f"Response data: {response.json()}")
            
            if response.status_code == 200:
                data = response.json()
                if 'error' in data:
                    print(f"\nERROR: {data['error']}")
                else:
                    print(f"\nSUCCESS! Recognized: {data['name']} (ID: {data['student_id']})")
        except requests.exceptions.ConnectionError:
            print("\nERROR: Could not connect to API! Make sure it's running at http://127.0.0.1:8000")
            print("Run: uvicorn main:app --reload --port 8000")
    
    print("\n" + "=" * 50)

if __name__ == "__main__":
    test_api()
