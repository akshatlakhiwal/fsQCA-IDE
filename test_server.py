"""
Quick test: start the Dash server and check if it responds.
Run: python test_server.py
If you see "Server responded OK" then the app is working and the issue is likely
browser opening too early. If you see an error, that explains the blank page.
"""
import sys
import threading
import time
from pathlib import Path

# Run from project folder
sys.path.insert(0, str(Path(__file__).resolve().parent))

def run_server():
    from app import app
    app.run(debug=True, port=8050, host='127.0.0.1')

def main():
    print("Starting server in background...")
    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()
    
    # Wait for server to be ready (try a few times)
    try:
        import urllib.request
        url = "http://127.0.0.1:8050/"
        for i in range(30):
            time.sleep(0.5)
            try:
                urllib.request.urlopen(url, timeout=2)
                print("Server responded OK at http://localhost:8050")
                print("Open that URL in your browser. Press Ctrl+C here to stop the server.")
                thread.join()
                return
            except Exception:
                pass
        print("Server did not respond after 15 seconds. Check for errors above.")
    except KeyboardInterrupt:
        print("\nStopped.")

if __name__ == "__main__":
    main()
