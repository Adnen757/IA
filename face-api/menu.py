import os
import sys
from live_recognition_raspberry import main as live_recognize_raspberry

def main():
    print("\n" + "="*50)
    print("  AI UNIVERSITY MANAGEMENT SYSTEM - AUTO START")
    print("="*50)
    print("[INFO] Lancement direct du modèle IA avec la caméra du Raspberry Pi...")
    # Cela va synchroniser avec la base de données et lancer la caméra
    live_recognize_raspberry()

if __name__ == "__main__":
    main()
