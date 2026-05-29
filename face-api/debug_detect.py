# -*- coding: utf-8 -*-
"""
debug_detect.py -- Diagnostic de detection sur image statique
Usage: python debug_detect.py <chemin_image>
"""
import sys
import os
import cv2
import numpy as np

BASE_PATH    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_PATH, 'model', 'Trainner.yml')
CASCADE_PATH = os.path.join(BASE_PATH, 'haarcascade_frontalface_default.xml')
TRAINING_DIR = os.path.join(BASE_PATH, 'TrainingImage')

def main():
    image_path = sys.argv[1] if len(sys.argv) > 1 else None
    if not image_path or not os.path.exists(image_path):
        print("Usage: python debug_detect.py <chemin_image>")
        sys.exit(1)

    print("=" * 60)
    print("DIAGNOSTIC DETECTION FACIALE")
    print("=" * 60)

    # 1. Verifications
    print(f"\n[1] Modele LBPH : {'OK' if os.path.exists(MODEL_PATH) else 'ABSENT'}")
    print(f"    -> {MODEL_PATH}")
    print(f"[1] Cascade Haar: {'OK' if os.path.exists(CASCADE_PATH) else 'ABSENT'}")
    nb_training = len([f for f in os.listdir(TRAINING_DIR) if f.endswith('.jpg')]) if os.path.exists(TRAINING_DIR) else 0
    print(f"[1] TrainingImage: {nb_training} fichiers jpg")

    # 2. Charger image
    img = cv2.imread(image_path)
    if img is None:
        print(f"\nERREUR: Impossible de lire l'image: {image_path}")
        sys.exit(1)
    print(f"\n[2] Image chargee: {img.shape[1]}x{img.shape[0]} px")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    # 3. Test detection avec differents parametres
    detector = cv2.CascadeClassifier(CASCADE_PATH)
    configs = [
        ("Strict (camera live) sf=1.1 mn=5",   gray,    1.1,  5, (30, 30)),
        ("Modere          sf=1.08 mn=4",        gray,    1.08, 4, (25, 25)),
        ("Permissif photo sf=1.05 mn=3",        gray,    1.05, 3, (20, 20)),
        ("EqualizeHist    sf=1.05 mn=3",        gray_eq, 1.05, 3, (20, 20)),
        ("Ultra-permissif sf=1.03 mn=2",        gray_eq, 1.03, 2, (15, 15)),
    ]

    print("\n[3] Resultats detection Haar Cascade:")
    best_faces = []
    best_gray  = gray_eq
    for label, g, sf, mn, ms in configs:
        faces = detector.detectMultiScale(g, scaleFactor=sf, minNeighbors=mn, minSize=ms)
        marker = " <-- MEILLEUR" if len(faces) > len(best_faces) else ""
        print(f"   {label:45s} -> {len(faces)} visage(s){marker}")
        if len(faces) > len(best_faces):
            best_faces = faces
            best_gray  = g

    # 4. Reconnaissance LBPH
    if os.path.exists(MODEL_PATH) and len(best_faces) > 0:
        print(f"\n[4] Reconnaissance LBPH sur {len(best_faces)} visage(s):")
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(MODEL_PATH)

        training_ids = set()
        for f in os.listdir(TRAINING_DIR):
            parts = f.split('.')
            if len(parts) >= 4:
                try:
                    training_ids.add(int(parts[-3]))
                except ValueError:
                    pass
        print(f"   IDs dans TrainingImage: {sorted(training_ids)}")

        for i, (x, y, w, h) in enumerate(best_faces):
            roi = best_gray[y:y+h, x:x+w]
            id_num, dist = recognizer.predict(roi)
            status = "RECONNU (dist < 85)" if dist < 85 else f"NON RECONNU (dist={dist:.1f} >= 85)"
            print(f"   Visage {i+1}: id_predit={id_num}, dist={dist:.1f}, dans_TrainingImage={id_num in training_ids} => {status}")

    elif len(best_faces) == 0:
        print("\nAUCUN VISAGE DETECTE avec aucune configuration.")
        print("-> Verifiez que l'image contient des visages bien visibles.")
    elif not os.path.exists(MODEL_PATH):
        print("\nModele absent. Lancez: python train_model.py")

    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
