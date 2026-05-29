"""
detect_from_image.py
Detection faciale sur image statique -- MEME logique que web_stream.py
Auto-retrain du modele depuis TrainingImage/ avant chaque detection.
"""

import sys
import os
import json
import hashlib
import cv2
import numpy as np
import requests
from PIL import Image

BASE_PATH    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_PATH, 'model', 'Trainner.yml')
CASCADE_PATH = os.path.join(BASE_PATH, 'haarcascade_frontalface_default.xml')
TRAINING_DIR = os.path.join(BASE_PATH, 'TrainingImage')
HASH_PATH    = os.path.join(BASE_PATH, 'model', '.training_hash')

BACKEND_URL = "http://localhost:3001"

# ================== PARAMETRES ==================
DIST_THRESHOLD = 85   # identique a web_stream.py / live_recognition_raspberry.py

PHOTO_SCALE_FACTOR  = 1.05
PHOTO_MIN_NEIGHBORS = 3
PHOTO_MIN_FACE_SIZE = (20, 20)
# ===============================================


# ---------------------------------------------------------------------------
# TrainingImage
# ---------------------------------------------------------------------------

def compute_training_hash():
    """Hash du contenu du dossier TrainingImage pour detecter les changements."""
    if not os.path.exists(TRAINING_DIR):
        return ""
    files = sorted([f for f in os.listdir(TRAINING_DIR) if f.lower().endswith('.jpg')])
    return hashlib.md5("|".join(files).encode()).hexdigest()


def parse_training_folder():
    ids_in_training = set()
    id_to_name_local = {}

    if not os.path.exists(TRAINING_DIR):
        return ids_in_training, id_to_name_local

    for filename in os.listdir(TRAINING_DIR):
        if not filename.lower().endswith('.jpg'):
            continue

        parts = filename.split('.')
        if len(parts) >= 4:
            try:
                user_id = int(parts[-3])
                name = parts[0].replace('_', ' ').strip()
                ids_in_training.add(user_id)
                if user_id not in id_to_name_local:
                    id_to_name_local[user_id] = name
            except:
                continue

    print(f"[INFO] TrainingImage IDs: {sorted(ids_in_training)}", file=sys.stderr)
    return ids_in_training, id_to_name_local


def train_from_training_folder():
    """
    Entraine le modele LBPH depuis TrainingImage/ -- identique a train_model.py.
    Sauvegarde un hash pour eviter de re-entrainer inutilement.
    """
    print("[TRAIN] Entrainement depuis TrainingImage/...", file=sys.stderr)

    detector = cv2.CascadeClassifier(CASCADE_PATH)
    faces = []
    ids   = []

    for filename in os.listdir(TRAINING_DIR):
        if not filename.lower().endswith('.jpg'):
            continue
        parts = filename.split('.')
        if len(parts) < 4:
            continue
        try:
            user_id = int(parts[-3])
        except ValueError:
            continue

        img_path = os.path.join(TRAINING_DIR, filename)
        try:
            pil_img  = Image.open(img_path).convert('L')
            img_np   = np.array(pil_img, 'uint8')
            detected = detector.detectMultiScale(img_np, 1.1, 4, minSize=(30, 30))
            if len(detected) == 0:
                # Fallback: utiliser l'image entiere (comme train.py)
                faces.append(img_np)
                ids.append(user_id)
            else:
                for (x, y, w, h) in detected:
                    faces.append(img_np[y:y+h, x:x+w])
                    ids.append(user_id)
        except Exception as e:
            print(f"[WARN] {filename}: {e}", file=sys.stderr)

    if not faces:
        print("[TRAIN-ERROR] Aucun visage extrait de TrainingImage/", file=sys.stderr)
        return False

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(ids))
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    recognizer.save(MODEL_PATH)

    # Sauvegarder le hash
    current_hash = compute_training_hash()
    with open(HASH_PATH, 'w') as f:
        f.write(current_hash)

    unique_ids = sorted(set(ids))
    print(f"[TRAIN] OK: {len(faces)} samples, {len(unique_ids)} etudiants: {unique_ids}", file=sys.stderr)
    return True


def ensure_model_up_to_date():
    """
    Verifie que le modele est a jour par rapport au contenu de TrainingImage.
    Re-entraine si:
      - Le modele n'existe pas
      - Le hash du dossier a change (fichiers ajoutes/supprimes)
    """
    current_hash = compute_training_hash()

    if os.path.exists(MODEL_PATH) and os.path.exists(HASH_PATH):
        with open(HASH_PATH, 'r') as f:
            saved_hash = f.read().strip()
        if saved_hash == current_hash:
            print("[INFO] Modele a jour (hash identique)", file=sys.stderr)
            return True

    print("[INFO] Modele absent ou obsolete -> re-entrainement", file=sys.stderr)
    if not os.path.exists(TRAINING_DIR) or not os.listdir(TRAINING_DIR):
        print("[ERROR] TrainingImage/ vide ou introuvable", file=sys.stderr)
        return False
    return train_from_training_folder()


# ---------------------------------------------------------------------------
# BDD
# ---------------------------------------------------------------------------

def get_student_names_from_db():
    try:
        r = requests.get(f"{BACKEND_URL}/inscription", timeout=10)
        data = r.json().get('inscription', [])
        return {int(i['user']['id']): i['user']['fullname']
                for i in data if i.get('user')}
    except:
        return {}


def get_students_in_class(classe_id):
    try:
        r = requests.get(f"{BACKEND_URL}/inscription?classeId={classe_id}", timeout=10)
        data = r.json()
        inscriptions = data.get('inscription', data) if isinstance(data, dict) else data
        ids = set()
        for i in inscriptions:
            user = i.get('user') if isinstance(i, dict) else None
            if user and user.get('id'):
                ids.add(int(user['id']))
        return ids
    except:
        return set()


# ---------------------------------------------------------------------------
# MAIN DETECTION
# ---------------------------------------------------------------------------

def detect_from_image(image_path, classe_id):

    # 1. S'assurer que le modele est a jour avec TrainingImage
    if not ensure_model_up_to_date():
        return {"detected_ids": [], "faces": [], "total_faces": 0, "img_w": 0, "img_h": 0}

    # 2. Charger modele + cascade
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)
    detector = cv2.CascadeClassifier(CASCADE_PATH)

    # 3. IDs et noms
    training_ids, id_to_name_local = parse_training_folder()
    db_names = get_student_names_from_db()
    id_to_name = {**id_to_name_local, **db_names}

    class_ids = get_students_in_class(classe_id)
    print(f"[INFO] Classe {classe_id} IDs: {sorted(class_ids)}", file=sys.stderr)

    # 4. Charger image
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Impossible de lire: {image_path}", file=sys.stderr)
        return {"detected_ids": [], "faces": [], "total_faces": 0, "img_w": 0, "img_h": 0}

    img_h, img_w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    # 5. Detection visages -- essayer plusieurs configurations
    faces = []

    configs = [
        (gray_eq, 1.05, 3, (20, 20), "eq sf=1.05 mn=3"),
        (gray_eq, 1.03, 2, (15, 15), "eq sf=1.03 mn=2"),
        (gray,    1.05, 3, (20, 20), "raw sf=1.05 mn=3"),
        (gray,    1.1,  5, (30, 30), "raw sf=1.1 mn=5"),
        (gray_eq, 1.01, 1, (10, 10), "ultra sf=1.01 mn=1"),
    ]

    for g, sf, mn, ms, label in configs:
        faces = detector.detectMultiScale(g, scaleFactor=sf, minNeighbors=mn, minSize=ms)
        print(f"[INFO] {label}: {len(faces)} faces", file=sys.stderr)
        if len(faces) > 0:
            break

    # 6. Reconnaissance + coordonnees pour chaque visage
    detected_ids = []
    face_results = []   # {x, y, w, h, name, id, dist, recognized}

    if len(faces) > 0:
        for (x, y, w, h) in faces:
            face_roi = gray_eq[y:y+h, x:x+w]
            try:
                id_num, dist = recognizer.predict(face_roi)
            except:
                face_results.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h),
                                     "name": "Erreur", "id": 0, "dist": 0, "recognized": False})
                continue

            print(f"[DEBUG] id={id_num}, dist={dist:.1f}", file=sys.stderr)

            recognized = False
            match_name = "Inconnu"

            if dist < DIST_THRESHOLD and id_num in training_ids:
                match_name = id_to_name.get(id_num, f"Student_{id_num}")
                # Filtre classe
                if not class_ids or id_num in class_ids:
                    recognized = True
                    if id_num not in detected_ids:
                        detected_ids.append(id_num)
                        print(f"[MATCH] {match_name} (id={id_num}, dist={dist:.1f})", file=sys.stderr)
                else:
                    print(f"[SKIP] {match_name}(id={id_num}) pas dans classe", file=sys.stderr)
            else:
                print(f"[SKIP] dist={dist:.1f} >= {DIST_THRESHOLD} ou pas dans TrainingImage", file=sys.stderr)

            face_results.append({
                "x": int(x), "y": int(y), "w": int(w), "h": int(h),
                "name": match_name, "id": int(id_num), "dist": round(dist, 1),
                "recognized": recognized
            })

    else:
        # FALLBACK: image entiere
        print("[INFO] Aucun visage Haar -> fallback image entiere", file=sys.stderr)
        try:
            id_num, dist = recognizer.predict(gray_eq)
            print(f"[DEBUG-FULL] id={id_num}, dist={dist:.1f}", file=sys.stderr)

            if dist < DIST_THRESHOLD and id_num in training_ids:
                match_name = id_to_name.get(id_num, f"Student_{id_num}")
                if not class_ids or id_num in class_ids:
                    detected_ids.append(id_num)
                    # Boite englobante = image entiere
                    face_results.append({
                        "x": 0, "y": 0, "w": img_w, "h": img_h,
                        "name": match_name, "id": int(id_num), "dist": round(dist, 1),
                        "recognized": True
                    })
                    print(f"[MATCH-FULL] {match_name} (id={id_num}, dist={dist:.1f})", file=sys.stderr)
        except Exception as e:
            print(f"[WARN] Fallback error: {e}", file=sys.stderr)

    total_faces = len(face_results)
    recognized_count = sum(1 for f in face_results if f["recognized"])
    print(f"[RESULT] {recognized_count}/{total_faces} reconnus, ids={detected_ids}", file=sys.stderr)

    return {
        "detected_ids": detected_ids,
        "faces": face_results,
        "total_faces": total_faces,
        "recognized_count": recognized_count,
        "img_w": img_w,
        "img_h": img_h
    }


# ---------------------------------------------------------------------------
# ENTRY
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 3:
        print(json.dumps({"detected_ids": [], "faces": [], "total_faces": 0}))
        return

    image_path = sys.argv[1]
    classe_id = int(sys.argv[2])

    result = detect_from_image(image_path, classe_id)
    print(json.dumps(result))


if __name__ == "__main__":
    main()