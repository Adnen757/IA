#!/usr/bin/env python3
"""
Client PC pour contrôler la caméra Raspberry Pi
Envoie les commandes et reçoit les données de la caméra
"""

import socket
import json
import cv2
import numpy as np
import time
import threading
import base64

class CameraClient:
    def __init__(self, host='192.168.1.18', port=5899):
        self.host = host
        self.port = port
        self.socket = None
        self.connected = False
        
    def connect(self):
        """Se connecter au serveur Raspberry Pi"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.settimeout(10)  # Timeout de 10 secondes
            self.socket.connect((self.host, self.port))
            self.connected = True
            print(f"[SUCCESS] Connecté au serveur {self.host}:{self.port}")
            return True
        except Exception as e:
            print(f"[ERROR] Erreur de connexion: {e}")
            self.connected = False
            return False
    
    def disconnect(self):
        """Se déconnecter du serveur"""
        if self.socket:
            try:
                self.send_command('quit')
                self.socket.close()
            except:
                pass
            finally:
                self.socket = None
                self.connected = False
                print("[INFO] Déconnecté du serveur")
    
    def send_command(self, command, **params):
        """Envoyer une commande au serveur"""
        if not self.connected:
            print("[ERROR] Non connecté au serveur")
            return None
        
        try:
            message = {"command": command, **params}
            self.socket.sendall(json.dumps(message).encode('utf-8'))
            
            # Recevoir la réponse (jusqu'au saut de ligne)
            response_data = b""
            while b'\n' not in response_data:
                chunk = self.socket.recv(4096)
                if not chunk:
                    break
                response_data += chunk
                
            if response_data:
                return json.loads(response_data.decode('utf-8').strip())
            return None
        except Exception as e:
            print(f"[ERROR] Erreur d'envoi de commande: {e}")
            self.connected = False
            return None
    
    def start_camera(self):
        """Démarrer la caméra sur la Raspberry Pi"""
        print("[INFO] Démarrage de la caméra...")
        response = self.send_command('start_camera')
        if response and response.get('status') == 'success':
            print("[SUCCESS] Caméra démarrée avec succès")
            return True
        else:
            err_msg = response.get('message', 'Erreur inconnue') if response else 'Pas de reponse du serveur'
            print(f"[ERROR] Erreur: {err_msg}")
            return False
    
    def stop_camera(self):
        """Arrêter la caméra sur la Raspberry Pi"""
        print("[INFO] Arrêt de la caméra...")
        response = self.send_command('stop_camera')
        if response and response.get('status') == 'success':
            print("[SUCCESS] Caméra arrêtée avec succès")
            return True
        else:
            err_msg = response.get('message', 'Erreur inconnue') if response else 'Pas de reponse du serveur'
            print(f"[ERROR] Erreur: {err_msg}")
            return False
    
    def get_status(self):
        """Obtenir le statut du serveur et de la caméra"""
        response = self.send_command('get_status')
        if response and response.get('status') == 'success':
            status = response
            print(f"[INFO] Statut:")
            print(f"   - Serveur actif: {status.get('server_running', False)}")
            print(f"   - Caméra active: {status.get('camera_active', False)}")
            return status
        else:
            err_msg = response.get('message', 'Erreur inconnue') if response else 'Pas de reponse du serveur'
            print(f"[ERROR] Erreur: {err_msg}")
            return None
            
    def start_streaming(self):
        """Démarrer le mode streaming pour reconnaissance faciale"""
        print("[INFO] Démarrage du streaming vidéo...")
        response = self.send_command('start_streaming')
        if response and response.get('status') == 'success':
            print("[SUCCESS] Streaming démarré avec succès")
            return True
        else:
            err_msg = response.get('message', 'Erreur inconnue') if response else 'Pas de reponse du serveur'
            print(f"[ERROR] Erreur: {err_msg}")
            return False
    
    def get_frame(self):
        """Capturer une frame depuis la Raspberry Pi et la décoder"""
        response = self.send_command('get_frame')
        if response and response.get('status') == 'success':
            frame_data = response.get('frame_data')
            if frame_data:
                # Décoder la frame base64
                frame_bytes = base64.b64decode(frame_data)
                # Convertir en image OpenCV
                frame_array = np.frombuffer(frame_bytes, dtype=np.uint8)
                frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
                return frame
        return None

def main():
    """Point d'entrée principal pour le client"""
    print("[INFO] Client de Caméra Raspberry Pi")
    print("=" * 40)
    
    # Configuration (à adapter selon votre réseau)
    RASPBERRY_PI_IP = "192.168.1.23"  # IP de votre Raspberry Pi
    PORT = 5899
    print(f"[INFO] Connexion a la Raspberry Pi ({RASPBERRY_PI_IP})...")
    
    client = CameraClient(RASPBERRY_PI_IP, PORT)
    
    try:
        # Se connecter au serveur
        if not client.connect():
            print("[ERROR] Impossible de se connecter au serveur")
            return
        
        # Menu interactif
        while True:
            print("\n" + "=" * 40)
            print("📋 Menu:")
            print("1. Démarrer la caméra")
            print("2. Arrêter la caméra")
            print("3. Vérifier le statut")
            print("4. Quitter")
            print("=" * 40)
            
            choice = input("👉 Choisissez une option (1-4): ").strip()
            
            if choice == '1':
                client.start_camera()
                time.sleep(1)  # Attendre que la caméra démarre
                
            elif choice == '2':
                client.stop_camera()
                
            elif choice == '3':
                client.get_status()
                
            elif choice == '4':
                break
                
            else:
                print("❌ Option invalide")
            
            # Attendre un peu avant le prochain menu
            time.sleep(0.5)
    
    except KeyboardInterrupt:
        print("\n⏹️  Interruption par l'utilisateur")
    finally:
        client.disconnect()

if __name__ == "__main__":
    main()
