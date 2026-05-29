#!/usr/bin/env python3
"""
Serveur de caméra pour Raspberry Pi
Reçoit les commandes du PC et contrôle la caméra
"""

import socket
import threading
import json

import base64
import sys
from picamera2 import Picamera2
import cv2
import numpy as np
import io
import time

class CameraServer:
    def __init__(self, host='0.0.0.0', port=5899):
        self.host = host
        self.port = port
        self.server_socket = None
        self.client_socket = None
        self.picam2 = None
        self.camera_active = False
        self.running = False
        self.streaming_mode = False
        
        # Initialiser la caméra
        self.init_camera()
    
    def init_camera(self):
        """Initialiser la caméra Raspberry Pi"""
        try:
            self.picam2 = Picamera2()
            # Configuration pour la capture vidéo
            config = self.picam2.create_preview_configuration(
                main={"size": (640, 480), "format": "XRGB8888"},
                lores={"size": (320, 240), "format": "YUV420"}
            )
            self.picam2.configure(config)
            print("✅ Caméra initialisée avec succès")
        except Exception as e:
            print(f"❌ Erreur d'initialisation de la caméra: {e}")
            sys.exit(1)
    
    def start_camera(self):
        """Démarrer la caméra"""
        try:
            if not self.camera_active:
                self.picam2.start()
                self.camera_active = True
                print("📷 Caméra démarrée")
                return True
        except Exception as e:
            print(f"❌ Erreur de démarrage de la caméra: {e}")
            return False
        return False
    
    def stop_camera(self):
        """Arrêter la caméra"""
        try:
            if self.camera_active:
                self.picam2.stop()
                self.camera_active = False
                print("🛑 Caméra arrêtée")
                # Fermer toutes les fenêtres OpenCV
                cv2.destroyAllWindows()
        except Exception as e:
            print(f"❌ Erreur d'arrêt de la caméra: {e}")
    
    def capture_frame(self):
        """Capturer une frame et la convertir en base64"""
        try:
            if self.camera_active:
                # Capturer une frame
                frame = self.picam2.capture_array()
                
                # Convertir en format OpenCV (BGR)
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
                # Encoder en JPEG
                _, buffer = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                frame_bytes = buffer.tobytes()
                
                # Encoder en base64
                frame_base64 = base64.b64encode(frame_bytes).decode('utf-8')
                return frame_base64
        except Exception as e:
            print(f"❌ Erreur de capture: {e}")
        return None
    
    def show_camera_preview(self):
        """Afficher le preview de la caméra dans une fenêtre"""
        try:
            while self.camera_active and self.running:
                frame = self.picam2.capture_array()
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                
                cv2.imshow("Camera Raspberry Pi", frame_bgr)
                
                # Quitter avec 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
                time.sleep(0.033)  # ~30 FPS
                
        except Exception as e:
            print(f"❌ Erreur preview: {e}")
        finally:
            cv2.destroyAllWindows()
    
    def handle_client(self, conn, addr):
        """Gérer les commandes du client"""
        print(f"📞 Client connecté: {addr}")
        self.client_socket = conn
        
        try:
            while self.running:
                data = conn.recv(4096)
                if not data:
                    break
                
                try:
                    command = json.loads(data.decode('utf-8'))
                    response = self.process_command(command)
                    
                    # Envoyer la réponse avec un saut de ligne comme délimiteur
                    conn.sendall(json.dumps(response).encode('utf-8') + b'\n')
                    
                except json.JSONDecodeError:
                    print(f"❌ Commande invalide reçue: {data}")
                    conn.sendall(json.dumps({"status": "error", "message": "Commande invalide"}).encode('utf-8') + b'\n')
                
        except Exception as e:
            print(f"❌ Erreur de communication: {e}")
        finally:
            print(f"📞 Client déconnecté: {addr}")
            self.client_socket = None
    
    def process_command(self, command):
        """Traiter les commandes reçues"""
        cmd = command.get('command', '')
        
        if cmd == 'start_camera':
            success = self.start_camera()
            if success:
                # Démarrer le preview dans un thread séparé
                preview_thread = threading.Thread(target=self.show_camera_preview, daemon=True)
                preview_thread.start()
            return {"status": "success" if success else "error", "message": "Caméra démarrée" if success else "Erreur démarrage"}
        
        elif cmd == 'start_streaming':
            success = self.start_camera()
            if success:
                # Mode streaming pour reconnaissance faciale
                self.streaming_mode = True
                return {"status": "success", "message": "Streaming démarré"}
            return {"status": "error", "message": "Erreur démarrage streaming"}
        
        elif cmd == 'get_frame':
            frame_data = self.capture_frame()
            if frame_data:
                return {
                    "status": "success", 
                    "message": "Frame capturée",
                    "frame_data": frame_data,
                    "frame_size": len(frame_data)
                }
            else:
                return {"status": "error", "message": "Erreur capture"}
        
        elif cmd == 'stop_camera':
            self.stop_camera()
            self.streaming_mode = False
            return {"status": "success", "message": "Caméra arrêtée"}
        
        elif cmd == 'capture_frame':
            frame_data = self.capture_frame()
            if frame_data:
                return {
                    "status": "success", 
                    "message": "Frame capturée",
                    "frame_size": len(frame_data)
                }
            else:
                return {"status": "error", "message": "Erreur capture"}
        
        elif cmd == 'get_status':
            return {
                "status": "success",
                "camera_active": self.camera_active,
                "server_running": self.running
            }
        
        elif cmd == 'quit':
            self.stop_camera()
            self.running = False
            return {"status": "success", "message": "Serveur arrêté"}
        
        else:
            return {"status": "error", "message": f"Commande inconnue: {cmd}"}
    
    def start_server(self):
        """Démarrer le serveur"""
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(5)
            
            self.running = True
            print(f"🚀 Serveur démarré sur {self.host}:{self.port}")
            print("⏳ En attente de connexion...")
            
            while self.running:
                try:
                    conn, addr = self.server_socket.accept()
                    # Gérer chaque client dans un thread séparé
                    client_thread = threading.Thread(
                        target=self.handle_client, 
                        args=(conn, addr),
                        daemon=True
                    )
                    client_thread.start()
                    
                except socket.error as e:
                    if self.running:
                        print(f"❌ Erreur d'acceptation: {e}")
                    break
                    
        except Exception as e:
            print(f"❌ Erreur du serveur: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Nettoyage des ressources"""
        print("🧹 Nettoyage en cours...")
        self.running = False
        self.stop_camera()
        
        if self.client_socket:
            self.client_socket.close()
        
        if self.server_socket:
            self.server_socket.close()
        
        print("✅ Serveur arrêté")

def main():
    """Point d'entrée principal"""
    print("🎬 Serveur de Caméra Raspberry Pi")
    print("=" * 40)
    
    # Créer et démarrer le serveur
    server = CameraServer()
    
    try:
        server.start_server()
    except KeyboardInterrupt:
        print("\n⏹️  Interruption par l'utilisateur")
        server.cleanup()
    except Exception as e:
        print(f"❌ Erreur fatale: {e}")
        server.cleanup()

if __name__ == "__main__":
    main()
