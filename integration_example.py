#!/usr/bin/env python3
"""
Exemple d'intégration avec votre modèle IA existant
Ce script montre comment intégrer le contrôle de caméra avec votre système IA
"""

import time
import threading
from camera_client import CameraClient

class AIWithCamera:
    def __init__(self, raspberry_pi_ip="192.168.1.21", port=5899):
        self.camera_client = CameraClient(raspberry_pi_ip, port)
        self.camera_active = False
        self.ai_running = False
        
    def start_system(self):
        """Démarrer le système complet (IA + Caméra)"""
        print("🤖 Démarrage du système IA avec caméra...")
        
        # 1. Se connecter à la Raspberry Pi
        if not self.camera_client.connect():
            print("❌ Impossible de se connecter à la Raspberry Pi")
            return False
        
        # 2. Démarrer la caméra
        if not self.camera_client.start_camera():
            print("❌ Impossible de démarrer la caméra")
            return False
        
        self.camera_active = True
        self.ai_running = True
        print("✅ Système démarré avec succès")
        
        # 3. Démarrer votre modèle IA dans un thread séparé
        ai_thread = threading.Thread(target=self.run_ai_model, daemon=True)
        ai_thread.start()
        
        return True
    
    def run_ai_model(self):
        """Votre modèle IA existant s'exécute ici"""
        print("🧠 Modèle IA en cours d'exécution...")
        
        # Remplacez ceci par votre code IA existant
        while self.ai_running:
            try:
                # Votre logique de traitement IA ici
                # Par exemple : traitement d'images, reconnaissance faciale, etc.
                
                # Simuler un traitement
                time.sleep(2)
                print("🔄 Traitement IA en cours...")
                
                # Vous pouvez ajouter ici votre logique pour capturer
                # et traiter les images de la caméra
                
            except Exception as e:
                print(f"❌ Erreur dans le modèle IA: {e}")
                break
    
    def stop_system(self):
        """Arrêter proprement le système"""
        print("⏹️ Arrêt du système...")
        
        self.ai_running = False
        
        # Arrêter la caméra
        if self.camera_active:
            self.camera_client.stop_camera()
            self.camera_active = False
        
        # Se déconnecter
        self.camera_client.disconnect()
        
        print("✅ Système arrêté")
    
    def get_system_status(self):
        """Obtenir le statut complet du système"""
        status = self.camera_client.get_status()
        if status:
            print(f"📊 Statut du système:")
            print(f"   - IA active: {self.ai_running}")
            print(f"   - Caméra active: {status.get('camera_active', False)}")
            print(f"   - Serveur actif: {status.get('server_running', False)}")
        return status

def main():
    """Point d'entrée principal"""
    print("🎯 Système IA avec Caméra Raspberry Pi")
    print("=" * 50)
    
    # Configuration
    RASPBERRY_PI_IP = "192.168.1.21"  # IP de votre Raspberry Pi
    PORT = 5899
    
    # Créer le système
    ai_system = AIWithCamera(RASPBERRY_PI_IP, PORT)
    
    try:
        # Démarrer le système
        if ai_system.start_system():
            print("\n📋 Menu:")
            print("1. Vérifier le statut")
            print("2. Arrêter le système")
            print("3. Quitter")
            
            while ai_system.ai_running:
                choice = input("\n👉 Choisissez une option (1-3): ").strip()
                
                if choice == '1':
                    ai_system.get_system_status()
                elif choice == '2':
                    ai_system.stop_system()
                    break
                elif choice == '3':
                    break
                else:
                    print("❌ Option invalide")
                
                time.sleep(0.5)
    
    except KeyboardInterrupt:
        print("\n⏹️ Interruption par l'utilisateur")
    finally:
        ai_system.stop_system()

if __name__ == "__main__":
    main()
