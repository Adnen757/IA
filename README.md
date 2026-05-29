# 🎬 Système de Caméra Raspberry Pi à Distance

Ce projet permet de contrôler une caméra Raspberry Pi depuis un PC distant via une connexion socket.

## 📋 Fichiers nécessaires

### Sur la Raspberry Pi :
- `camera_server.py` - Serveur principal qui contrôle la caméra
- `requirements.txt` - Dépendances Python
- `start_camera_server.sh` - Script de démarrage automatique

### Sur le PC :
- `camera_client.py` - Client pour contrôler la caméra

## 🚀 Installation et Configuration

### 1. Sur la Raspberry Pi :

```bash
# Copier les fichiers sur la Raspberry Pi
scp camera_server.py requirements.txt start_camera_server.sh pi@192.168.1.21:~/camera/

# Se connecter à la Raspberry Pi
ssh pi@192.168.1.21

# Installer les dépendances
cd ~/camera
pip3 install -r requirements.txt

# Rendre le script exécutable
chmod +x start_camera_server.sh
```

### 2. Sur le PC :

```bash
# Le client utilise les bibliothèques standard Python
# Pas d'installation supplémentaire nécessaire
```

## 🎯 Utilisation

### Démarrer le serveur sur Raspberry Pi :

```bash
# Méthode 1: Script automatique
./start_camera_server.sh

# Méthode 2: Manuel
python3 camera_server.py
```

### Lancer le client sur PC :

```bash
python3 camera_client.py
```

## 📱 Menu du Client

Le client propose un menu interactif :
1. **Démarrer la caméra** - Active la caméra sur Raspberry Pi
2. **Arrêter la caméra** - Désactive la caméra
3. **Vérifier le statut** - Affiche l'état du serveur et de la caméra
4. **Quitter** - Ferme la connexion

## 🔧 Configuration

### Modifier l'IP de la Raspberry Pi :

Dans `camera_client.py` :
```python
RASPBERRY_PI_IP = "192.168.1.21"  # Remplacer par votre IP
PORT = 5899
```

### Modifier le port du serveur :

Dans `camera_server.py` :
```python
def __init__(self, host='0.0.0.0', port=5899):
    self.host = host
    self.port = port  # Modifier si nécessaire
```

## 🎮 Commandes Supportées

| Commande | Description | Réponse |
|----------|-------------|---------|
| `start_camera` | Démarre la caméra et affiche le preview | `{"status": "success", "message": "Caméra démarrée"}` |
| `stop_camera` | Arrête la caméra et ferme les fenêtres | `{"status": "success", "message": "Caméra arrêtée"}` |
| `get_status` | Vérifie l'état du système | `{"status": "success", "camera_active": true, "server_running": true}` |
| `quit` | Arrête le serveur proprement | `{"status": "success", "message": "Serveur arrêté"}` |

## 🛠️ Dépannage

### Erreurs communes :

1. **"Connexion refusée"**
   - Vérifiez que le serveur est démarré sur la Raspberry Pi
   - Vérifiez l'IP et le port dans le client

2. **"Caméra non trouvée"**
   - Assurez-vous que la caméra est bien connectée
   - Activez la caméra avec `sudo raspi-config`

3. **"Permission refusée"**
   - Ajoutez votre utilisateur au groupe `video` : `sudo usermod -a -G video $USER`
   - Redémarrez la Raspberry Pi

### Vérifier l'IP de la Raspberry Pi :

```bash
# Sur la Raspberry Pi
hostname -I
# ou
ip addr show
```

### Tester la caméra localement :

```bash
# Sur la Raspberry Pi
python3 -c "
from picamera2 import Picamera2
import cv2
picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration())
picam2.start()
while True:
    frame = picam2.capture_array()
    cv2.imshow('Test', frame)
    if cv2.waitKey(1) == ord('q'):
        break
cv2.destroyAllWindows()
"
```

## 🔄 Intégration avec votre modèle IA

Pour intégrer avec votre modèle IA existant :

```python
# Dans votre script principal
from camera_client import CameraClient

# Créer le client
client = CameraClient("192.168.1.21", 5899)

# Se connecter et démarrer la caméra
if client.connect():
    client.start_camera()
    
    # Votre code de traitement IA ici...
    
    # Arrêter proprement
    client.stop_camera()
    client.disconnect()
```

## 📝 Notes

- Le serveur écoute sur toutes les interfaces (`0.0.0.0`)
- Le port par défaut est `5899` (modifiable)
- La caméra s'affiche sur la Raspberry Pi, pas sur le PC
- Le preview s'arrête avec la touche 'q' sur la Raspberry Pi
- Le support multi-clients est implémenté

## 🎬 Démo

1. Lancez `camera_server.py` sur la Raspberry Pi
2. Lancez `camera_client.py` sur le PC
3. Choisissez "Démarrer la caméra" dans le menu
4. La caméra s'ouvre automatiquement sur la Raspberry Pi
5. Sur la Raspberry Pi, appuyez sur 'q' pour fermer le preview
6. Sur le PC, choisissez "Arrêter la caméra" pour arrêter complètement
