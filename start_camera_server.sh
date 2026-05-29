#!/bin/bash
# Script de démarrage automatique du serveur de caméra sur Raspberry Pi

echo "🎬 Démarrage du serveur de caméra Raspberry Pi"
echo "============================================="

# Vérifier si Python3 est installé
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 n'est pas installé. Veuillez l'installer d'abord."
    exit 1
fi

# Vérifier si les dépendances sont installées
echo "📦 Vérification des dépendances..."
python3 -c "import picamera2, cv2, numpy" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "⚠️  Dépendances manquantes. Installation en cours..."
    pip3 install -r requirements.txt
    if [ $? -ne 0 ]; then
        echo "❌ Erreur lors de l'installation des dépendances"
        exit 1
    fi
fi

# Créer le répertoire de logs s'il n'existe pas
mkdir -p logs

# Démarrer le serveur
echo "🚀 Démarrage du serveur de caméra..."
python3 camera_server.py

echo "📝 Serveur arrêté"
