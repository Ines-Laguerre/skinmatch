# ADR 001 — Héberger la production sur Hugging Face Spaces

- **Statut :** accepté
- **Date :** 4 décembre 2026

## Contexte

La solution doit tourner en production à une URL publique, filmable, et se déployer automatiquement après validation par les tests. Elle compte quatre services Docker : l'interface Streamlit et trois API FastAPI (acné, type de peau, recommandation). Les deux API de vision ont besoin de torch et de mediapipe ; l'API de recommandation construit un index ChromaDB au démarrage et appelle Groq.

Contraintes : livraison sous trois jours, budget minimal, aucun secret ni poids de modèle dans git.

## Décision

1. **Un Space Docker par service** sur Hugging Face (`InesLgr/glowup-app`, `glowup-acne`, `glowup-oily`, `glowup-product`), sur le CPU de base (2 vCPU, 16 Go).
2. **Les poids des modèles dans un dépôt de modèles Hugging Face** (`InesLgr/glowup-models`), téléchargés par les API au démarrage. La version servie est choisie par la variable `MODEL_REVISION` (une étiquette comme `v1`).
3. **Un script de déploiement unique**, `deploy/deploy_spaces.py`, lancé à la main ou par le workflow GitHub Actions `cd.yml` après le passage des tests. Il n'envoie que les fichiers suivis par git.

## Alternatives écartées

| Option | Raison de l'écarter |
|---|---|
| Serveur EC2 avec `docker compose` (crédit AWS) | Plus de mise en place (réseau, SSH, mises à jour système, HTTPS) pour un gain nul sur la démo, avec trois jours de délai. |
| Offres gratuites type Render | Environ 512 Mo de mémoire : insuffisant pour torch, mediapipe et le modèle d'embeddings. |
| Poids copiés à la main dans chaque Space | Pas de versioning des poids, rollback manuel, étape cachée hors du dépôt. |

## Conséquences

- **Coût :** l'hébergement de Spaces Docker exige l'abonnement PRO (9 $/mois, sans engagement), découvert au premier déploiement. Le CPU de base reste sans frais supplémentaires.
- **Rollback :** revenir à un modèle précédent consiste à changer `MODEL_REVISION` dans les réglages du Space, puis à le redémarrer. Aucune reconstruction d'image.
- **Déploiement :** un push qui ne modifie pas le dossier d'un service ne reconstruit pas son Space (pas de commit vide).
- **Sécurité :** les conteneurs tournent sous un utilisateur non root (uid 1000, imposé par les Spaces). La clé Groq est un secret du Space ; le jeton Hugging Face est un secret GitHub.
- **Limites assumées :**
  - les API sont publiques et sans authentification ; un vrai produit ajouterait un jeton d'accès ;
  - un Space peut être mis en veille après une période sans trafic et met alors quelques minutes à se réveiller ;
  - l'index ChromaDB est reconstruit à chaque redémarrage (quelques minutes) ;
  - une seule instance par service : le passage à l'échelle demanderait plusieurs réplicas derrière un répartiteur de charge (Kubernetes, service managé).
