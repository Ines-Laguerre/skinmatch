# Cahier des charges — GlowUp AI

- **Version :** 1.0, 7 décembre 2026
- **Autrice :** Inès Laguerre
- **Périmètre :** application de diagnostic de peau et de recommandation de soins, et sa chaîne MLOps (déploiement, monitoring, réentraînement).

## 1. Contexte et besoin

Choisir un soin de la peau sans connaître son type de peau mène à des achats inutiles, à de la frustration, parfois à l'aggravation d'une acné ou d'une sécheresse. Les conseils personnalisés existent (dermatologue, conseiller en magasin) mais sont coûteux ou orientés vers une marque.

**Objectif :** à partir d'un selfie et de quelques préférences, indiquer à l'utilisateur son type de peau (sèche, normale, grasse) et la présence d'acné, puis lui recommander un produit adapté et une routine matin-soir, en expliquant pourquoi.

**Ce que l'application n'est pas :** un dispositif médical. Le résultat est indicatif ; une acné sévère relève d'un dermatologue.

**Utilisateurs :** grand public, adulte, sans compte ni connaissance technique, sur ordinateur ou mobile. **Exploitants :** une ingénieure IA qui maintient les modèles, surveille la production et décide des mises en production.

## 2. Besoins fonctionnels

| # | Besoin | Priorité |
|---|---|---|
| F1 | Importer un selfie (JPEG ou PNG) | Indispensable |
| F2 | Détecter le type de peau : sèche, normale, grasse | Indispensable |
| F3 | Détecter la présence d'acné | Indispensable |
| F4 | Saisir des préférences : formulation (vegan, clean, bio), origine française, type de produit, budget | Indispensable |
| F5 | Recommander un produit du catalogue adapté au diagnostic et aux préférences, avec une explication en français | Indispensable |
| F6 | Proposer une routine matin-soir complète | Important |
| F7 | Recueillir l'avis de l'utilisateur sur le diagnostic et le produit | Indispensable (sert au monitoring) |
| F8 | Avec consentement explicite, conserver la photo labellisée pour améliorer le modèle | Important |
| F9 | Permettre à l'utilisateur de faire supprimer son avis et sa photo | Indispensable (RGPD) |
| F10 | Pour l'exploitante : voir l'état du modèle en production et les alertes | Indispensable |

## 3. Besoins techniques

### Modèles

| # | Exigence | Cible |
|---|---|---|
| T1 | F1 pondéré du modèle de type de peau, sur un jeu de test jamais vu à l'entraînement | ≥ 0,90 |
| T2 | F1 pondéré du modèle d'acné | ≥ 0,90 |
| T3 | Même prétraitement à l'entraînement et en production (détection et recadrage du visage) | Une seule fonction partagée |
| T4 | Entraînement reproductible par script, paramètres et métriques tracés | Graine fixée, MLflow |
| T5 | Modèles légers, inférence sans GPU | CPU, quelques secondes par photo |

### Plateforme et exploitation

| # | Exigence |
|---|---|
| T6 | Application accessible à une URL publique en HTTPS |
| T7 | Services découplés (une API par modèle, une pour la recommandation, une pour la journalisation), documentés (OpenAPI) et testés |
| T8 | Tests automatiques à chaque modification du code ; déploiement automatique après fusion sur la branche principale |
| T9 | Journalisation des prédictions et des feedbacks ; la journalisation ne doit jamais faire échouer une prédiction |
| T10 | Suivi de la dérive des données et de la performance, avec alerte quand un seuil est franchi |
| T11 | Réentraînement automatisé, déclenché par l'arrivée de nouvelles données ou à la main, avec comparaison à la version en production |
| T12 | Versioning des modèles et retour à la version précédente en quelques minutes |
| T13 | Aucun secret, aucune donnée personnelle dans le dépôt de code |
| T14 | Un développeur doit pouvoir lancer le projet depuis un clone vierge à l'aide du README |

### Montée en charge

La cible de démonstration est de quelques dizaines d'utilisateurs simultanés. L'architecture doit pouvoir évoluer sans réécriture : services sans état, modèles chargés au démarrage, stockage externe (S3).

## 4. Besoins économiques

Contrainte : un budget de projet personnel, proche de zéro, sans engagement de durée.

| Poste | Choix | Coût mensuel |
|---|---|---|
| Hébergement des 5 services | Hugging Face Spaces (CPU de base), abonnement PRO requis pour les Spaces Docker | 9 $ (résiliable à tout moment) |
| Stockage des logs et photos | AWS S3, région eu-north-1, quelques Mo | < 0,10 $ (couvert par le crédit gratuit AWS) |
| LLM | Groq, `openai/gpt-oss-120b`, offre gratuite (limites de débit) | 0 $ |
| CI/CD | GitHub Actions (quota gratuit) | 0 $ |
| Réentraînement | Poste local (Mac, GPU Apple) | 0 $ |
| Données | Jeux publics Kaggle et images générées avec Gemini | 0 $ |
| **Total** | | **≈ 9 $ par mois** |

**Hors démonstration** (estimations, voir aussi `docs/budget.md`) : le premier poste à grossir serait le LLM, au token, avec deux appels par recommandation ; puis l'hébergement (réplicas, instances plus puissantes) ; et un serveur pour le réentraînement.

## 5. Données personnelles (RGPD)

Une photo de visage analysée pour en déduire des caractéristiques de peau est une donnée sensible : la protection doit être renforcée.

| Exigence | Mise en œuvre |
|---|---|
| Minimisation | Ni compte, ni nom, ni e-mail. Pour chaque prédiction, seules la classe prédite, la confiance et des statistiques de l'image (luminosité, contraste, netteté, couleurs moyennes) sont journalisées, jamais la photo. |
| Consentement explicite | La photo n'est conservée que si l'utilisateur coche une case dédiée, qui en explique l'usage (amélioration du modèle) et la durée. Sans case cochée, le logger refuse l'image. |
| Durée de conservation | 90 jours, appliquée automatiquement par une règle d'expiration S3. |
| Droit à l'effacement | Une référence est affichée après l'envoi ; elle permet de supprimer avis et photo depuis l'application. |
| Sécurité | Bucket privé, chiffré au repos ; un seul service détient les accès, avec des droits limités au bucket ; HTTPS. |
| Sous-traitants | Hugging Face (hébergement), AWS (stockage, UE), Groq (LLM : ne reçoit que le diagnostic et les préférences, jamais la photo). |

## 6. Accessibilité

Exigence : l'application doit être utilisable par des personnes en situation de handicap (visuel, moteur, cognitif) et le modèle doit fonctionner de manière équitable pour tous les utilisateurs. Référentiel visé : WCAG 2.1 niveau AA (base du RGAA).

### Interface

| # | Exigence | Mise en œuvre | État |
|---|---|---|---|
| A1 | Contraste du texte ≥ 4,5:1 | Texte principal #3C2A21 sur fond #FFF9F4 : 13:1 ; boutons blanc sur #3C2A21 : 13,6:1 | Conforme |
| A2 | Contraste des titres de section | Titres « 01 — VOTRE SELFIE »… en #7A6359 sur fond #FFF9F4 : 5,3:1 (2,4:1 avant correction) | Conforme |
| A3 | Information jamais portée par la couleur seule | Résultats affichés en texte (« Votre type de peau : Grasse », « Est-elle acnéique ? Oui / Non ») ; alertes du monitoring en texte | Conforme |
| A4 | Navigation au clavier | Composants Streamlit natifs (import de fichier, cases, listes, boutons), atteignables à la tabulation | Conforme, à confirmer par un test avec lecteur d'écran |
| A5 | Champs et images légendés | Champ d'import libellé ; photo affichée avec la légende « Photo importée » ; case de consentement avec texte explicite | Conforme |
| A6 | Structure lisible par un lecteur d'écran | Titres de section en vrais titres HTML (`h2`), navigables au lecteur d'écran | Conforme |
| A7 | Langage simple | Textes courts en français, y compris le type de peau (« Sèche », « Normale », « Grasse ») ; explication du produit en langage courant | Conforme |
| A8 | Utilisable sur mobile et avec zoom | Mise en page centrée sur une colonne, responsive par défaut | Conforme |

### Modèle

| # | Exigence | Mise en œuvre | État |
|---|---|---|---|
| A9 | Performance équitable selon la teinte de peau (échelle de Fitzpatrick) | Le jeu de données n'est pas annoté par teinte : l'écart de performance n'est pas mesurable aujourd'hui | **Non couvert** : annoter un échantillon de test par phototype et comparer le F1 par groupe |
| A10 | Robustesse aux photos difficiles (sombres, floues, mal cadrées), fréquentes avec une déficience visuelle ou motrice | Recadrage automatique du visage ; l'API renvoie `face_detected` ; taux de visages détectés, luminosité et netteté suivis par le monitoring, avec alerte | Partiel : l'utilisateur est prévenu quand aucun visage n'est détecté, avec un conseil pour reprendre la photo ; l'exploitante est alertée par le monitoring ; le modèle lui-même n'est pas encore entraîné sur de telles photos |
| A11 | Le résultat ne doit pas être présenté comme un diagnostic médical | Mention sous les résultats : résultat indicatif, pas un diagnostic médical, consulter un dermatologue en cas de doute | Conforme |

## 7. Critères d'acceptation et conformité

| Exigence | Réalisation | Où le vérifier | État |
|---|---|---|---|
| F1–F6 | Parcours complet dans l'application publique | https://ineslgr-glowup-app.hf.space | Conforme |
| F7–F9 | Formulaire d'avis, consentement, référence et suppression | Application, `docs/api.md` (logger) | Conforme |
| F10 | Page Monitoring : indicateurs, alertes, rapport Evidently | Application, page Monitoring ; ADR 003 | Conforme |
| T1 | F1 pondéré de test 0,978 (version en production, v2) | MLflow, ADR 004 | Conforme |
| T2 | F1 pondéré de validation 0,982 ; acné légère moins bien détectée | `README.md`, notebook acné | Conforme, avec réserve : mesure sur la validation, pas sur un test indépendant |
| T3–T4 | `oily/predict.py` partagé ; `oily/train.py` avec tuning, MLflow | `README.md`, section Training | Conforme |
| T6–T7 | 5 Spaces publics ; 4 API documentées et testées | `docs/api.md`, `tests/` | Conforme |
| T8 | CI sur chaque push et pull request ; CD vers les Spaces après fusion sur `main` | `.github/workflows/` ; ADR 001 | Conforme |
| T9 | Logger S3, appels en tâche de fond, erreurs ignorées | ADR 002 | Conforme |
| T10 | Evidently (dérive) et règles d'alerte (confiance, visage détecté, avis utilisateurs) | ADR 003 | Conforme |
| T11–T12 | DAG Airflow, promotion humaine, rollback par étiquette | ADR 004 | Conforme |
| T13 | `.env` ignoré, secrets GitHub et Hugging Face | `.gitignore`, ADR 001 | Conforme |
| T14 | README d'installation et de déploiement | `README.md` | Conforme |
| A1–A11 | Voir section 6 | | Partiel : A9 non couvert, A10 partiel |

## 8. Limites connues et évolutions

- **Données générées :** le modèle de type de peau est entraîné en grande partie sur des images générées par Gemini. Les vraies photos sont plus sombres et plus nettes ; le monitoring rend cet écart visible. Il faut collecter de vraies photos (avec consentement) pour confirmer la généralisation : c'est le rôle de la boucle de réentraînement.
- **Jeu de test petit (138 images)** : un écart de 1 à 2 points de F1 n'est pas significatif, d'où une mise en production décidée par un humain.
- **Acné légère** mal détectée par le modèle d'acné.
- **Montée en charge :** chaque service tourne sur un seul conteneur. Pour un trafic multiplié par 100 : plusieurs réplicas derrière un répartiteur de charge (Kubernetes, autoscaling sur la charge CPU), cache des recommandations fréquentes, offre payante du LLM, et calcul périodique du monitoring au lieu d'un calcul à chaque consultation.
- **Réentraînement local :** Airflow tourne sur le poste de l'exploitante ; à déplacer sur un serveur dédié.
