"""Page Monitoring : dérive des données, santé du modèle et alertes, calculées par le logger."""

import requests
from feedback import LOGGER_URL

import streamlit as st

PERIODS = {"24 heures": 1, "7 jours": 7, "30 jours": 30}


@st.cache_data(ttl=60, show_spinner=False)
def fetch_monitoring(days: int, html: bool) -> dict | None:
    try:
        response = requests.get(
            f"{LOGGER_URL}/monitoring",
            params={"days": days, "html": html},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.0%}"


def render_alerts(result: dict) -> None:
    if not result["enough_data"]:
        st.info(
            f"Pas assez de données : {result['n_predictions']} prédiction(s) sur la période, "
            "il en faut au moins 5 pour analyser la dérive."
        )
        return
    alerts = result["alerts"]
    if not alerts:
        st.success(
            "Aucune alerte : le modèle se comporte comme sur ses données de référence."
        )
        return
    st.error(f"Alerte : {len(alerts)} indicateur(s) hors seuil sur la période")
    for alert in alerts:
        st.markdown(
            f"- {alert['message']} (valeur {alert['value']}, seuil {alert['threshold']})"
        )


def render_metrics(result: dict) -> None:
    metrics = result["metrics"]
    cols = st.columns(3)
    cols[0].metric("Prédictions", result["n_predictions"])
    cols[1].metric("Confiance moyenne", percent(metrics.get("mean_confidence")))
    cols[2].metric("Visages détectés", percent(metrics.get("face_detected_rate")))
    cols = st.columns(3)
    cols[0].metric("Feedbacks", result["n_feedbacks"])
    cols[1].metric("Bonnes réponses (feedback)", percent(result["feedback_accuracy"]))
    cols[2].metric("Photos labellisées", result["labeled_images"])
    status = "prêt" if result["retraining_ready"] else "en attente"
    st.markdown(
        f"**Réentraînement : {status}** ({result['labeled_images']} photo(s) labellisée(s), seuil : 5)."
    )
    if result["drifted_columns"]:
        st.markdown(f"Colonnes en dérive : {', '.join(result['drifted_columns'])}.")
    if metrics.get("prediction_distribution"):
        st.markdown("**Répartition des types de peau prédits**")
        st.table(
            {
                "Type de peau": list(metrics["prediction_distribution"]),
                "Part": [
                    percent(v) for v in metrics["prediction_distribution"].values()
                ],
            }
        )


st.set_page_config(page_title="GlowUp AI — Monitoring", layout="wide")
st.title("Monitoring du modèle de type de peau")
st.caption(
    "Compare les photos reçues en production aux données d'entraînement (Evidently) "
    "et vérifie la santé du modèle. Statistiques agrégées uniquement, aucune photo affichée."
)

period = st.radio("Période analysée", list(PERIODS), index=1, horizontal=True)
result = fetch_monitoring(PERIODS[period], html=False)
if result is None:
    st.warning("Le service de monitoring est injoignable pour le moment.")
    st.stop()

render_alerts(result)
render_metrics(result)

if result["enough_data"] and st.toggle("Afficher le rapport Evidently détaillé"):
    with st.spinner("Calcul du rapport…"):
        detailed = fetch_monitoring(PERIODS[period], html=True)
    if detailed and detailed["report_html"]:
        st.iframe(detailed["report_html"], height=900)
    else:
        st.warning("Rapport indisponible pour le moment.")
