"""Feedback utilisateur et consentement RGPD, envoyés au service logger."""

import json
import logging
import os
from pathlib import Path

import requests

import streamlit as st

logger = logging.getLogger(__name__)

LOGGER_URL = os.getenv("LOGGER_URL", "http://logger:8000")
SKIN_TYPES = {"dry": "Sèche", "normal": "Normale", "oily": "Grasse"}
YES_NO = ["Oui", "Non"]

Image = tuple[str, bytes, str]


def to_bool(answer: str | None) -> bool | None:
    return None if answer is None else answer == "Oui"


def build_feedback(
    analysis: dict,
    skin_correct: bool,
    skin_label: str,
    acne_correct: bool | None,
    product_useful: bool | None,
    image_consent: bool,
) -> dict:
    """Assemble le feedback ; `skin_type_label` est le label de réentraînement."""
    oily, acne = analysis["oily"], analysis["acne"]
    return {
        "skin_type_predicted": oily["prediction"],
        "skin_type_confidence": oily.get("confidence"),
        "skin_type_correct": skin_correct,
        "skin_type_label": oily["prediction"] if skin_correct else skin_label,
        "acne_predicted": acne["prediction"],
        "acne_correct": acne_correct,
        "product_name": analysis["recommendation"].get("product_name"),
        "product_useful": product_useful,
        "image_consent": image_consent,
    }


def send_feedback(payload: dict, image: Image | None) -> str | None:
    """Envoie au logger et renvoie la référence du feedback ; None en cas d'échec, sans exception."""
    files = None
    if image:
        name, content, mime = image
        # Minimisation RGPD : le nom d'origine peut contenir des données personnelles.
        files = {"image": ("image" + Path(name).suffix.lower(), content, mime)}
    try:
        response = requests.post(
            f"{LOGGER_URL}/feedback",
            data={"payload": json.dumps(payload)},
            files=files,
            timeout=5,
        )
        response.raise_for_status()
        return response.json()["id"]
    except (requests.RequestException, ValueError, KeyError) as exc:
        logger.warning("Feedback non transmis au logger : %s", exc)
        return None


def delete_feedback(reference: str) -> bool:
    """Droit à l'effacement : supprime le feedback et sa photo éventuelle."""
    try:
        response = requests.delete(
            f"{LOGGER_URL}/feedback/{reference.strip()}", timeout=5
        )
    except requests.RequestException as exc:
        logger.warning("Suppression non transmise au logger : %s", exc)
        return False
    return response.status_code == 200


def render_feedback(analysis: dict) -> None:
    predicted = analysis["oily"]["prediction"]
    has_product = bool(analysis["recommendation"].get("product_name"))

    with st.form("feedback"):
        st.markdown("**Votre avis nous aide à améliorer GlowUp AI**")
        skin_answer = st.radio(
            f"Votre type de peau est-il bien « {SKIN_TYPES[predicted]} » ?",
            YES_NO,
            index=None,
            horizontal=True,
        )
        skin_label = st.selectbox(
            "Si non, quel est votre type de peau ?",
            list(SKIN_TYPES),
            index=list(SKIN_TYPES).index(predicted),
            format_func=SKIN_TYPES.get,
        )
        acne_answer = st.radio(
            "Le diagnostic d'acné est-il correct ?", YES_NO, index=None, horizontal=True
        )
        product_answer = None
        if has_product:
            product_answer = st.radio(
                "Ce produit vous semble-t-il adapté ?",
                YES_NO,
                index=None,
                horizontal=True,
            )
        consent = st.checkbox(
            "J'accepte que ma photo soit conservée pour améliorer le modèle (facultatif). "
            "Elle est supprimée automatiquement au bout de 90 jours, "
            "ou à tout moment sur demande avec la référence affichée après l'envoi."
        )
        submitted = st.form_submit_button("Envoyer mon avis")

    if not submitted:
        return
    if skin_answer is None:
        st.warning("Indiquez au moins si votre type de peau est correct.")
        return
    if skin_answer == "Non" and skin_label == predicted:
        st.warning("Choisissez votre type de peau dans la liste.")
        return

    payload = build_feedback(
        analysis,
        skin_correct=skin_answer == "Oui",
        skin_label=skin_label,
        acne_correct=to_bool(acne_answer),
        product_useful=to_bool(product_answer),
        image_consent=consent,
    )
    reference = send_feedback(payload, analysis["image"] if consent else None)
    if reference:
        st.success(
            f"Merci, votre avis a bien été enregistré. Référence : `{reference}`. "
            "Conservez-la pour demander la suppression de vos données."
        )
    else:
        st.warning("Votre avis n'a pas pu être enregistré pour le moment.")


def render_deletion() -> None:
    with st.expander("Supprimer mes données"):
        with st.form("deletion"):
            reference = st.text_input("Référence reçue après l'envoi de votre avis")
            submitted = st.form_submit_button("Supprimer")
        if not submitted or not reference:
            return
        if delete_feedback(reference):
            st.success("Votre avis et votre photo éventuelle ont été supprimés.")
        else:
            st.warning(
                "Suppression impossible : vérifiez la référence ou réessayez plus tard."
            )
