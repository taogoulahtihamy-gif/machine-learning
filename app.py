
import streamlit as st
import pandas as pd
import joblib


# Chemin des fichiers sauvegardés
path = "/content/drive/MyDrive/streamilt/"


# Chargement du modèle et des outils
model = joblib.load(path + "modele_fraude.pkl")
scaler = joblib.load(path + "scaler.pkl")
encoder = joblib.load(path + "label_encoder.pkl")
columns = joblib.load(path + "colonnes.pkl")


# Configuration de la page
st.set_page_config(
    page_title="Détection de fraude bancaire",
    page_icon=" "
)


st.title(" Détection des transactions bancaires")
st.write("Prédiction : Normal / Suspect / Fraude")


# -------------------------------
# Entrées utilisateur
# -------------------------------

montant = st.number_input(
    "Montant de la transaction",
    min_value=0.0,
    value=50000.0
)


type_transaction = st.selectbox(
    "Type de transaction",
    [
        "ATM",
        "Paiement en ligne",
        "Paiement électronique"
    ]
)


status = st.selectbox(
    "Status opération",
    [
        "Validé",
        "Echoué",
        "En attente"
    ]
)


localisation = st.selectbox(
    "Localisation",
    [
        "Dakar",
        "Thiès",
        "Kaolack",
        "Saint-Louis",
        "Tambacounda",
        "Ziguinchor"
    ]
)


heure = st.slider(
    "Heure",
    0,
    23,
    12
)


jour = st.slider(
    "Jour",
    1,
    31,
    15
)


mois = st.slider(
    "Mois",
    1,
    12,
    2
)


# -------------------------------
# Prédiction
# -------------------------------

if st.button(" Prédire"):


    nouvelle_transaction = pd.DataFrame({

        "Montant": [montant],
        "Annee": [2025],
        "Mois": [mois],
        "Jour": [jour],
        "Jour_semaine": [0],
        "Heure": [heure],
        "Minute": [0],

        "Type de transaction_" + type_transaction: [1],
        "Status operation_" + status: [1],
        "Localisation_" + localisation: [1]

    })


    # Recréer exactement les mêmes colonnes que pendant l'entraînement

    nouvelle_transaction = nouvelle_transaction.reindex(
        columns=columns,
        fill_value=0
    )


    # Standardisation

    nouvelle_transaction_scaled = scaler.transform(
        nouvelle_transaction
    )


    # Prediction

    prediction = model.predict(
        nouvelle_transaction_scaled
    )


    resultat = encoder.inverse_transform(
        prediction
    )


    # Affichage résultat

    if resultat[0] == "Fraude":

        st.error(" Transaction FRAUDE détectée")

    elif resultat[0] == "Suspect":

        st.warning(" Transaction SUSPECTE")

    else:

        st.success(" Transaction NORMALE")
