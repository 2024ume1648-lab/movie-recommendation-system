import streamlit as st
import numpy as np
import pandas as pd

from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# -----------------------------
# Load dataset (IMPORTANT: path change karo)
# -----------------------------
df = pd.read_csv("ML PROJECT 1 - Final 1_extended.csv.xls")

df = df.drop(['Timestamp', 'Email Address'], axis=1)

# -----------------------------
# Prepare categories (same as training)
# -----------------------------
gender = df["What's your gender ?"].unique()
selection_criteria = df["First thing you look while selecting a movie to watch."].unique()
language_criteria = df['Which language do you prefer for watching movie?  '].unique()
industry_criteria = df['Which movie industry do you prefer ?'].unique()
frequency_criteria = df['How many movies do you watch per month?'].unique()
duration_criteria = df['What movie duration do you prefer?'].unique()
OTT_criteria = df['Which OTT platforms do you use?'].unique()

# -----------------------------
# Encoding training data
# -----------------------------
OHE_gender = OneHotEncoder(categories=[gender], drop='first', sparse_output=False)
OHE_selection = OneHotEncoder(categories=[selection_criteria], drop='first', sparse_output=False)
OHE_language = OneHotEncoder(categories=[language_criteria], drop='first', sparse_output=False)
OHE_industry = OneHotEncoder(categories=[industry_criteria], drop='first', sparse_output=False)
OHE_frequency = OneHotEncoder(categories=[frequency_criteria], drop='first', sparse_output=False)
OHE_duration = OneHotEncoder(categories=[duration_criteria], drop='first', sparse_output=False)
OHE_ott = OneHotEncoder(categories=[OTT_criteria], drop='first', sparse_output=False)

X1 = OHE_gender.fit_transform(df[["What's your gender ?"]])
X2 = OHE_selection.fit_transform(df[["First thing you look while selecting a movie to watch."]])
X3 = OHE_language.fit_transform(df[['Which language do you prefer for watching movie?  ']])
X4 = OHE_industry.fit_transform(df[['Which movie industry do you prefer ?']])
X5 = OHE_frequency.fit_transform(df[['How many movies do you watch per month?']])
X6 = OHE_duration.fit_transform(df[['What movie duration do you prefer?']])
X7 = OHE_ott.fit_transform(df[['Which OTT platforms do you use?']])

# Ordinal Encoding
OE = OrdinalEncoder(categories=[['Under 18','16 to 18','Above 18']])
X_age = OE.fit_transform(df.iloc[:,[0]].values)

# Ratings
ratings = df.iloc[:, 8:16].values

# Final dataset
X = np.hstack((X_age, X1, X2, X3, X4, X5, X6, X7, ratings))

# Scaling + PCA + KMeans
SS = StandardScaler()
X_scaled = SS.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

kmeans = KMeans(n_clusters=4, random_state=42)
kmeans.fit(X_pca)

# -----------------------------
# UI START
# -----------------------------
st.title("🎬 Movie Recommendation System")

st.subheader("Enter your preferences:")

age = st.selectbox("Age", ['Under 18','16 to 18','Above 18'])
gender_input = st.selectbox("Gender", gender)
selection_input = st.selectbox("Movie selection priority", selection_criteria)
language_input = st.selectbox("Preferred Language", language_criteria)
industry_input = st.selectbox("Preferred Industry", industry_criteria)
frequency_input = st.selectbox("Movies per month", frequency_criteria)
duration_input = st.selectbox("Preferred Duration", duration_criteria)
ott_input = st.selectbox("OTT Platform", OTT_criteria)

st.subheader("Rate Movies (1-5)")

r1 = st.slider("Romantic", 1, 5, 3)
r2 = st.slider("Comedy", 1, 5, 3)
r3 = st.slider("Horror", 1, 5, 3)
r4 = st.slider("Thriller", 1, 5, 3)
r5 = st.slider("Biopic", 1, 5, 3)
r6 = st.slider("Sci-Fi", 1, 5, 3)
r7 = st.slider("Action", 1, 5, 3)
r8 = st.slider("Inspirational", 1, 5, 3)

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict Cluster"):

    input_df = pd.DataFrame([[
        age, gender_input, selection_input, language_input,
        industry_input, frequency_input, duration_input, ott_input,
        r1,r2,r3,r4,r5,r6,r7,r8
    ]], columns=df.columns)

    # Encoding
    age_enc = OE.transform(input_df.iloc[:,[0]])
    g = OHE_gender.transform(input_df[["What's your gender ?"]])
    s = OHE_selection.transform(input_df[["First thing you look while selecting a movie to watch."]])
    l = OHE_language.transform(input_df[['Which language do you prefer for watching movie?  ']])
    i = OHE_industry.transform(input_df[['Which movie industry do you prefer ?']])
    f = OHE_frequency.transform(input_df[['How many movies do you watch per month?']])
    d = OHE_duration.transform(input_df[['What movie duration do you prefer?']])
    o = OHE_ott.transform(input_df[['Which OTT platforms do you use?']])

    ratings = input_df.iloc[:,8:16].values

    final_input = np.hstack((age_enc, g, s, l, i, f, d, o, ratings))

    # Scaling + PCA
    scaled = SS.transform(final_input)
    pca_input = pca.transform(scaled)

    cluster = kmeans.predict(pca_input)[0]

    st.success(f"🎯 You belong to Cluster {cluster}")

    # Interpretation
    if cluster == 0:
        st.info("Highly engaged Bollywood-focused viewer 🎥")
    elif cluster == 1:
        st.info("Balanced viewer with mixed preferences 🎬")
    elif cluster == 2:
        st.info("Casual YouTube-focused viewer 📺")
    else:
        st.info("Selective & critical viewer 🎯")