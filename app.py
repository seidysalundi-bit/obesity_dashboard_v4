import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Rasvumise andmestiku analüüs", layout="wide")

# -----------------------------
# Püsiv järjestus ja seletused
# -----------------------------
CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]

FEATURE_LABELS = {
    "Age": "Vanus",
    "Height": "Pikkus",
    "Weight": "Kehakaal",
    "BMI": "Kehamassiindeks",
    "FCVC": "Köögiviljade tarbimise sagedus",
    "NCP": "Päevaste põhitoidukordade arv",
    "CH2O": "Vee tarbimine",
    "FAF": "Füüsiline aktiivsus",
    "TUE": "Ekraaniaeg",
    "Gender": "Sugu",
    "family_history_with_overweight": "Perekondlik ülekaalu ajalugu",
    "FAVC": "Kõrge kalorsusega toidu tarbimine",
    "CAEC": "Vahepalade söömine põhitoidukordade vahel",
    "SMOKE": "Suitsetamine",
    "SCC": "Kalorite jälgimine",
    "CALC": "Alkoholi tarbimine",
    "MTRANS": "Peamine transpordiviis",
}

ABBREVIATIONS = pd.DataFrame({
    "Lühend": ["BMI", "FCVC", "NCP", "CH2O", "FAF", "TUE", "FAVC", "CAEC", "CALC", "SCC", "MTRANS", "NObeyesdad"],
    "Selgitus": [
        "Kehamassiindeks",
        "Köögiviljade tarbimise sagedus",
        "Päevaste põhitoidukordade arv",
        "Vee tarbimine",
        "Füüsiline aktiivsus",
        "Ekraaniaeg",
        "Kõrge kalorsusega toidu tarbimine",
        "Vahepalade söömine põhitoidukordade vahel",
        "Alkoholi tarbimine",
        "Kalorite jälgimine",
        "Peamine transpordiviis",
        "Rasvumise/kehakaalu klass",
    ]
})

# Random Foresti feature importance väärtused projekti tulemustest
RF_IMPORTANCE = pd.DataFrame({
    "Tunnus": ["Age", "FCVC", "FAF", "NCP", "CH2O", "TUE", "Gender", "family_history_with_overweight", "CALC", "CAEC"],
    "Olulisus": [0.1465, 0.1292, 0.0870, 0.0866, 0.0829, 0.0803, 0.0787, 0.0578, 0.0495, 0.0461],
})
RF_IMPORTANCE["Selgitus"] = RF_IMPORTANCE["Tunnus"].map(FEATURE_LABELS)
RF_IMPORTANCE = RF_IMPORTANCE.sort_values("Olulisus", ascending=True)

@st.cache_data
def load_data():
    df = pd.read_csv("ObesityDataSet.csv")
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)
    df["NObeyesdad"] = pd.Categorical(
        df["NObeyesdad"],
        categories=CLASS_ORDER,
        ordered=True,
    )
    return df


df = load_data()

st.title("Rasvumise andmestiku analüüs")
st.write(
    "Lihtne Streamlit töölaud, mis võtab kokku projekti olulisemad tulemused: "
    "andmestiku ülevaade, uuriv andmeanalüüs ja juhendatud masinõppe mudelite võrdlus."
)

# -----------------------------
# Sidebar filters
# -----------------------------
st.sidebar.header("Filtrid")

selected_classes = st.sidebar.multiselect(
    "Rasvumise klass",
    CLASS_ORDER,
    default=CLASS_ORDER,
)

genders = sorted(df["Gender"].dropna().unique())
selected_genders = st.sidebar.multiselect(
    "Sugu",
    genders,
    default=genders,
)

age_min = int(df["Age"].min())
age_max = int(df["Age"].max())
age_range = st.sidebar.slider("Vanusevahemik", age_min, age_max, (age_min, age_max))

filtered_df = df[
    (df["NObeyesdad"].isin(selected_classes))
    & (df["Gender"].isin(selected_genders))
    & (df["Age"].between(age_range[0], age_range[1]))
]

if filtered_df.empty:
    st.warning("Valitud filtritega ei leitud andmeid.")
    st.stop()

# -----------------------------
# Overview
# -----------------------------
st.header("1. Andmestiku ülevaade")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Ridu", filtered_df.shape[0])
col2.metric("Veerge", df.shape[1])
col3.metric("Puuduvaid väärtusi", int(filtered_df.isnull().sum().sum()))
col4.metric("Rasvumise klasse", filtered_df["NObeyesdad"].nunique())

st.subheader("Rasvumise klasside jaotus")
fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(data=filtered_df, x="NObeyesdad", order=CLASS_ORDER, ax=ax)
ax.set_xlabel("Rasvumise klass")
ax.set_ylabel("Vaatluste arv")
plt.xticks(rotation=45, ha="right")
st.pyplot(fig)

# -----------------------------
# EDA
# -----------------------------
st.header("2. Uuriv andmeanalüüs")

numeric_options = ["Age", "Height", "Weight", "BMI", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
selected_numeric = st.selectbox(
    "Vali arvuline tunnus boxploti jaoks",
    numeric_options,
    format_func=lambda x: f"{x} — {FEATURE_LABELS.get(x, x)}",
)

fig, ax = plt.subplots(figsize=(10, 5))
sns.boxplot(data=filtered_df, x="NObeyesdad", y=selected_numeric, order=CLASS_ORDER, ax=ax)
ax.set_xlabel("Rasvumise klass")
ax.set_ylabel(f"{selected_numeric} — {FEATURE_LABELS.get(selected_numeric, selected_numeric)}")
plt.xticks(rotation=45, ha="right")
st.pyplot(fig)

st.write(
    "Kaaluklassid on graafikul järjestatud alakaalust kuni kõrgeima rasvumise klassini. "
    "Nii on näiteks BMI, kehakaalu ja pikkuse muutumist klasside lõikes lihtsam võrrelda."
)

categorical_options = ["Gender", "family_history_with_overweight", "FAVC", "CAEC", "SMOKE", "SCC", "CALC", "MTRANS"]
selected_category = st.selectbox(
    "Vali kategooriline tunnus",
    categorical_options,
    format_func=lambda x: f"{x} — {FEATURE_LABELS.get(x, x)}",
)

ordinal_orders = {
    "CAEC": ["no", "Sometimes", "Frequently", "Always"],
    "CALC": ["no", "Sometimes", "Frequently", "Always"],
    "FAVC": ["no", "yes"],
    "SMOKE": ["no", "yes"],
    "SCC": ["no", "yes"],
    "family_history_with_overweight": ["no", "yes"],
    "Gender": ["Female", "Male"],
    "MTRANS": ["Walking", "Bike", "Motorbike", "Public_Transportation", "Automobile"],
}

fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(
    data=filtered_df,
    x=selected_category,
    order=ordinal_orders.get(selected_category, None),
    hue="NObeyesdad",
    hue_order=CLASS_ORDER,
    ax=ax,
)
ax.set_xlabel(f"{selected_category} — {FEATURE_LABELS.get(selected_category, selected_category)}")
ax.set_ylabel("Vaatluste arv")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Rasvumise klass", bbox_to_anchor=(1.05, 1), loc="upper left")
st.pyplot(fig)

# -----------------------------
# Model results
# -----------------------------
st.header("3. Juhendatud masinõppe mudelite võrdlus")
st.write(
    "Juhendatud mudelites eemaldati Weight ja Height, et hinnata, kui hästi saab rasvumise klassi ennustada "
    "peamiselt elustiili- ja tervisekäitumise tunnuste põhjal."
)

results = pd.DataFrame({
    "Mudel": ["Mitmene regressioon", "Decision Tree", "KNN", "Random Forest"],
    "Mõõdik": ["R²", "Accuracy", "Accuracy", "Accuracy"],
    "Tulemus": [0.558, 0.644, 0.787, 0.825],
})

st.dataframe(results, use_container_width=True)

fig, ax = plt.subplots(figsize=(8, 4))
sns.barplot(data=results, x="Mudel", y="Tulemus", ax=ax)
ax.set_ylim(0, 1)
ax.set_ylabel("Tulemus")
plt.xticks(rotation=25, ha="right")
st.pyplot(fig)

st.write(
    "Mudelite võrdluses saavutas parima tulemuse Random Forest. See viitab sellele, et keerukam mudel suudab "
    "paremini tabada mitme elustiili- ja tervisekäitumise tunnuse koosmõju."
)

st.subheader("Random Forest mudeli tunnuste olulisus")
fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=RF_IMPORTANCE, x="Olulisus", y="Selgitus", ax=ax)
ax.set_xlabel("Feature importance")
ax.set_ylabel("Tunnus")
ax.set_title("Olulisemad tunnused Random Forest mudelis")
st.pyplot(fig)

st.write(
    "Graafik näitab, millistele tunnustele Random Forest mudel ennustamisel kõige rohkem toetus. "
    "Suurimat rolli mängisid vanus, köögiviljade tarbimine, füüsiline aktiivsus, toidukordade arv, vee tarbimine ja ekraaniaeg."
)

# -----------------------------
# Abbreviations
# -----------------------------
st.header("4. Lühendite selgitus")
st.dataframe(ABBREVIATIONS, use_container_width=True)

st.header("5. Kokkuvõte")
st.write(
    "Dashboardi põhjal on näha, et rasvumise klassiga on kõige tugevamalt seotud kehamõõtmed, eriti Weight ja BMI. "
    "Kuna need annaksid mudelitele liiga otsese vihje, eemaldati need juhendatud mudelitest. "
    "Ilma otseste kehamõõtmeteta töötasid mudelid mõõduka kuni hea täpsusega, mis näitab, et ka elustiili- ja "
    "tervisekäitumise tunnused sisaldavad rasvumise klassi kohta olulist infot."
)
