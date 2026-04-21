import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

st.title("🧪 LLM Benchmark Dashboard")

# -----------------------
# LOAD DATA
# -----------------------
df = pd.read_csv("output/benchmark_pro.csv")

# -----------------------
# FILTRI
# -----------------------
models = st.multiselect(
    "Seleziona modelli", df["model"].unique(), default=df["model"].unique()
)
prompts = st.multiselect(
    "Seleziona prompt", df["prompt"].unique(), default=df["prompt"].unique()
)

filtered_df = df[(df["model"].isin(models)) & (df["prompt"].isin(prompts))]

st.write("### 📊 Dati filtrati")
st.dataframe(filtered_df)

# -----------------------
# METRICHE GLOBALI
# -----------------------
st.write("## 📈 Metriche medie per modello")

grouped = filtered_df.groupby("model").mean(numeric_only=True)

st.dataframe(grouped)

# -----------------------
# GRAFICI
# -----------------------


def plot_metric(metric, title):
    fig, ax = plt.subplots()
    grouped[metric].plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_ylabel(metric)
    st.pyplot(fig)


col1, col2 = st.columns(2)

with col1:
    plot_metric("tps (tokens/s)", "⚡ Tokens/sec")
    plot_metric("accuracy (1-5)", "🎯 Accuracy")

with col2:
    plot_metric("avg_time (s)", "⏱️ Tempo medio")
    plot_metric("hallucination (1-5)", "🧠 Hallucination score")

# -----------------------
# RANKING
# -----------------------
st.write("## 🏆 Ranking")

ranking = []

for model in grouped.index:
    row = grouped.loc[model]

    quality = (
        row["accuracy (1-5)"] * 0.4
        + row["coherence (1-5)"] * 0.2
        + row["adherence (1-5)"] * 0.2
        + row["hallucination (1-5)"] * 0.2
    )

    score = quality * 0.7 + (row["tps (tokens/s)"] / 50) * 0.3

    ranking.append((model, score))

ranking.sort(key=lambda x: x[1], reverse=True)

ranking_df = pd.DataFrame(ranking, columns=["Model", "Score"])

st.dataframe(ranking_df)

# -----------------------
# GRAFICO RANKING
# -----------------------
fig, ax = plt.subplots()
ax.bar(ranking_df["Model"], ranking_df["Score"])
ax.set_title("🏆 Ranking Finale")
ax.set_ylabel("Score")

st.pyplot(fig)
