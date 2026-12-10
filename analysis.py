import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from plotly.graph_objects import Figure
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "data" / "clean"
CHUNKS_FILE = ROOT / "data" / "vectors" / "chunks.json"

STOPWORDS = {
    "afin", "ainsi", "alors", "après", "article", "articles", "aussi", "autre",
    "autres", "avant", "avec", "avoir", "ceci", "cela", "celle", "celles",
    "celui", "ces", "cet", "cette", "dans", "deux", "dont", "être", "fait",
    "faire", "même", "non", "parce", "plus", "pour", "quel", "quelle",
    "quels", "quelles", "sans", "selon", "sous", "sur", "tous", "tout",
    "très", "une", "vers", "vos", "votre", "mais", "comme", "car", "elle",
    "elles", "leur", "leurs", "nous", "vous", "sont", "été", "aux", "des",
    "les", "du", "un", "la", "le", "de", "et", "en", "à", "ce", "que",
}
CHART_COLORS = ["#c4a875", "#879687", "#a46d58", "#71818a", "#a6a18b"]


def _style_chart(figure: Figure, height: int) -> Figure:
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#191f1b",
        plot_bgcolor="#191f1b",
        colorway=CHART_COLORS,
        font={"family": "Arial, sans-serif", "color": "#e8e4d9", "size": 12},
        title_font={
            "family": "Georgia, Times New Roman, serif",
            "color": "#e8e4d9",
            "size": 18,
        },
        margin={"l": 22, "r": 22, "t": 58, "b": 24},
        xaxis={"gridcolor": "#343d36", "zerolinecolor": "#343d36"},
        yaxis={"gridcolor": "#343d36", "zerolinecolor": "#343d36"},
        height=height,
    )
    return figure


def load_format_counts(clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    counts: Counter[str] = Counter()
    for path in sorted(clean_dir.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        format_name = str(document.get("format", "inconnu")).strip() or "inconnu"
        counts[format_name.upper()] += 1
    return pd.DataFrame(counts.items(), columns=["Format", "Nombre"]).sort_values(
        "Nombre", ascending=False
    )


def load_keyword_counts(
    chunks_file: Path = CHUNKS_FILE,
    limit: int = 20,
) -> pd.DataFrame:
    payload = json.loads(chunks_file.read_text(encoding="utf-8"))
    counts: Counter[str] = Counter()
    words = re.compile(r"[A-Za-zÀ-ÿ]+(?:[-'][A-Za-zÀ-ÿ]+)*", re.UNICODE)
    for chunk in payload.get("chunks", []):
        for word in words.findall(str(chunk.get("texte", "")).lower()):
            word = word.replace("'", "")
            if len(word) >= 4 and word not in STOPWORDS and not word.isdigit():
                counts[word] += 1
    rows = counts.most_common(limit)
    return pd.DataFrame(rows, columns=["Mot-clé", "Occurrences"])


def load_chunk_lengths(chunks_file: Path = CHUNKS_FILE) -> pd.DataFrame:
    payload = json.loads(chunks_file.read_text(encoding="utf-8"))
    lengths = [
        int(chunk["nb_caracteres"])
        for chunk in payload.get("chunks", [])
        if isinstance(chunk.get("nb_caracteres"), (int, float))
    ]
    return pd.DataFrame({"Longueur (caractères)": lengths})


def render_analysis() -> None:
    st.subheader("Analyse exploratoire du corpus")
    st.caption(
        "Ces indicateurs décrivent les données locales; ils n'évaluent pas "
        "la valeur juridique des sources."
    )

    if not CLEAN_DIR.exists():
        st.warning("Le dossier data/clean est indisponible.")
        return

    try:
        formats = load_format_counts()
        keywords = load_keyword_counts()
        chunk_lengths = load_chunk_lengths()
    except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
        st.error(f"Impossible de charger les données d'analyse : {error}")
        return

    st.markdown("#### 01 / Formats des documents")
    fig_formats = _style_chart(
        px.pie(
            formats,
            names="Format",
            values="Nombre",
            hole=0.35,
        ),
        height=340,
    )
    fig_formats.update_traces(
        textinfo="percent+label",
        textfont={"color": "#e8e4d9"},
        marker={
            "colors": CHART_COLORS,
            "line": {"color": "#191f1b", "width": 3},
        },
    )
    fig_formats.update_layout(
        margin={"l": 20, "r": 20, "t": 20, "b": 24},
        legend={"orientation": "h", "y": -0.05, "x": 0.5, "xanchor": "center"},
    )
    st.plotly_chart(
        fig_formats,
        width="stretch",
        height=340,
        theme=None,
        config={"displayModeBar": False},
    )

    st.markdown("#### 02 / Vocabulaire dominant")
    fig_keywords = _style_chart(
        px.bar(
            keywords.sort_values("Occurrences"),
            x="Occurrences",
            y="Mot-clé",
            orientation="h",
        ),
        height=500,
    )
    fig_keywords.update_traces(
        marker_color="#c4a875",
        marker_line_color="#d9c59d",
        marker_line_width=0.5,
    )
    fig_keywords.update_layout(
        xaxis_title="Occurrences",
        yaxis_title=None,
        margin={"l": 20, "r": 28, "t": 20, "b": 36},
    )
    st.plotly_chart(
        fig_keywords,
        width="stretch",
        height=500,
        theme=None,
        config={"displayModeBar": False},
    )

    st.markdown("#### 03 / Longueur des passages")
    fig_lengths = _style_chart(
        px.histogram(
            chunk_lengths,
            x="Longueur (caractères)",
            nbins=40,
        ),
        height=360,
    )
    fig_lengths.update_traces(
        marker_color="#879687",
        marker_line_color="#b4c0b2",
        marker_line_width=0.5,
    )
    fig_lengths.update_layout(
        xaxis_title="Longueur (caractères)",
        yaxis_title="Nombre de passages",
        margin={"l": 20, "r": 28, "t": 20, "b": 36},
    )
    st.plotly_chart(
        fig_lengths,
        width="stretch",
        height=360,
        theme=None,
        config={"displayModeBar": False},
    )
