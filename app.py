"""Interface Streamlit de prédiction des issues 1N2.

Lancement (depuis la racine du projet, environnement virtuel activé) ::

    streamlit run app.py

L'application télécharge les résultats réels des cinq grands championnats
européens, entraîne un modèle XGBoost validé de façon temporelle, puis affiche
pour une affiche donnée :

* les probabilités des trois issues sous forme de jauges ;
* les marchés de paris (BTTS, buts, équipe qui marque) et le meilleur choix ;
* un tableau croisé, les confrontations directes et la forme récente ;
* l'importance globale des variables et leur contribution à *cette* prédiction.

La performance du modèle est systématiquement située entre deux références :
une prédiction naïve (référence basse) et les cotes d'un bookmaker (référence
haute).
"""

from __future__ import annotations

import html
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.auth import render_logout_button, require_login
from src.data_loader import (
    RESULT_AWAY_WIN,
    RESULT_DESCRIPTIONS,
    RESULT_DRAW,
    RESULT_HOME_WIN,
    RESULT_LABELS,
    format_season_record,
    list_leagues,
    list_teams,
    load_matches,
    season_matchup_table,
    team_history,
    team_season_record,
)
from src.data_sources import (
    DEFAULT_DIVISIONS,
    DEFAULT_N_SEASONS,
    LEAGUES,
    FetchReport,
    load_real_matches,
)
from src.features import (
    head_to_head_results,
    head_to_head_summary,
    humanize,
)
from src.journal import (
    JournalSummary,
    journal_to_frame,
    record_prediction,
    resolve_journal,
)
from src.markets import (
    build_market_table,
    format_market_table,
    pick_headline,
    pick_safer,
)
from src.model import (
    ModelConfig,
    TrainingArtifacts,
    load_training_artifacts,
    save_training_artifacts,
    train_predictor,
)
from src.pwa import inject_pwa, render_install_help
from src.reliability import AdjustedForecast, adjust_probability
from src.scores import format_score_ranking, predict_scoreline, score_market_hints

# --------------------------------------------------------------------------- #
# Configuration de la page
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="Prédicteur de matchs 1N2",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

#: Palette associée aux trois issues possibles.
OUTCOME_COLORS: Dict[str, str] = {
    RESULT_HOME_WIN: "#2e9e5b",
    RESULT_DRAW: "#8a8f98",
    RESULT_AWAY_WIN: "#2f6fd0",
}

POSITIVE_COLOR: str = "#2e9e5b"
NEGATIVE_COLOR: str = "#d1495b"

#: Au-delà de ce délai, les données sont signalées comme potentiellement datées.
STALE_AFTER_DAYS: int = 7

APP_STYLE: str = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }
    h1 { letter-spacing: -0.03em; font-weight: 720 !important; }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 0.35rem;
        padding: 0.25rem;
        border-radius: 14px;
        background: rgba(127, 127, 127, 0.08);
    }
    [data-testid="stTabs"] [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 0.45rem 0.95rem;
        font-weight: 600;
    }
    .forecast-card {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 18px;
        padding: 1rem 1.05rem 0.95rem;
        margin-bottom: 0.7rem;
        min-height: 168px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
    }
    .forecast-card.hero {
        background: linear-gradient(
            135deg,
            rgba(46, 158, 91, 0.22),
            rgba(47, 111, 208, 0.16)
        );
        border-color: rgba(46, 158, 91, 0.28);
        min-height: 150px;
    }
    .forecast-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.6rem;
        margin-bottom: 0.35rem;
    }
    .forecast-title {
        font-size: 0.92rem;
        font-weight: 650;
        line-height: 1.25;
        opacity: 0.95;
    }
    .forecast-value {
        font-size: 2.45rem;
        font-weight: 760;
        letter-spacing: -0.04em;
        line-height: 1;
        margin: 0.35rem 0 0.15rem;
    }
    .forecast-value span { font-size: 1.15rem; font-weight: 650; opacity: 0.72; }
    .forecast-sub { font-size: 0.8rem; opacity: 0.72; margin-bottom: 0.55rem; }
    .forecast-meta { font-size: 0.8rem; opacity: 0.86; }
    .score-card {
        background: linear-gradient(
            135deg,
            rgba(47, 111, 208, 0.20),
            rgba(46, 158, 91, 0.14)
        );
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 18px;
        padding: 1.15rem 1.2rem 1.05rem;
        margin-bottom: 0.8rem;
        text-align: center;
    }
    .score-label { font-size: 0.85rem; opacity: 0.75; margin-bottom: 0.2rem; }
    .score-value {
        font-size: 2.8rem;
        font-weight: 760;
        letter-spacing: -0.04em;
        line-height: 1.05;
    }
    .score-meta { font-size: 0.85rem; opacity: 0.8; margin-top: 0.35rem; }
    .stAppDeployButton { display: none; }
    footer { visibility: hidden; height: 0; }
    [data-baseweb="select"] > div { min-height: 44px; }
    @media (max-width: 900px) {
        .block-container {
            padding-top: 0.65rem;
            padding-bottom: 5rem;
            padding-left: 0.75rem;
            padding-right: 0.75rem;
        }
        h1 { font-size: 1.45rem !important; line-height: 1.15; }
        [data-testid="stTabs"] [data-baseweb="tab-list"] {
            overflow-x: auto;
            flex-wrap: nowrap;
            -webkit-overflow-scrolling: touch;
        }
        [data-testid="stTabs"] [data-baseweb="tab"] {
            padding: 0.75rem 0.9rem;
            font-size: 0.9rem;
            white-space: nowrap;
        }
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.4rem !important;
        }
        .forecast-card, .forecast-card.hero { min-height: 0; }
        .forecast-value { font-size: 2.05rem; }
        .score-value { font-size: 2.35rem; }
        .stApp {
            padding-bottom: env(safe-area-inset-bottom);
        }
    }
</style>
"""


def inject_theme() -> None:
    """Injecte la feuille de style et les méta PWA."""
    inject_pwa()
    st.markdown(APP_STYLE, unsafe_allow_html=True)


def forecast_card_html(
    title: str, forecast: AdjustedForecast, hero: bool = False
) -> str:
    """Construit une carte : chance retenue, puis ce que disait le modèle.

    Args:
        title: Libellé du marché.
        forecast: Probabilités brute et prudente.
        hero: Si vrai, applique le style mis en avant.

    Returns:
        Le fragment HTML de la carte.
    """
    klass = "forecast-card hero" if hero else "forecast-card"
    return (
        f'<div class="{klass}">'
        f'<div class="forecast-head">'
        f'<span class="forecast-title">{html.escape(title)}</span>'
        f"</div>"
        f'<div class="forecast-value">{100.0 * forecast.conservative:.0f}'
        f"<span>%</span></div>"
        f'<div class="forecast-sub">chance retenue</div>'
        f'<div class="forecast-meta">Le modèle donnait '
        f"{100.0 * forecast.raw:.0f} %</div>"
        f"</div>"
    )


def score_card_html(score: str, probability: float, subtitle: str) -> str:
    """Carte du score le plus probable.

    Args:
        score: Score au format ``2 - 1``.
        probability: Probabilité de ce score.
        subtitle: Texte d'accompagnement.

    Returns:
        Le fragment HTML.
    """
    return (
        f'<div class="score-card">'
        f'<div class="score-label">Score le plus probable</div>'
        f'<div class="score-value">{html.escape(score)}</div>'
        f'<div class="score-meta">{100.0 * probability:.0f} % · '
        f"{html.escape(subtitle)}</div>"
        f"</div>"
    )


def render_forecast_cards(items: Sequence[Tuple[str, AdjustedForecast]]) -> None:
    """Affiche une rangée de cartes de prédiction.

    Args:
        items: Couples ``(titre, prévision ajustée)``.
    """
    if not items:
        return
    columns = st.columns(len(items))
    for column, (title, forecast) in zip(columns, items):
        column.markdown(forecast_card_html(title, forecast), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Chargement et entraînement (mis en cache)
# --------------------------------------------------------------------------- #


@st.cache_data(show_spinner="Chargement des résultats réels…")
def load_dataset(
    divisions: Tuple[str, ...], n_seasons: int, cache_token: int
) -> Tuple[pd.DataFrame, Optional[FetchReport]]:
    """Charge l'historique des matchs depuis le cache disque ou le réseau.

    Le rafraîchissement explicite est déclenché par le bouton de la barre
    latérale, qui réécrit le cache disque puis vide ce cache mémoire : cette
    fonction se contente donc de lire les fichiers déjà présents.

    Args:
        divisions: Codes des championnats à charger.
        n_seasons: Nombre de saisons d'historique.
        cache_token: Jeton incrémenté à chaque actualisation manuelle.

    Returns:
        Un couple ``(matchs, rapport de récupération)``.
    """
    del cache_token  # sert uniquement de clé d'invalidation du cache
    return load_matches(divisions=list(divisions), n_seasons=n_seasons)


@st.cache_resource(show_spinner="Chargement du modèle…")
def train_model(
    divisions: Tuple[str, ...],
    n_seasons: int,
    window: int,
    min_history: int,
    n_splits: int,
    cache_token: int,
) -> TrainingArtifacts:
    """Charge un modèle déjà entraîné, ou l'entraîne si besoin.

    Sur Streamlit Cloud, réentraîner à chaque démarrage dépasse le quota
    CPU gratuit. On recharge donc ``models/artifacts.joblib`` tant que
    l'utilisateur n'a pas demandé un rafraîchissement.

    Args:
        divisions: Codes des championnats chargés.
        n_seasons: Nombre de saisons d'historique.
        window: Fenêtre des moyennes glissantes, en nombre de matchs.
        min_history: Historique minimal exigé par équipe.
        n_splits: Nombre de plis de validation temporelle.
        cache_token: Jeton d'invalidation du cache.

    Returns:
        Les artefacts d'entraînement (modèle, rapport de validation, données).
    """
    if cache_token == 0:
        stored = load_training_artifacts()
        if stored is not None:
            return stored

    matches, _ = load_dataset(divisions, n_seasons, cache_token)
    artifacts = train_predictor(
        matches,
        window=window,
        min_history=min_history,
        config=ModelConfig(),
        n_splits=n_splits,
    )
    save_training_artifacts(artifacts)
    return artifacts


def refresh_sources(divisions: Tuple[str, ...], n_seasons: int) -> None:
    """Retélécharge les fichiers source puis invalide les caches applicatifs.

    Args:
        divisions: Codes des championnats à rafraîchir.
        n_seasons: Nombre de saisons à rafraîchir.
    """
    load_real_matches(
        divisions=list(divisions), n_seasons=n_seasons, force_refresh=True
    )
    load_dataset.clear()
    train_model.clear()


# --------------------------------------------------------------------------- #
# Composants graphiques
# --------------------------------------------------------------------------- #


def probability_gauge(label: str, probability: float, subtitle: str) -> go.Figure:
    """Construit une jauge Plotly pour une probabilité d'issue.

    Args:
        label: Issue concernée (``"1"``, ``"N"`` ou ``"2"``).
        probability: Probabilité comprise entre 0 et 1.
        subtitle: Texte affiché sous le titre de la jauge.

    Returns:
        La figure Plotly correspondante.
    """
    color = OUTCOME_COLORS[label]
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(100.0 * probability, 1),
            number={"suffix": " %", "font": {"size": 34}},
            title={
                "text": f"<b>{label} — {RESULT_DESCRIPTIONS[label]}</b><br>"
                f"<span style='font-size:0.8em;color:gray'>{subtitle}</span>",
                "font": {"size": 15},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color, "thickness": 0.75},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 33], "color": "rgba(140,140,140,0.12)"},
                    {"range": [33, 66], "color": "rgba(140,140,140,0.20)"},
                    {"range": [66, 100], "color": "rgba(140,140,140,0.28)"},
                ],
            },
        )
    )
    figure.update_layout(height=260, margin={"t": 70, "b": 10, "l": 20, "r": 20})
    return figure


def global_importance_chart(importance: pd.DataFrame) -> go.Figure:
    """Trace l'importance globale des variables du modèle.

    Args:
        importance: Tableau renvoyé par ``MatchPredictor.global_importance``.

    Returns:
        Un histogramme horizontal trié par importance croissante.
    """
    frame = importance.iloc[::-1]
    figure = go.Figure(
        go.Bar(
            x=frame["importance_pct"],
            y=[humanize(name) for name in frame["feature"]],
            orientation="h",
            marker={"color": "#2f6fd0"},
            hovertemplate="%{y}<br>Poids : %{x:.1f} %<extra></extra>",
        )
    )
    figure.update_layout(
        height=max(320, 30 * len(frame)),
        margin={"t": 30, "b": 40, "l": 10, "r": 20},
        xaxis_title="Part de l'importance totale (gain, %)",
        yaxis_title="",
    )
    return figure


def local_contribution_chart(contributions: pd.DataFrame, outcome: str) -> go.Figure:
    """Trace les contributions des variables à une prédiction donnée.

    Args:
        contributions: Tableau renvoyé par
            ``MatchPredictor.local_contributions``.
        outcome: Issue expliquée (``"1"``, ``"N"`` ou ``"2"``).

    Returns:
        Un histogramme horizontal signé (vert : pousse vers l'issue,
        rouge : l'éloigne).
    """
    frame = contributions.iloc[::-1]
    colors = [
        POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR
        for value in frame["contribution"]
    ]
    labels = [
        f"{humanize(name)} = {value:.2f}"
        for name, value in zip(frame["feature"], frame["value"])
    ]
    figure = go.Figure(
        go.Bar(
            x=frame["contribution"],
            y=labels,
            orientation="h",
            marker={"color": colors},
            hovertemplate="%{y}<br>Impact : %{x:+.3f}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_width=1, line_color="#999999")
    figure.update_layout(
        height=max(320, 32 * len(frame)),
        margin={"t": 30, "b": 40, "l": 10, "r": 20},
        xaxis_title=(
            f"Impact sur l'issue « {outcome} » (log-odds ; "
            "positif = augmente la probabilité)"
        ),
        yaxis_title="",
    )
    return figure


# --------------------------------------------------------------------------- #
# Barre latérale
# --------------------------------------------------------------------------- #


def render_sidebar() -> Tuple[Tuple[str, ...], int, int, int, int, int]:
    """Affiche les réglages et renvoie les paramètres sélectionnés.

    Seuls les réglages courants (championnats, profondeur d'historique,
    actualisation) sont visibles d'emblée ; les paramètres de modélisation
    restent accessibles mais repliés.

    Returns:
        Le tuple ``(divisions, n_seasons, window, min_history, n_splits,
        cache_token)``.
    """
    st.session_state.setdefault("cache_token", 0)

    with st.sidebar:
        st.header("⚙️ Paramètres")

        selected = st.multiselect(
            "Championnats",
            options=list(LEAGUES),
            default=list(DEFAULT_DIVISIONS),
            format_func=lambda code: LEAGUES[code],
            help=(
                "Le modèle est entraîné sur l'ensemble des championnats "
                "sélectionnés : plus de matchs, donc des estimations plus "
                "stables."
            ),
        )
        divisions = tuple(selected) if selected else DEFAULT_DIVISIONS
        n_seasons = st.slider("Saisons d'historique", 1, 6, DEFAULT_N_SEASONS)

        if st.button("🔄 Actualiser les résultats", width="stretch"):
            with st.spinner("Téléchargement des derniers résultats…"):
                try:
                    refresh_sources(divisions, n_seasons)
                    st.session_state["cache_token"] += 1
                    st.session_state["refresh_error"] = None
                except Exception as error:
                    st.session_state["refresh_error"] = str(error)
            st.rerun()

        if st.session_state.get("refresh_error"):
            st.error(f"Actualisation impossible : {st.session_state['refresh_error']}")

        render_logout_button()
        render_install_help()

        with st.expander("Réglages avancés"):
            window = st.slider(
                "Fenêtre des moyennes glissantes",
                3,
                10,
                5,
                help="Nombre de matchs retenus pour mesurer la forme récente.",
            )
            min_history = st.slider(
                "Historique minimal par équipe",
                3,
                15,
                5,
                help="Matchs déjà disputés exigés pour qu'une rencontre serve "
                "à l'entraînement.",
            )
            n_splits = st.slider(
                "Plis de validation temporelle",
                2,
                8,
                5,
                help="Nombre de découpages chronologiques servant à évaluer "
                "le modèle.",
            )

    return (
        divisions,
        int(n_seasons),
        int(window),
        int(min_history),
        int(n_splits),
        int(st.session_state["cache_token"]),
    )


def render_fixture_picker(matches: pd.DataFrame) -> Optional[Tuple[str, str, str]]:
    """Affiche le sélecteur d'affiche, placé juste sous le titre.

    Args:
        matches: Historique chargé, utilisé pour lister championnats et équipes.

    Returns:
        Le triplet ``(championnat, équipe à domicile, équipe à l'extérieur)``,
        ou ``None`` si le championnat retenu ne contient pas assez d'équipes.
    """
    leagues = list_leagues(matches)
    league_column, home_column, versus_column, away_column = st.columns(
        [3, 4, 1, 4], vertical_alignment="bottom"
    )

    league = (
        league_column.selectbox("🏆 Championnat", leagues, index=0)
        if leagues
        else None
    )
    teams: List[str] = list_teams(matches, league=league)
    if len(teams) < 2:
        st.error("Pas assez d'équipes dans ce championnat pour une prédiction.")
        return None

    home_team = home_column.selectbox("🏠 Équipe à domicile", teams, index=0)
    versus_column.markdown(
        "<div style='text-align:center;padding-bottom:0.6rem;"
        "font-size:1.2rem;opacity:0.6'>vs</div>",
        unsafe_allow_html=True,
    )
    away_options = [team for team in teams if team != home_team]
    away_team = away_column.selectbox("✈️ Équipe à l'extérieur", away_options, index=0)

    return str(league), str(home_team), str(away_team)


def render_prediction_tab(
    probabilities: Dict[str, float],
    home_team: str,
    away_team: str,
    reliability: float,
) -> None:
    """Affiche les jauges de probabilités et l'issue la plus probable.

    Args:
        probabilities: Dictionnaire ``{issue: probabilité}``.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        reliability: Fiabilité mesurée du modèle 1N2.
    """
    favourite = max(probabilities, key=probabilities.get)
    subtitles = {
        RESULT_HOME_WIN: home_team,
        RESULT_DRAW: "Partage des points",
        RESULT_AWAY_WIN: away_team,
    }
    forecasts = {
        label: adjust_probability(probabilities[label], reliability)
        for label in RESULT_LABELS
    }

    for column, label in zip(st.columns(3), RESULT_LABELS):
        column.plotly_chart(
            probability_gauge(label, probabilities[label], subtitles[label]),
            width="stretch",
        )

    render_forecast_cards(
        [
            (f"{label} · {subtitles[label]}", forecasts[label])
            for label in RESULT_LABELS
        ]
    )

    prudent = forecasts[favourite]
    st.success(
        f"Issue la plus probable : **{favourite} — "
        f"{RESULT_DESCRIPTIONS[favourite]}** "
        f"({100.0 * prudent.conservative:.0f} % retenus, "
        f"modèle {100.0 * prudent.raw:.0f} %)."
    )
    st.caption(
        "Le grand pourcentage est la chance retenue : toujours un peu plus "
        "basse que le modèle, pour laisser une marge à l'imprévu."
    )


def _row_forecast(row: pd.Series) -> AdjustedForecast:
    """Reconstruit une prévision ajustée depuis une ligne de tableau.

    Args:
        row: Ligne produite par :func:`build_market_table`.

    Returns:
        L'objet :class:`AdjustedForecast` correspondant.
    """
    return AdjustedForecast(
        raw=float(row["probability"]),
        reliability=float(row["reliability"]),
        reliability_label=str(row["reliability_label"]),
        conservative=float(row["conservative"]),
        haircut=float(row["haircut"]),
    )


def render_betting_tab(
    matches: pd.DataFrame,
    probabilities: Dict[str, float],
    market_probabilities: Dict[str, float],
    markets,
    home_team: str,
    away_team: str,
    outcome_reliability: float,
    league: Optional[str] = None,
) -> None:
    """Affiche le score prévu, le pari le plus probable et le plus sûr.

    Args:
        matches: Historique complet, utilisé pour le score de saison.
        probabilities: Probabilités 1N2 du modèle principal.
        market_probabilities: Probabilités des marchés binaires.
        markets: Modèles de marchés entraînés (:class:`src.markets.MarketModels`).
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        outcome_reliability: Fiabilité mesurée du modèle 1N2.
        league: Championnat de l'affiche.
    """
    table = build_market_table(
        probabilities,
        market_probabilities,
        home_team,
        away_team,
        models=markets,
        outcome_reliability=outcome_reliability,
    )

    score = predict_scoreline(matches, home_team, away_team, league=league)
    hints = " · ".join(score_market_hints(score))
    score_column, ranking_column = st.columns([2, 3])
    with score_column:
        st.markdown(
            score_card_html(str(score["score"]), float(score["probability"]), hints),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Buts attendus : {home_team} {score['lambda_home']:.2f} · "
            f"{away_team} {score['lambda_away']:.2f}, d'après le rythme "
            "offensif et défensif de la saison (domicile / extérieur)."
        )
    with ranking_column:
        st.markdown("##### Autres scores possibles")
        st.dataframe(
            format_score_ranking(score["ranking"]),
            hide_index=True,
            width="stretch",
        )

    headline = pick_headline(table)
    safer = pick_safer(table, headline) if headline is not None else None

    left, right = st.columns(2)
    with left:
        st.markdown("##### Le plus probable")
        if headline is None:
            st.info("Aucun marché disponible.")
        else:
            st.markdown(
                forecast_card_html(
                    str(headline["market"]), _row_forecast(headline), hero=True
                ),
                unsafe_allow_html=True,
            )
    with right:
        st.markdown("##### Le pari le plus sûr")
        if safer is None:
            st.info("Aucun marché disponible.")
        elif safer["key"] == headline["key"]:
            st.markdown(
                forecast_card_html(
                    str(safer["market"]), _row_forecast(safer), hero=True
                ),
                unsafe_allow_html=True,
            )
            st.caption("C'est déjà le pari le plus couvrant parmi les options utiles.")
        else:
            st.markdown(
                forecast_card_html(
                    str(safer["market"]), _row_forecast(safer), hero=True
                ),
                unsafe_allow_html=True,
            )
            st.caption(
                f"Version plus large de « {headline['market']} » : "
                "on couvre davantage de scénarios, donc la chance retenue "
                "est plus haute."
            )

    st.markdown("##### Les autres lectures")
    by_key = {row["key"]: row for row in table.to_dict("records")}
    featured = (
        ("home_scores", f"{home_team} marque"),
        ("away_scores", f"{away_team} marque"),
        ("btts", "Les deux marquent"),
        ("over_2_5", "Plus de 2,5 buts"),
    )
    render_forecast_cards(
        [
            (label, _row_forecast(pd.Series(by_key[key])))
            for key, label in featured
            if key in by_key
        ]
    )

    with st.expander("Tous les marchés"):
        st.dataframe(format_market_table(table), hide_index=True, width="stretch")
        st.caption(
            "La chance retenue est toujours plus basse que le modèle. "
            "C'est ce pourcentage-là qu'il faut lire."
        )

    st.caption(
        "Lecture indicative, pas un conseil en pari. Un score reste le "
        "scénario le plus fréquent, pas une certitude."
    )


def render_comparison_tab(
    matches: pd.DataFrame,
    fixture_row: pd.Series,
    home_team: str,
    away_team: str,
    league: Optional[str] = None,
) -> None:
    """Affiche le bilan de saison, domicile / extérieur, et les H2H.

    Args:
        matches: Historique complet.
        fixture_row: Ligne de variables de la rencontre à venir.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        league: Championnat de l'affiche.
    """
    st.markdown("##### Cette saison, au lieu du match")
    st.caption(
        f"{home_team} à domicile contre {away_team} à l'extérieur, "
        "depuis le début de la saison en cours."
    )
    st.dataframe(
        season_matchup_table(matches, home_team, away_team, league=league),
        hide_index=True,
        width="stretch",
    )

    st.divider()
    st.markdown("##### Bilan complet de la saison")
    left, right = st.columns(2)
    for column, team in ((left, home_team), (right, away_team)):
        with column:
            st.markdown(f"**{team}**")
            st.dataframe(
                format_season_record(
                    team_season_record(matches, team, league=league)
                ),
                hide_index=True,
                width="stretch",
            )

    st.divider()
    st.markdown("##### Trois derniers matchs")
    st.caption("Résultats les plus récents, du point de vue de chaque équipe.")
    left, right = st.columns(2)
    for column, team in ((left, home_team), (right, away_team)):
        with column:
            st.markdown(f"**{team}**")
            recent = team_history(matches, team, limit=3)
            if recent.empty:
                st.info("Aucun match récent dans l'historique chargé.")
            else:
                st.dataframe(recent, hide_index=True, width="stretch")

    st.divider()
    st.markdown("##### Confrontations directes")
    summary = head_to_head_summary(fixture_row, home_team)
    if summary.empty:
        st.info(
            f"Aucune confrontation entre {home_team} et {away_team} dans "
            "l'historique chargé. Augmentez le nombre de saisons dans la "
            "barre latérale pour remonter plus loin."
        )
    else:
        summary_column, results_column = st.columns([2, 3])
        summary_column.dataframe(summary, hide_index=True, width="stretch")
        results_column.dataframe(
            head_to_head_results(matches, home_team, away_team, limit=8),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Ces confrontations sont affichées à titre informatif : mesurées "
            "en validation temporelle, elles n'améliorent pas les prédictions "
            "et sont donc exclues des variables du modèle."
        )


def render_drivers_tab(
    predictor, fixture_row: pd.Series, favourite: str
) -> None:
    """Affiche les variables influentes, localement puis globalement.

    Args:
        predictor: Modèle entraîné (:class:`src.model.MatchPredictor`).
        fixture_row: Ligne de variables de la rencontre à venir.
        favourite: Issue la plus probable, sélectionnée par défaut.
    """
    explained = st.radio(
        "Issue à expliquer",
        RESULT_LABELS,
        index=RESULT_LABELS.index(favourite),
        format_func=lambda label: f"{label} — {RESULT_DESCRIPTIONS[label]}",
        horizontal=True,
    )
    contributions = predictor.local_contributions(
        fixture_row.to_frame().T, outcome=explained, top_n=10
    )
    st.plotly_chart(
        local_contribution_chart(contributions, explained), width="stretch"
    )
    st.caption(
        "Valeurs SHAP exactes calculées par XGBoost : elles décomposent "
        "l'écart entre la prédiction et la probabilité de base du modèle."
    )

    with st.expander("Importance globale du modèle (toutes prédictions)"):
        st.plotly_chart(
            global_importance_chart(predictor.global_importance(top_n=15)),
            width="stretch",
        )
        st.caption(
            "Importance moyenne par gain, calculée sur l'ensemble des arbres "
            "du modèle entraîné."
        )


def render_journal_section(summary: JournalSummary) -> None:
    """Affiche le suivi des prédictions confrontées aux vrais résultats.

    Args:
        summary: Synthèse renvoyée par :func:`src.journal.resolve_journal`.
    """
    st.markdown("#### Suivi des prédictions")
    st.caption(
        "Chaque affiche consultée est figée. Quand de nouveaux résultats "
        "sont chargés, on vérifie si l'issue et le score étaient justes. "
        "Ces matchs rentrent ensuite dans le prochain entraînement."
    )

    if summary.newly_resolved:
        st.success(
            f"{summary.newly_resolved} prédiction(s) viennent d'être "
            "confrontées aux nouveaux résultats."
        )

    left, middle, right = st.columns(3)
    left.metric("En attente", str(len(summary.pending)))
    middle.metric(
        "Issues justes",
        (
            f"{100.0 * summary.result_accuracy:.0f} %"
            if pd.notna(summary.result_accuracy)
            else "—"
        ),
        delta=f"{len(summary.resolved)} matchs vérifiés",
        delta_color="off",
    )
    right.metric(
        "Scores exacts",
        (
            f"{100.0 * summary.score_accuracy:.0f} %"
            if pd.notna(summary.score_accuracy)
            else "—"
        ),
    )

    history = summary.resolved + summary.pending
    if not history:
        st.info(
            "Consultez une affiche : la prédiction sera enregistrée. "
            "Après « Actualiser les résultats », le modèle dira s'il "
            "avait vu juste, puis réapprendra avec ce match."
        )
        return

    st.dataframe(journal_to_frame(history), hide_index=True, width="stretch")


def render_model_tab(
    artifacts: TrainingArtifacts,
    matches: pd.DataFrame,
    fetch_report: Optional[FetchReport],
    journal: Optional[JournalSummary] = None,
) -> None:
    """Affiche la performance du modèle et l'état des données.

    Args:
        artifacts: Artefacts produits par l'entraînement.
        matches: Historique chargé.
        fetch_report: Rapport de récupération ; ``None`` si les données sont
            synthétiques.
    """
    report = artifacts.report
    gain = 100.0 * (report.mean_accuracy - report.baseline_accuracy)

    st.markdown("#### Performance en validation temporelle")
    left, middle, right, extra = st.columns(4)
    left.metric(
        "Précision du modèle",
        f"{100.0 * report.mean_accuracy:.1f} %",
        delta=f"{gain:+.1f} pts vs prédiction naïve",
    )
    middle.metric("Log-loss", f"{report.mean_log_loss:.3f}")
    right.metric(
        "Cotes bookmaker",
        (
            f"{100.0 * report.bookmaker_accuracy:.1f} %"
            if report.has_bookmaker_reference
            else "—"
        ),
        help="Référence haute : précision des cotes sur les mêmes plis de test.",
    )
    extra.metric(
        "Fiabilité 1N2",
        f"{100.0 * report.reliability:.0f} %",
        delta=f"température {report.temperature:.2f}",
        delta_color="off",
    )
    st.caption(
        f"Écart-type : {100.0 * report.std_accuracy:.1f} pts · "
        f"{len(report.folds)} plis · "
        f"{len(artifacts.training_frame)} matchs exploités pour l'entraînement."
    )
    with st.expander("Détail des plis temporels"):
        st.dataframe(report.to_frame(), hide_index=True, width="stretch")

    if journal is not None:
        st.divider()
        render_journal_section(journal)

    st.divider()
    st.markdown("#### État des données")

    if fetch_report is None:
        st.warning(
            "Les résultats réels n'ont pas pu être récupérés : l'application "
            "fonctionne sur des données simulées. Vérifiez votre connexion "
            "puis utilisez « Actualiser les résultats »."
        )
        return

    last_match = pd.Timestamp(fetch_report.last_match_date)
    age_days = (pd.Timestamp.now().normalize() - last_match.normalize()).days
    refreshed = fetch_report.refreshed_at

    left, middle, right = st.columns(3)
    left.metric("Matchs chargés", f"{len(matches):,}".replace(",", " "))
    middle.metric("Dernier match", last_match.strftime("%d/%m/%Y"))
    right.metric(
        "Données téléchargées",
        refreshed.astimezone().strftime("%d/%m/%Y %H:%M") if refreshed else "—",
    )

    if age_days > STALE_AFTER_DAYS:
        st.warning(
            f"Le dernier match chargé date de {age_days} jours. "
            "Cliquez sur « Actualiser les résultats » dans la barre latérale."
        )

    if fetch_report.errors:
        st.error(f"{len(fetch_report.errors)} source(s) en erreur.")
    st.dataframe(fetch_report.to_frame(), hide_index=True, width="stretch")

    with st.expander("Derniers résultats chargés"):
        columns = [
            "date",
            "league",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
            "result",
        ]
        recent = matches.sort_values("date", ascending=False).head(100)
        st.dataframe(recent[columns], hide_index=True, width="stretch")


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #


def main() -> None:
    """Point d'entrée de l'interface Streamlit.

    L'écran s'organise en trois blocs : le titre, le choix de l'affiche, puis
    une barre d'onglets donnant accès aux différentes analyses.
    """
    inject_theme()
    if not require_login():
        return

    st.title("⚽ Prédicteur de matchs")
    st.caption(
        "Cinq grands championnats européens · probabilités calibrées, "
        "puis toujours revues à la baisse pour l'aléa d'un match."
    )

    divisions, n_seasons, window, min_history, n_splits, token = render_sidebar()

    matches, fetch_report = load_dataset(divisions, n_seasons, token)
    journal = resolve_journal(matches)
    artifacts = train_model(
        divisions, n_seasons, window, min_history, n_splits, token
    )
    predictor = artifacts.predictor

    fixture = render_fixture_picker(matches)
    if fixture is None:
        return
    league, home_team, away_team = fixture

    unknown = predictor.unknown_teams(home_team, away_team)
    if unknown:
        st.warning(
            "Équipe(s) absente(s) du jeu d'entraînement : "
            f"{', '.join(unknown)}. La prédiction reste possible mais reposera "
            "uniquement sur les statistiques de forme."
        )

    probabilities, fixture_row = predictor.predict_fixture(
        matches, home_team, away_team
    )
    favourite = max(probabilities, key=probabilities.get)

    market_probabilities = (
        artifacts.markets.predict(fixture_row.to_frame().T)
        if artifacts.markets is not None
        else {}
    )
    score = predict_scoreline(matches, home_team, away_team, league=league)
    favourite_forecast = adjust_probability(
        probabilities[favourite], artifacts.report.reliability
    )
    record_prediction(
        matches,
        home_team,
        away_team,
        probabilities,
        favourite,
        favourite_forecast.conservative,
        str(score["score"]),
        int(score["home_goals"]),
        int(score["away_goals"]),
        league=league,
    )
    journal = resolve_journal(matches)

    prediction_tab, betting_tab, comparison_tab, drivers_tab, model_tab = st.tabs(
        [
            "🎯 Prédiction",
            "💰 Paris et marchés",
            "📊 Statistiques",
            "🔍 Variables influentes",
            "⚙️ Modèle et données",
        ]
    )

    with prediction_tab:
        render_prediction_tab(
            probabilities, home_team, away_team, artifacts.report.reliability
        )
        st.caption(
            "Cette prédiction est enregistrée. Au prochain chargement des "
            "résultats, on vérifiera si l'issue et le score étaient justes, "
            "puis le match servira à réentraîner le modèle."
        )

    with betting_tab:
        if artifacts.markets is None:
            st.info("Les marchés dérivés ne sont pas disponibles.")
        else:
            render_betting_tab(
                matches,
                probabilities,
                market_probabilities,
                artifacts.markets,
                home_team,
                away_team,
                artifacts.report.reliability,
                league,
            )

    with comparison_tab:
        render_comparison_tab(
            matches, fixture_row, home_team, away_team, league
        )

    with drivers_tab:
        render_drivers_tab(predictor, fixture_row, favourite)

    with model_tab:
        render_model_tab(artifacts, matches, fetch_report, journal)


if __name__ == "__main__":
    main()
