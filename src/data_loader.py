"""Chargement de l'historique des matchs et génération de données de repli.

Ce module expose un point d'entrée unique, :func:`load_matches`, qui privilégie
les **résultats réels** récupérés par :mod:`src.data_sources` et retombe sur un
jeu **synthétique** si aucune donnée réelle n'est disponible (première
exécution hors connexion, source indisponible, etc.).

Schéma interne commun aux deux origines :

==========================  ==================================================
Colonne                     Description
==========================  ==================================================
``match_id``                Identifiant unique du match.
``date``                    Date du match (``datetime64[ns]``).
``league``                  Nom du championnat.
``division``                Code du championnat (``"F1"``, ``"E0"``, ...).
``season``                  Code de saison (``"2627"``).
``home_team``               Nom de l'équipe recevante.
``away_team``               Nom de l'équipe visiteuse.
``home_goals`` / ``away_goals``
                            Buts marqués par chaque équipe.
``home_shots`` / ``away_shots``
                            Tirs tentés.
``home_shots_on_target`` / ``away_shots_on_target``
                            Tirs cadrés.
``home_corners`` / ``away_corners``
                            Corners obtenus.
``odds_home`` / ``odds_draw`` / ``odds_away``
                            Cotes de clôture d'un bookmaker de référence.
                            **Jamais utilisées comme variables du modèle** :
                            elles servent uniquement de point de comparaison.
``result``                  Issue du match : ``"1"``, ``"N"`` ou ``"2"``.
==========================  ==================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Final, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .data_sources import (
    DEFAULT_DIVISIONS,
    DEFAULT_N_SEASONS,
    FetchReport,
    load_real_matches,
)

# --------------------------------------------------------------------------- #
# Constantes
# --------------------------------------------------------------------------- #

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"

RESULT_HOME_WIN: Final[str] = "1"
RESULT_DRAW: Final[str] = "N"
RESULT_AWAY_WIN: Final[str] = "2"

#: Ordre canonique des classes, utilisé partout (modèle, graphiques, jauges).
RESULT_LABELS: Final[Tuple[str, str, str]] = (
    RESULT_HOME_WIN,
    RESULT_DRAW,
    RESULT_AWAY_WIN,
)

#: Libellés lisibles associés aux classes.
RESULT_DESCRIPTIONS: Final[Dict[str, str]] = {
    RESULT_HOME_WIN: "Victoire domicile",
    RESULT_DRAW: "Match nul",
    RESULT_AWAY_WIN: "Victoire extérieur",
}

#: Colonnes indispensables au pipeline de variables.
REQUIRED_COLUMNS: Final[Tuple[str, ...]] = (
    "match_id",
    "date",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
)

#: Statistiques de match, comptées en nombres entiers.
COUNT_COLUMNS: Final[Tuple[str, ...]] = (
    "home_goals",
    "away_goals",
    "home_shots",
    "away_shots",
    "home_shots_on_target",
    "away_shots_on_target",
    "home_corners",
    "away_corners",
)

#: Cotes du bookmaker de référence, exclues des variables du modèle.
ODDS_COLUMNS: Final[Tuple[str, str, str]] = ("odds_home", "odds_draw", "odds_away")

#: Championnat fictif utilisé par le générateur de repli.
DEFAULT_TEAMS: Final[Tuple[str, ...]] = (
    "Paris FC",
    "Olympique Lyonnais",
    "AS Monaco",
    "Stade Rennais",
    "LOSC Lille",
    "OGC Nice",
    "RC Lens",
    "Olympique Marseille",
    "FC Nantes",
    "Montpellier HSC",
    "Stade Brestois",
    "Toulouse FC",
    "RC Strasbourg",
    "AJ Auxerre",
    "Angers SCO",
    "FC Metz",
)

_DEFAULT_START_DATE: Final[str] = "2021-08-07"
_BASE_SCORING_RATE: Final[float] = 1.35  # buts moyens par équipe et par match
_HOME_ADVANTAGE: Final[float] = 0.16  # en échelle logarithmique
_TALENT_SPREAD: Final[float] = 0.30  # amplitude des niveaux entre 1er et dernier


# --------------------------------------------------------------------------- #
# Génération synthétique (repli)
# --------------------------------------------------------------------------- #


def _draw_team_strengths(
    teams: Sequence[str], rng: np.random.Generator
) -> pd.DataFrame:
    """Tire au sort les forces latentes d'attaque et de défense des équipes.

    Args:
        teams: Noms des équipes du championnat.
        rng: Générateur aléatoire NumPy (pour la reproductibilité).

    Returns:
        Un ``DataFrame`` indexé par équipe avec les colonnes ``attack`` et
        ``defense`` (échelle logarithmique, centrée sur 0).
    """
    n_teams = len(teams)
    # Échelle de talent : quelques cadors, un ventre mou, quelques mal classés.
    talent = np.linspace(_TALENT_SPREAD, -_TALENT_SPREAD, n_teams) + rng.normal(
        0.0, 0.08, n_teams
    )
    rng.shuffle(talent)

    attack = talent + rng.normal(0.0, 0.10, n_teams)
    defense = talent + rng.normal(0.0, 0.10, n_teams)
    return pd.DataFrame({"attack": attack, "defense": defense}, index=list(teams))


def _build_round(
    teams: Sequence[str], rng: np.random.Generator
) -> List[Tuple[str, str]]:
    """Construit une journée : chaque équipe joue exactement une fois.

    Args:
        teams: Noms des équipes (le nombre doit être pair).
        rng: Générateur aléatoire NumPy.

    Returns:
        La liste des affiches de la journée, ``(domicile, extérieur)``.

    Raises:
        ValueError: Si le nombre d'équipes est impair.
    """
    if len(teams) % 2 != 0:
        raise ValueError("Le nombre d'équipes doit être pair pour générer une journée.")

    shuffled = list(teams)
    rng.shuffle(shuffled)
    half = len(shuffled) // 2
    fixtures: List[Tuple[str, str]] = []
    for home, away in zip(shuffled[:half], shuffled[half:]):
        # Une affiche sur deux est inversée pour équilibrer domicile/extérieur.
        if rng.random() < 0.5:
            home, away = away, home
        fixtures.append((home, away))
    return fixtures


def _simulate_match(
    home_team: str,
    away_team: str,
    strengths: pd.DataFrame,
    rng: np.random.Generator,
) -> Dict[str, int]:
    """Simule les statistiques d'un match unique.

    Les buts suivent une loi de Poisson dont l'intensité dépend de l'attaque de
    l'équipe, de la défense adverse et de l'avantage du terrain. Tirs, tirs
    cadrés et corners sont corrélés à cette intensité, ce qui rend les
    variables explicatives réellement informatives.

    Args:
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        strengths: Forces latentes renvoyées par :func:`_draw_team_strengths`.
        rng: Générateur aléatoire NumPy.

    Returns:
        Un dictionnaire de statistiques brutes du match.
    """
    home_attack = float(strengths.at[home_team, "attack"])
    home_defense = float(strengths.at[home_team, "defense"])
    away_attack = float(strengths.at[away_team, "attack"])
    away_defense = float(strengths.at[away_team, "defense"])

    lambda_home = _BASE_SCORING_RATE * np.exp(
        home_attack - away_defense + _HOME_ADVANTAGE
    )
    lambda_away = _BASE_SCORING_RATE * np.exp(away_attack - home_defense)

    stats: Dict[str, int] = {}
    for prefix, intensity in (("home", lambda_home), ("away", lambda_away)):
        goals = int(rng.poisson(intensity))
        # Tirs cadrés : au moins autant que de buts, avec une part d'échecs.
        on_target = int(max(goals, rng.poisson(1.1 + 2.1 * intensity)))
        # Tirs tentés : environ un tiers sont cadrés.
        shots = int(on_target + rng.poisson(4.0 + 2.5 * intensity))
        corners = int(rng.poisson(2.5 + 1.8 * intensity))
        stats[f"{prefix}_goals"] = goals
        stats[f"{prefix}_shots_on_target"] = on_target
        stats[f"{prefix}_shots"] = shots
        stats[f"{prefix}_corners"] = corners

    return stats


def compute_result(home_goals: int, away_goals: int) -> str:
    """Convertit un score en issue 1N2.

    Args:
        home_goals: Buts de l'équipe à domicile.
        away_goals: Buts de l'équipe à l'extérieur.

    Returns:
        ``"1"`` (victoire domicile), ``"N"`` (nul) ou ``"2"`` (victoire ext.).
    """
    if home_goals > away_goals:
        return RESULT_HOME_WIN
    if home_goals < away_goals:
        return RESULT_AWAY_WIN
    return RESULT_DRAW


def generate_synthetic_matches(
    n_matches: int = 500,
    teams: Optional[Sequence[str]] = None,
    seed: int = 42,
    start_date: str = _DEFAULT_START_DATE,
) -> pd.DataFrame:
    """Génère un historique synthétique réaliste de matchs.

    Args:
        n_matches: Nombre de matchs à générer.
        teams: Équipes du championnat (``DEFAULT_TEAMS`` par défaut).
        seed: Graine aléatoire garantissant la reproductibilité.
        start_date: Date de la première journée (format ``YYYY-MM-DD``).

    Returns:
        Un ``DataFrame`` trié chronologiquement, au schéma interne.

    Raises:
        ValueError: Si ``n_matches`` est négatif ou s'il y a moins de 4 équipes.
    """
    if n_matches <= 0:
        raise ValueError("`n_matches` doit être strictement positif.")

    team_list: List[str] = list(teams) if teams is not None else list(DEFAULT_TEAMS)
    if len(team_list) < 4:
        raise ValueError("Il faut au moins 4 équipes pour générer un championnat.")
    if len(team_list) % 2 != 0:
        team_list = team_list[:-1]  # on garantit un nombre pair d'équipes

    rng = np.random.default_rng(seed)
    strengths = _draw_team_strengths(team_list, rng)

    rows: List[Dict[str, object]] = []
    current_date = pd.Timestamp(start_date)

    while len(rows) < n_matches:
        for home_team, away_team in _build_round(team_list, rng):
            if len(rows) >= n_matches:
                break
            stats = _simulate_match(home_team, away_team, strengths, rng)
            rows.append(
                {
                    "date": current_date + pd.Timedelta(days=int(rng.integers(0, 3))),
                    "league": "Championnat simulé",
                    "division": "SIM",
                    "season": "0000",
                    "home_team": home_team,
                    "away_team": away_team,
                    "result": compute_result(
                        stats["home_goals"], stats["away_goals"]
                    ),
                    **stats,
                }
            )
        current_date += pd.Timedelta(days=7)

    matches = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    matches.insert(0, "match_id", np.arange(1, len(matches) + 1))
    for column in ODDS_COLUMNS:
        matches[column] = np.nan
    return validate_matches(matches)


# --------------------------------------------------------------------------- #
# Validation et chargement
# --------------------------------------------------------------------------- #


def validate_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Valide et normalise un historique de matchs.

    Args:
        matches: Données brutes à contrôler.

    Returns:
        Une copie typée et triée chronologiquement du ``DataFrame``.

    Raises:
        ValueError: Si des colonnes obligatoires manquent ou si une issue est
            invalide.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in matches.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans les données : {missing}")

    frame = matches.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame["home_team"] = frame["home_team"].astype(str).str.strip()
    frame["away_team"] = frame["away_team"].astype(str).str.strip()

    for column in COUNT_COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")

    for column in ODDS_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype(float)

    for column, default in (("league", "Inconnu"), ("division", "NA"), ("season", "")):
        if column not in frame.columns:
            frame[column] = default

    known_results = set(RESULT_LABELS)
    observed = set(frame["result"].dropna().astype(str).unique())
    unexpected = observed - known_results
    if unexpected:
        raise ValueError(
            f"Issues inconnues rencontrées : {sorted(unexpected)}. "
            f"Valeurs attendues : {sorted(known_results)}."
        )

    return frame.sort_values(["date", "match_id"]).reset_index(drop=True)


def load_matches(
    divisions: Sequence[str] = DEFAULT_DIVISIONS,
    n_seasons: int = DEFAULT_N_SEASONS,
    force_refresh: bool = False,
    allow_synthetic_fallback: bool = True,
) -> Tuple[pd.DataFrame, Optional[FetchReport]]:
    """Charge l'historique des matchs, réel de préférence.

    Args:
        divisions: Championnats à charger.
        n_seasons: Nombre de saisons d'historique.
        force_refresh: Force le téléchargement des fichiers source.
        allow_synthetic_fallback: Autorise le repli sur des données simulées
            si aucune donnée réelle n'est accessible.

    Returns:
        Un couple ``(matchs, rapport)``. Le rapport vaut ``None`` lorsque les
        données proviennent du générateur synthétique.

    Raises:
        RuntimeError: Si aucune donnée réelle n'est disponible alors que le
            repli synthétique est désactivé.
    """
    try:
        matches, report = load_real_matches(
            divisions=divisions, n_seasons=n_seasons, force_refresh=force_refresh
        )
        return validate_matches(matches), report
    except Exception:
        if not allow_synthetic_fallback:
            raise
        return generate_synthetic_matches(n_matches=500), None


def odds_to_probabilities(odds: np.ndarray) -> np.ndarray:
    """Convertit des cotes décimales en probabilités implicites normalisées.

    L'inverse d'une cote surestime la probabilité réelle, car le bookmaker y
    intègre sa marge : la somme des trois inverses dépasse toujours 1. On
    normalise donc les trois valeurs pour qu'elles somment à 1, ce qui donne
    une estimation comparable à la sortie d'un modèle.

    Args:
        odds: Tableau ``(n_matchs, 3)`` de cotes décimales, dans l'ordre
            ``(domicile, nul, extérieur)``.

    Returns:
        Un tableau ``(n_matchs, 3)`` de probabilités ; les lignes dont une cote
        est manquante ou invalide contiennent des ``NaN``.
    """
    values = np.asarray(odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        implied = np.where(values > 0, 1.0 / values, np.nan)
        totals = implied.sum(axis=1, keepdims=True)
        probabilities = implied / totals
    return probabilities


def list_teams(matches: pd.DataFrame, league: Optional[str] = None) -> List[str]:
    """Renvoie la liste triée des équipes présentes dans l'historique.

    Args:
        matches: Historique des matchs.
        league: Si renseigné, restreint la liste à ce championnat.

    Returns:
        Les noms d'équipes, triés par ordre alphabétique.
    """
    frame = matches if league is None else matches[matches["league"] == league]
    teams = pd.concat([frame["home_team"], frame["away_team"]], ignore_index=True)
    return sorted(teams.dropna().astype(str).unique().tolist())


def list_leagues(matches: pd.DataFrame) -> List[str]:
    """Renvoie la liste triée des championnats présents dans l'historique.

    Args:
        matches: Historique des matchs.

    Returns:
        Les noms de championnats, triés par ordre alphabétique.
    """
    if "league" not in matches.columns:
        return []
    return sorted(matches["league"].dropna().astype(str).unique().tolist())


def current_season_matches(
    matches: pd.DataFrame, league: Optional[str] = None
) -> pd.DataFrame:
    """Restreint l'historique à la saison en cours, éventuellement une ligue.

    Args:
        matches: Historique complet.
        league: Nom du championnat ; ignoré s'il est ``None``.

    Returns:
        Les matchs de la saison la plus récente présente dans les données.
    """
    frame = matches
    if "season" in matches.columns:
        seasons = matches["season"].astype(str).replace("", np.nan).dropna()
        seasons = seasons[seasons.str.len() >= 4]
        if not seasons.empty:
            current = str(seasons.max())
            frame = matches[matches["season"].astype(str) == current]
    if league is not None and "league" in frame.columns:
        frame = frame[frame["league"] == league]
    return frame


def _team_record(played: pd.DataFrame, team: str) -> Dict[str, object]:
    """Agrège le bilan d'une équipe sur un sous-ensemble de matchs.

    Args:
        played: Matchs déjà filtrés (saison, lieu...).
        team: Équipe dont on calcule le bilan.

    Returns:
        Un dictionnaire de totaux et de moyennes.
    """
    if played.empty:
        return {
            "Matchs": 0,
            "V": 0,
            "N": 0,
            "D": 0,
            "BP": 0,
            "BC": 0,
            "Pts": 0,
            "Buts / match": float("nan"),
            "Encaissés / match": float("nan"),
        }

    is_home = played["home_team"] == team
    goals_for = pd.to_numeric(
        played["home_goals"].where(is_home, played["away_goals"]), errors="coerce"
    )
    goals_against = pd.to_numeric(
        played["away_goals"].where(is_home, played["home_goals"]), errors="coerce"
    )
    wins = int((goals_for > goals_against).sum())
    draws = int((goals_for == goals_against).sum())
    losses = int((goals_for < goals_against).sum())
    scored = float(goals_for.sum())
    conceded = float(goals_against.sum())
    n_matches = int(len(played))
    return {
        "Matchs": n_matches,
        "V": wins,
        "N": draws,
        "D": losses,
        "BP": int(scored),
        "BC": int(conceded),
        "Pts": 3 * wins + draws,
        "Buts / match": scored / n_matches,
        "Encaissés / match": conceded / n_matches,
    }


def team_season_record(
    matches: pd.DataFrame, team: str, league: Optional[str] = None
) -> pd.DataFrame:
    """Bilan de saison d'une équipe : ensemble, domicile, extérieur.

    Args:
        matches: Historique complet.
        team: Équipe concernée.
        league: Championnat, pour isoler la saison locale.

    Returns:
        Un ``DataFrame`` de trois lignes (Saison, Domicile, Extérieur).
    """
    season = current_season_matches(matches, league=league)
    played = season[
        (season["home_team"] == team) | (season["away_team"] == team)
    ]
    home = played[played["home_team"] == team]
    away = played[played["away_team"] == team]

    rows = []
    for label, subset in (
        ("Saison", played),
        ("Domicile", home),
        ("Extérieur", away),
    ):
        record = _team_record(subset, team)
        record["Lieu"] = label
        rows.append(record)

    frame = pd.DataFrame(rows)
    return frame[
        [
            "Lieu",
            "Matchs",
            "V",
            "N",
            "D",
            "BP",
            "BC",
            "Pts",
            "Buts / match",
            "Encaissés / match",
        ]
    ]


def format_season_record(record: pd.DataFrame) -> pd.DataFrame:
    """Met en forme un bilan de saison pour l'affichage.

    Args:
        record: Tableau renvoyé par :func:`team_season_record`.

    Returns:
        Le même tableau, moyennes arrondies.
    """
    formatted = record.copy()
    for column in ("Buts / match", "Encaissés / match"):
        formatted[column] = formatted[column].map(
            lambda value: "—" if pd.isna(value) else f"{float(value):.2f}"
        )
    return formatted


def season_matchup_table(
    matches: pd.DataFrame,
    home_team: str,
    away_team: str,
    league: Optional[str] = None,
) -> pd.DataFrame:
    """Compare le domicile de l'hôte à l'extérieur du visiteur, saison en cours.

    Args:
        matches: Historique complet.
        home_team: Équipe qui reçoit.
        away_team: Équipe qui se déplace.
        league: Championnat de l'affiche.

    Returns:
        Un tableau croisé prêt à afficher.
    """
    home = team_season_record(matches, home_team, league=league)
    away = team_season_record(matches, away_team, league=league)
    home_row = home.loc[home["Lieu"] == "Domicile"].iloc[0]
    away_row = away.loc[away["Lieu"] == "Extérieur"].iloc[0]

    def _fmt(value: object, digits: int = 0) -> str:
        if pd.isna(value):
            return "—"
        number = float(value)
        return f"{number:.{digits}f}" if digits else f"{int(number)}"

    rows = [
        ("Matchs", _fmt(home_row["Matchs"]), _fmt(away_row["Matchs"])),
        ("Victoires", _fmt(home_row["V"]), _fmt(away_row["V"])),
        ("Nuls", _fmt(home_row["N"]), _fmt(away_row["N"])),
        ("Défaites", _fmt(home_row["D"]), _fmt(away_row["D"])),
        ("Points", _fmt(home_row["Pts"]), _fmt(away_row["Pts"])),
        ("Buts marqués", _fmt(home_row["BP"]), _fmt(away_row["BP"])),
        ("Buts encaissés", _fmt(home_row["BC"]), _fmt(away_row["BC"])),
        (
            "Buts / match",
            _fmt(home_row["Buts / match"], 2),
            _fmt(away_row["Buts / match"], 2),
        ),
        (
            "Encaissés / match",
            _fmt(home_row["Encaissés / match"], 2),
            _fmt(away_row["Encaissés / match"], 2),
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "Indicateur",
            f"{home_team} à domicile",
            f"{away_team} à l'extérieur",
        ],
    )


def team_history(matches: pd.DataFrame, team: str, limit: int = 5) -> pd.DataFrame:
    """Extrait les derniers matchs disputés par une équipe.

    Args:
        matches: Historique complet des matchs.
        team: Nom de l'équipe recherchée.
        limit: Nombre maximal de matchs renvoyés (les plus récents).

    Returns:
        Un ``DataFrame`` lisible : date, adversaire, lieu, score et issue vue
        depuis l'équipe (``V``, ``N`` ou ``D``).
    """
    played = matches[
        (matches["home_team"] == team) | (matches["away_team"] == team)
    ].sort_values("date", ascending=False)
    played = played.head(limit)

    is_home = played["home_team"] == team
    goals_for = played["home_goals"].where(is_home, played["away_goals"])
    goals_against = played["away_goals"].where(is_home, played["home_goals"])
    opponents = played["away_team"].where(is_home, played["home_team"])

    outcome = np.select(
        [goals_for > goals_against, goals_for == goals_against],
        ["V", "N"],
        default="D",
    )

    return pd.DataFrame(
        {
            "Date": played["date"].dt.strftime("%d/%m/%Y").to_numpy(),
            "Adversaire": opponents.to_numpy(),
            "Lieu": np.where(is_home.to_numpy(), "Domicile", "Extérieur"),
            "Score": [
                f"{int(gf)} - {int(ga)}" for gf, ga in zip(goals_for, goals_against)
            ],
            "Issue": outcome,
        }
    )
