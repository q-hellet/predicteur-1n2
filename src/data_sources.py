"""Récupération des résultats réels de football depuis football-data.co.uk.

La source retenue publie, pour chaque championnat et chaque saison, un fichier
CSV librement accessible (aucune clé d'API) contenant les scores, les
statistiques de match et les cotes des principaux bookmakers. Les fichiers sont
rafraîchis plusieurs fois par semaine.

Organisation du module :

* :func:`season_codes` déduit les codes de saison à télécharger de la date du
  jour (une saison européenne débute en été) ;
* :func:`fetch_division_season` télécharge **ou** relit le cache disque d'un
  couple championnat/saison ;
* :func:`load_real_matches` agrège l'ensemble et renvoie un historique
  normalisé, accompagné d'un rapport de fraîcheur.

Le cache disque (``data/raw/``) rend l'application utilisable hors connexion :
sans réseau, les fichiers déjà téléchargés sont réutilisés et un avertissement
est remonté plutôt qu'une erreur.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Dict, Final, List, Optional, Sequence, Tuple

import pandas as pd
import requests

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
RAW_CACHE_DIR: Final[Path] = PROJECT_ROOT / "data" / "raw"

BASE_URL: Final[str] = "https://www.football-data.co.uk/mmz4281/{season}/{division}.csv"
_USER_AGENT: Final[str] = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
)
_REQUEST_TIMEOUT: Final[int] = 30
_SOURCE_ENCODING: Final[str] = "latin-1"

#: Championnats couverts : code football-data.co.uk → nom affiché.
LEAGUES: Final[Dict[str, str]] = {
    "F1": "Ligue 1",
    "E0": "Premier League",
    "SP1": "Liga",
    "I1": "Serie A",
    "D1": "Bundesliga",
}

#: Championnats sélectionnés par défaut (les « cinq grands »).
DEFAULT_DIVISIONS: Final[Tuple[str, ...]] = tuple(LEAGUES)

#: Nombre de saisons d'historique chargées par défaut.
DEFAULT_N_SEASONS: Final[int] = 3

#: Mois (inclus) à partir duquel une nouvelle saison européenne démarre.
_SEASON_START_MONTH: Final[int] = 7

#: Correspondance entre les colonnes de la source et le schéma interne.
_COLUMN_MAPPING: Final[Dict[str, str]] = {
    "Date": "date",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_shots_on_target",
    "AST": "away_shots_on_target",
    "HC": "home_corners",
    "AC": "away_corners",
    "B365H": "odds_home",
    "B365D": "odds_draw",
    "B365A": "odds_away",
}

#: Colonnes sans lesquelles un fichier est considéré comme inexploitable.
_MANDATORY_SOURCE_COLUMNS: Final[Tuple[str, ...]] = (
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR",
)

#: Traduction du code résultat de la source vers le code interne 1N2.
_RESULT_MAPPING: Final[Dict[str, str]] = {"H": "1", "D": "N", "A": "2"}


# --------------------------------------------------------------------------- #
# Rapports
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SourceStatus:
    """État de récupération d'un couple championnat / saison.

    Attributes:
        division: Code du championnat (``"F1"``, ``"E0"``, ...).
        season: Code de saison football-data (``"2627"``).
        n_matches: Nombre de matchs exploitables récupérés.
        from_cache: ``True`` si les données proviennent du cache disque.
        downloaded_at: Horodatage UTC du fichier utilisé.
        error: Message d'erreur si la récupération a échoué.
    """

    division: str
    season: str
    n_matches: int = 0
    from_cache: bool = False
    downloaded_at: Optional[datetime] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        """Indique si la récupération s'est déroulée sans erreur."""
        return self.error is None


@dataclass(frozen=True)
class FetchReport:
    """Synthèse d'un chargement de données réelles.

    Attributes:
        statuses: État détaillé de chaque fichier source.
        last_match_date: Date du match le plus récent de l'historique.
        refreshed_at: Horodatage UTC du téléchargement le plus récent.
        used_network: ``True`` si au moins un fichier a été téléchargé.
    """

    statuses: List[SourceStatus] = field(default_factory=list)
    last_match_date: Optional[pd.Timestamp] = None
    refreshed_at: Optional[datetime] = None
    used_network: bool = False

    @property
    def errors(self) -> List[SourceStatus]:
        """Liste des sources en échec."""
        return [status for status in self.statuses if not status.ok]

    @property
    def n_matches(self) -> int:
        """Nombre total de matchs chargés."""
        return sum(status.n_matches for status in self.statuses)

    def to_frame(self) -> pd.DataFrame:
        """Restitue le détail des sources sous forme de tableau.

        Returns:
            Un ``DataFrame`` lisible destiné à l'interface.
        """
        return pd.DataFrame(
            [
                {
                    "Championnat": LEAGUES.get(status.division, status.division),
                    "Saison": format_season(status.season),
                    "Matchs": status.n_matches,
                    "Origine": "cache" if status.from_cache else "téléchargé",
                    "Mise à jour": (
                        status.downloaded_at.astimezone().strftime("%d/%m/%Y %H:%M")
                        if status.downloaded_at
                        else "—"
                    ),
                    "Erreur": status.error or "",
                }
                for status in self.statuses
            ]
        )


# --------------------------------------------------------------------------- #
# Saisons
# --------------------------------------------------------------------------- #


def current_season_code(reference: Optional[datetime] = None) -> str:
    """Détermine le code de la saison en cours.

    Args:
        reference: Date de référence ; date du jour si ``None``.

    Returns:
        Le code sur quatre chiffres attendu par la source (ex. ``"2627"``
        pour la saison 2026/2027).
    """
    today = reference or datetime.now()
    start_year = today.year if today.month >= _SEASON_START_MONTH else today.year - 1
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_codes(
    n_seasons: int = DEFAULT_N_SEASONS, reference: Optional[datetime] = None
) -> List[str]:
    """Liste les codes des ``n_seasons`` dernières saisons, saison en cours incluse.

    Args:
        n_seasons: Nombre de saisons souhaitées.
        reference: Date de référence ; date du jour si ``None``.

    Returns:
        Les codes de saison, de la plus ancienne à la plus récente.

    Raises:
        ValueError: Si ``n_seasons`` est inférieur à 1.
    """
    if n_seasons < 1:
        raise ValueError("`n_seasons` doit valoir au moins 1.")

    today = reference or datetime.now()
    start_year = today.year if today.month >= _SEASON_START_MONTH else today.year - 1
    years = range(start_year - n_seasons + 1, start_year + 1)
    return [f"{year % 100:02d}{(year + 1) % 100:02d}" for year in years]


def format_season(season: str) -> str:
    """Met en forme un code de saison pour l'affichage.

    Args:
        season: Code sur quatre chiffres (``"2627"``).

    Returns:
        La saison au format ``"2026/2027"``.
    """
    if len(season) != 4 or not season.isdigit():
        return season
    first, second = int(season[:2]), int(season[2:])
    return f"20{first:02d}/20{second:02d}"


# --------------------------------------------------------------------------- #
# Téléchargement et cache
# --------------------------------------------------------------------------- #


def cache_path(division: str, season: str, cache_dir: Optional[Path] = None) -> Path:
    """Renvoie le chemin de cache d'un couple championnat / saison.

    Args:
        division: Code du championnat.
        season: Code de saison.
        cache_dir: Répertoire de cache ; ``data/raw`` par défaut.

    Returns:
        Le chemin du fichier CSV local.
    """
    directory = Path(cache_dir) if cache_dir is not None else RAW_CACHE_DIR
    return directory / f"{division}_{season}.csv"


def _download(division: str, season: str) -> str:
    """Télécharge le CSV brut d'un championnat pour une saison.

    Args:
        division: Code du championnat.
        season: Code de saison.

    Returns:
        Le contenu textuel du CSV.

    Raises:
        requests.HTTPError: Si la source renvoie un statut d'erreur.
        requests.RequestException: En cas de problème réseau.
    """
    url = BASE_URL.format(season=season, division=division)
    response = requests.get(
        url, headers={"User-Agent": _USER_AGENT}, timeout=_REQUEST_TIMEOUT
    )
    response.raise_for_status()
    response.encoding = _SOURCE_ENCODING
    return response.text


def fetch_division_season(
    division: str,
    season: str,
    force_refresh: bool = False,
    cache_dir: Optional[Path] = None,
) -> Tuple[Optional[pd.DataFrame], SourceStatus]:
    """Récupère les matchs d'un championnat pour une saison donnée.

    Le cache disque est utilisé en priorité : le réseau n'est sollicité que si
    le fichier local est absent ou si ``force_refresh`` est demandé. En cas
    d'échec réseau, le cache existant sert de solution de repli.

    Args:
        division: Code du championnat.
        season: Code de saison.
        force_refresh: Force un nouveau téléchargement.
        cache_dir: Répertoire de cache ; ``data/raw`` par défaut.

    Returns:
        Un couple ``(matchs, statut)``. ``matchs`` vaut ``None`` si la source
        n'a pu être ni téléchargée ni relue depuis le cache.
    """
    path = cache_path(division, season, cache_dir)
    should_download = force_refresh or not path.exists()
    download_error: Optional[str] = None

    if should_download:
        try:
            payload = _download(division, season)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(payload, encoding=_SOURCE_ENCODING)
        except Exception as error:  # réseau indisponible, 404, proxy, ...
            download_error = f"{type(error).__name__}: {error}"

    if not path.exists():
        return None, SourceStatus(
            division=division,
            season=season,
            error=download_error or "Aucune donnée locale ni distante.",
        )

    try:
        raw = pd.read_csv(path, encoding=_SOURCE_ENCODING)
        matches = normalize_raw(raw, division=division, season=season)
    except Exception as error:
        return None, SourceStatus(
            division=division,
            season=season,
            error=f"Lecture impossible ({type(error).__name__}: {error})",
        )

    status = SourceStatus(
        division=division,
        season=season,
        n_matches=len(matches),
        from_cache=download_error is not None or not should_download,
        downloaded_at=datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
        error=download_error,
    )
    return matches, status


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #


def normalize_raw(raw: pd.DataFrame, division: str, season: str) -> pd.DataFrame:
    """Convertit un CSV brut de la source vers le schéma interne.

    Args:
        raw: Contenu brut du fichier source.
        division: Code du championnat.
        season: Code de saison.

    Returns:
        Un ``DataFrame`` au schéma interne, trié par date, limité aux matchs
        effectivement joués.

    Raises:
        ValueError: Si des colonnes indispensables sont absentes.
    """
    missing = [c for c in _MANDATORY_SOURCE_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"Colonnes absentes du fichier source : {missing}")

    frame = raw.dropna(how="all").copy()
    available = {
        source: target
        for source, target in _COLUMN_MAPPING.items()
        if source in frame.columns
    }
    matches = frame[list(available)].rename(columns=available)

    # La source utilise le format jour/mois/année, sur deux ou quatre chiffres.
    matches["date"] = pd.to_datetime(
        matches["date"], format="mixed", dayfirst=True, errors="coerce"
    )
    matches["result"] = frame["FTR"].map(_RESULT_MAPPING)

    matches["league"] = LEAGUES.get(division, division)
    matches["division"] = division
    matches["season"] = season

    for column in (
        "home_goals",
        "away_goals",
        "home_shots",
        "away_shots",
        "home_shots_on_target",
        "away_shots_on_target",
        "home_corners",
        "away_corners",
    ):
        if column not in matches.columns:
            matches[column] = pd.NA
        numeric = pd.to_numeric(matches[column], errors="coerce")
        matches[column] = numeric.astype("Int64")

    for column in ("odds_home", "odds_draw", "odds_away"):
        if column not in matches.columns:
            matches[column] = pd.NA
        matches[column] = pd.to_numeric(matches[column], errors="coerce").astype(float)

    for column in ("home_team", "away_team"):
        matches[column] = matches[column].astype(str).str.strip()

    # On ne conserve que les rencontres réellement disputées et datées.
    playable = (
        matches["date"].notna()
        & matches["result"].notna()
        & matches["home_goals"].notna()
        & matches["away_goals"].notna()
    )
    matches = matches.loc[playable]

    return matches.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Chargement agrégé
# --------------------------------------------------------------------------- #


def load_real_matches(
    divisions: Sequence[str] = DEFAULT_DIVISIONS,
    n_seasons: int = DEFAULT_N_SEASONS,
    force_refresh: bool = False,
    cache_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, FetchReport]:
    """Charge l'historique réel de plusieurs championnats sur plusieurs saisons.

    Args:
        divisions: Codes des championnats à charger.
        n_seasons: Nombre de saisons d'historique, saison en cours incluse.
        force_refresh: Force le téléchargement de toutes les sources.
        cache_dir: Répertoire de cache ; ``data/raw`` par défaut.

    Returns:
        Un couple ``(matchs, rapport)`` où ``matchs`` est l'historique
        normalisé et trié chronologiquement.

    Raises:
        RuntimeError: Si aucune source n'a pu être chargée.
    """
    seasons = season_codes(n_seasons)
    frames: List[pd.DataFrame] = []
    statuses: List[SourceStatus] = []

    for division in divisions:
        for season in seasons:
            matches, status = fetch_division_season(
                division, season, force_refresh=force_refresh, cache_dir=cache_dir
            )
            statuses.append(status)
            if matches is not None and not matches.empty:
                frames.append(matches)

    if not frames:
        details = "; ".join(
            f"{status.division}/{status.season}: {status.error}"
            for status in statuses
            if status.error
        )
        raise RuntimeError(f"Aucune donnée réelle disponible. {details}")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["date", "home_team"]).reset_index(drop=True)
    combined.insert(0, "match_id", range(1, len(combined) + 1))

    downloads = [s.downloaded_at for s in statuses if s.downloaded_at is not None]
    report = FetchReport(
        statuses=statuses,
        last_match_date=combined["date"].max(),
        refreshed_at=max(downloads) if downloads else None,
        used_network=any(not s.from_cache and s.ok for s in statuses),
    )
    return combined, report
