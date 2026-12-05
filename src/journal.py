"""Journal des prédictions : enregistrement, puis vérification au chargement.

Le modèle s'entraîne sur l'historique *connu*. Pour savoir s'il a raison
en conditions réelles, on fige une prédiction **avant** que le résultat
n'apparaisse dans les données. Au prochain chargement des nouveaux matchs :

1. on rattache chaque prédiction en attente au premier match homonyme
   postérieur à la date de coupure ;
2. on note si l'issue 1N2 et le score étaient justes ;
3. ces matchs, désormais connus, rentrent dans le prochain entraînement.

Une prédiction n'est donc jamais jugée sur un match déjà présent dans
l'historique au moment où elle a été émise : pas de fuite temporelle.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .data_loader import DATA_DIR, RESULT_AWAY_WIN, RESULT_DRAW, RESULT_HOME_WIN

JOURNAL_PATH: Path = DATA_DIR / "predictions.json"

_RESULT_LABELS = {
    RESULT_HOME_WIN: "Victoire domicile",
    RESULT_DRAW: "Match nul",
    RESULT_AWAY_WIN: "Victoire extérieur",
}


@dataclass
class JournalEntry:
    """Une prédiction figée, éventuellement déjà confrontée au résultat.

    Attributes:
        id: Identifiant unique.
        predicted_at: Horodatage d'enregistrement (UTC).
        data_cutoff: Dernière date connue dans l'historique au moment
            de la prédiction. Le match retenu devra être strictement
            postérieur.
        league: Championnat.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        p1: Probabilité brute de victoire domicile.
        pN: Probabilité brute de match nul.
        p2: Probabilité brute de victoire extérieur.
        favourite: Issue retenue (``1``, ``N`` ou ``2``).
        p_favourite: Probabilité prudente de cette issue.
        score: Score le plus probable, au format ``2 - 1``.
        home_goals: Buts domicile du score prévu.
        away_goals: Buts extérieur du score prévu.
        status: ``pending`` ou ``resolved``.
        actual_date: Date du match réel, si résolu.
        actual_result: Issue réelle.
        actual_home_goals: Buts domicile réels.
        actual_away_goals: Buts extérieur réels.
        result_hit: ``True`` si l'issue 1N2 était juste.
        score_hit: ``True`` si le score exact était juste.
    """

    id: str
    predicted_at: str
    data_cutoff: str
    league: str
    home_team: str
    away_team: str
    p1: float
    pN: float
    p2: float
    favourite: str
    p_favourite: float
    score: str
    home_goals: int
    away_goals: int
    status: str = "pending"
    actual_date: Optional[str] = None
    actual_result: Optional[str] = None
    actual_home_goals: Optional[int] = None
    actual_away_goals: Optional[int] = None
    result_hit: Optional[bool] = None
    score_hit: Optional[bool] = None

    @property
    def is_pending(self) -> bool:
        """Indique si le résultat n'est pas encore connu."""
        return self.status == "pending"


@dataclass
class JournalSummary:
    """Synthèse du journal, pour l'affichage et le suivi.

    Attributes:
        pending: Prédictions encore en attente d'un résultat.
        resolved: Prédictions déjà confrontées à un match réel.
        result_accuracy: Taux de bonnes issues 1N2, ``NaN`` si rien.
        score_accuracy: Taux de scores exacts, ``NaN`` si rien.
        newly_resolved: Nombre de prédictions tranchées au dernier passage.
    """

    pending: List[JournalEntry] = field(default_factory=list)
    resolved: List[JournalEntry] = field(default_factory=list)
    result_accuracy: float = float("nan")
    score_accuracy: float = float("nan")
    newly_resolved: int = 0


def _now_iso() -> str:
    """Horodatage UTC au format ISO."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _cutoff_iso(matches: pd.DataFrame) -> str:
    """Date du dernier match connu, au format ISO (jour).

    Args:
        matches: Historique chargé.

    Returns:
        Une date ``YYYY-MM-DD``, ou la date du jour si l'historique est vide.
    """
    if matches.empty or "date" not in matches.columns:
        return datetime.now(timezone.utc).date().isoformat()
    last = pd.Timestamp(matches["date"].max()).normalize()
    return last.strftime("%Y-%m-%d")


def load_journal(path: Optional[Path] = None) -> List[JournalEntry]:
    """Charge le journal depuis le disque.

    Args:
        path: Fichier JSON ; ``data/predictions.json`` par défaut.

    Returns:
        La liste des prédictions, éventuellement vide.
    """
    source = path or JOURNAL_PATH
    if not source.exists():
        return []
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    raw = payload.get("entries", payload if isinstance(payload, list) else [])
    entries: List[JournalEntry] = []
    for item in raw:
        try:
            entries.append(JournalEntry(**item))
        except TypeError:
            continue
    return entries


def save_journal(
    entries: Sequence[JournalEntry], path: Optional[Path] = None
) -> Path:
    """Écrit le journal sur le disque.

    Args:
        entries: Prédictions à persister.
        path: Destination ; ``data/predictions.json`` par défaut.

    Returns:
        Le chemin effectivement écrit.
    """
    target = path or JOURNAL_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": _now_iso(),
        "entries": [asdict(entry) for entry in entries],
    }
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return target


def record_prediction(
    matches: pd.DataFrame,
    home_team: str,
    away_team: str,
    probabilities: Dict[str, float],
    favourite: str,
    p_favourite: float,
    score: str,
    home_goals: int,
    away_goals: int,
    league: str = "",
    path: Optional[Path] = None,
) -> JournalEntry:
    """Enregistre (ou met à jour) la prédiction en attente d'une affiche.

    S'il existe déjà une prédiction *en attente* pour le même couple
    domicile / extérieur, on la remplace par la version la plus récente
    du modèle. Les prédictions déjà tranchées ne sont jamais écrasées.

    Args:
        matches: Historique connu au moment de la prédiction.
        home_team: Équipe recevante.
        away_team: Équipe visiteuse.
        probabilities: Probabilités 1N2 brutes.
        favourite: Issue retenue.
        p_favourite: Probabilité prudente de cette issue.
        score: Score le plus probable.
        home_goals: Buts domicile prévus.
        away_goals: Buts extérieur prévus.
        league: Championnat.
        path: Fichier du journal.

    Returns:
        L'entrée enregistrée.
    """
    entries = load_journal(path)
    cutoff = _cutoff_iso(matches)
    pending = next(
        (
            entry
            for entry in entries
            if entry.is_pending
            and entry.home_team == home_team
            and entry.away_team == away_team
        ),
        None,
    )
    if pending is None:
        pending = JournalEntry(
            id=uuid.uuid4().hex[:12],
            predicted_at=_now_iso(),
            data_cutoff=cutoff,
            league=league,
            home_team=home_team,
            away_team=away_team,
            p1=float(probabilities.get(RESULT_HOME_WIN, 0.0)),
            pN=float(probabilities.get(RESULT_DRAW, 0.0)),
            p2=float(probabilities.get(RESULT_AWAY_WIN, 0.0)),
            favourite=favourite,
            p_favourite=float(p_favourite),
            score=score,
            home_goals=int(home_goals),
            away_goals=int(away_goals),
        )
        entries.append(pending)
    else:
        pending.predicted_at = _now_iso()
        pending.data_cutoff = cutoff
        pending.league = league
        pending.p1 = float(probabilities.get(RESULT_HOME_WIN, 0.0))
        pending.pN = float(probabilities.get(RESULT_DRAW, 0.0))
        pending.p2 = float(probabilities.get(RESULT_AWAY_WIN, 0.0))
        pending.favourite = favourite
        pending.p_favourite = float(p_favourite)
        pending.score = score
        pending.home_goals = int(home_goals)
        pending.away_goals = int(away_goals)

    save_journal(entries, path)
    return pending


def resolve_journal(
    matches: pd.DataFrame, path: Optional[Path] = None
) -> JournalSummary:
    """Confronte les prédictions en attente aux nouveaux résultats.

    Args:
        matches: Historique à jour, après chargement ou rafraîchissement.
        path: Fichier du journal.

    Returns:
        La synthèse, avec le nombre de prédictions nouvellement tranchées.
    """
    entries = load_journal(path)
    if not entries or matches.empty:
        return summarize(entries, newly_resolved=0)

    known = matches.dropna(subset=["home_team", "away_team", "date", "result"])
    newly = 0
    for entry in entries:
        if not entry.is_pending:
            continue
        cutoff = pd.Timestamp(entry.data_cutoff)
        played = known[
            (known["home_team"] == entry.home_team)
            & (known["away_team"] == entry.away_team)
            & (pd.to_datetime(known["date"]) > cutoff)
        ].sort_values("date")
        if played.empty:
            continue
        match = played.iloc[0]
        actual_result = str(match["result"])
        home_goals = pd.to_numeric(match["home_goals"], errors="coerce")
        away_goals = pd.to_numeric(match["away_goals"], errors="coerce")
        actual_home = 0 if pd.isna(home_goals) else int(home_goals)
        actual_away = 0 if pd.isna(away_goals) else int(away_goals)
        entry.status = "resolved"
        entry.actual_date = pd.Timestamp(match["date"]).strftime("%Y-%m-%d")
        entry.actual_result = actual_result
        entry.actual_home_goals = actual_home
        entry.actual_away_goals = actual_away
        entry.result_hit = actual_result == entry.favourite
        entry.score_hit = (
            actual_home == entry.home_goals and actual_away == entry.away_goals
        )
        newly += 1

    if newly:
        save_journal(entries, path)
    return summarize(entries, newly_resolved=newly)


def summarize(
    entries: Sequence[JournalEntry], newly_resolved: int = 0
) -> JournalSummary:
    """Agrège le journal.

    Args:
        entries: Prédictions chargées.
        newly_resolved: Nombre de résolutions lors de ce passage.

    Returns:
        La synthèse :class:`JournalSummary`.
    """
    pending = [entry for entry in entries if entry.is_pending]
    resolved = [entry for entry in entries if not entry.is_pending]
    result_hits = [
        entry.result_hit for entry in resolved if entry.result_hit is not None
    ]
    score_hits = [
        entry.score_hit for entry in resolved if entry.score_hit is not None
    ]
    return JournalSummary(
        pending=pending,
        resolved=resolved,
        result_accuracy=(
            float(np.mean(result_hits)) if result_hits else float("nan")
        ),
        score_accuracy=float(np.mean(score_hits)) if score_hits else float("nan"),
        newly_resolved=newly_resolved,
    )


def journal_to_frame(entries: Sequence[JournalEntry]) -> pd.DataFrame:
    """Met le journal en tableau lisible.

    Args:
        entries: Prédictions à afficher.

    Returns:
        Un ``DataFrame`` trié, les plus récentes d'abord.
    """
    if not entries:
        return pd.DataFrame(
            columns=[
                "Date prévue",
                "Affiche",
                "Pronostic",
                "Score prévu",
                "Résultat",
                "Score réel",
                "Issue",
                "Score exact",
            ]
        )

    rows: List[Dict[str, str]] = []
    for entry in sorted(entries, key=lambda item: item.predicted_at, reverse=True):
        if entry.status == "resolved":
            issue = "Juste" if entry.result_hit else "Faux"
            exact = "Juste" if entry.score_hit else "Faux"
            actual = _RESULT_LABELS.get(entry.actual_result or "", "—")
            actual_score = (
                f"{entry.actual_home_goals} - {entry.actual_away_goals}"
                if entry.actual_home_goals is not None
                else "—"
            )
            when = entry.actual_date or entry.predicted_at[:10]
        else:
            issue, exact, actual, actual_score = "En attente", "—", "—", "—"
            when = entry.predicted_at[:10]

        rows.append(
            {
                "Date prévue": when,
                "Affiche": f"{entry.home_team} - {entry.away_team}",
                "Pronostic": _RESULT_LABELS.get(entry.favourite, entry.favourite),
                "Score prévu": entry.score,
                "Résultat": actual,
                "Score réel": actual_score,
                "Issue": issue,
                "Score exact": exact,
            }
        )
    return pd.DataFrame(rows)
