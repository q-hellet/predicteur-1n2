"""Contrôle d'accès par mot de passe, avant tout chargement de données.

Le mot de passe ne vit **jamais** dans le code. Il est lu, dans cet ordre :

1. la variable d'environnement ``APP_PASSWORD`` ;
2. le secret Streamlit ``app_password`` (fichier local
   ``.streamlit/secrets.toml``, ou secrets du cloud).

La comparaison utilise :func:`hmac.compare_digest` pour éviter les fuites
par timing. Tant que la session n'est pas authentifiée, le modèle n'est
pas entraîné et aucune statistique n'est affichée.
"""

from __future__ import annotations

import hmac
import os
import streamlit as st

_SESSION_KEY: str = "authenticated"


def configured_password() -> str:
    """Renvoie le mot de passe attendu, ou une chaîne vide s'il manque.

    Returns:
        Le secret configuré, éventuellement vide.
    """
    from_env = os.environ.get("APP_PASSWORD", "").strip()
    if from_env:
        return from_env
    try:
        value = st.secrets.get("app_password", "")
    except Exception:
        return ""
    return str(value).strip()


def is_authenticated() -> bool:
    """Indique si la session courante a déjà saisi le bon mot de passe."""
    return bool(st.session_state.get(_SESSION_KEY))


def logout() -> None:
    """Oublie l'authentification de la session."""
    st.session_state[_SESSION_KEY] = False


def _passwords_match(offered: str, expected: str) -> bool:
    """Compare deux secrets à temps constant.

    Args:
        offered: Saisie utilisateur.
        expected: Mot de passe configuré.

    Returns:
        ``True`` si les deux chaînes coïncident.
    """
    offered_b = offered.encode("utf-8")
    expected_b = expected.encode("utf-8")
    if len(offered_b) != len(expected_b):
        hmac.compare_digest(expected_b, expected_b)
        return False
    return hmac.compare_digest(offered_b, expected_b)


def render_login(expected: str) -> bool:
    """Affiche le formulaire d'entrée.

    Args:
        expected: Mot de passe configuré.

    Returns:
        ``True`` si l'utilisateur vient de s'authentifier.
    """
    st.markdown("### Accès protégé")
    st.caption("Cette application est privée. Saisis le mot de passe pour entrer.")
    with st.form("login_form", clear_on_submit=False):
        offered = st.text_input("Mot de passe", type="password")
        submitted = st.form_submit_button("Entrer", width="stretch")
    if not submitted:
        return False
    if _passwords_match(offered, expected):
        st.session_state[_SESSION_KEY] = True
        st.rerun()
        return True
    st.error("Mot de passe incorrect.")
    return False


def require_login() -> bool:
    """Bloque l'app tant que la session n'est pas authentifiée.

    Returns:
        ``True`` si l'accès est autorisé, ``False`` sinon (l'appelant doit
        s'arrêter : aucune donnée n'a été chargée).
    """
    if is_authenticated():
        return True

    expected = configured_password()
    if not expected:
        st.error(
            "Aucun mot de passe n'est configuré. Ajoute `app_password` dans "
            "`.streamlit/secrets.toml` (en local) ou dans les secrets "
            "Streamlit Cloud, sans jamais le committer."
        )
        return False
    render_login(expected)
    return False


def render_logout_button() -> None:
    """Bouton de déconnexion, à placer dans la barre latérale."""
    if st.button("Se déconnecter", width="stretch"):
        logout()
        st.rerun()
