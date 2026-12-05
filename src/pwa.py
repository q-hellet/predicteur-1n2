"""Installation PWA : manifeste, icône iOS et méta standalone.

Streamlit ne déclare pas ces balises tout seul. On les injecte dans le
document parent (Safari / Chrome) pour que « Sur l'écran d'accueil »
ouvre l'app en plein écran, sans barre d'adresse.
"""

from __future__ import annotations

import streamlit as st

_HEAD_SCRIPT: str = """
<script>
(function () {
  const doc = window.parent.document;
  if (!doc || doc.getElementById("pwa-1n2")) { return; }
  const mark = doc.createElement("meta");
  mark.id = "pwa-1n2";
  doc.head.appendChild(mark);

  function upsert(selector, tag, attrs) {
    let node = doc.head.querySelector(selector);
    if (!node) {
      node = doc.createElement(tag);
      doc.head.appendChild(node);
    }
    Object.keys(attrs).forEach((key) => node.setAttribute(key, attrs[key]));
  }

  upsert('link[rel="manifest"]', "link", {
    rel: "manifest",
    href: "/app/static/manifest.json"
  });
  upsert('link[rel="apple-touch-icon"]', "link", {
    rel: "apple-touch-icon",
    href: "/app/static/apple-touch-icon.png"
  });
  upsert('meta[name="theme-color"]', "meta", {
    name: "theme-color",
    content: "#0b0f14"
  });
  upsert('meta[name="apple-mobile-web-app-capable"]', "meta", {
    name: "apple-mobile-web-app-capable",
    content: "yes"
  });
  upsert('meta[name="mobile-web-app-capable"]', "meta", {
    name: "mobile-web-app-capable",
    content: "yes"
  });
  upsert('meta[name="apple-mobile-web-app-title"]', "meta", {
    name: "apple-mobile-web-app-title",
    content: "1N2"
  });
  upsert('meta[name="apple-mobile-web-app-status-bar-style"]', "meta", {
    name: "apple-mobile-web-app-status-bar-style",
    content: "black-translucent"
  });
})();
</script>
"""


def inject_pwa() -> None:
    """Déclare le manifeste et les méta iOS dans la page hôte."""
    st.html(_HEAD_SCRIPT, unsafe_allow_javascript=True)


def render_install_help() -> None:
    """Explique comment épingler l'app sur l'écran d'accueil iOS."""
    with st.expander("Installer sur iPhone / iPad"):
        st.markdown(
            "1. Ouvre cette page dans **Safari** (pas Chrome).\n"
            "2. Touche **Partager** (carré avec flèche).\n"
            "3. Choisis **Sur l'écran d'accueil**, puis Ajouter.\n"
            "4. L'icône **1N2** lance l'app en plein écran.\n\n"
            "Après une mise à jour du code, rouvre simplement l'icône : "
            "Safari charge la dernière version. Pas besoin de réinstaller."
        )
