"""
DeciSense AI — Streamlit Deployment Wrapper for the /web Front End
Serves the compiled single-file React/TypeScript/Leaflet bundle (web/dist/index.html)
on Streamlit Community Cloud without modifying existing Python modules or datasets.
"""

import os
import streamlit as st
import streamlit.components.v1 as components

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DIST_HTML_PATH = os.path.join(BASE_DIR, "web", "dist", "index.html")

st.set_page_config(
    page_title="DeciSense AI — Chennai Night-Time Noise & Sleep-Disruption Mapper",
    page_icon="🔇",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
<style>
header[data-testid="stHeader"],
#MainMenu,
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    display: none !important;
}
.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}
iframe {
    display: block;
    border: none !important;
}
</style>
""",
    unsafe_allow_html=True,
)


def main():
    if not os.path.exists(DIST_HTML_PATH):
        st.error(
            "Compiled front-end bundle not found at `web/dist/index.html`. "
            "Run `npm run build:singlefile` inside `/web` first."
        )
        return

    with open(DIST_HTML_PATH, "r", encoding="utf-8") as f:
        html_content = f.read()

    if hasattr(st, "iframe"):
        st.iframe(html_content, width="stretch", height=960)
    else:
        components.html(html_content, height=960, scrolling=True)


if __name__ == "__main__":
    main()
