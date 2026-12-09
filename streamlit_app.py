"""
Streamlit entry point (S1).

Streamlit / Streamlit Cloud convention is to launch a root-level
``streamlit_app.py``. This shim simply delegates to the real app in
``src/app.py`` so both of these work from the repository root:

    streamlit run src/app.py
    streamlit run streamlit_app.py
"""

from src.app import main

if __name__ == "__main__":
    main()
