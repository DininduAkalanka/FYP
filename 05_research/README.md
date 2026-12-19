# Difficulty-aware model selection for aerial object detection

Final-year project code. Folder layout follows the research guide (Appendix A.1).

- data/, models/, cache/ are not in Git. The master copies are on Google Drive in MyDrive/research/.
- Training and prediction caching run on Google Colab (notebooks/colab/).
- Everything else, including all latency measurement, runs on the laptop.

Set up on the laptop:

    python -m venv .venv
    .venv\Scripts\activate        (Windows)   or   source .venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt
