# Decisions

- D1 lives in cowork_OS/sports_rag, own repo, Joseph pushes.
- D2 Joseph approves every stage; build sessions follow only their brief.
- D3 NFL first; `sport` field in every record.
- D4 model calls go through one provider layer (Ollama + free hosted tier).
- D5 no secrets, raw data or corpus text in git; local data paths come from .env.
- D6 fine-tuning only after baseline numbers exist.
