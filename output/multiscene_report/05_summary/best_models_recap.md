## Best model per metrica (cross-scena)

| Metrica | Best model | Valore medio | Gruppo |
|---|---|---:|---|
| M1 Edit (↑) | SDXL LoRA | 0.995 | SDXL |
| M2 Protect (↓) | SD1.5 CN | 0.000 | SD1.5 |
| M3 Border (↓) | SDXL CN | 0.598 | SDXL |
| M4 Color (↓) | Gemini 2.5 Flash | 18.63 | Gemini |
| M6 Texture (↑) | SDXL CN | 0.664 | SDXL |

## Best model composito

- **Gemini 2.5 Flash** (Gemini) con composite_score=0.783

## Note metodologiche

- M5 esclusa dal report (nessuna analisi multiseed).
- Aggregazione scena: mediana su varianti immagine del sottomodello.
- Aggregazione cross-scena: media sulle 6 scene (con std riportata nei summary).
- M2 spesso guardrail con elevata saturazione verso 0 nei modelli mascherati.
