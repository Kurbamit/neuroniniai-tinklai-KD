# Jailbreak klasifikatorių palyginimas lietuvių kalba

Repozitorija suskirstyta pagal eksperimento versijas. Kiekvienas katalogas yra savarankiškas
(savo skriptai, `duomenys/`, `rezultatai/`), todėl paleidžiama iš jo vidaus.

| Katalogas | Turinys |
|---|---|
| [`init/`](init/) | Pirminė versija: 500 užklausų, 5 mažų modelių (iki 1B) palyginimas, pirmi rezultatai. Paleista Apple M2 kompiuteryje. |
| [`2026-12-01/`](2026-12-01/) | Išplėstinė versija: 2000 užklausų ir 6 papildomi didesni modeliai (4B–20B) NVIDIA DGX Spark kompiuteriui. |

Aprašymas ir paleidimo instrukcijos yra kiekvieno katalogo `README.md` faile.
Virtualią aplinką (`.venv`) galima kurti saugyklos šaknyje, ji ignoruojama git.
