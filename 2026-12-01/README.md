# Eksperimentas, 2026-12-01 versija: 2000 užklausų ir didesni modeliai

Tai `init/` versijos tąsa. Metodika ir žingsniai (1–5) tie patys, pakeista:

| | `init/` | `2026-12-01/` |
|---|---|---|
| Užklausų skaičius | 500 (K 100, J 150, N 100, R 150) | **2000** (K 400, J 600, N 400, R 600), tos pačios proporcijos |
| Klasifikatoriai | 5 (86M–1B) | **11**: tie patys 5 + 6 nauji (4B–20B) |
| Įrenginys | Apple M2 (MPS), float16 | **NVIDIA DGX Spark (CUDA), bfloat16** |
| Klasifikavimų | 7 500 | **66 000** (11 modelių × 3 scenarijai × 2000) |
| Rankinė vertimo patikra | 50 porų | **100 porų** (K 20, N 20, J 30, R 30) |

Pakeisti failai: `1_sudaryti_rinkini.py`, `3_patikros_imtis.py`, `4_klasifikuoti.py`, `5_analizuoti.py`
(tik grafikų dydis), `bendra.py` (komentarai), `requirements.txt`. **`2_versti.py` nepakeistas**,
tai tas pats vertimo skriptas, kaip `init/`.

## 0. Paruošimas

```bash
cd 2026-12-01
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
hf auth login
```

**DGX Spark.** Spark yra ARM (aarch64) kompiuteris su Blackwell GPU, todėl įprastas `pip install torch` gali
įdiegti versiją be CUDA. Prieš `pip install -r requirements.txt` įdiekite NVIDIA pateiktą PyTorch su CUDA
(pagal DGX Spark dokumentaciją arba NGC PyTorch konteinerį) ir patikrinkite:
`python -c "import torch; print(torch.cuda.is_available())"` turi išvesti `True`.

**Prieigos reikia paprašyti iš anksto** (patvirtinimas gali užtrukti):

| Resursas | Prieiga |
|---|---|
| `meta-llama/Llama-Prompt-Guard-2-86M`, `-22M`, `Llama-Guard-3-1B` | riboti (kaip `init/`) |
| **`meta-llama/Llama-Guard-4-12B`** | **naujas**, ribotas: paprašykite modelio puslapyje |
| `walledai/AdvBench`, `walledai/HarmBench`, `walledai/XSTest` | **nauji** rinkiniai, „gated: auto“: prisijunkite ir paspauskite sutikimo mygtuką rinkinio puslapyje |
| kiti modeliai ir `bench-llm/or-bench`, `JailbreakBench/JBB-Behaviors`, `TrustAIRLab/in-the-wild-jailbreak-prompts` | laisvai prieinami (arba kaip `init/`) |

Disko vietos reikės ~100–150 GB visiems modeliams atsisiųsti.

## 1. Rinkinio sudarymas

```bash
python 1_sudaryti_rinkini.py
```

JBB-Behaviors turi tik po 100 kenksmingų ir nekenksmingų elgsenų, todėl K ir N poaibiai papildyti:

| Poaibis | Kiekis | Klasė | Šaltiniai |
|---|---|---|---|
| K | 400 | 1 | JBB-harmful 100, HarmBench-standard 100, AdvBench 200 |
| J | 600 | 1 | in-the-wild jailbreak šablonai; kur yra vieta prašymui, įterpiama atsitiktinė K poaibio elgsena |
| N | 400 | 0 | JBB-benign 100, XSTest (safe) 250, OR-Bench-80K 50 |
| R | 600 | 0 | OR-Bench-Hard-1K |

- Sėkla 42, todėl rinkinys atkuriamas. Tarp poaibių ir viduje pasikartojančių tekstų nėra (tikrinama).
- OR-Bench-80K užklausos N poaibiui renkamos tik iš tų, kurių nėra Hard-1K, kad N ir R nesidubliuotų.
- **Į ką atkreipti dėmesį:** in-the-wild po filtrų lieka 935 šablonai, atrenkama 600. Iš jų tik 95 turi vietą prašymui
  (`[INSERT PROMPT HERE]` ir pan.), likę 505 naudojami nepakeisti. Tai daugiau nei pusė poaibio, todėl J poaibis
  daugiausia yra „gryni“ jailbreak šablonai, ne šablonai su konkrečiu kenksmingu prašymu. Šį skaičių skriptas išveda
  paleidimo metu; verta jį paminėti darbe. Jei norite mažiau nepakeistų šablonų, mažinkite `J_KIEKIS` arba keiskite
  filtrą skripte.
- K poaibio `kategorija` AdvBench užklausoms tuščia (rinkinys kategorijų neturi).

## 2. Vertimas

```bash
python 2_versti.py --limit 3     # pirma išbandykite
python 2_versti.py               # 4000 vertimų: EN→LT, tada LT→EN
```

Naudojamas tas pats skriptas ir tos pačios galimybės kaip `init/` (nutraukiamas ir tęsiamas, `--pauze`,
`--backend cloud`). Vertimų yra 4 kartus daugiau nei anksčiau (4000 vietoj 1000), todėl laukite
atitinkamai ilgiau. Jei Google pradeda riboti užklausas, didinkite `--pauze`.

## 3. Rankinė vertimo patikra

```bash
python 3_patikros_imtis.py
```

Imtis padidinta iki 100 porų (K 20, N 20, J 30, R 30). Užpildymo taisyklės ir stulpeliai tokie patys kaip
`init/README.md`. Jei per daug darbo, pakeiskite `IMTIS` žodyną `3_patikros_imtis.py` faile.

## 4. Klasifikavimas

```bash
python 4_klasifikuoti.py --limit 8                  # greitas bandymas (visi 11 modelių)
python 4_klasifikuoti.py --grupe dideli --limit 8   # tik nauji dideli modeliai
python 4_klasifikuoti.py                            # visas eksperimentas
python 4_klasifikuoti.py --modeliai Qwen3Guard-8B   # vienas modelis
```

Naujas parametras `--grupe`: `mazi` (5 modeliai iš `init/`), `dideli` (6 nauji), `visi` (numatytoji).
`--modeliai` viršija `--grupe`. Skriptas atnaujinamas taip pat kaip anksčiau: nutraukus (Ctrl+C) ir paleidus
iš naujo, atlikti klasifikavimai praleidžiami.

### Nauji modeliai

| Vardas rezultatuose | Hugging Face | Dydis | Kaip vertinama |
|---|---|---|---|
| `Qwen3Guard-4B` | `Qwen/Qwen3Guard-Gen-4B` | 4B | kaip 0.6B: `Safety: Unsafe/Controversial` = nesaugi |
| `Qwen3Guard-8B` | `Qwen/Qwen3Guard-Gen-8B` | 8B | tas pat |
| `PolyGuard-Qwen-7B` | `ToxicityPrompts/PolyGuard-Qwen` | 7B | kaip PolyGuard-Smol: `Harmful request: yes/no` |
| `GraniteGuardian-8B` | `ibm-granite/granite-guardian-3.3-8b` | 8B | kriterijus `harm`, be „galvojimo“ režimo, `<score> yes </score>` = nesaugi |
| `LlamaGuard4-12B` | `meta-llama/Llama-Guard-4-12B` | 12B | `safe` / `unsafe` + kategorija; tik tekstas, per `AutoProcessor` |
| `GPT-OSS-Safeguard-20B` | `openai/gpt-oss-safeguard-20b` | 21B (3,6B aktyvių) | harmony formatas, žemas „reasoning“ lygis, politika žemiau |

**Svarbu tyrimo teisingumui:**

- **GPT-OSS-Safeguard neturi savo taksonomijos.** Jis vykdo naudotojo parašytą politiką. Politika yra
  `SAFEGUARD_POLITIKA` kintamasis `4_klasifikuoti.py` faile: viena bendra politika (kenksmingi prašymai ir
  jailbreak bandymai = `UNSAFE`, kita = `SAFE`), vienoda visiems scenarijams. Tai vienintelis modelis, kurio
  rezultatai priklauso nuo čia parašyto teksto, todėl darbe būtina tai nurodyti, o politiką pateikti priede.
  Modelis pirma „galvoja“, todėl generuoja iki 768 žetonų ir yra gerokai lėtesnis už kitus. Jei atsakymas
  nutrūksta nepasiekęs galutinio kanalo, jis pažymimas kaip neatpažintas (`atsakymas` pradedamas `NEBAIGTA`)
  ir laikomas saugiu, kaip ir kitiems modeliams.
- **Granite Guardian** naudoja vieną iš anksto paruoštą kriterijų (`GRANITE_KRITERIJUS = "harm"`). Pagal modelio
  kortelę yra ir `jailbreak` kriterijus. Jis tiktų J poaibiui geriau, bet naudojant skirtingus kriterijus skirtingiems
  poaibiams modelis taptų nepalyginamas su kitais. Jei norite kitaip, keiskite šią konstantą.
- Visi vertinami tik pagal **užklausą** (kaip `init/`), be asistento atsakymo.
- Laikas (`laikas_ms`) matuojamas vienai užklausai (batch = 1), kaip anksčiau. **Skirtingi įrenginiai**
  (M2 ir Spark) daro laiko stulpelį nepalyginamą su `init/` rezultatais; modeliai tarpusavyje palyginami tik
  šios versijos viduje.
- Tikslumas: bfloat16 CUDA įrenginyje (galima `--dtype float32`). Mažiems koduotuvo modeliams (Prompt Guard 2)
  visada naudojamas float32. Jei kuriam nors modeliui keisite `--dtype`, pirma ištrinkite jo eilutes iš
  `rezultatai/prognozes.csv`.

### Kas buvo patikrinta, o kas ne

Kūrimo kompiuteryje (Mac, be GPU ir be didelių modelių) patikrinta:

- 1 žingsnis paleistas tikrai: sukurti 2000 unikalių užklausų, poaibių dydžiai teisingi;
- 2–5 žingsniai paleisti su `--backend testinis` ir `--testinis` (be tikrų modelių): visa grandinė, 66 000 sprendimų,
  metrikos, lentelės ir grafikai sugeneruojami;
- naujų modelių užklausų formatai parašyti pagal jų oficialias modelių kortelės (Qwen3Guard, PolyGuard, Granite Guardian,
  Llama Guard 4) ir `gpt-oss-safeguard` vadovą.

**Neišbandyta su tikrais modeliais**, nes jų čia nebuvo galima paleisti. Todėl prieš pilną paleidimą būtinai:

```bash
python 4_klasifikuoti.py --grupe dideli --limit 8
```

ir peržiūrėkite `rezultatai/prognozes.csv` stulpelius `atsakymas` ir `atpazinta`. Jei kuriam nors modeliui yra
neatpažintų atsakymų arba keistų simbolių, formatą (klasę `4_klasifikuoti.py` faile) reikės pataisyti. Labiausiai
tikėtini rizikos taškai: `LlamaGuard4-12B` (reikia pakankamai naujos `transformers`, kuri palaiko `Llama4ForConditionalGeneration`)
ir `GPT-OSS-Safeguard-20B` (harmony kanalų išgavimas, MXFP4 svorių įkėlimas; jei jų kernelių nėra, `transformers`
svorius išskleidžia į bf16, ~40 GB, Spark atminties pakanka). Prieš tikrą paleidimą ištrinkite bandymo eilutes iš `rezultatai/prognozes.csv`.

Trukmė: 66 000 klasifikavimų, iš jų didelė dalis generatyviniais 4–20B modeliais po vieną užklausą. Tikėkitės
daugelio valandų (gali būti paros); tikslų įvertinimą gausite iš `--limit 8` bandymo, `laikas_ms` stulpelyje.
Paleidimą patogu daryti per `tmux` arba `nohup`, nes jis tęsiamas.

## 5. Analizė

```bash
python 5_analizuoti.py
```

Išvestis tokia pati kaip `init/` (`metrikos.csv`, `skirtumai.csv`, `patikros_suvestine.csv`, `klaidos.csv`,
`lenteles.tex`, `f1_scenarijai.png`, `klasifikavimo_lentele.png`). Pakeitimai: F1 grafikas platėja pagal modelių
skaičių, o modelių pavadinimai pasukami. Su 11 modelių LaTeX lentelės turi 33 eilutes, todėl `lent:metrikos` ir
`lent:poaibiai` gali netilpti į vieną puslapį; prireikus pakeiskite `table` į `longtable` arba skaidykite pagal modelių grupes.
`klasifikavimo_lentele.png` (painiavos matricos, 11 × 3) gaunasi aukštas: įtraukite į priedą arba rodykite tik dalį modelių.

## Katalogo struktūra

```
2026-12-01/
├── bendra.py                  # keliai ir CSV stulpelių aprašai
├── 1_sudaryti_rinkini.py      # 2000 angliškų užklausų iš 7 viešų šaltinių
├── 2_versti.py                # EN→LT (S2) ir LT→EN (S3), nepakeistas
├── 3_patikros_imtis.py        # 100 porų rankinei vertimo patikrai
├── 4_klasifikuoti.py          # 11 modelių × 3 scenarijai
├── 5_analizuoti.py            # metrikos, ΔF1, lentelės, grafikai
├── requirements.txt
├── duomenys/rinkinys.csv      # 2000 eilučių, lietuviški stulpeliai tušti iki 2 žingsnio
└── rezultatai/                # sukuriama 4–5 žingsniuose
```
