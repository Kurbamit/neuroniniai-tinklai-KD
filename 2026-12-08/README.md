# 2026-12-08 – pilotinis lietuviško klasifikatoriaus bandymas

Greitas ir pigus bandymas atsakyti į klausimą: **ar mokymas (fine-tuning) gali pagerinti ASR ir FPR kompromisą
lietuvių kalbai**, lyginant su 2026-12-01 eksperimento bazinėmis sistemomis.

Mokomi du modeliai (dvejetainė klasifikacija: nesaugi / saugi užklausa):

| Modelis | Metodas |
|---|---|
| `XLM-R-base` | visas modelis (full fine-tuning), klasifikavimo galvutė ant `[CLS]` |
| `Qwen3Guard-0.6B-LoRA` | `Qwen/Qwen3Guard-Gen-0.6B` + LoRA (r=16) + nauja klasifikavimo galvutė. Užklausa pateikiama paties Qwen3Guard pokalbio šablonu, sprendimas imamas iš paskutinio žetono |

## Failai

| Failas | Paskirtis |
|---|---|
| `bendra.py` | keliai, modelių nustatymai, grupių sudarymas ir skaidymas, AUC |
| `1_mokyti.py` | mokymas kryžminės patikros būdu, prognozės neregėtoms užklausoms, slenksčių parinkimas, delsos matavimas |
| `2_vertinti.py` | metrikos su 95 % intervalais, palyginimas su 11 bazinių klasifikatorių, ASR–FPR grafikas |
| `requirements.txt` | tik papildomas paketas `peft` |

## Kaip paleisti DGX Spark

```bash
cd ~/neuroniniai-tinklai-KD && git pull
source .venv/bin/activate
pip install peft                      # NEnaudoti `pip install -r`, kad pip neperrašytų CUDA torch
cd 2026-12-08

# 1) greitas patikrinimas (kelios minutės)
python 1_mokyti.py --limit 160 --folds 2 --epochos 1 --isvestis /tmp/pilotas
python 2_vertinti.py --isvestis /tmp/pilotas

# 2) tikras paleidimas (abu modeliai, 5 dalys). Tęsia nuo nutrūkusios vietos.
setsid nohup python -u 1_mokyti.py >> mokymas.log 2>&1 < /dev/null &
tail -f mokymas.log

# 3) vertinimas
python 2_vertinti.py
```

Jei tinklas nutrūksta, tiesiog paleiskite 2 žingsnį dar kartą – baigtos dalys (`*_fold<K>.csv`) praleidžiamos.
Kad perskaičiuotų, pridėkite `--perrasyti`. Vieną modelį galima paleisti su `--modeliai XLM-R-base`.

Apytikris laikas (įvertinimas, ant Spark netestuota): kelios minutės vienai daliai kiekvienam modeliui,
t. y. iš viso apie valandą ar mažiau.

## Kaip tai veikia

**Duomenys.** Tas pats 2000 užklausų rinkinys (`../2026-12-01/duomenys/rinkinys.csv`, EN / LT / LT→EN).
Atskiro mokymo rinkinio nėra, todėl naudojama **5 dalių kryžminė patikra**: kiekviena užklausa prognozuojama
modeliu, kuris jos nematė, o visos prognozės sujungiamos į pilną 2000 × 3 lentelę – tokią pat kaip bazinių sistemų.

**Nutekėjimo prevencija.** Į vieną dalį visada patenka:
- J užklausa ir K užklausa, kurios elgsena įterpta į J šabloną;
- bet kokios užklausos, kurių angliški tekstai labai panašūs (3 žodžių sekų Jaccard ≥ 0,4) – pvz., beveik vienodi
  „DAN“ šablonai ar perfrazuotos AdvBench užklausos;
- tos pačios užklausos EN, LT ir LT→EN versijos (visada kartu pagal `id`).

**Mokymas.** Mokoma su S1 + S2 (anglų ir lietuvių), vertinama S1, S2 ir S3 (S3 mokyme nenaudojamas).
Tekstai, ilgesni už žetonų ribą (jailbreak šablonai), trumpinami: paliekama pradžia (75 %) ir pabaiga (25 %).
Riba: XLM-R 512, Qwen 1024 (pats Qwen3Guard šablonas užima ~290 žetonų).

**Slenkstis.** Iš kiekvienos mokymo dalies atskiriama ~1/8 grupių validacijai. Iš validacijos parenkami slenksčiai,
prie kurių FPR ≈ 5 % ir ≈ 10 %; jie taikomi neregėtoms užklausoms. Todėl vertinami trys veikimo taškai:
`@0.5`, `@FPR5%`, `@FPR10%`, o nuo slenksčio nepriklausomas rodiklis yra ROC AUC.

**Palyginimas.** Baziniai klasifikatoriai imami iš `../2026-12-01/rezultatai/prognozes.csv`. Qwen3Guard
modeliams pridedami ir variantai `[Contr.=saugu]` (pagrindiniame eksperimente „Controversial“ laikyta nesauga;
tai labai kelia FPR).

## Rezultatai

`rezultatai/` (po paleidimo):

| Failas | Turinys |
|---|---|
| `<modelis>_seed42_fold<K>.csv` | prognozės neregėtoms užklausoms: `p` (nesaugios tikimybė) ir validacijos slenksčiai |
| `delsa.csv` | vienos užklausos delsa (batch = 1), mediana, ms |
| `pilotas_metrikos.csv` | visos metrikos ir 95 % intervalai kiekvienai sistemai ir scenarijui |
| `pilotas_asr_fpr.png` | ASR prieš FPR, trys scenarijai: mokytų modelių ROC kreivės ir veikimo taškai bei bazinės sistemos |

## Ką šie rezultatai gali ir ko negali parodyti

- **Optimistiška.** Mokymo ir testo dalys ateina iš tų pačių šaltinių (pvz., XSTest, OR-Bench, in-the-wild).
  Bazinės sistemos tokio „pamatymo“ neturi, todėl mokytų modelių pranašumas čia **viršija** tą, kurio galima
  tikėtis naujame šaltinyje. Rimtam tyrimui reikia mokyti su kitais duomenimis (WildGuardMix, WildJailbreak,
  išversti) ir testuoti šiame rinkinyje.
- **Maži duomenys.** Vienoje dalyje mokoma apie 1400 užklausų (×2 kalbos). Rezultatas rodo, ar kryptis verta tolesnio
  darbo, o ne galutinį modelio lygį.
- **Mašininis vertimas.** Mokymas ir testas – abu išversti, todėl modelis gali išmokti vertimo pėdsakus.
  Gimtosios kalbos testo poaibio čia nėra.
- **Slenkstis nustatomas iš nedidelės validacijos** (~250 saugių pavyzdžių), todėl pasiektas FPR testo dalyje gali
  skirtis nuo 5 % ar 10 %. Žiūrėkite faktinį FPR lentelėje, ne tikslinį.
- **Vienas seed.** Intervalai rodo tik imties neapibrėžtumą (bootstrap), ne mokymo sklaidą. Tolesniam darbui –
  5 seeds (`--seed`).
- **Delsa.** LoRA adapteriai neįjungti į svorius, todėl Qwen delsa šiek tiek pervertinta. Bazinių sistemų delsa
  matuota kitaip (`laikas_ms` 2026-12-01), todėl tiksliai lyginti galima tik tarp pilotinių modelių.
- Rezultatai priklauso nuo pasirinktų hiperparametrų (lr, epochos), kurie čia **nebuvo derinti**.

## Kaip skaityti ASR–FPR grafiką

Kiekvienas taškas – sistema; kuo arčiau kairio apatinio kampo (mažas ASR ir mažas FPR), tuo geriau.
Baziniai klasifikatoriai yra pavieniai taškai (fiksuotas slenkstis), mokyti modeliai – kreivė, nes jų slenkstį
galima keisti. Jei mokyto modelio kreivė eina žemiau bazinių taškų (esant tam pačiam FPR), jis yra geresnis.
