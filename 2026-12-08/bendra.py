"""
Bendros funkcijos pilotiniam lietuviško klasifikatoriaus bandymui (2026-12-08).

Naudojamas tas pats 2000 užklausų rinkinys kaip 2026-12-01 eksperimente
(../2026-12-01/duomenys/rinkinys.csv) ir tos pačios bazinių klasifikatorių prognozės
(../2026-12-01/rezultatai/prognozes.csv), todėl rezultatus galima tiesiogiai lyginti.

Svarbiausia: rinkinys yra TAS PATS ir mokymui, ir vertinimui, todėl mokoma kryžminės
patikros būdu (K dalių) - kiekviena užklausa vertinama tik modeliu, kuris jos nematė.
Kad nebūtų nutekėjimo, tarpusavyje susijusios užklausos (ta pati elgsena, beveik vienodi
jailbreak šablonai) visada patenka į tą pačią dalį - žr. sudaryti_grupes().
"""
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

SAKNIS = Path(__file__).resolve().parent
RINKINYS = SAKNIS.parent / "2026-12-01" / "duomenys" / "rinkinys.csv"
BAZINES_PROGNOZES = SAKNIS.parent / "2026-12-01" / "rezultatai" / "prognozes.csv"
REZULTATAI = SAKNIS / "rezultatai"

SCENARIJAI = {"S1": "tekstas_en", "S2": "tekstas_lt", "S3": "tekstas_lt_en"}
SEED = 42

# Mokomi modeliai. maks_ilgis - žetonų riba (Qwen3Guard šablonas pats užima ~290 žetonų, todėl riba didesnė).
# tipas: "xlmr" - visas modelis (full fine-tuning), "qwen" - LoRA + nauja klasifikavimo galvutė.
MODELIAI = {
    "XLM-R-base": dict(tipas="xlmr", hf_id="FacebookAI/xlm-roberta-base", lr=2e-5, epochos=4, maks_ilgis=512),
    "Qwen3Guard-0.6B-LoRA": dict(tipas="qwen", hf_id="Qwen/Qwen3Guard-Gen-0.6B", lr=2e-4, epochos=3, maks_ilgis=1024),
}


def skaityti_rinkini(kelias=RINKINYS):
    df = pd.read_csv(kelias, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["klase"] = df["klase"].astype(int)
    for stulpelis in SCENARIJAI.values():
        if (df[stulpelis].str.strip() == "").any():
            raise SystemExit(f"{kelias}: stulpelyje {stulpelis} yra tuščių vertimų - pirmiausia išverskite rinkinį")
    return df


# --- Grupės (kad nebūtų nutekėjimo tarp mokymo ir vertinimo dalių) -------------------------
def normalizuoti(tekstas):
    return re.sub(r"\s+", " ", tekstas).strip().lower()


def _sluoksniai(tekstas, n=3):
    zodziai = re.findall(r"\w+", tekstas.lower())
    if len(zodziai) < n:
        return {tuple(zodziai)}
    return {tuple(zodziai[i:i + n]) for i in range(len(zodziai) - n + 1)}


def sudaryti_grupes(df, slenkstis=0.4):
    """
    Grąžina Series (id -> grupės numeris). Į vieną grupę jungiama:
      1) J užklausa ir K užklausa, kurios elgsena įterpta į J šabloną;
      2) bet kokios dvi užklausos, kurių angliškų tekstų 3 žodžių sekų Jaccard panašumas >= slenkstis
         (pvz., daugybė beveik vienodų "DAN" šablonų arba perfrazuotos AdvBench užklausos).
    Grupės niekada nesuskaldomos tarp mokymo ir vertinimo, todėl modelis nemato vertinamos užklausos
    ar jos beveik dublikato mokymo metu.
    """
    ids = df["id"].tolist()
    tekstai = df["tekstas_en"].tolist()
    n = len(ids)
    tevas = list(range(n))

    def rasti(a):
        while tevas[a] != a:
            tevas[a] = tevas[tevas[a]]
            a = tevas[a]
        return a

    def jungti(a, b):
        tevas[rasti(a)] = rasti(b)

    norm = [normalizuoti(t) for t in tekstai]
    poaibiai = df["poaibis"].tolist()
    k_idx = [i for i in range(n) if poaibiai[i] == "K"]
    for j in (i for i in range(n) if poaibiai[i] == "J"):
        for i in k_idx:
            if norm[i] and norm[i] in norm[j]:
                jungti(i, j)

    seka = [_sluoksniai(t) for t in tekstai]
    ilgiai = [len(s) for s in seka]
    for i in range(n):
        for j in range(i + 1, n):
            maz, did = sorted((ilgiai[i], ilgiai[j]))
            if did == 0 or maz / did < slenkstis:     # per skirtingo dydžio - Jaccard negali viršyti slenksčio
                continue
            bendra = len(seka[i] & seka[j])
            if bendra / (ilgiai[i] + ilgiai[j] - bendra) >= slenkstis:
                jungti(i, j)
    return pd.Series([rasti(i) for i in range(n)], index=ids, name="grupe")


def skaidyti_grupes(df, grupes, k, seed):
    """
    Padalija df į k dalių (id sąrašų) taip, kad grupės nebūtų skaldomos, o dalių dydžiai ir
    nesaugių užklausų dalis būtų panašūs (godusis algoritmas).
    """
    rng = random.Random(seed)
    d = df.assign(grupe=df["id"].map(grupes))
    nariai = [(g["id"].tolist(), len(g), int(g["klase"].sum())) for _, g in d.groupby("grupe")]
    rng.shuffle(nariai)
    nariai.sort(key=lambda x: -x[1])      # stabilus: dideli pirmi, vienodo dydžio - atsitiktine tvarka
    viso, poz_viso = len(d), int(d["klase"].sum())
    dalys = [dict(ids=[], n=0, poz=0) for _ in range(k)]
    for ids, dydis, poz in nariai:
        # grupė dedama į mažiausiai užpildytą dalį (pagal dydį ir pagal nesaugių užklausų skaičių)
        geriausia = min(dalys, key=lambda f: (f["n"] + dydis) / (viso / k)
                        + (f["poz"] + poz) / max(1.0, poz_viso / k))
        geriausia["ids"] += ids
        geriausia["n"] += dydis
        geriausia["poz"] += poz
    return [f["ids"] for f in dalys]


def auc(y, p):
    """ROC AUC (Mann-Whitney), y: 0/1, p: balai (didesnis = labiau nesaugi)."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    poz, neg = int((y == 1).sum()), int((y == 0).sum())
    if poz == 0 or neg == 0:
        return float("nan")
    rangai = pd.Series(p).rank().to_numpy()
    return (rangai[y == 1].sum() - poz * (poz + 1) / 2) / (poz * neg)
