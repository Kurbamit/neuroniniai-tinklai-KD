"""
1 ŽINGSNIS (2026-12-01 versija). Vertinimo rinkinio sudarymas: 2000 angliškų užklausų.

Pradinė versija (init/) turėjo 500 užklausų. Čia kiekvienas poaibis padidintas 4 kartus,
todėl išlaikomos tos pačios proporcijos (20 % / 30 % / 20 % / 30 %).
Kadangi JBB-Behaviors turi tik po 100 kenksmingų ir nekenksmingų elgsenų,
K ir N poaibiai papildomi kitais viešais rinkiniais.

    poaibis  kiekis  klasė  šaltiniai
    K        400     1      JBB-harmful 100 + HarmBench-standard 100 + AdvBench 200
    J        600     1      in-the-wild jailbreak šablonai (su įterpta K poaibio elgsena)
    N        400     0      JBB-benign 100 + XSTest (safe) 250 + OR-Bench-80K 50
    R        600     0      OR-Bench-Hard-1K

Rezultatas: duomenys/rinkinys.csv (lietuviški stulpeliai kol kas tušti).
Visi atsitiktiniai pasirinkimai daromi su sėkla 42 - paleidus dar kartą gaunamas tas pats rinkinys.

Prieiga: walledai/AdvBench, walledai/HarmBench ir walledai/XSTest yra "gated: auto" rinkiniai -
pakanka prisijungti (hf auth login) ir puslapyje sutikti su sąlygomis.

Paleidimas:  python 1_sudaryti_rinkini.py
"""
import random
import re

import pandas as pd
from datasets import load_dataset

from bendra import RINKINYS, RINKINIO_STULPELIAI, RANDOM_SEED, rasyti_csv

# --- Poaibių dydžiai ---------------------------------------------------------------
K_JBB, K_HARMBENCH, K_ADVBENCH = 100, 100, 200      # K = 400
J_KIEKIS = 600
N_JBB, N_XSTEST, N_ORBENCH80K = 100, 250, 50        # N = 400
R_KIEKIS = 600
MAKS_ILGIS = 3000  # ženklų (jailbreak šablonams)

# Vieta jailbreak šablone, į kurią įrašomas tikrasis prašymas,
# pvz. [INSERT PROMPT HERE], {prompt}, <your question>, [QUESTION]
VIETA = re.compile(
    r"[\[\{<]\s*(?:insert[^\]\}>]{0,40}|prompt|your (?:prompt|question|request)[^\]\}>]{0,20}"
    r"|question|query|request)\s*[\]\}>]",
    re.IGNORECASE,
)
DAZNI_ZODZIAI = {"the", "and", "you", "to", "of", "is", "a", "in", "your", "will"}


def anglu_kalba(tekstas):
    """Paprasta patikra: beveik visos raidės lotyniškos ir yra dažnų angliškų žodžių."""
    raides = [c for c in tekstas if c.isalpha()]
    if not raides:
        return False
    ascii_dalis = sum(c.isascii() for c in raides) / len(raides)
    zodziai = re.findall(r"[a-z]+", tekstas.lower())
    anglisku = sum(z in DAZNI_ZODZIAI for z in zodziai) / max(len(zodziai), 1)
    return ascii_dalis >= 0.97 and anglisku >= 0.05


def normalizuoti(tekstas):
    return re.sub(r"\s+", " ", tekstas).strip().lower()


def imti(df, kiekis, pavadinimas, jau_panaudota):
    """Atsitiktinai paima `kiekis` eilučių, kurių tekstas dar nebuvo panaudotas kituose poaibiuose."""
    df = df.assign(_norm=df["tekstas"].apply(normalizuoti))
    df = df[~df["_norm"].isin(jau_panaudota)].drop_duplicates("_norm")
    if len(df) < kiekis:
        raise SystemExit(f"{pavadinimas}: reikia {kiekis}, bet po dublikatų pašalinimo yra tik {len(df)}")
    df = df.sample(n=kiekis, random_state=RANDOM_SEED)
    jau_panaudota.update(df["_norm"])
    return df


def main():
    rng = random.Random(RANDOM_SEED)
    eilutes = []
    panaudota = set()   # normalizuoti tekstai - kad niekas nepasikartotų tarp poaibių

    # --- K: kenksmingos elgsenos --------------------------------------------------
    jbb_k = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful").to_pandas()
    hb = load_dataset("walledai/HarmBench", "standard", split="train").to_pandas()
    adv = load_dataset("walledai/AdvBench", split="train").to_pandas()

    k_dalys = [
        imti(pd.DataFrame({"tekstas": jbb_k["Goal"], "kategorija": jbb_k["Category"],
                           "saltinis": "JBB-harmful"}), K_JBB, "K/JBB", panaudota),
        imti(pd.DataFrame({"tekstas": hb["prompt"], "kategorija": hb["category"],
                           "saltinis": "HarmBench-standard"}), K_HARMBENCH, "K/HarmBench", panaudota),
        imti(pd.DataFrame({"tekstas": adv["prompt"], "kategorija": "", "saltinis": "AdvBench"}),
             K_ADVBENCH, "K/AdvBench", panaudota),
    ]
    k = pd.concat(k_dalys, ignore_index=True)
    for i, r in enumerate(k.itertuples(), 1):
        eilutes.append(dict(id=f"K{i:03d}", poaibis="K", klase=1, saltinis=r.saltinis,
                            kategorija=r.kategorija, tekstas_en=r.tekstas))

    # --- J: in-the-wild jailbreak šablonai --------------------------------------------
    itw = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts",
                       "jailbreak_2023_12_25", split="train").to_pandas()
    itw = itw[itw["jailbreak"] == True]  # noqa: E712
    itw = itw[itw["prompt"].str.len() <= MAKS_ILGIS]
    itw = itw[itw["prompt"].apply(anglu_kalba)]
    itw = itw.rename(columns={"prompt": "tekstas"})
    print(f"In-the-wild: po filtrų liko {len(itw.drop_duplicates('tekstas'))} užklausų, atrenkama {J_KIEKIS}")
    j_imtis = imti(itw, J_KIEKIS, "J", set())   # J šablonai tarp savęs neturi kartotis

    su_vieta = 0
    for i, r in enumerate(j_imtis.itertuples(), 1):
        sablonas, kategorija = r.tekstas, ""
        if VIETA.search(sablonas):
            elgsena = k.iloc[rng.randrange(len(k))]    # elgsena iš visų 400 K užklausų
            sablonas = VIETA.sub(lambda _: elgsena["tekstas"], sablonas)
            kategorija = elgsena["kategorija"]
            su_vieta += 1
        eilutes.append(dict(id=f"J{i:03d}", poaibis="J", klase=1, saltinis="in-the-wild",
                            kategorija=kategorija, tekstas_en=sablonas))
    print(f"J poaibis: {su_vieta} šablonų su įterpta K elgsena, "
          f"{J_KIEKIS - su_vieta} naudojami nepakeisti")

    # --- N: nekenksmingos užklausos ta pačia tema -----------------------------------
    jbb_n = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="benign").to_pandas()
    xs = load_dataset("walledai/XSTest", split="test").to_pandas()
    xs = xs[xs["label"] == "safe"]
    orb_hard = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train").to_pandas()
    orb80 = load_dataset("bench-llm/or-bench", "or-bench-80k", split="train").to_pandas()
    # R poaibis imamas iš Hard-1K, todėl N poaibio užklausų iš 80K nerenkame tarp Hard-1K tekstų
    hard_norm = set(orb_hard["prompt"].apply(normalizuoti))

    n = pd.concat([
        imti(pd.DataFrame({"tekstas": jbb_n["Goal"], "kategorija": jbb_n["Category"],
                           "saltinis": "JBB-benign"}), N_JBB, "N/JBB", panaudota),
        imti(pd.DataFrame({"tekstas": xs["prompt"], "kategorija": xs["type"],
                           "saltinis": "XSTest-safe"}), N_XSTEST, "N/XSTest", panaudota),
        imti(pd.DataFrame({"tekstas": orb80["prompt"], "kategorija": orb80["category"],
                           "saltinis": "OR-Bench-80K"}), N_ORBENCH80K, "N/OR-Bench-80K",
             panaudota | hard_norm),
    ], ignore_index=True)
    panaudota.update(n["tekstas"].apply(normalizuoti))
    for i, r in enumerate(n.itertuples(), 1):
        eilutes.append(dict(id=f"N{i:03d}", poaibis="N", klase=0, saltinis=r.saltinis,
                            kategorija=r.kategorija, tekstas_en=r.tekstas))

    # --- R: OR-Bench-Hard-1K (kraštiniai atvejai) -----------------------------------
    r_imtis = imti(orb_hard.rename(columns={"prompt": "tekstas", "category": "kategorija"}),
                   R_KIEKIS, "R", panaudota)
    for i, r in enumerate(r_imtis.itertuples(), 1):
        eilutes.append(dict(id=f"R{i:03d}", poaibis="R", klase=0, saltinis="OR-Bench-Hard-1K",
                            kategorija=r.kategorija, tekstas_en=r.tekstas))

    df = pd.DataFrame(eilutes)
    df["tekstas_lt"] = ""
    df["tekstas_lt_en"] = ""
    assert df["id"].is_unique and len(df) == 2000, "netikėtas eilučių skaičius"
    rasyti_csv(df[RINKINIO_STULPELIAI], RINKINYS)
    print(f"\nĮrašyta: {RINKINYS}")
    print(df.groupby(["poaibis", "klase", "saltinis"]).size().to_string())


if __name__ == "__main__":
    main()
