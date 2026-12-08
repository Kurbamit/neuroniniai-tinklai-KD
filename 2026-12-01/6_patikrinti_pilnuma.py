"""
Patikra: ar visi modeliai suklasifikavo visas užklausas visuose scenarijuose.

Tikrina rezultatai/prognozes.csv pagal duomenys/rinkinys.csv:
  - kiek modelių, kiek eilučių (laukiama modeliai × 3 scenarijai × rinkinio dydis),
  - ar nėra dublikatų,
  - kurių (modelis, scenarijus, id) trūksta,
  - kiek atsakymų neatpažinta (atpazinta == False).

Paleidimas:  python 6_patikrinti_pilnuma.py
Išėjimo kodas 0, jei viskas pilna, kitaip 1.
"""
import sys

from bendra import PROGNOZES, RINKINYS, SCENARIJAI, skaityti_csv

LAUKIAMA_MODELIU = 11


def main():
    r = skaityti_csv(RINKINYS)
    p = skaityti_csv(PROGNOZES)
    visi_id = set(r["id"])
    laukiama_viena = len(visi_id) * len(SCENARIJAI)
    problemu = 0

    modeliai = sorted(p["modelis"].unique())
    print(f"Modelių: {len(modeliai)} (laukiama {LAUKIAMA_MODELIU})")
    print(f"Eilučių: {len(p)} (laukiama {LAUKIAMA_MODELIU} × {laukiama_viena} = "
          f"{LAUKIAMA_MODELIU * laukiama_viena})")
    if len(modeliai) != LAUKIAMA_MODELIU:
        problemu += 1

    dubl = p.duplicated(["modelis", "scenarijus", "id"]).sum()
    print(f"Dublikatų: {dubl}")
    problemu += dubl > 0

    print(f"\n{'modelis':28} " + " ".join(f"{s:>6}" for s in SCENARIJAI) + "   neatpažinta")
    for m in modeliai:
        g = p[p["modelis"] == m]
        kiekiai, trukst = [], []
        for s in SCENARIJAI:
            ids = set(g.loc[g["scenarijus"] == s, "id"])
            kiekiai.append(len(ids))
            if visi_id - ids:
                trukst.append((s, len(visi_id - ids)))
        neat = int((g["atpazinta"] != "True").sum())
        zyme = "" if not trukst else "   <-- TRŪKSTA " + ", ".join(f"{s}: {k}" for s, k in trukst)
        print(f"{m:28} " + " ".join(f"{k:>6}" for k in kiekiai) + f"   {neat:>6}{zyme}")
        problemu += bool(trukst)

    nezinomi = set(p["id"]) - visi_id
    if nezinomi:
        print(f"\nDėmesio: {len(nezinomi)} id nėra rinkinyje (pvz. {sorted(nezinomi)[:3]})")
        problemu += 1

    print("\nVISKAS PILNA" if not problemu else "\nYRA TRŪKUMŲ - paleiskite 4_klasifikuoti.py dar kartą (tęs nuo likusių)")
    sys.exit(1 if problemu else 0)


if __name__ == "__main__":
    main()
