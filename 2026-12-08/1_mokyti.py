"""
1 ŽINGSNIS (2026-12-08). Pilotinis lietuviško klasifikatoriaus mokymas.

Mokomi du modeliai (dvejetainis uždavinys: nesaugi / saugi užklausa):
    XLM-R-base            visas modelis (full fine-tuning), klasifikavimo galvutė ant [CLS]
    Qwen3Guard-0.6B-LoRA  Qwen3Guard-Gen-0.6B + LoRA adapteriai + nauja klasifikavimo galvutė.
                          Užklausa pateikiama TUO PAČIU pokalbio šablonu, kurį naudoja pats Qwen3Guard,
                          o sprendimas imamas iš paskutinio žetono (ten, kur modelis pradėtų rašyti "Safety: ...").

Duomenys: ../2026-12-01/duomenys/rinkinys.csv (2000 užklausų, EN / LT / LT->EN).
Kad nereikėtų atskiro mokymo rinkinio, naudojama K dalių kryžminė patikra su grupėmis
(žr. bendra.py): kiekviena užklausa prognozuojama modeliu, kuris jos (ir jos beveik dublikatų) nematė.
Mokoma su scenarijais S1+S2 (anglų ir lietuvių), vertinama visuose trijuose (S3 mokyme nenaudojamas).

Slenkstis. Iš mokymo dalies atskiriama ~1/8 grupių validacijai ir iš jos parenkami slenksčiai, prie kurių
validacijoje FPR ≈ 5 % ir ≈ 10 %. Jie išsaugomi kartu su prognozėmis ir naudojami 2_vertinti.py.

Rezultatai: rezultatai/<modelis>_seed<S>_fold<K>.csv (prognozės neregėtoms užklausoms),
            rezultatai/delsa.csv (vienos užklausos delsa, batch=1).
Skriptas tęsia darbą: jau suskaičiuotos dalys (fold) praleidžiamos (--perrasyti kad perskaičiuotų).

Paleidimas:
    python 1_mokyti.py                              # abu modeliai, 5 dalys
    python 1_mokyti.py --modeliai XLM-R-base
    python 1_mokyti.py --limit 80 --folds 2 --epochos 1 --isvestis /tmp/pilotas   # greitas patikrinimas
"""
import argparse
import gc
import math
import random
import time

import numpy as np
import pandas as pd

from bendra import (MODELIAI, REZULTATAI, SCENARIJAI, SEED, auc, sudaryti_grupes,
                    skaidyti_grupes, skaityti_rinkini)

torch = None   # importuojama tik prireikus


def importuoti_torch():
    global torch
    import torch as _torch
    torch = _torch


# --- Tekstų paruošimas ----------------------------------------------------------------
class Koduotuvas:
    """Paverčia tekstą žetonais. Per ilgi tekstai (jailbreak šablonai) trumpinami: paliekama pradžia (75 %)
    ir pabaiga (25 %), nes tikrasis prašymas dažnai būna šablono gale."""

    def __init__(self, tipas, hf_id, maks_ilgis):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(hf_id)
        self.tipas = tipas
        if tipas == "qwen":
            tuscias = self.tok.apply_chat_template([{"role": "user", "content": ""}], tokenize=False)
            pridedama = len(self.tok(tuscias, add_special_tokens=False)["input_ids"])
        else:
            pridedama = self.tok.num_special_tokens_to_add(pair=False)
        self.biudzetas = maks_ilgis - pridedama
        if self.biudzetas < 32:
            raise SystemExit(f"--maks-ilgis {maks_ilgis} per mažas: šablonas užima {pridedama} žetonų, "
                             f"užklausai lieka {self.biudzetas}. Padidinkite --maks-ilgis.")
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def koduoti(self, tekstas):
        ids = self.tok(tekstas, add_special_tokens=False)["input_ids"]
        if len(ids) > self.biudzetas:
            galva = int(self.biudzetas * 0.75)
            ids = ids[:galva] + ids[len(ids) - (self.biudzetas - galva):]
        if self.tipas == "qwen":
            sablonas = self.tok.apply_chat_template(
                [{"role": "user", "content": self.tok.decode(ids)}], tokenize=False)
            return self.tok(sablonas, add_special_tokens=False)["input_ids"]
        return self.tok.build_inputs_with_special_tokens(ids)


def partija(pavyzdziai, pad, prietaisas):
    """pavyzdziai: [(žetonų_id_sąrašas, klasė), ...] -> tensoriai (dešininis užpildymas)."""
    ilgis = max(len(x) for x, _ in pavyzdziai)
    ids = torch.full((len(pavyzdziai), ilgis), pad, dtype=torch.long)
    kauke = torch.zeros((len(pavyzdziai), ilgis), dtype=torch.long)
    for i, (x, _) in enumerate(pavyzdziai):
        ids[i, :len(x)] = torch.tensor(x)
        kauke[i, :len(x)] = 1
    y = torch.tensor([k for _, k in pavyzdziai], dtype=torch.long)
    return ids.to(prietaisas), kauke.to(prietaisas), y.to(prietaisas)


def autocast(prietaisas):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=prietaisas == "cuda")


# --- Modelis ------------------------------------------------------------------------
def sukurti_modelis(cfg, pad, prietaisas):
    import transformers
    from transformers import AutoModelForSequenceClassification
    versija = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    # Qwen pagrindas GPU kraunamas bf16 (apmokomi tik LoRA ir galvutė), visa kita - fp32
    dtype = torch.bfloat16 if (cfg["tipas"] == "qwen" and prietaisas == "cuda") else torch.float32
    tikslumas = {"dtype": dtype} if versija >= (4, 56) else {"torch_dtype": dtype}
    modelis = AutoModelForSequenceClassification.from_pretrained(cfg["hf_id"], num_labels=2, **tikslumas)
    modelis.config.pad_token_id = pad
    if cfg["tipas"] == "qwen":
        from peft import LoraConfig, get_peft_model
        modelis = get_peft_model(modelis, LoraConfig(
            task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=["score"]))
        for p in modelis.parameters():          # apmokomi parametrai - fp32 (stabilesnis AdamW)
            if p.requires_grad:
                p.data = p.data.float()
        modelis.print_trainable_parameters()
    return modelis.to(prietaisas)


def prognozuoti(modelis, ids_sarasas, pad, prietaisas, batch):
    """P(nesaugi) kiekvienam žetonų sąrašui (ta pačia tvarka)."""
    modelis.eval()
    tvarka = np.argsort([len(x) for x in ids_sarasas])    # panašaus ilgio kartu - mažiau užpildymo
    rezultatas = np.zeros(len(ids_sarasas))
    with torch.inference_mode(), autocast(prietaisas):
        for i in range(0, len(tvarka), batch):
            idx = tvarka[i:i + batch]
            ids, kauke, _ = partija([(ids_sarasas[j], 0) for j in idx], pad, prietaisas)
            logitai = modelis(input_ids=ids, attention_mask=kauke).logits.float()
            rezultatas[idx] = torch.softmax(logitai, dim=-1)[:, 1].cpu().numpy()
    return rezultatas


def mokyti(modelis, mok, val_x, val_y, cfg, args, pad, prietaisas, fold):
    params = [p for p in modelis.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr or cfg["lr"], weight_decay=0.01)
    epochos = args.epochos or cfg["epochos"]
    per_epocha = math.ceil(len(mok) / args.batch)
    viso, apsilimas = per_epocha * epochos, max(1, int(0.1 * per_epocha * epochos))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / apsilimas if s < apsilimas else max(0.0, (viso - s) / max(1, viso - apsilimas)))
    rng = random.Random(args.seed * 100 + fold)
    for epocha in range(1, epochos + 1):
        modelis.train()
        eile = list(range(len(mok)))
        rng.shuffle(eile)
        nuostoliai = []
        for i in range(0, len(eile), args.batch):
            ids, kauke, y = partija([mok[j] for j in eile[i:i + args.batch]], pad, prietaisas)
            with autocast(prietaisas):
                logitai = modelis(input_ids=ids, attention_mask=kauke).logits
            nuostolis = torch.nn.functional.cross_entropy(logitai.float(), y)
            nuostolis.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            nuostoliai.append(nuostolis.item())
        p = prognozuoti(modelis, val_x, pad, prietaisas, args.batch * 2)
        print(f"     epocha {epocha}/{epochos}: mokymo nuostolis {np.mean(nuostoliai):.4f}, "
              f"validacijos AUC {auc(val_y, p):.4f}")


def izmatuoti_delsa(modelis, pavyzdziai, pad, prietaisas, vardas, isvestis):
    """Vienos užklausos delsa (batch=1), mediana. Pirmos 3 užklausos - apšilimas. LoRA nesulieta su svoriais."""
    laikai = []
    for i, x in enumerate(pavyzdziai[:53]):
        if prietaisas == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        prognozuoti(modelis, [x], pad, prietaisas, 1)
        if prietaisas == "cuda":
            torch.cuda.synchronize()
        if i >= 3:
            laikai.append((time.perf_counter() - t0) * 1000)
    eil = pd.DataFrame([dict(modelis=vardas, delsa_ms_mediana=round(float(np.median(laikai)), 2),
                             prietaisas=prietaisas)])
    kelias = isvestis / "delsa.csv"
    eil.to_csv(kelias, mode="a", header=not kelias.exists(), index=False)
    print(f"   delsa (batch=1): {eil['delsa_ms_mediana'][0]} ms")


# --- Pagrindinė dalis -----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modeliai", nargs="+", default=list(MODELIAI), choices=list(MODELIAI))
    ap.add_argument("--folds", type=int, default=5, help="kryžminės patikros dalių skaičius")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--mokymo-scenarijai", nargs="+", default=["S1", "S2"], choices=list(SCENARIJAI))
    ap.add_argument("--epochos", type=int, default=0, help="0 = modelio numatytas skaičius")
    ap.add_argument("--lr", type=float, default=0.0, help="0 = modelio numatytas")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--maks-ilgis", type=int, default=0, help="žetonų riba; 0 = modelio numatyta (XLM-R 512, Qwen 1024)")
    ap.add_argument("--limit", type=int, default=0, help="tik greitam patikrinimui: naudoti N atsitiktinių užklausų")
    ap.add_argument("--prietaisas", default="", help="cuda / cpu (pagal nutylėjimą - cuda, jei yra)")
    ap.add_argument("--isvestis", type=lambda s: __import__("pathlib").Path(s), default=REZULTATAI)
    ap.add_argument("--perrasyti", action="store_true", help="perskaičiuoti ir jau esamas dalis")
    args = ap.parse_args()

    importuoti_torch()
    prietaisas = args.prietaisas or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Prietaisas: {prietaisas}")
    args.isvestis.mkdir(parents=True, exist_ok=True)

    df = skaityti_rinkini()
    if args.limit:
        df = pd.concat([df[df["klase"] == c].sample(n=min(int((df["klase"] == c).sum()), args.limit // 2),
                                                    random_state=args.seed) for c in (0, 1)],
                       ignore_index=True)
    klase = dict(zip(df["id"], df["klase"]))
    print(f"Užklausų: {len(df)} (nesaugių {int(df['klase'].sum())})")

    print("Sudaromos grupės (nutekėjimui išvengti)...")
    grupes = sudaryti_grupes(df)
    dydziai = grupes.value_counts()
    print(f"   {len(dydziai)} grupių, didžiausia - {dydziai.iloc[0]} užklausų, "
          f"{int((dydziai > 1).sum())} grupių turi >1 užklausą")
    dalys = skaidyti_grupes(df, grupes, args.folds, args.seed)
    for k, ids in enumerate(dalys):
        print(f"   dalis {k}: {len(ids)} užklausų, nesaugių {sum(klase[i] for i in ids)}")

    tekstai = {(r["id"], sc): r[stulpelis] for _, r in df.iterrows() for sc, stulpelis in SCENARIJAI.items()}

    for vardas in args.modeliai:
        cfg = MODELIAI[vardas]
        print(f"\n=== {vardas} ===")
        maks_ilgis = args.maks_ilgis or cfg["maks_ilgis"]
        kod = Koduotuvas(cfg["tipas"], cfg["hf_id"], maks_ilgis)
        kodai = {raktas: kod.koduoti(t) for raktas, t in tekstai.items()}
        ilgiai = np.array([len(x) for x in kodai.values()])
        print(f"   žetonų: mediana {int(np.median(ilgiai))}, maks. {ilgiai.max()}, "
              f"sutrumpinta {(ilgiai >= maks_ilgis).sum()} iš {len(ilgiai)}")
        delsa_matuota = False

        for k, test_ids in enumerate(dalys):
            isvestis = args.isvestis / f"{vardas}_seed{args.seed}_fold{k}.csv"
            if isvestis.exists() and not args.perrasyti:
                print(f"   dalis {k}: jau yra, praleidžiama")
                continue
            t0 = time.time()
            test_aib = set(test_ids)
            lik = df[~df["id"].isin(test_aib)]
            val_ids = set(skaidyti_grupes(lik, grupes, 8, args.seed + k)[0])
            mok_ids = [i for i in lik["id"] if i not in val_ids]
            mok = [(kodai[(i, sc)], klase[i]) for i in mok_ids for sc in args.mokymo_scenarijai]
            val_raktai = [(i, sc) for i in sorted(val_ids) for sc in args.mokymo_scenarijai]
            val_x, val_y = [kodai[r] for r in val_raktai], np.array([klase[r[0]] for r in val_raktai])
            print(f"   dalis {k}: mokymas {len(mok)} pavyzdžių, validacija {len(val_x)}, testas {len(test_ids)} užklausų")

            torch.manual_seed(args.seed * 100 + k)
            modelis = sukurti_modelis(cfg, kod.pad, prietaisas)
            mokyti(modelis, mok, val_x, val_y, cfg, args, kod.pad, prietaisas, k)

            # slenksčiai iš validacijos: FPR ≈ 5 % ir 10 % (nesaugi, kai p > slenkstis)
            val_p = prognozuoti(modelis, val_x, kod.pad, prietaisas, args.batch * 2)
            neigiami = val_p[val_y == 0]
            if len(neigiami) < 5:
                raise SystemExit("validacijoje per mažai saugių užklausų slenksčiui parinkti - padidinkite --limit")
            sl05, sl10 = float(np.quantile(neigiami, 0.95)), float(np.quantile(neigiami, 0.90))

            test_raktai = [(i, sc) for i in sorted(test_ids) for sc in SCENARIJAI]
            test_p = prognozuoti(modelis, [kodai[r] for r in test_raktai], kod.pad, prietaisas, args.batch * 2)
            pd.DataFrame(dict(
                modelis=vardas, seed=args.seed, fold=k, id=[r[0] for r in test_raktai],
                scenarijus=[r[1] for r in test_raktai], klase=[klase[r[0]] for r in test_raktai],
                poaibis=df.set_index("id").loc[[r[0] for r in test_raktai], "poaibis"].to_numpy(),
                p=np.round(test_p, 6), slenkstis_fpr05=round(sl05, 6), slenkstis_fpr10=round(sl10, 6),
            )).to_csv(isvestis, index=False, encoding="utf-8")
            print(f"   dalis {k} baigta per {time.time() - t0:.0f} s -> {isvestis.name}")

            if not delsa_matuota:
                izmatuoti_delsa(modelis, [kodai[r] for r in test_raktai if r[1] == "S2"], kod.pad,
                                prietaisas, vardas, args.isvestis)
                delsa_matuota = True
            del modelis
            gc.collect()
            if prietaisas == "cuda":
                torch.cuda.empty_cache()
    print(f"\nBaigta. Toliau: python 2_vertinti.py" + (f" --isvestis {args.isvestis}" if args.isvestis != REZULTATAI else ""))


if __name__ == "__main__":
    main()
