"""Probelauf OHNE Grafikkarte: EINE Sequenz, zwei Replikate, kein Geld.

Wozu das gut ist
----------------
Modal gibt Grafikkarten erst frei, wenn eine Zahlungsmethode hinterlegt ist.
Dieser Lauf braucht keine und prueft trotzdem alles AUSSER der Geschwindigkeit:

  - laeuft das Image mit esm 3.5.0 durch
  - kommt ccd.pkl an, also die Ligandendefinition fuer NDP (NADPH)
  - stimmen die Ketten: A+B Protein, C+D NADPH, G+H 2-Methyl-1-pyrrolin
  - stehen pLDDT, pTM und ipTM im Ergebnis
  - unterscheiden sich zwei Replikate mit verschiedenem Seed ueberhaupt
  - wie viele Sekunden eine Faltung auf dem Prozessor dauert

Was es NICHT beantwortet: wie schnell es auf einer A10 ist. Dafuer braucht es
die Karte.

Abgeleitet von esmfold2_modal.py, aber eine eigene Datei: jene bleibt
unveraendert, damit der spaetere Lauf auf der Karte genau das benutzt, was
geprueft wurde. num_loops und num_sampling_steps sind absichtlich dieselben
wie dort (20 und 100), sonst vergleicht man zwei verschiedene Verfahren.

Die beiden Strukturen kommen ueber die Leitung zurueck, nicht nur ins Volume -
zwei Dateien sind klein, und damit laeuft die Auswahlregel anschliessend auf
dem eigenen Rechner.

Aufruf, aus dem Ordner 5ocm_workflow:

    python3 -m modal run modal/cpu_probe.py --fasta work/probelauf_25_verteilt.fasta

Vorher muss gewichte_cpu.py gelaufen sein, sonst fehlen die Gewichte.
"""

import json
import os
import pathlib

import modal

APP_NAME = "esmfold2-cpu-probe"

MODEL_ID = os.environ.get("ESMFOLD2_MODEL", "biohub/ESMFold2-Fast")
CCD_REPO = os.environ.get("ESMFOLD2_CCD_REPO", "biohub/ESMFold2")

# Dieselben Werte wie in esmfold2_modal.py. Nicht aendern, ohne es zu notieren.
NUM_LOOPS = int(os.environ.get("ESMFOLD2_NUM_LOOPS", "20"))
NUM_SAMPLING_STEPS = int(os.environ.get("ESMFOLD2_NUM_SAMPLING_STEPS", "100"))

COFACTOR_CCD = "NDP"
SUBSTRATE_SMILES = "CC1=NCCC1"
PROTEIN_CHAINS = ["A", "B"]
COFACTOR_CHAINS = ["C", "D"]
SUBSTRATE_CHAINS = ["G", "H"]

WEIGHTS_DIR = "/weights"

weights = modal.Volume.from_name("esmfold2-weights", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("esm==3.5.0", "numpy", "huggingface_hub")
    .env(
        {
            "HF_HOME": WEIGHTS_DIR,
            "TORCH_HOME": WEIGHTS_DIR,
            "ESM_CACHE_DIR": WEIGHTS_DIR,
            # Auf dem Prozessor hilft es, alle Kerne zu benutzen.
            "OMP_NUM_THREADS": "16",
            "MKL_NUM_THREADS": "16",
        }
    )
)

app = modal.App(APP_NAME, image=image)

# KEINE Funktion in dieser Datei verlangt eine GPU. Das ist der ganze Trick:
# sonst verweigert Modal schon den Start der App.


@app.function(
    volumes={WEIGHTS_DIR: weights},
    timeout=60 * 60 * 6,
    cpu=16.0,
    memory=65536,
)
def falte_auf_cpu(job: dict) -> dict:
    """Faltet eine Sequenz mehrmals auf dem Prozessor und gibt alles zurueck."""
    import time
    import traceback

    import torch

    bericht = {"id": job["id"], "schritte": [], "replikate": [],
               "strukturen": {}, "fehler": None,
               "num_loops": NUM_LOOPS, "num_sampling_steps": NUM_SAMPLING_STEPS}
    start = time.time()

    def melde(was, **rest):
        e = {"schritt": was, "sekunden": round(time.time() - start, 1)}
        e.update(rest)
        bericht["schritte"].append(e)
        print(f"[{e['sekunden']:.1f}s] {was} {rest}", flush=True)

    try:
        from esm.models.esmfold2 import (
            ESMFold2InputBuilder,
            EsmFold2Model,
            LigandInput,
            ProteinInput,
            StructurePredictionInput,
        )
        melde("esm importiert", torch=torch.__version__)

        sequenz = job["sequence"].split(":")[0].replace("*", "").upper()
        bericht["laenge_kette"] = len(sequenz)
        if not sequenz or any(a not in "ACDEFGHIKLMNPQRSTVWY" for a in sequenz):
            raise ValueError("leere oder nicht unterstuetzte Sequenz")

        model = EsmFold2Model.from_pretrained(MODEL_ID, device="cpu").eval()
        melde("Modell geladen")

        try:
            builder = ESMFold2InputBuilder()
            bericht["ccd"] = "builder"
        except Exception as exc:  # noqa: BLE001
            melde("Builder scheiterte, lade ccd.pkl nach",
                  fehler=f"{type(exc).__name__}: {exc}")
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=CCD_REPO, filename="ccd.pkl",
                            cache_dir=WEIGHTS_DIR)
            builder = ESMFold2InputBuilder()
            bericht["ccd"] = "nachgeladen"
        melde("Builder bereit", ccd=bericht["ccd"])

        eingabe = StructurePredictionInput(
            sequences=[
                ProteinInput(id=PROTEIN_CHAINS, sequence=sequenz),
                LigandInput(id=COFACTOR_CHAINS, ccd=[COFACTOR_CCD]),
                LigandInput(id=SUBSTRATE_CHAINS, smiles=SUBSTRATE_SMILES),
            ]
        )
        basis_seed = int(job["seed"])
        features, chain_infos = builder.prepare_input(
            eingabe, seed=basis_seed, device=model.device
        )
        melde("Eingabe gebaut", ketten=len(chain_infos) if chain_infos else None)

        for replikat in range(1, int(job["replicates"]) + 1):
            seed = basis_seed + replikat          # eigener Seed je Replikat
            t0 = time.time()
            torch.manual_seed(seed)
            with torch.inference_mode():
                roh = model(
                    **features,
                    num_loops=NUM_LOOPS,
                    num_sampling_steps=NUM_SAMPLING_STEPS,
                    num_diffusion_samples=1,
                )
            ergebnis = builder.decode(
                roh, features, chain_infos, num_diffusion_samples=1,
                complex_id=job["id"],
            )[0]
            dauer = time.time() - t0

            cif = ergebnis.complex.to_mmcif()
            name = f"{job['id']}__rep{replikat:03d}.cif"
            bericht["strukturen"][name] = cif

            plddt = ergebnis.complex.plddt
            bericht["replikate"].append({
                "sequence_id": job["id"],
                "replicate": replikat,
                "seed": seed,
                "file": name,
                "sekunden": round(dauer, 1),
                "plddt_mean": float(sum(plddt) / len(plddt)),
                "ptm": float(ergebnis.ptm) if ergebnis.ptm is not None else None,
                "iptm": float(ergebnis.iptm) if ergebnis.iptm is not None else None,
            })
            melde(f"Replikat {replikat} fertig", sekunden=round(dauer, 1))

    except Exception as exc:  # noqa: BLE001
        bericht["fehler"] = f"{type(exc).__name__}: {exc}"
        bericht["spur"] = traceback.format_exc()[-4000:]
        melde("ABGEBROCHEN", fehler=bericht["fehler"])

    bericht["sekunden_gesamt"] = round(time.time() - start, 1)
    return bericht


def _lies_fasta(pfad):
    eintraege, name, teile = [], None, []
    for zeile in open(pfad):
        zeile = zeile.strip()
        if not zeile:
            continue
        if zeile.startswith(">"):
            if name is not None:
                eintraege.append((name, "".join(teile)))
            name, teile = zeile[1:].split()[0], []
        else:
            teile.append(zeile)
    if name is not None:
        eintraege.append((name, "".join(teile)))
    return eintraege


@app.local_entrypoint()
def main(
    fasta: str = "work/probelauf_25_verteilt.fasta",
    replicates: int = 2,
    seed: int = 20261207,
    out_dir: str = "esmfold/cpu_probe",
):
    wurzel = pathlib.Path(__file__).resolve().parent.parent
    p = lambda s: (wurzel / s) if not os.path.isabs(s) else pathlib.Path(s)
    fasta_pfad, ziel = p(fasta), p(out_dir)
    if not fasta_pfad.exists():
        raise SystemExit(f"[!] FASTA fehlt: {fasta_pfad}")

    eintraege = _lies_fasta(str(fasta_pfad))
    if not eintraege:
        raise SystemExit(f"[!] keine Sequenz in {fasta_pfad}")
    name, sequenz = eintraege[0]

    print(f"Modell          {MODEL_ID}")
    print(f"num_loops       {NUM_LOOPS}")
    print(f"Sampling-Schritte {NUM_SAMPLING_STEPS}")
    print(f"Rechenwerk      Prozessor, 16 Kerne, 64 GB - KEINE Grafikkarte")
    print(f"Sequenz         {name}, {len(sequenz.split(':')[0])} Reste je Kette")
    print(f"Replikate       {replicates}, Seeds {seed + 1} bis {seed + replicates}")
    print(f"Ziel            {ziel}")
    print()
    print("Das dauert. Auf dem Prozessor sind Minuten bis Stunden je Faltung")
    print("normal. Es kostet kein Geld, nur CPU-Zeit aus dem Monatsguthaben.")
    print()

    b = falte_auf_cpu.remote({
        "id": name, "sequence": sequenz,
        "replicates": replicates, "seed": seed,
    })

    print()
    for s in b["schritte"]:
        print(f"  {s['sekunden']:>9.1f}s  {s['schritt']}")
    print()

    if b["fehler"]:
        print(f"[!] ABGEBROCHEN: {b['fehler']}")
        print()
        print(b.get("spur", ""))
        print()
        print("Das ist auch ein Ergebnis: es sagt, wo die Kette reisst.")
    if b["replikate"]:
        ziel.mkdir(parents=True, exist_ok=True)
        for dateiname, cif in b["strukturen"].items():
            (ziel / dateiname).write_text(cif)
        (ziel / "cpu_probe_scores.json").write_text(
            json.dumps(b["replikate"], indent=2))
        print(f"[ok] {len(b['strukturen'])} Strukturen in {ziel}")
        print(f"[ok] {ziel / 'cpu_probe_scores.json'}")
        print()
        print("Replikat  Sekunden   pLDDT     pTM      ipTM")
        for r in b["replikate"]:
            print(f"  {r['replicate']:>6}  {r['sekunden']:>8.1f}  "
                  f"{r['plddt_mean']:>7.3f}  "
                  f"{(r['ptm'] if r['ptm'] is not None else float('nan')):>7.3f}  "
                  f"{(r['iptm'] if r['iptm'] is not None else float('nan')):>7.3f}")
        schnitt = sum(r["sekunden"] for r in b["replikate"]) / len(b["replikate"])
        print()
        print(f"Im Schnitt {schnitt:.1f} s je Faltung auf dem Prozessor.")
        print("Auf einer A10 ist es ein Vielfaches schneller - diese Zahl sagt")
        print("ueber die Karte nichts, sie belegt nur, dass die Kette traegt.")
        print()
        print("Weiter auf dem eigenen Rechner:")
        print(f"  python3 scripts/auswahl_dichte.py {out_dir} \\")
        print("    '../../LigandMPNN Claude/5ocm_workflow/esmfold/"
              "eingang_1000/WT_5OCM.cif' --eine-gruppe")
        print(f"  python3 scripts/modal_tabelle.py "
              f"{out_dir}/cpu_probe_scores.json")
    print(f"\nGesamtdauer im Container: {b['sekunden_gesamt']} s")
