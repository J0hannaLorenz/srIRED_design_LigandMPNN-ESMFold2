"""ESMFold2 auf Modal, mit gestapelten Replikaten. Die guenstige Fassung.

Was hier anders ist als in esmfold2_modal.py
--------------------------------------------
1. GESTAPELTE REPLIKATE. ESMFold2 arbeitet in zwei Teilen: der Rumpf liest die
   Sequenz und baut ein inneres Bild des Proteins - das ist der teure Teil, und
   er ist fuer alle Replikate derselben Sequenz identisch. Danach zieht der
   Diffusionskopf daraus eine Struktur, mit Rauschen; das ist der billige Teil,
   und das Rauschen ist der Grund, warum Replikate sich unterscheiden.
   esmfold2_modal.py ruft das Modell je Replikat einmal ganz auf, rechnet den
   Rumpf also hundertmal statt einmal. Hier laeuft der Rumpf einmal je Stapel
   und liefert mehrere Ziehungen auf einmal (num_diffusion_samples > 1). Es
   sind dieselben Replikate, nur ohne die Verschwendung.

2. MODELL EINMAL JE CONTAINER. Ueber @modal.enter() wird das Modell beim Start
   des Containers geladen und fuer alle Sequenzen wiederverwendet, die dieser
   Container bearbeitet. Vorher wurde es je Sequenz neu geladen, also bis zu
   1000-mal.

3. EINSTELLUNGEN NACH config.sh DES HAUPTORDNERS, nicht nach den Vorgaben der
   Bibliothek. Belegt in config.sh (Zeilen 195-200) und benutzt von
   06b_esmfold2_vorhersage.sh:
       num_loops            3      (Bibliothek: 20)
       num_sampling_steps  50      (Bibliothek: 100)
       Praezision        bf16      (fp8 braucht Hopper/Ada, nicht Ampere)
       Tasche             an       Kontakte 94,170,174,177,178 an Kette A
   Mit diesen Werten sind die Wildtyp-Referenz und die 1000 vorhandenen
   Strukturen entstanden. Wer sie aendert, vergleicht Verfahren statt Designs.

esmfold2_modal.py bleibt unveraendert daneben liegen.

Aufruf, aus dem Ordner 5ocm_workflow
------------------------------------
    # Kostenvorschau, verschickt nichts, braucht keine Karte:
    python3 modal/esmfold2_gestapelt.py --sequenzen 1000 --replikate 100

    # Probelauf, 25 Sequenzen mal 5 Replikate:
    python3 -m modal run modal/esmfold2_gestapelt.py \
        --fasta work/probelauf_25_verteilt.fasta --replikate 5

    # der grosse Lauf:
    python3 -m modal run modal/esmfold2_gestapelt.py \
        --fasta work/designs_chainA.fasta --replikate 100

Vorher muessen die Gewichte im Volume liegen: modal/gewichte_cpu.py.
"""

import json
import os
import pathlib

import modal

APP_NAME = "esmfold2-gestapelt"

MODEL_ID = os.environ.get("ESMFOLD2_MODEL", "biohub/ESMFold2-Fast")
CCD_REPO = os.environ.get("ESMFOLD2_CCD_REPO", "biohub/ESMFold2")

# --- Einstellungen aus config.sh des Hauptordners. Nicht leichtfertig aendern.
NUM_LOOPS = int(os.environ.get("ESMFOLD2_NUM_LOOPS", "3"))
NUM_SAMPLING_STEPS = int(os.environ.get("ESMFOLD2_NUM_SAMPLING_STEPS", "50"))
# bf16 ist die belegte Wahl. fp8 waere schneller, laeuft aber nur auf Hopper
# oder Ada (H100, L40S, L4) - auf einer A10 (Ampere) nicht. Und es waere eine
# andere Einstellung als die der Referenz.
PRECISION = os.environ.get("ESMFOLD2_PRECISION", "bf16")

COFACTOR_CCD = "NDP"                 # NADPH. NAP waere NADP+, NAD etwas anderes.
SUBSTRATE_SMILES = "CC1=NCCC1"       # 2-Methyl-1-pyrrolin
PROTEIN_CHAINS = ["A", "B"]
COFACTOR_CHAINS = ["C", "D"]
SUBSTRATE_CHAINS = ["G", "H"]
# Sequenzpositionen 1..291, nicht die PDB-Nummern (dort 96,172,176,179,180).
POCKET_CONTACTS = [94, 170, 174, 177, 178]
POCKET_AN = os.environ.get("ESMFOLD2_POCKET", "yes").lower() in ("yes", "ja", "1")

GPU_TYPE = os.environ.get("MODAL_GPU", "A10")
MAX_CONTAINERS = int(os.environ.get("MODAL_CONCURRENCY", "10"))
# Wie viele Ziehungen in EINEM Modelldurchgang. Grosser Stapel = billiger, aber
# mehr Kartenspeicher. 5 ist konservativ; der Probelauf sagt, was passt.
STAPEL = int(os.environ.get("ESMFOLD2_STAPEL", "5"))

WEIGHTS_DIR = "/weights"
OUTPUT_DIR = "/output"

weights = modal.Volume.from_name("esmfold2-weights", create_if_missing=True)
output = modal.Volume.from_name("esmfold2-output", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("esm==3.5.0", "numpy", "huggingface_hub")
    .env({"HF_HOME": WEIGHTS_DIR, "TORCH_HOME": WEIGHTS_DIR,
          "ESM_CACHE_DIR": WEIGHTS_DIR})
)

app = modal.App(APP_NAME, image=image)

# Preise je GPU-Sekunde, nur fuer die Vorschau. Quelle: modal.com/pricing.
PREIS_JE_SEKUNDE = {
    "T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "A10G": 0.000275,
    "L40S": 0.000553, "A100-40GB": 0.000608, "A100-80GB": 0.000747,
    "H100": 0.001192,
}


@app.cls(
    gpu=GPU_TYPE,
    volumes={WEIGHTS_DIR: weights, OUTPUT_DIR: output},
    timeout=60 * 60 * 6,
    max_containers=MAX_CONTAINERS,
)
class Falter:
    """Haelt das Modell im Container, damit es nicht je Sequenz neu laedt."""

    @modal.enter()
    def lade(self):
        import time

        import torch
        from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model

        t0 = time.time()
        try:
            self.model = EsmFold2Model.from_pretrained(
                MODEL_ID, device="cuda", esmc_precision=PRECISION).eval()
        except TypeError:
            # Aeltere oder neuere Signatur ohne esmc_precision
            self.model = EsmFold2Model.from_pretrained(
                MODEL_ID, device="cuda").eval()
        try:
            self.builder = ESMFold2InputBuilder()
        except Exception:                                   # noqa: BLE001
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=CCD_REPO, filename="ccd.pkl",
                            cache_dir=WEIGHTS_DIR)
            self.builder = ESMFold2InputBuilder()
        self.torch = torch
        self.ladezeit = round(time.time() - t0, 1)
        print(f"[Container] Modell geladen in {self.ladezeit} s "
              f"({PRECISION}, loops {NUM_LOOPS}, steps {NUM_SAMPLING_STEPS})",
              flush=True)

    def _eingabe(self, seq):
        from esm.models.esmfold2 import (LigandInput, PocketConditioning,
                                         ProteinInput, StructurePredictionInput)
        sequences = [
            ProteinInput(id=PROTEIN_CHAINS, sequence=seq),
            LigandInput(id=COFACTOR_CHAINS, ccd=[COFACTOR_CCD]),
            LigandInput(id=SUBSTRATE_CHAINS, smiles=SUBSTRATE_SMILES),
        ]
        pocket = None
        if POCKET_AN and POCKET_CONTACTS:
            # Nur EINE Tasche ist vorgebbar; die zweite fuellt das Modell
            # selbst, was bei einem Homodimer vertretbar ist.
            pocket = PocketConditioning(
                binder_chain_id="G",
                contacts=[("A", i) for i in POCKET_CONTACTS])
        return StructurePredictionInput(sequences=sequences, pocket=pocket)

    @modal.method()
    def falte(self, job: dict) -> dict:
        """Faltet EINE Sequenz mit gestapelten Ziehungen."""
        import time
        import traceback
        from pathlib import Path

        kennung = job["id"]
        seq = job["sequence"].split(":")[0].replace("*", "").upper()
        replikate = int(job["replicates"])
        basis_seed = int(job["seed"])
        stapel = max(1, int(job.get("stapel", STAPEL)))

        bericht = {"sequence_id": kennung, "replikate": [], "fehler": None,
                   "ladezeit": self.ladezeit, "durchgaenge": 0,
                   "sekunden_durchgaenge": 0.0, "sekunden_gesamt": 0.0,
                   "num_loops": NUM_LOOPS,
                   "num_sampling_steps": NUM_SAMPLING_STEPS,
                   "precision": PRECISION, "stapel": stapel,
                   "pocket": bool(POCKET_AN and POCKET_CONTACTS)}
        t_start = time.time()
        ziel = Path(OUTPUT_DIR) / kennung
        ziel.mkdir(parents=True, exist_ok=True)

        try:
            if not seq or any(a not in "ACDEFGHIKLMNPQRSTVWY" for a in seq):
                raise ValueError("leere oder nicht unterstuetzte Sequenz")
            spi = self._eingabe(seq)

            fertig = 0
            while fertig < replikate:
                wieviele = min(stapel, replikate - fertig)
                seed = basis_seed + fertig
                t0 = time.time()
                features, chain_infos = self.builder.prepare_input(
                    spi, seed=seed, device=self.model.device)
                self.torch.manual_seed(seed)
                with self.torch.inference_mode():
                    roh = self.model(
                        **features,
                        num_loops=NUM_LOOPS,
                        num_sampling_steps=NUM_SAMPLING_STEPS,
                        num_diffusion_samples=wieviele,
                    )
                ergebnisse = self.builder.decode(
                    roh, features, chain_infos,
                    num_diffusion_samples=wieviele, complex_id=kennung)
                dauer = time.time() - t0
                bericht["durchgaenge"] += 1
                bericht["sekunden_durchgaenge"] += dauer

                for k, erg in enumerate(ergebnisse):
                    nummer = fertig + k + 1
                    name = f"{kennung}__rep{nummer:03d}.cif"
                    (ziel / name).write_text(erg.complex.to_mmcif())
                    plddt = erg.complex.plddt
                    bericht["replikate"].append({
                        "sequence_id": kennung, "replicate": nummer,
                        "seed": seed, "stapel_position": k + 1,
                        "file": f"{kennung}/{name}",
                        "plddt_mean": float(sum(plddt) / len(plddt)),
                        "ptm": float(erg.ptm) if erg.ptm is not None else None,
                        "iptm": float(erg.iptm) if erg.iptm is not None else None,
                        "sekunden_stapel": round(dauer, 2),
                    })
                print(f"  {kennung}: Ziehungen {fertig + 1}-{fertig + wieviele} "
                      f"in {dauer:.1f} s", flush=True)
                fertig += wieviele

            (ziel / "scores.json").write_text(
                json.dumps(bericht["replikate"], indent=2))
            output.commit()

        except Exception as exc:                            # noqa: BLE001
            bericht["fehler"] = f"{type(exc).__name__}: {exc}"
            bericht["spur"] = traceback.format_exc()[-3000:]
            print(f"[!] {kennung}: {bericht['fehler']}", flush=True)

        bericht["sekunden_gesamt"] = round(time.time() - t_start, 1)
        if bericht["replikate"]:
            bericht["sekunden_je_faltung"] = round(
                bericht["sekunden_gesamt"] / len(bericht["replikate"]), 2)
        return bericht


# ------------------------------------------------------------------ Vorschau ---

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


def _vorschau(sequenzen, replikate, stapel, gpu, rumpf_s, ziehung_s):
    """Was es kostet - getrennt nach Durchgang und Ziehung."""
    preis = PREIS_JE_SEKUNDE.get(gpu, 0.000275)
    durchgaenge_je_seq = -(-replikate // stapel)          # aufrunden
    sek_je_seq = durchgaenge_je_seq * rumpf_s + replikate * ziehung_s
    gesamt_s = sequenzen * sek_je_seq
    ohne_stapel_s = sequenzen * replikate * rumpf_s
    return {
        "faltungen": sequenzen * replikate,
        "durchgaenge": sequenzen * durchgaenge_je_seq,
        "stunden": gesamt_s / 3600,
        "kosten": gesamt_s * preis,
        "stunden_ohne_stapel": ohne_stapel_s / 3600,
        "kosten_ohne_stapel": ohne_stapel_s * preis,
        "ersparnis": (ohne_stapel_s / gesamt_s) if gesamt_s else 0,
    }


@app.local_entrypoint()
def main(
    fasta: str = "work/probelauf_25_verteilt.fasta",
    replikate: int = 5,
    seed: int = 20261207,
    stapel: int = 0,
    limit: int = 0,
    scores_out: str = "work/gestapelt_scores.json",
):
    wurzel = pathlib.Path(__file__).resolve().parent.parent
    p = lambda s: (wurzel / s) if not os.path.isabs(s) else pathlib.Path(s)
    fasta_pfad = p(fasta)
    if not fasta_pfad.exists():
        raise SystemExit(f"[!] FASTA fehlt: {fasta_pfad}")
    stapel = stapel or STAPEL

    eintraege = _lies_fasta(str(fasta_pfad))
    eintraege = [(n, s) for n, s in eintraege if "wt" not in n.lower()]
    if limit:
        eintraege = eintraege[:limit]
    if not eintraege:
        raise SystemExit(f"[!] keine Sequenzen in {fasta_pfad}")

    print(f"Modell            {MODEL_ID}")
    print(f"num_loops         {NUM_LOOPS}   (nach config.sh)")
    print(f"Sampling-Schritte {NUM_SAMPLING_STEPS}  (nach config.sh)")
    print(f"Praezision        {PRECISION}")
    print(f"Tasche            {'an, Kontakte ' + str(POCKET_CONTACTS) if POCKET_AN else 'aus'}")
    print(f"Karte             {GPU_TYPE}, bis zu {MAX_CONTAINERS} Container")
    print(f"Sequenzen         {len(eintraege)}")
    print(f"Replikate je Seq  {replikate}, in Stapeln von {stapel}")
    print(f"Strukturen        {len(eintraege) * replikate}")
    v = _vorschau(len(eintraege), replikate, stapel, GPU_TYPE, 2.0, 0.35)
    print(f"geschaetzt        {v['stunden']:.1f} GPU-Stunden, etwa "
          f"{v['kosten']:.2f} $   (ohne Stapeln: {v['kosten_ohne_stapel']:.2f} $, "
          f"Faktor {v['ersparnis']:.1f})")
    print("                  Schaetzung mit 2,0 s je Durchgang und 0,35 s je "
          "Ziehung - der Lauf misst die echten Werte.")
    print()

    jobs = [{"id": n, "sequence": s, "replicates": replikate,
             "stapel": stapel, "seed": seed + 1_000_003 * i}
            for i, (n, s) in enumerate(eintraege, start=1)]

    falter = Falter()
    alle, zeiten, rumpf_zeiten, ladezeiten, fehler = [], [], [], [], []
    for b in falter.falte.map(jobs, order_outputs=False):
        if b["fehler"]:
            fehler.append((b["sequence_id"], b["fehler"]))
            continue
        alle.extend(b["replikate"])
        if b.get("sekunden_je_faltung"):
            zeiten.append(b["sekunden_je_faltung"])
        if b["durchgaenge"]:
            rumpf_zeiten.append(b["sekunden_durchgaenge"] / b["durchgaenge"])
        ladezeiten.append(b["ladezeit"])
        print(f"{b['sequence_id']}: {len(b['replikate'])} Replikate, "
              f"{b['sekunden_je_faltung']} s je Faltung, "
              f"{b['durchgaenge']} Durchgaenge")

    ziel = p(scores_out)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(json.dumps(alle, indent=2))
    print(f"\n[ok] {ziel}")
    print(f"[ok] Strukturen im Modal-Volume esmfold2-output")

    if fehler:
        print(f"\n[!] {len(fehler)} Sequenzen gescheitert:")
        for n, f in fehler[:10]:
            print(f"    {n}: {f}")

    if zeiten:
        mittel = sum(zeiten) / len(zeiten)
        preis = PREIS_JE_SEKUNDE.get(GPU_TYPE, 0.000275)
        print(f"\nGEMESSEN")
        print(f"  je Faltung            {mittel:.2f} s")
        if rumpf_zeiten:
            print(f"  je Stapel-Durchgang   "
                  f"{sum(rumpf_zeiten) / len(rumpf_zeiten):.2f} s "
                  f"(Stapel von {stapel})")
        if ladezeiten:
            print(f"  Modell laden          "
                  f"{sum(ladezeiten) / len(ladezeiten):.1f} s je Container, "
                  f"{len(set(ladezeiten))} Container")
        for n_rep in (5, 10, 100):
            v = _vorschau(1000, n_rep, stapel, GPU_TYPE, mittel * stapel, mittel)
            print(f"  1000 Sequenzen x {n_rep:>3} Replikate: "
                  f"{v['faltungen']:>7} Faltungen, {v['stunden']:>6.1f} GPU-h, "
                  f"etwa {v['kosten']:>7.2f} $")
        print(f"  (Preis {preis} $/s fuer {GPU_TYPE}; auf modal.com/pricing pruefen)")

    print("\nWeiter auf dem eigenen Rechner:")
    print(f"  python3 scripts/modal_tabelle.py {scores_out}")


# Kostenvorschau ohne Modal, ohne Token, ohne Karte:
#   python3 modal/esmfold2_gestapelt.py --sequenzen 1000 --replikate 100
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(
        description="Kostenvorschau. Verschickt nichts und kostet nichts.")
    ap.add_argument("--sequenzen", type=int, default=1000)
    ap.add_argument("--replikate", type=int, default=100)
    ap.add_argument("--stapel", type=int, default=STAPEL)
    ap.add_argument("--gpu", default=GPU_TYPE)
    ap.add_argument("--rumpf-sekunden", type=float, default=2.0)
    ap.add_argument("--ziehung-sekunden", type=float, default=0.35)
    a = ap.parse_args()

    print("=== Kostenvorschau, es wird nichts verschickt ===\n")
    print(f"Karte {a.gpu}, {a.sequenzen} Sequenzen x {a.replikate} Replikate, "
          f"Stapel von {a.stapel}")
    print(f"Annahme: {a.rumpf_sekunden} s je Modelldurchgang, "
          f"{a.ziehung_sekunden} s je weiterer Ziehung\n")
    print(f"{'Stapel':>7} {'Durchgaenge':>12} {'GPU-Std':>9} {'Kosten':>10}")
    for s in sorted({1, 2, 5, 10, 20, a.stapel, a.replikate}):
        if s < 1 or s > a.replikate:
            continue
        v = _vorschau(a.sequenzen, a.replikate, s, a.gpu,
                      a.rumpf_sekunden, a.ziehung_sekunden)
        marke = "  <- Vorgabe" if s == a.stapel else ""
        print(f"{s:>7} {v['durchgaenge']:>12} {v['stunden']:>9.1f} "
              f"{v['kosten']:>9.2f} ${marke}")
    print(f"\n{a.sequenzen * a.replikate} Faltungen insgesamt.")
    print("Stapel 1 ist das Verhalten von esmfold2_modal.py. Je groesser der")
    print("Stapel, desto billiger - begrenzt vom Speicher der Karte.")
    print("Die Zahlen sind geschaetzt. Ein Probelauf misst die echten.")
