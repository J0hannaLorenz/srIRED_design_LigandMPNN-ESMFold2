"""Laedt die ESMFold2-Gewichte in das Modal-Volume. Nur CPU, keine Karte.

Warum diese Datei getrennt von esmfold2_modal.py existiert: Modal prueft beim
Start der ganzen App, ob eine Zahlungsmethode hinterlegt ist, sobald IRGENDEINE
Funktion darin eine GPU verlangt. In esmfold2_modal.py steckt fold_sequence mit
gpu="A10", deshalb scheitert dort auch prepare_weights, das selbst nur CPU
braucht. In dieser Datei gibt es keine GPU-Funktion, also laeuft sie ohne Karte.

esmfold2_modal.py bleibt unveraendert. Beide schreiben in dasselbe Volume
esmfold2-weights, der Download ist also nicht doppelt zu bezahlen.

Aufruf, aus dem Ordner 5ocm_workflow:

    python3 -m modal run modal/gewichte_cpu.py

Dauert lange - etwa 26 GB. Es kostet kein Geld, nur CPU-Zeit aus dem
Monatsguthaben.
"""

import os

import modal

APP_NAME = "esmfold2-gewichte"

MODEL_ID = os.environ.get("ESMFOLD2_MODEL", "biohub/ESMFold2-Fast")
# ccd.pkl liegt im Hauptrepo, nicht im -Fast-Ableger. Ohne diese Datei
# scheitert die erste Faltung, weil die Ligandendefinition fuer NDP fehlt.
CCD_REPO = os.environ.get("ESMFOLD2_CCD_REPO", "biohub/ESMFold2")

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
        }
    )
)

app = modal.App(APP_NAME, image=image)


@app.function(volumes={WEIGHTS_DIR: weights}, timeout=60 * 60 * 4,
              cpu=4.0, memory=16384)
def laden() -> dict:
    """Holt Gewichte und Ligandenwoerterbuch. Keine GPU im Spiel."""
    import subprocess
    import time
    import traceback

    bericht = {"model": MODEL_ID, "schritte": []}
    start = time.time()

    def melde(was, **rest):
        eintrag = {"schritt": was, "sekunden": round(time.time() - start, 1)}
        eintrag.update(rest)
        bericht["schritte"].append(eintrag)
        print(f"[{eintrag['sekunden']:.1f}s] {was} {rest}", flush=True)

    from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model

    melde("esm importiert")

    EsmFold2Model.from_pretrained(MODEL_ID, device="cpu")
    melde("Gewichte geladen")

    # Erster Versuch: der Builder holt ccd.pkl selbst.
    try:
        ESMFold2InputBuilder()
        melde("ccd.pkl ueber den Builder", quelle="builder")
        bericht["ccd"] = "builder"
    except Exception as exc:  # noqa: BLE001
        melde("Builder scheiterte", fehler=f"{type(exc).__name__}: {exc}")
        bericht["ccd_builder_fehler"] = traceback.format_exc()[-2000:]
        # Zweiter Versuch: ccd.pkl ausdruecklich aus dem Hauptrepo holen.
        from huggingface_hub import hf_hub_download

        pfad = hf_hub_download(repo_id=CCD_REPO, filename="ccd.pkl",
                               cache_dir=WEIGHTS_DIR)
        melde("ccd.pkl ausdruecklich geholt", pfad=pfad)
        bericht["ccd"] = pfad
        ESMFold2InputBuilder()
        melde("Builder nach dem Nachladen in Ordnung")

    weights.commit()
    melde("Volume gesichert")

    groesse = subprocess.run(["du", "-sh", WEIGHTS_DIR],
                             capture_output=True, text=True).stdout.strip()
    bericht["groesse"] = groesse
    bericht["sekunden_gesamt"] = round(time.time() - start, 1)
    return bericht


@app.local_entrypoint()
def main():
    print(f"Lade {MODEL_ID} in das Volume esmfold2-weights (nur CPU) ...")
    b = laden.remote()
    print()
    for s in b["schritte"]:
        print(f"  {s['sekunden']:>8.1f}s  {s['schritt']}")
    print()
    print(f"ccd.pkl        : {b.get('ccd')}")
    if b.get("ccd_builder_fehler"):
        print("  Hinweis: der Builder konnte ccd.pkl nicht selbst holen, es")
        print("  wurde ausdruecklich nachgeladen. Fuer die Faltung reicht das.")
    print(f"Volume         : {b.get('groesse')}")
    print(f"Dauer          : {b['sekunden_gesamt']} s")
