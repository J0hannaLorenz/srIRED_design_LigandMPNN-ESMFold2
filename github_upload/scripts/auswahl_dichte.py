#!/usr/bin/env python3
"""Waehlt je Sequenz EIN Replikat aus: das im Dichtemaximum der Verteilung.

Unabhaengig davon, woher die Replikate kommen - Modal, Biohub oder eine
Institutskarte. Eingabe ist ein Ordner mit Replikatstrukturen (.cif oder
.pdb) und eine Wildtyp-Referenz. Alles andere steht in den Dateien selbst:
der pLDDT kommt aus der B-Faktor-Spalte, die Koordinaten aus den CA-Atomen.

Die Regel
---------
Zwei Groessen entscheiden, sonst nichts:
  - mittlerer pLDDT ueber die CA-Atome der ersten Proteinkette
  - Ca-RMSD gegen den ESMFold2-Wildtyp, nach optimaler Ueberlagerung

Beide werden ueber die Replikate EINER Sequenz standardisiert (Median und
MAD, nicht Mittelwert und Streuung - bei fuenf Werten ist der Median
robuster). Dann wird die Dichte mit einem Gauss-Kern geschaetzt und das
Replikat genommen, das im Dichtemaximum liegt. Nicht das beste, sondern das
typischste: wo die Verteilung am dichtesten ist, liegt das Ergebnis, das das
Modell reproduzierbar liefert.

Was die Tabelle zusaetzlich ausgibt
-----------------------------------
  anteil_dichteste      Anteil der Replikate in der dichtesten Haeufung
  n_haeufungen          wie viele Haeufungen es gibt (1 = einheitlich)
  bestes_plddt_rep      was die einfache Regel "hoechster pLDDT" gewaehlt haette
  regel_unterscheidet   ja/nein - aendert die Dichteregel ueberhaupt etwas?

Die letzte Spalte ist der Punkt: faellt sie durchweg auf "nein", ist der
Aufwand umsonst und man nimmt den hoechsten pLDDT.

Aufruf
------
    python3 scripts/auswahl_dichte.py REPLIKATORDNER WILDTYP.cif [-o tabelle.tsv]

Die Replikate werden am Dateinamen gruppiert: alles vor "__rep" gilt als
Sequenzname. Dateien ohne "__rep" landen jede in ihrer eigenen Gruppe.
Mit --eine-gruppe gelten ALLE Dateien im Ordner als Replikate einer Sequenz
(so laeuft der Trockentest gegen vorhandene Strukturen).
"""
import argparse
import math
import pathlib
import statistics
import sys

import numpy as np


# ----------------------------------------------------------- Dateien lesen ---

def _cif_spalten(zeilen):
    """Ordnet die _atom_site-Spalten ihren Positionen zu."""
    spalten = {}
    for z in zeilen:
        if z.startswith("_atom_site."):
            spalten[z.split(".", 1)[1].strip()] = len(spalten)
    return spalten


def lies_cif(text):
    """CA-Atome der ersten Proteinkette: {restnummer: (x,y,z)}, und pLDDTs."""
    zeilen = text.splitlines()
    spalten = _cif_spalten(zeilen)
    if not spalten:
        return {}, []
    hol = lambda f, k: f[spalten[k]] if k in spalten and spalten[k] < len(f) else "."
    ca, plddt, erste = {}, [], None
    for z in zeilen:
        if z.startswith(("_", "#", "loop_", "data_")) or not z.strip():
            continue
        f = z.split()
        if len(f) < len(spalten):
            continue
        if hol(f, "group_PDB") != "ATOM":
            continue
        if hol(f, "label_atom_id").strip('"') != "CA":
            continue
        kette = hol(f, "auth_asym_id")
        if kette == ".":
            kette = hol(f, "label_asym_id")
        if erste is None:
            erste = kette
        if kette != erste:
            continue
        try:
            nr = int(hol(f, "auth_seq_id"))
            ca[nr] = (float(hol(f, "Cartn_x")), float(hol(f, "Cartn_y")),
                      float(hol(f, "Cartn_z")))
            b = hol(f, "B_iso_or_equiv")
            if b not in (".", "?"):
                plddt.append(float(b))
        except ValueError:
            continue
    return ca, plddt


def lies_pdb(text):
    ca, plddt, erste = {}, [], None
    for z in text.splitlines():
        if not z.startswith("ATOM") or z[12:16].strip() != "CA":
            continue
        kette = z[21]
        if erste is None:
            erste = kette
        if kette != erste:
            continue
        try:
            ca[int(z[22:26])] = (float(z[30:38]), float(z[38:46]), float(z[46:54]))
            plddt.append(float(z[60:66]))
        except ValueError:
            continue
    return ca, plddt


def lies_struktur(pfad):
    text = pathlib.Path(pfad).read_text()
    return lies_pdb(text) if pfad.suffix.lower() == ".pdb" else lies_cif(text)


# --------------------------------------------------------------- Rechnungen ---

def rmsd(a, b):
    """Ca-RMSD nach optimaler Ueberlagerung, ueber die gemeinsamen Reste."""
    gemeinsam = sorted(set(a) & set(b))
    if len(gemeinsam) < 50:
        return float("nan")
    P = np.array([a[i] for i in gemeinsam], dtype=float)
    Q = np.array([b[i] for i in gemeinsam], dtype=float)
    P -= P.mean(0)
    Q -= Q.mean(0)
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    return float(np.sqrt(((P @ R - Q) ** 2).sum(1).mean()))


def dichte_wahl(zeilen):
    """zeilen = [[plddt, rmsd], ...] -> welches Replikat liegt im Maximum?

    Gibt Index, Anteil der dichtesten Haeufung, Zahl der Haeufungen und die
    Bandbreite zurueck. Spalten, die ueberall unbekannt sind, fallen weg.
    """
    brauchbar = [i for i, r in enumerate(zeilen)
                 if all(v is not None and v == v for v in r)]
    if not brauchbar:
        return {"index": None, "anteil": "", "n_haeufungen": "", "bandbreite": ""}
    if len(brauchbar) == 1:
        return {"index": brauchbar[0], "anteil": 1.0, "n_haeufungen": 1,
                "bandbreite": ""}

    dim = len(zeilen[brauchbar[0]])
    med = [statistics.median([zeilen[i][d] for i in brauchbar]) for d in range(dim)]
    skala = []
    for d in range(dim):
        mad = statistics.median([abs(zeilen[i][d] - med[d]) for i in brauchbar]) * 1.4826
        skala.append(mad if mad > 1e-9 else 1.0)
    z = [[(zeilen[i][d] - med[d]) / skala[d] for d in range(dim)] for i in brauchbar]
    n = len(z)
    h = max(0.25, n ** (-1.0 / (dim + 4)))

    def abstand(a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    punkte = [sum(math.exp(-abstand(a, b) ** 2 / (2 * h * h)) for b in z) for a in z]
    beste = max(range(n), key=lambda i: punkte[i])

    def verschiebe(p, runden=40):
        akt = list(p)
        for _ in range(runden):
            zaehler, nenner = [0.0] * dim, 0.0
            for b in z:
                w = math.exp(-abstand(akt, b) ** 2 / (2 * h * h))
                nenner += w
                for d in range(dim):
                    zaehler[d] += w * b[d]
            if nenner == 0:
                break
            neu = [zaehler[d] / nenner for d in range(dim)]
            if abstand(akt, neu) < 1e-4:
                return neu
            akt = neu
        return akt

    gipfel = [verschiebe(p) for p in z]
    haeufungen = []
    for i, g in enumerate(gipfel):
        for hf in haeufungen:
            if abstand(g, hf[0]) <= h:
                hf[1].append(i)
                break
        else:
            haeufungen.append([g, [i]])
    eigene = next((hf for hf in haeufungen if beste in hf[1]), haeufungen[0])
    anteil = len(eigene[1]) / n
    rest = [i for i in range(n) if i not in eigene[1]]
    schwelle = max(2, int(round(0.05 * n)))
    n_h = 2 if len(rest) >= schwelle else 1
    return {"index": brauchbar[beste], "anteil": round(anteil, 3),
            "n_haeufungen": n_h, "bandbreite": round(h, 3)}


def paarweise_rmsd(cas):
    """Alle paarweisen Ca-RMSD-Werte einer Replikatgruppe."""
    werte = []
    for i in range(len(cas)):
        for j in range(i + 1, len(cas)):
            w = rmsd(cas[i], cas[j])
            if w == w:
                werte.append(w)
    return werte


# ------------------------------------------------------------------- Ablauf ---

def gruppiere(dateien, eine_gruppe):
    gruppen = {}
    for p in dateien:
        if eine_gruppe:
            name = "TESTGRUPPE"
        elif "__rep" in p.stem:
            name = p.stem.split("__rep")[0]
        else:
            name = p.stem
        gruppen.setdefault(name, []).append(p)
    for g in gruppen.values():
        g.sort()
    return gruppen


def main():
    ap = argparse.ArgumentParser(
        description="Waehlt je Sequenz das Replikat im Dichtemaximum.")
    ap.add_argument("ordner", help="Ordner mit den Replikatstrukturen")
    ap.add_argument("wildtyp", help="ESMFold2-Wildtyp als .cif oder .pdb")
    ap.add_argument("-o", "--ausgabe", default=None,
                    help="Zieldatei der Tabelle (Vorgabe: auswahl_dichte.tsv "
                         "im Replikatordner)")
    ap.add_argument("--eine-gruppe", action="store_true",
                    help="alle Dateien im Ordner als Replikate EINER Sequenz "
                         "behandeln (fuer den Trockentest)")
    a = ap.parse_args()

    ordner = pathlib.Path(a.ordner)
    if not ordner.is_dir():
        raise SystemExit(f"[!] kein Ordner: {ordner}")
    wt = pathlib.Path(a.wildtyp)
    if not wt.exists():
        raise SystemExit(f"[!] Wildtyp-Referenz fehlt: {wt}")

    wt_ca, _ = lies_struktur(wt)
    if not wt_ca:
        raise SystemExit(f"[!] keine CA-Atome in der Referenz: {wt}")
    print(f"Referenz: {wt.name}, {len(wt_ca)} CA-Atome")

    dateien = sorted([p for p in ordner.iterdir()
                      if p.suffix.lower() in (".cif", ".pdb")
                      and p.resolve() != wt.resolve()])
    if not dateien:
        raise SystemExit(f"[!] keine .cif/.pdb im Ordner: {ordner}")
    gruppen = gruppiere(dateien, a.eine_gruppe)
    print(f"{len(dateien)} Strukturen in {len(gruppen)} Gruppe(n)\n")

    ziel = pathlib.Path(a.ausgabe) if a.ausgabe else ordner / "auswahl_dichte.tsv"
    kopf = ["sequenz", "n_replikate", "gewaehlt", "gewaehlt_plddt",
            "gewaehlt_rmsd_wt", "plddt_median", "rmsd_median",
            "anteil_dichteste", "n_haeufungen", "bandbreite",
            "bestes_plddt_rep", "regel_unterscheidet",
            "paar_rmsd_median", "paar_rmsd_min", "paar_rmsd_max"]

    anders, gesamt, alle_paare, sek = 0, 0, [], []
    with open(ziel, "w") as fh:
        fh.write("\t".join(kopf) + "\n")
        for name in sorted(gruppen):
            pfade = gruppen[name]
            cas, plddts, rmsds = [], [], []
            for p in pfade:
                ca, pl = lies_struktur(p)
                cas.append(ca)
                plddts.append(statistics.fmean(pl) if pl else float("nan"))
                rmsds.append(rmsd(ca, wt_ca))

            wahl = dichte_wahl([[plddts[i], rmsds[i]] for i in range(len(pfade))])
            i = wahl["index"]
            if i is None:
                # ohne RMSD entscheidet der pLDDT allein
                wahl = dichte_wahl([[p] for p in plddts])
                i = wahl["index"] if wahl["index"] is not None else 0

            gut = [k for k in range(len(plddts)) if plddts[k] == plddts[k]]
            best_pl = max(gut, key=lambda k: plddts[k]) if gut else 0
            unterschied = "ja" if best_pl != i else "nein"
            gesamt += 1
            anders += unterschied == "ja"

            paare = paarweise_rmsd(cas)
            alle_paare.extend(paare)

            fh.write("\t".join([
                name, str(len(pfade)), pfade[i].name,
                f"{plddts[i]:.4f}" if plddts[i] == plddts[i] else "",
                f"{rmsds[i]:.4f}" if rmsds[i] == rmsds[i] else "",
                f"{statistics.median([p for p in plddts if p == p]):.4f}" if gut else "",
                f"{statistics.median([r for r in rmsds if r == r]):.4f}"
                if any(r == r for r in rmsds) else "",
                str(wahl["anteil"]), str(wahl["n_haeufungen"]),
                str(wahl["bandbreite"]), pfade[best_pl].name, unterschied,
                f"{statistics.median(paare):.4f}" if paare else "",
                f"{min(paare):.4f}" if paare else "",
                f"{max(paare):.4f}" if paare else "",
            ]) + "\n")
            print(f"  {name}: {len(pfade)} Replikate, gewaehlt {pfade[i].name}, "
                  f"Anteil {wahl['anteil']}, Haeufungen {wahl['n_haeufungen']}, "
                  f"anders als hoechster pLDDT: {unterschied}")

    print(f"\n[ok] {ziel}")
    print(f"Dichteregel waehlt in {anders} von {gesamt} Faellen ein anderes "
          f"Replikat als 'hoechster pLDDT'.")
    if anders == 0 and gesamt > 0:
        print("     -> Bei diesen Daten aendert die aufwendige Regel nichts. "
              "Dann reicht der hoechste pLDDT.")
    if alle_paare:
        print(f"Paarweiser Ca-RMSD der Replikate: Median "
              f"{statistics.median(alle_paare):.4f} A, "
              f"von {min(alle_paare):.4f} bis {max(alle_paare):.4f} A "
              f"({len(alle_paare)} Paare)")
        if max(alle_paare) < 0.05:
            print("     -> Die Replikate sind praktisch identisch. Dann bringen "
                  "mehrere Replikate nichts, und der Seed wirkt nicht.")
    else:
        print("Keine Paare - zur Streuung sagt das nichts.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
