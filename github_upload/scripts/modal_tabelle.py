#!/usr/bin/env python3
"""Macht aus modal_scores.json zwei lesbare Tabellen.

Aufruf, aus dem Ordner 5ocm_workflow:

    python3 scripts/modal_tabelle.py modal_scores.json

Schreibt daneben:
    <name>_replikate.tsv   eine Zeile je Replikat
    <name>_je_sequenz.tsv  eine Zeile je Sequenz, mit Spanne und Median

Braucht kein Modal und kein Netz - reine Rechnung auf der Datei, die der
Faltungslauf zurueckgibt.
"""
import json
import pathlib
import statistics
import sys


def zahl(x):
    return "" if x is None else f"{x:.4f}"


def main(pfad):
    p = pathlib.Path(pfad)
    rows = json.loads(p.read_text())
    if not rows:
        raise SystemExit(f"[!] {p} ist leer - der Lauf hat keine Werte geliefert")

    spalten = ["sequence_id", "replicate", "seed", "plddt_mean", "ptm", "iptm", "file"]
    ziel = p.with_name(p.stem + "_replikate.tsv")
    with open(ziel, "w") as fh:
        fh.write("\t".join(spalten) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(k, "")) for k in spalten) + "\n")
    print(f"[ok] {ziel}  ({len(rows)} Replikate)")

    je_seq = {}
    for r in rows:
        je_seq.setdefault(r["sequence_id"], []).append(r)

    ziel2 = p.with_name(p.stem + "_je_sequenz.tsv")
    with open(ziel2, "w") as fh:
        fh.write("sequenz\tn_replikate\tplddt_median\tplddt_min\tplddt_max"
                 "\tplddt_spanne\tptm_median\tiptm_median\n")
        for name in sorted(je_seq):
            rs = je_seq[name]
            pl = [r["plddt_mean"] for r in rs if r.get("plddt_mean") is not None]
            pt = [r["ptm"] for r in rs if r.get("ptm") is not None]
            ip = [r["iptm"] for r in rs if r.get("iptm") is not None]
            fh.write("\t".join([
                name, str(len(rs)),
                zahl(statistics.median(pl)) if pl else "",
                zahl(min(pl)) if pl else "",
                zahl(max(pl)) if pl else "",
                zahl(max(pl) - min(pl)) if pl else "",
                zahl(statistics.median(pt)) if pt else "",
                zahl(statistics.median(ip)) if ip else "",
            ]) + "\n")
    print(f"[ok] {ziel2}  ({len(je_seq)} Sequenzen)")

    alle = [r["plddt_mean"] for r in rows if r.get("plddt_mean") is not None]
    if alle:
        print(f"\npLDDT ueber alles: Median {statistics.median(alle):.4f}, "
              f"von {min(alle):.4f} bis {max(alle):.4f}")
    spannen = []
    for rs in je_seq.values():
        pl = [r["plddt_mean"] for r in rs if r.get("plddt_mean") is not None]
        if len(pl) > 1:
            spannen.append(max(pl) - min(pl))
    if spannen:
        print(f"Streuung der Replikate je Sequenz (pLDDT-Spanne): "
              f"Median {statistics.median(spannen):.4f}, "
              f"groesste {max(spannen):.4f}")
    else:
        print("Nur ein Replikat je Sequenz - zur Streuung sagt das nichts.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
