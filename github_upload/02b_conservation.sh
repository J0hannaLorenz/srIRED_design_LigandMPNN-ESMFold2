#!/usr/bin/env bash
# Step 2b: conservation analysis - the evolutionary constraints.
# Separate from the distance analysis. Recomputing it would need BLAST+ and
# a database, but the finished alignment ships with this package, so the
# BLAST step is skipped automatically.
#
# Usage:  bash 02b_conservation.sh
#
# One-off preparation of the database (slow, needs a lot of disk space):
#   mkdir -p "$HOME/Documents/dbs" && cd "$HOME/Documents/dbs"
#   curl -O https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz
#   gunzip uniref50.fasta.gz
#   makeblastdb -in uniref50.fasta -title uniref50 -dbtype prot \
#               -out uniref50 -parse_seqids
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
mkdir -p "$PROJ/blast"

QUERY="$WORK_DIR/query.fasta"

# Pick the data source according to CONSERVATION_SOURCE in config.sh.
#   uniref50 = broad search against the UniRef50 database
#   srired   = familienspezifischer Pool (3000 Imin-Reduktasen aus
#              blast_report_srired.txt, per NCBI geladen)
case "${CONSERVATION_SOURCE:-uniref50}" in
    srired)
        DB="${SRIRED_DB:-$WORK_DIR/srired_pool/srired_db}"
        HITS="${SRIRED_HITS:-$WORK_DIR/srired_pool/blast_hits_srired.tsv}"
        echo "source: SrIRED pool (family specific)"
        ;;
    uniref50)
        DB="$BLAST_DB"
        HITS="$PROJ/blast/blast_hits.tsv"
        echo "source: UniRef50 (superfamily)"
        ;;
    *)
        echo "[!] CONSERVATION_SOURCE=\"$CONSERVATION_SOURCE\" unknown - allowed: uniref50, srired"
        exit 1
        ;;
esac
echo "database : $DB"
echo "hits     : $HITS"
echo

if [[ ! -f "$QUERY" ]]; then
    echo "[!] $QUERY is missing - run 01_prepare_and_map.sh first."
    exit 1
fi

# Note: the alignment columns qseq and sseq have to be included.
# This lets the conservation be counted query-anchored, without a separate
# alignment program.
OUTFMT="6 qseqid sseqid pident length qstart qend sstart send evalue bitscore qseq sseq"

# If a finished multiple alignment is present, BLAST is not needed.
if [[ -n "${CONSERVATION_MSA:-}" && -f "${CONSERVATION_MSA}" ]]; then
    echo "multiple alignment present - the BLAST step is skipped:"
    echo "  $CONSERVATION_MSA"
elif [[ -f "$HITS" ]]; then
    echo "BLAST result already exists: $HITS ($(wc -l < "$HITS") lines)"
    echo "(delete it to search again)"
else
    if ! command -v blastp >/dev/null 2>&1; then
        echo "[!] blastp is not in PATH."
        echo "    add it to PATH, for example:"
        echo "    echo 'export PATH=\$PATH:\$HOME/Documents/ncbi-blast-2.15.0+/bin' >> ~/.zshrc && source ~/.zshrc"
        exit 1
    fi
    echo "=== blastp gegen $DB ==="
    blastp -query "$QUERY" \
           -db "$DB" \
           -out "$HITS" \
           -evalue 1e-4 \
           -max_target_seqs 2000 \
           -num_threads 4 \
           -outfmt "$OUTFMT"
    echo "ok: $HITS ($(wc -l < "$HITS") HSPs)"
fi

echo
echo "=== evaluating the conservation ==="
# When CONSERVATION_MSA is set, a finished multiple alignment is evaluated
# instead of counting the query-anchored BLAST HSPs.
if [[ -n "${CONSERVATION_MSA:-}" && -f "${CONSERVATION_MSA}" ]]; then
    SRC_ARGS=(--msa "$CONSERVATION_MSA")
    echo "conservation source: multiple alignment"
    echo "  $CONSERVATION_MSA"
else
    SRC_ARGS=(--blast-tsv "$HITS")
    echo "conservation source: BLAST HSPs from $HITS"
fi
echo

python3 "$PROJ/scripts/conservation_analysis.py" \
    "${SRC_ARGS[@]}" \
    --query-fasta "$QUERY" \
    --mapping "$WORK_DIR/mapping.csv" \
    --chains "$CHAINS" \
    --min-identity 0.30 \
    --max-identity 0.95 \
    --conservation-threshold "$CONSERVATION_THRESHOLD" \
    --freq-wt-threshold "$FREQ_WT_THRESHOLD" \
    --out-dir "$WORK_DIR" \
    | tee "$WORK_DIR/conservation_report.txt"

echo
echo "Result: $WORK_DIR/conservation.csv"
echo "To fix conserved positions as well:"
echo "  in config.sh FIX_CONSERVED=\"yes\" setzen, dann 03_constraints.sh"
