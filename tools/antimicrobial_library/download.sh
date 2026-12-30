#!/bin/bash
# Downloads the Antimicrobial Compounds Database (Malloci et al., Molecules 2015,
# doi 10.3390/molecules200813997, CC BY 4.0) to import it into molechestra's
# parameter library.
#
# Three files are downloaded for each compound:
#   <c>_mk_hf.prep  RESP HF/6-31G(d) charges with a Merz-Kollman grid
#   <c>.frcmod      missing parameters (GAFF1, from their parmchk2)
#   <c>.sdf         optimised geometry, with bond orders
#
# Usage:  bash download.sh [TARGET_DIR]      (default: ./original)
#
# BEWARE of the certificate: the server does NOT send the intermediate, so wget
# fails with "unable to verify the first certificate". Verification is not
# skipped: the intermediate is downloaded from its own AIA, checked against
# the system CAs and a bundle is built. If the intermediate did not validate,
# the script stops.
set -u
DEST=${1:-$(dirname "$0")/original}
mkdir -p "$DEST"
cd "$DEST" || exit 1

BASE=https://www.dsf.unica.it/translocation/db
AIA=http://crt.harica.gr/HARICA-GEANT-TLS-R1.cer
CA_SYSTEM=${CA_SYSTEM:-${CA_SISTEMA:-/etc/ssl/certs/ca-certificates.crt}}   # CA_SISTEMA: old name

echo "[download] certificate chain"
wget -q -O inter.cer "$AIA" || { echo "could not download the intermediate"; exit 1; }
openssl x509 -inform DER -in inter.cer -out inter.pem 2>/dev/null \
    || cp inter.cer inter.pem
if ! openssl verify -CAfile "$CA_SYSTEM" inter.pem; then
    echo "[download] the intermediate does NOT verify against the system CAs: stopping."
    exit 1
fi
cat inter.pem "$CA_SYSTEM" > bundle.pem
W="wget -q --ca-certificate=bundle.pem"

echo "[download] index"
$W -O db.html "$BASE/db.html" || { echo "could not download the index"; exit 1; }
grep -oiE 'href="[a-z0-9_]+\.html"' db.html \
    | sed 's/href=//;s/"//g;s/\.html//' \
    | grep -vE '^(index|left|right|db|center1|protocol|disclaimer|popup)$' \
    | sort -u > compuestos.txt
echo "[download] compounds in the index: $(wc -l < compuestos.txt)"

ok=0; incomplete=""
while read -r c; do
    missing=0
    for suf in _mk_hf.prep .frcmod .sdf; do
        $W -O "$c$suf" "$BASE/dat/$c$suf" 2>/dev/null
        [ -s "$c$suf" ] || { rm -f "$c$suf"; missing=1; }
    done
    if [ "$missing" = 0 ]; then
        ok=$((ok+1))
    else
        # without the complete set it is useless: nothing is left half done
        rm -f "$c"_mk_hf.prep "$c".frcmod "$c".sdf
        incomplete="$incomplete $c"
    fi
done < compuestos.txt

rm -f inter.cer inter.pem bundle.pem db.html
echo "[download] with the complete set: $ok"
[ -n "$incomplete" ] && echo "[download] incomplete (discarded):$incomplete"
echo "[download] FINISHED rc=0 -> $DEST"
