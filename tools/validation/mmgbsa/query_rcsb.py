"""Downloads from RCSB the entries of a UniProt with annotated affinity and describes them.

Usage: python3 query_rcsb.py P24941 cdk2.json
Writes a JSON with, per entry: resolution, non-polymeric ligands, metals,
annotated affinities (rcsb_binding_affinity, provenance BindingDB/PDBbind) and the
primary citation. It filters nothing: the selection script does that, so it can be audited.
"""
import json
import sys
import time
import urllib.request

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL = "https://data.rcsb.org/graphql"

METALS = {
    "LI", "NA", "K", "RB", "CS", "BE", "MG", "CA", "SR", "BA", "AL", "GA",
    "IN", "TL", "SN", "PB", "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI",
    "CU", "ZN", "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD",
    "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG", "LA", "CE", "PR",
    "ND", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU", "U",
}


def post(url, payload):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def search(uniprot):
    q = {
        "query": {
            "type": "group", "logical_operator": "and", "nodes": [
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": ("rcsb_polymer_entity_container_identifiers"
                                  ".reference_sequence_identifiers"
                                  ".database_accession"),
                    "operator": "exact_match", "value": uniprot}},
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": ("rcsb_polymer_entity_container_identifiers"
                                  ".reference_sequence_identifiers"
                                  ".database_name"),
                    "operator": "exact_match", "value": "UniProt"}},
                {"type": "terminal", "service": "text", "parameters": {
                    "attribute": "rcsb_binding_affinity.value",
                    "operator": "exists"}},
            ]},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 1000},
                            "results_verbosity": "compact"},
    }
    return post(SEARCH, q)["result_set"]


GQL = """
{
  entries(entry_ids: [%s]) {
    rcsb_id
    rcsb_entry_info {
      resolution_combined
      polymer_entity_count_protein
      deposited_polymer_entity_instance_count
      deposited_nonpolymer_entity_instance_count
      deposited_model_count
      selected_polymer_entity_types
    }
    rcsb_binding_affinity { comp_id type value unit provenance_code link }
    rcsb_primary_citation {
      pdbx_database_id_DOI pdbx_database_id_PubMed title journal_abbrev year
    }
    nonpolymer_entities {
      rcsb_nonpolymer_entity_container_identifiers { auth_asym_ids }
      nonpolymer_comp { chem_comp { id name formula formula_weight } }
    }
    polymer_entities {
      entity_poly { rcsb_sample_sequence_length }
      rcsb_polymer_entity { pdbx_description }
      rcsb_polymer_entity_container_identifiers { auth_asym_ids }
    }
  }
}
"""


def describe(ids):
    out = []
    for i in range(0, len(ids), 40):
        batch = ids[i:i + 40]
        arg = ", ".join('"%s"' % x for x in batch)
        d = post(GRAPHQL, {"query": GQL % arg})
        if "errors" in d:
            print("GraphQL error:", d["errors"][:1], file=sys.stderr)
        out.extend(d["data"]["entries"])
        time.sleep(0.3)
    return out


def main():
    uniprot, dest = sys.argv[1], sys.argv[2]
    ids = search(uniprot)
    print("entries with annotated affinity for %s: %d" % (uniprot, len(ids)))
    ent = describe(ids)
    for e in ent:
        hets = [n["nonpolymer_comp"]["chem_comp"]["id"]
                for n in (e.get("nonpolymer_entities") or [])]
        e["_hets"] = hets
        e["_metals"] = sorted(set(hets) & METALS)
    json.dump(ent, open(dest, "w"), indent=1)
    print("wrote %s (%d entries)" % (dest, len(ent)))


if __name__ == "__main__":
    main()
