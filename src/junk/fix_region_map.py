# ─────────────────────────────────────────────────────────────────────────────
# PATCH: fix all four causes of "Other" in subclass region assignment
#
# Run this cell BEFORE calling build_subclass_summary_table().
# It monkey-patches the module in-place, so no need to reload.
# ─────────────────────────────────────────────────────────────────────────────
import subclass_summary_table as _sst

# ══════════════════════════════════════════════════════════════════════════════
# FIX 1 — Missing / incorrect map entries
#
# Problems:
#   • "L5", "L6", "L6b", "L2", "L4" — pure layer names (no slash) weren't in map
#   • "MH", "LH", "NLOT", "ARH" — nuclei missing entirely
#   • "CM", "IAD", "CL", "PCN", "SPA", "SPF", "POL", "PIL", "PoT" — thalamic nuclei
#   • "STN", "PSTN" — subthalamic
#   • "RE", "Xi" — thalamic reuniens
#   • "EPd" — endopiriform (cortex)
#   • "PPP", "RSP", "ACA", "PIR" — cortical areas in region token
#   • "ABC", "CHOR" — non-neuronal (will be filtered by neuronal_only, but map cleanly anyway)
# ══════════════════════════════════════════════════════════════════════════════

_sst.ABCA_REGION_MAP.update({

    # ── Cortical layers (no slash) ───────────────────────────────────────
    "L2":  "Cortex",   "L3":  "Cortex",   "L4":  "Cortex",
    "L5":  "Cortex",   "L6":  "Cortex",   "L6b": "Cortex",
    "EPd": "Cortex",   # endopiriform area (deep)

    # ── Cortical areas used as region tokens ────────────────────────────
    "RSP": "Cortex",   # retrosplenial cortex
    "ACA": "Cortex",   # anterior cingulate
    "PPP": "Cortex",   # parahippocampal (peripheral to HPF, often grouped w/ cortex)
    "PIR": "Cortex",   # piriform cortex
    "ENT": "Cortex",   # entorhinal cortex
    "TPE": "Cortex",   # temporal association
    "APr": "Cortex",   # area prostriata

    # ── Habenula (epithalamus) ───────────────────────────────────────────
    "MH":  "Thalamus",   # medial habenula
    "LH":  "Thalamus",   # lateral habenula  (LHA = lateral hypothalamus, different)

    # ── Arcuate / periventricular hypothalamus ───────────────────────────
    "ARH": "Hypothalamus",   "PVp": "Hypothalamus",

    # ── Subthalamic / prethalamus ────────────────────────────────────────
    "STN":  "Thalamus",   "PSTN": "Thalamus",

    # ── Additional thalamic nuclei ───────────────────────────────────────
    "RE":  "Thalamus",   "Xi":  "Thalamus",   # reuniens, xiphoid
    "CM":  "Thalamus",   "IAD": "Thalamus",   # centromedian, interanterodorsal
    "CL":  "Thalamus",   "PCN": "Thalamus",   # central-lateral, paracentral
    "SPA": "Thalamus",   "SPF": "Thalamus",   # subparafascicular area/nucleus
    "SPFm":"Thalamus",   "SPFp":"Thalamus",
    "POL": "Thalamus",   "PIL": "Thalamus",   # posterior limitans
    "PoT": "Thalamus",   # posterior triangular

    # ── Olfactory / cortical amygdala ────────────────────────────────────
    "NLOT": "Cortex",   # nucleus of lateral olfactory tract (allocated to CTX in ABCA)

    # ── Non-neuronal (filtered by neuronal_only=True, but map for completeness) ──
    "ABC":  "Non-neuronal",   # arachnoid border cells
    "CHOR": "Non-neuronal",   # choroid plexus
})


# ══════════════════════════════════════════════════════════════════════════════
# FIX 2 — Slash handling in token-2
#
# "L2/3", "L4/5", "L5/6", "L6b/CT" contain "/" — the original code split
# compound tokens only on "-", not "/".  Fix: also split on "/".
# ══════════════════════════════════════════════════════════════════════════════

def _extract_region_fixed(subclass_name: str,
                          region_map=None) -> str:
    if region_map is None:
        region_map = _sst.ABCA_REGION_MAP

    parts = str(subclass_name).strip().split()
    if len(parts) < 2:
        return "Unknown"

    # Token 1: "L2/3", "L6b/CT", "PAG-MRN", "SPA-SPFm-SPFp-POL-PIL-PoT"
    import re
    # Split on both "-" and "/"
    region_codes = re.split(r"[-/]", parts[1])

    for code in region_codes:
        if code in region_map:
            return region_map[code]
        # Prefix-match fallback (e.g. "HYa" → "HY", "ENTl" → "ENT")
        for key in sorted(region_map.keys(), key=len, reverse=True):
            if code.startswith(key) and len(key) >= 2:
                return region_map[key]

    # FIX 3 — Fallback: scan ALL tokens for a region code
    # Handles cases where the region appears later in the name
    # (e.g. "050 Lamp5 Lhx6 Gaba" has no region prefix at all →
    #  scan remaining tokens; still won't find one → handled by FIX 4)
    for tok in parts[2:]:
        codes = re.split(r"[-/]", tok)
        for code in codes:
            if code in region_map:
                return region_map[code]
            for key in sorted(region_map.keys(), key=len, reverse=True):
                if code.startswith(key) and len(key) >= 2:
                    return region_map[key]

    return "Other"

# Swap in the fixed function
_sst._extract_region = _extract_region_fixed


# ══════════════════════════════════════════════════════════════════════════════
# FIX 3 — Interneuron subclasses with no region prefix
#
# "049 Lamp5 Gaba", "053 Sst Gaba", "046 Vip Gaba", "052 Pvalb Gaba"
# use the marker gene as token-2 with no geographic prefix.
# These are pan-cortical CGE/MGE interneurons in ABCA; assign "Cortex".
#
# Listed here explicitly so it's easy to override if your data differs.
# ══════════════════════════════════════════════════════════════════════════════

INTERNEURON_MARKER_REGION = {
    # CGE-derived
    "Lamp5": "Cortex",
    "Vip":   "Cortex",
    # MGE-derived
    "Sst":   "Cortex",
    "Pvalb": "Cortex",
    # Extended
    "Ndnf":  "Cortex",
    "Meis2": "Striatum",   # striatal interneurons
    "Pthlh": "Cortex",
}


def _extract_region_with_interneurons(subclass_name: str,
                                      region_map=None) -> str:
    """
    Full extraction logic:
      1. slash/dash split on token-2  (FIX 2)
      2. prefix-match fallback
      3. scan all tokens              (FIX 3 - general)
      4. interneuron-marker lookup    (FIX 3 - specific)
    """
    if region_map is None:
        region_map = _sst.ABCA_REGION_MAP

    # Step 1-3: geographical extraction (already covers slash)
    result = _extract_region_fixed(subclass_name, region_map)
    if result != "Other":
        return result

    # Step 4: check if token-2 is a known interneuron marker
    parts = str(subclass_name).strip().split()
    if len(parts) >= 2:
        marker = parts[1]
        if marker in INTERNEURON_MARKER_REGION:
            return INTERNEURON_MARKER_REGION[marker]

    return "Other"

# Final swap
_sst._extract_region = _extract_region_with_interneurons


# ══════════════════════════════════════════════════════════════════════════════
# FIX 4 — Non-neuronal "NN" subclasses leaking through _is_neuronal()
#
# "329 ABC NN" and "325 CHOR NN" end with "NN" (= Non-Neuronal in ABCA).
# The original GLIAL_KEYWORDS didn't include "NN", so they weren't filtered.
# ══════════════════════════════════════════════════════════════════════════════

_sst.GLIAL_KEYWORDS = _sst.GLIAL_KEYWORDS + ("NN",)
