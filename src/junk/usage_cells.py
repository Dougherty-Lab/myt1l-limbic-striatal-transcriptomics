# ─────────────────────────────────────────────────────────────────────────────
# CELL 1 — Load the summary-table builder
# (paste subclass_summary_table.py into your notebook dir, or copy these
#  imports directly)
# ─────────────────────────────────────────────────────────────────────────────

import sys
sys.path.insert(0, ".")          # so Python finds the .py file in notebook dir

from subclass_summary_table import (
    build_subclass_summary_table,
    style_summary_table,
    ABCA_REGION_MAP,              # import to extend if needed
)

# ─────────────────────────────────────────────────────────────────────────────
# CELL 2 — Load inputs
#
# Assumes these are already in your namespace from earlier notebook cells:
#   adata       — full AnnData (obs has subclass_name)
#   de_all      — pseudobulk DE DataFrame
#
# If not already loaded, uncomment:
# ─────────────────────────────────────────────────────────────────────────────

# de_all = pd.read_csv("results/de_all.csv")   # if not already in memory

# Load the TF Wilcoxon screen (written by screen_tf_activity)
tf_de_screen = pd.read_csv("results/celloracle_results/tf_de_screen.csv")
print(f"TF screen: {tf_de_screen.shape}  cols: {tf_de_screen.columns.tolist()}")

# ── Optional: pathway results ────────────────────────────────────────────────
# If you have gprofiler results stored as a dict {cell_type: df}:
#   pathway_results = gprofiler_results   # already in memory
#
# If you have them as a flat CSV with columns [cell_type, direction, name, p_value, source]:
#   pathway_results = pd.read_csv("results/pathway_results.csv")
#
# Skip pathways for now if not yet run:
pathway_results = None    # <─ swap in your results when ready

# ─────────────────────────────────────────────────────────────────────────────
# CELL 3 — Build the table
# ─────────────────────────────────────────────────────────────────────────────

summary = build_subclass_summary_table(
    adata           = adata,
    de_all          = de_all,
    tf_de_screen    = tf_de_screen,
    pathway_results = pathway_results,
    # region_col    = "brain_region",   # ← uncomment if adata.obs has a region col
    fdr_cutoff      = 0.05,
    lfc_cutoff      = 0.25,
    tf_fdr_cutoff   = 0.05,
    top_n_pathways  = 3,
    top_n_tfs       = 5,
    neuronal_only   = True,
)

# ─────────────────────────────────────────────────────────────────────────────
# CELL 4 — Inspect & export
# ─────────────────────────────────────────────────────────────────────────────

# Styled preview in Jupyter
display(style_summary_table(summary))

# Check any subclasses that didn't get a region (→ "Other")
no_region = summary[summary["region"] == "Other"][["subclass", "region"]]
if not no_region.empty:
    print("\nSubclasses mapped to 'Other' — add their abbreviations to ABCA_REGION_MAP:")
    print(no_region.to_string(index=False))

# ── Add entries to ABCA_REGION_MAP for any "Other" rows, for example: ───────
#   ABCA_REGION_MAP["SFO"] = "Hypothalamus"
#   ABCA_REGION_MAP["NDB"] = "Striatum"
# Then re-run Cell 3.

# Save
summary.to_csv("results/celloracle_results/subclass_summary_table.csv", index=False)
print("\nSaved → results/celloracle_results/subclass_summary_table.csv")

# ── Quick region-level overview ───────────────────────────────────────────────
region_overview = (
    summary.groupby("region")
    .agg(
        n_subclasses   = ("subclass",     "count"),
        total_DEGs     = ("nDEGs_total",  "sum"),
        mean_DEGs      = ("nDEGs_total",  "mean"),
        max_DEGs       = ("nDEGs_total",  "max"),
        # TF coverage: fraction of subclasses with ≥1 significant TF hit
        frac_with_TFs  = ("TF_DEGs", lambda x: (x != "—").mean()),
    )
    .round(2)
    .sort_values("total_DEGs", ascending=False)
)
print("\nRegion-level overview:")
display(region_overview)

# ─────────────────────────────────────────────────────────────────────────────
# CELL 5 — Add pathway results later (swap None → your dict/df above and rerun)
# ─────────────────────────────────────────────────────────────────────────────
# Example: if gprofiler_results is a dict {cell_type: {"up": df, "down": df}}
# you need to flatten it first:
#
# flat_rows = []
# for ct, dirs in gprofiler_results.items():
#     for direction, df in dirs.items():
#         df = df.copy()
#         df["cell_type"]  = ct
#         df["direction"]  = direction
#         flat_rows.append(df)
# pathway_df = pd.concat(flat_rows, ignore_index=True)
#
# Then pass pathway_results=pathway_df to build_subclass_summary_table.
