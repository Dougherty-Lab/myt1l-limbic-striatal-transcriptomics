"""
# Authors: Travis Law (original), Emma Jones (edit)
# Date: 08/28/2025
# Objective: pre-processing scRNA data without ribosomal filtering
"""

import argparse
import collections
import datetime
import math
import os
import subprocess
import sys
import warnings

import matplotlib.pyplot as plt
import numpy
import pandas
import pylab
import scanpy
import scipy
import scipy.io as io
import scipy.optimize as sopt
import scipy.stats as stats
import scrublet
import seaborn
from scipy.optimize import OptimizeWarning

warnings.filterwarnings("ignore", message=".*The 'nopython' keyword.*")
warnings.filterwarnings("ignore", message=".*divide by zero encountered.*")
warnings.filterwarnings("ignore", message=".*invalid value encontered.*")

def printStatus(message, out=sys.stdout):
    out.write(
        "[{:0>4d}.{:0>2d}.{:0>2d}-{:0>2d}:{:0>2d}:{:0>2d}] ".format(
            *datetime.datetime.now().timetuple()[:7]
        )
        + message
        + "\n"
    )
    if out == sys.stdout:
        out.flush()
    return True

def getInputs():
    parser = argparse.ArgumentParser(
        description="Process CellRanger Outputs",
        epilog="Preprocessing for scRNA-seq data",
        add_help=True,
        allow_abbrev=True,
    )
    parser.add_argument(
        "-input",
        metavar="Input",
        help="The filtered_feature_bc_matrix.h5 from CellRanger",
        required=True,
        type=str,
        dest="input",
    )
    parser.add_argument(
        "-output",
        metavar="Output",
        help="Output Path",
        default="",
        type=str,
        dest="output",
    )
    parser.add_argument(
        "-mitocarta",
        metavar="MitoCarta",
        help="Path to MitoCarta Gene List",
        default="",
        type=str,
        dest="mitocarta",
    )
    parser.add_argument(
        "-min_genes",
        metavar="Min_Genes",
        help="Minimum Genes",
        default=500,
        type=int,
        dest="mingene",
    )
    parser.add_argument(
        "-min_fraction",
        metavar="Min_Fraction",
        help="Minimum Fraction of Cells",
        default=0.001,
        type=float,
        dest="minfraction",
    )
    parser.add_argument(
        "--mtx", action="store_true", help="Generate MTX output", dest="mtx"
    )
    parser.add_argument(
        "--force-mt",
        metavar="Force Mito",
        help="Forced Mito Threshold",
        default=-1.0,
        type=float,
        dest="forceMT",
    )
    args = parser.parse_args()
    printStatus(message="Collect CLI Inputs")

    if not os.path.exists(args.input):
        printStatus(message=f"[ERROR] {args.input} must exist")
        exit()
    if not os.access(args.input, os.R_OK):
        printStatus(message=f"[ERROR] {args.input} must be readable")
        exit()

    args.input = os.path.abspath(args.input)
    if args.output == "":
        args.output = "{}.preprocessed.h5ad".format(
            args.input[: args.input.rfind(".h5")]
        )
    args.output = os.path.abspath(args.output)
    if not args.output.endswith(".h5ad"):
        args.output = f"{args.output}.h5ad"

    for flag, value in vars(args).items():
        printStatus(message=f"{flag}: {value}")
    return args


def loadAnnData(path, mitocarta=""):
    """
    Load in CellRanger filtered h5 file, filtering it to have 500 genes or more per cell
    and every gene in at least 0.1% of all cells.
    """
    printStatus(message=f"Loading: {path}")
    adata = scanpy.read_10x_h5(filename=path)

    # Robust gene name handling
    if "gene_symbols" in adata.var.columns:
        adata.var.rename(columns={"gene_symbols": "gene_name"}, inplace=True)
    elif "feature_name" in adata.var.columns:
        adata.var.rename(columns={"feature_name": "gene_name"}, inplace=True)
    elif "gene_name" not in adata.var.columns:
        # Fallback: use var_names as gene_name
        adata.var["gene_name"] = adata.var_names

    if "gene_ids" not in adata.var.columns:
        adata.var["gene_id"] = adata.var_names

    # Lowercase gene names for consistency
    adata.var["gene_name"] = adata.var["gene_name"].astype(str).str.lower()

    # Annotate mitochondria
    if mitocarta == "":
        printStatus(message='Annotate mitochondria by "mt-*"')
        adata.var["mt"] = adata.var["gene_name"].str.startswith("mt-")
    else:
        printStatus(message="Annotate Mitochondria by MitoCarta")
        mitocarta = set(open(mitocarta, "r").read().split("\n"))
        adata.var["mt"] = adata.var["gene_name"].isin(mitocarta)

    scanpy.pp.calculate_qc_metrics(
        adata,
        qc_vars=["mt"],
        percent_top=None,
        inplace=True,
        log1p=False,
    )
    printStatus(
        f"AnnData loaded with {adata.n_obs} cells and {adata.n_vars} genes"
    )
    return adata


def filterAnnData(adata, min_genes=500, min_fraction=0.001, forceMT=-1):
    """
    Filtering of an AnnData object by the following traits
        Minimum Genes per cell to be retained
        Minimum of at least 0.1% of cells with expression for each gene
    """

    def determineLeidenResolution(adata):
        for resolution in numpy.arange(start=10.0, stop=0.99, step=-0.05):
            scanpy.tl.leiden(adata, resolution=resolution)
            if (
                numpy.array(
                    [
                        adata.obs[adata.obs["leiden"] == leiden].shape[0]
                        for leiden in adata.obs["leiden"].unique()
                    ]
                ).mean()
                > int(math.sqrt(adata.obs.shape[0]))
            ):
                break
        printStatus(message="Dynamic Filtering with Resolution {:0.02f} to give {} mean".format(resolution, int(math.sqrt(adata.obs.shape[0]))))
        return adata

    # Filter by Minimum Genes and Cells
    cells = adata.obs.shape[0]
    min_cells = int(adata.obs.shape[0] * min_fraction)
    scanpy.pp.filter_cells(adata, min_genes=min_genes, inplace=True)
    scanpy.pp.filter_genes(adata, min_cells=min_cells, inplace=True)
    scanpy.pp.filter_cells(adata, min_genes=min_genes, inplace=True)
    scanpy.pp.filter_genes(adata, min_cells=min_cells, inplace=True)
    printStatus(
        message="Filter by {} minimum genes and {} minimum cells, removing {} cells".format(
            min_genes, min_cells, cells - adata.obs.shape[0]
        )
    )
    # Filter by %mt per leiden cluster (2 SD above mean)
    cells = adata.obs.shape[0]
    printStatus(message="Generate Clusters for Dynamic Filtering")
    data = adata.copy()
    keep = dict()
    scanpy.pp.normalize_total(data, target_sum=1e4)
    scanpy.pp.log1p(data)
    scanpy.pp.highly_variable_genes(data, n_top_genes=2000, inplace=True)
    data = data[:, data.var.highly_variable].copy()
    scanpy.pp.scale(data, max_value=10)
    scanpy.pp.neighbors(data, n_neighbors=15, n_pcs=50, use_rep="X")
    data = determineLeidenResolution(data)
    printStatus(message="Filter all clusters on Mito % reads")
    for i in data.obs["leiden"].unique():
        cell_percent = data.obs.loc[data.obs["leiden"] == i][
            ["pct_counts_mt"]
        ]
        m = numpy.mean(cell_percent["pct_counts_mt"])
        std_m = numpy.std(cell_percent["pct_counts_mt"])
        threshold_m = m + 2 * std_m
        priorCount = len(keep)
        for cell in cell_percent.itertuples():
            keep[cell.Index] = (
                cell.pct_counts_mt < threshold_m
            )
        printStatus(message="Thresholds for cluster {}: {:0.02f} mito".format(
            i,
            threshold_m,
        ))
    adata = adata[list(map(lambda x: keep[x], adata.obs.index)), :].copy()
    printStatus(
        message="{} cells removed by dynamic thresholds".format(
            cells - adata.obs.shape[0]
        )
    )
    if forceMT != -1:
        priorCount = adata.obs.shape[0]
        adata = adata[adata.obs["pct_counts_mt"] <= forceMT].copy()
        printStatus(message="Forcing Mito Threshold of {} removing {} cells".format(forceMT, priorCount - adata.obs.shape[0]))

    printStatus(message="Update calculated QC Metrics")
    adata.obs.drop(
        [
            "n_genes",
            "n_genes_by_counts",
            "total_counts",
            "total_counts_mt",
            "pct_counts_mt",
        ],
        axis=1,
        inplace=True,
    )
    adata.var.drop(
        [
            "n_cells",
            "n_cells_by_counts",
            "mean_counts",
            "pct_dropout_by_counts",
            "total_counts",
        ],
        axis=1,
        inplace=True,
    )
    scanpy.pp.filter_cells(adata, min_genes=min_genes, inplace=True)
    scanpy.pp.filter_genes(
        adata, min_cells=int(adata.obs.shape[0] * min_fraction), inplace=True
    )
    scanpy.pp.filter_cells(adata, min_genes=min_genes, inplace=True)
    scanpy.pp.filter_genes(
        adata, min_cells=int(adata.obs.shape[0] * min_fraction), inplace=True
    )
    scanpy.pp.calculate_qc_metrics(
        adata,
        expr_type="counts",
        var_type="genes",
        qc_vars=["mt"],
        percent_top=None,
        use_raw=False,
        inplace=True,
        log1p=False,
    )
    printStatus(
        "Filtering Complete with {} cells and {} genes surviving".format(
            adata.obs.shape[0], adata.var.shape[0]
        )
    )
    return adata

class HiddenPrints:
    """
    From Alexander Chzhen on StackOverflow
    """

    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, "w")

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout

def saveProcessedData(adata, path, mtx=True, raw=False):
    printStatus(message="Save to {}".format(path))
    adata.write_h5ad(path, compression="gzip")
    if mtx:
        mtx = "{}".format(path[: path.rfind("/")])
        printStatus(message="Writing Sparse Matrix to {}".format(mtx))
        subprocess.run("mkdir -p {}".format(mtx), shell=True)
        adata.obs.to_csv(
            "{}/barcodes.tsv".format(mtx), sep="\t", header=True, index=True
        )
        adata.var.to_csv(
            "{}/features.tsv".format(mtx), sep="\t", header=True, index=True
        )
        if raw:
            io.mmwrite("{}/matrix.raw.mtx".format(mtx), adata.layers["raw"].transpose())
            io.mmwrite(
                "{}/matrix.cleaned.mtx".format(mtx), adata.layers["cleaned"].transpose()
            )
        else:
            io.mmwrite("{}/matrix.mtx".format(mtx), adata.X.transpose())
        subprocess.run("gzip {}/*mtx".format(mtx), shell=True)
    printStatus(message="Saving Complete")
    return True


def main():
    args = getInputs()
    adata = loadAnnData(path=args.input, mitocarta=args.mitocarta)
    adata = filterAnnData(
        adata,
        min_genes=args.mingene,
        min_fraction=args.minfraction,
        forceMT=args.forceMT,
    )
    adata.var["ensembl_id"] = adata.var["gene_ids"]
    adata.var["gene_name"] = adata.var.index
    adata.var["gene_symbol"] = adata.var["gene_name"]
    adata.var_names_make_unique()
    adata.var.index = adata.var["ensembl_id"]
    saveProcessedData(adata=adata, path=args.output, mtx=args.mtx, raw=False)
    return True


if __name__ == "__main__":
    main()
    printStatus(message="Complete")
