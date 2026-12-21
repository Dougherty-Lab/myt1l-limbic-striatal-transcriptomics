"""
# Author: Travis Law, Mati Nemera
# Date: 04/29/2025
# Objective: Pre-Processing MERSCOPE and Xenium Cell Level Data
"""

#DATA_PATH = "../../data"
#REF_PATH = "../../ref"
MIN_TRANSCRIPTS = 100
XENIUM_MIN_AREA = 20

import datetime
import json
import os
import subprocess
import sys

import anndata
import numpy
import pandas
import scanpy
import scipy
import shapely
from pathlib import Path

import argparse

# 1. Initialize the parser
parser = argparse.ArgumentParser()

# 2. Tell Python to expect a directory argument
parser.add_argument("path_argument", type=str, help="Path to the data directory")

# 3. Parse the arguments from the terminal command
args = parser.parse_args()

# 4. Assign the argument directly to your existing variable
DATA_PATH = args.path_argument




def printStatus(message, out=sys.stdout):
    """Prints Status Message during CLI script execution

    Parameters
    ----------
    message: list
        A list of 2 long tuples containing gene names
    out: file object, default=sys.stdout
        Default is standard out, but any file for logging

    Returns
    ----------
    bool
        Boolean True on succesfsul call
    """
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


def getSamples():
    printStatus(message="Collect Sample IDs")
    xenium = [x for x in os.scandir("{}".format(DATA_PATH))]
    printStatus(message="Found {} Xenium Samples".format(len(xenium)))
    return xenium

def load_polygon(roi_base, geojson_scale=0.2125):
    '''
    Function to subset anndata object for region contained in roi file
    roi_base: path to roi.geojson or roi.csv minus the file extension
    geojson_scale: scaling factor to get geojson to match coordinate system of cells
    '''
    roi_base = Path(roi_base)

    geojson_path = roi_base.with_suffix(".geojson")
    csv_path = roi_base.with_suffix(".csv")

    if geojson_path.exists():
        with open(geojson_path) as f:
            geojson = json.load(f)

        coords = (
            geojson["features"][0]["geometry"]["coordinates"][0]
        )

        # Scale GeoJSON coordinates to match AnnData coordinates
        coords = numpy.array(coords) * geojson_scale

        polygon = shapely.geometry.Polygon(coords)

    elif csv_path.exists():
        df = pandas.read_csv(csv_path, comment="#")

        # CSV coordinates are already in the correct coordinate system
        polygon = shapely.geometry.Polygon(zip(df["X"], df["Y"]))

    else:
        raise FileNotFoundError("No ROI file found.")

    if not polygon.is_valid:
        polygon = polygon.buffer(0)

    return polygon

def subset_anndata_by_polygon(adata, polygon):
    '''
    Function to subset anndata object by roi polygon
    '''
    points = shapely.points(
        adata.obs["x_centroid"].to_numpy(),
        adata.obs["y_centroid"].to_numpy(),
    )

    mask = shapely.contains(polygon, points)
    return adata[mask].copy()

def loadXENIUM(direntry):
    printStatus(message="Load Xenium Sample: {}".format(direntry.name))
    # Define data files
    metadata = "{}/data/cells.csv.gz".format(direntry.path)
    if not os.path.isfile(metadata):
        printStatus(message="[ERROR] {} not found".format(metadata))
        exit()
    mtx = "{}/data/cell_feature_matrix/matrix.mtx.gz".format(direntry.path)
    if not os.path.isfile(mtx):
        printStatus(message="[ERROR] {} not found".format(mtx))
        exit()
    features = "{}/data/cell_feature_matrix/features.tsv.gz".format(direntry.path)
    if not os.path.isfile(features):
        printStatus(message="[ERROR] {} not found".format(features))
        exit()
    barcodes = "{}/data/cell_feature_matrix/barcodes.tsv.gz".format(direntry.path)
    if not os.path.isfile(barcodes):
        printStatus(message="[ERROR] {} not found".format(barcodes))
        exit()
    roi = load_polygon("{}/data/roi".format(direntry.path))
    name = direntry.name
    # Assembly AnnData
    cells = pandas.read_csv(metadata, sep=",", header=0, index_col=0)
    cells.index = [str(x) for x in cells.index]
    barcodes = pandas.read_csv(barcodes, sep="\t", header=None, index_col=0)
    if cells.shape[0] != barcodes.shape[0]:
        printStatus(message="[ERROR] Mismatch between metadata and mtx")
        exit()
    adata = scanpy.read_mtx(mtx)
    adata = adata.transpose()
    adata.obs = cells.copy()
    features = pandas.read_csv(features, sep="\t", header=None, index_col=None)
    features.columns = ["ensembl", "gene", "x"]
    features = features[["ensembl", "gene"]]
    features.index = [str(x) for x in features["ensembl"]]
    adata.var = features
    coordinates = cells[["x_centroid", "y_centroid"]]
    adata.obsm["spatial"] = numpy.array(coordinates)
    adata = subset_anndata_by_polygon(adata=adata, polygon=roi)
    printStatus(message="Detected {:,} total cells".format(adata.obs.shape[0]))
    if "total_count" not in adata.obs.columns:
        adata.obs["total_count"] = numpy.array(adata.X.sum(axis=1))[:, 0]
    printStatus(
        message="Detected {:,} total molecules across {} genes and blanks".format(
            adata.obs["total_count"].sum(), adata.var.shape[0]
        )
    )
    adata.var["NegControlProbe"] = ["NegControlProbe" in x for x in adata.var["gene"]]
    adata.var["Codeword"] = ["Codeword" in x for x in adata.var["gene"]]
    adata.uns["sample"] = name
    return adata


def filterAnnData(adata, lowerVolume, upperVolume, lowerCounts, upperCounts):
    """When applied to AnnData.obs of MERFISH, filters on volume and counts

    Keyword Arguments:
    adata -- MERFISH AnnData to filter
    lowerVolume -- Minimum cell volume
    upperVolume -- Maximum cell volume
    lowerCounts -- Minimum cell transcripts
    upperCounts -- Maximum cell transcripts
    """

    def keep(row):
        return (
            row["volume"] >= lowerVolume
            and row["volume"] <= upperVolume
            and row["total_count"] >= lowerCounts
            and row["total_count"] <= upperCounts
        )

    printStatus(
        message="Filtering with:\n\t\t\t{} <= Transcripts per Cell <= {}\n\t\t\t{} Cell Volume <= {:0.01f}".format(
            lowerCounts, upperCounts, lowerVolume, upperVolume
        )
    )
    adata = adata[adata.obs.apply(keep, axis=1), :].copy()
    return adata


def addCCFv3(adata, regions, method, symmetry=None):
    """Add Region Annotations to MERFISH AnnData

    Keyword Arguments:
    adata -- Xenium AnnData Object to Annotate
    regions -- Path for Region Director
    """
    printStatus(message="Adding region annotations from {}".format(regions))
    regions = [
        x
        for x in os.scandir(regions)
        if ".csv" == x.name[-4:] and "coordinates" not in x.name
    ]
    printStatus(message="Found {} regions".format(len(regions)))
    allCells = list(adata.obs.index)
    if symmetry is None:
        printStatus(message="Annotating Hemisection Sides")
        hemisphereDict = {"L": list(), "R": list(), "": list()}
        for region in regions:
            if ".L." in region.name:
                hemisphereDict["L"].append(region)
            elif ".R." in region.name:
                hemisphereDict["R"].append(region)
            else:
                hemisphereDict[""].append(region)
        hemisphereLookup = dict()
        for key in ["L", "R", ""]:
            match method:
                case "merscope":
                    None
                case "xenium":
                    for region in hemisphereDict[key]:
                        for line in open(region.path, "r"):
                            if line[0] != "#" and line[:7] != "Cell ID":
                                cell = line[: line.find(",")]
                                if cell in hemisphereLookup:
                                    if hemisphereLookup[cell] != key:
                                        printStatus(
                                            message="[WARNING] {} cell in multiple hemispheres".format(
                                                cell
                                            )
                                        )
                                hemisphereLookup[cell] = key if key != "" else numpy.nan
        for cell in allCells:
            if cell not in hemisphereLookup:
                hemisphereLookup[cell] = numpy.nan
    regionDict = dict()
    for region in regions:
        ccf = region.name[: region.name.find(".")]
        if ccf not in regionDict:
            regionDict[ccf] = list()
        regionDict[ccf].append(region)
    regionLookup = dict()
    for key in regionDict.keys():
        match method:
            case "merscope":
                None
            case "xenium":
                cells = list()
                for region in regionDict[key]:
                    for line in open(region.path, "r"):
                        if line[0] != "#" and line[:7] != "Cell ID":
                            cells.append(line[: line.find(",")])
                regionLookup[key] = set(cells)
    cellLabel = dict()
    if symmetry is None:
        cellLabel["hemisphere"] = [hemisphereLookup[cell] for cell in allCells]
    else:
        cellLabel["hemisphere"] = [symmetry for cell in allCells]
    ccfs = list(regionLookup.keys())
    ccfs.sort()
    for ccf in ccfs:
        printStatus(message="Adding {} Region".format(ccf))
        cellLabel[ccf] = [cell in regionLookup[ccf] for cell in allCells]
    df = pandas.DataFrame.from_dict(
        cellLabel,
        orient="columns",
    )
    df.index = allCells
    adata.obs = adata.obs.merge(
        df,
        how="left",
        left_index=True,
        right_index=True,
        validate="one_to_one",
    )
    return adata


def addAllenMMC(adata, csvPath, jsonPath, alt=False):
    """Add Type Annotation from Allen MapMyCells Utility

    Keyword Arguments:
    adata -- AnnData object to annotate
    csv -- CSV Report of Type Mapping
    json -- JSON Report of Type Mapping
    """

    def serializeHelperMappingJSON(result, possibleKeys):
        values = list()
        for key in possibleKeys:
            key = key.split(".")
            if "-" in key[1]:
                key.append("")
                key[1], key[2] = key[1].split("-")
                key[2] = int(key[2])
                if len(result[key[0]][key[1]]) > key[2]:
                    values.append(result[key[0]][key[1]][key[2]])
                else:
                    values.append(numpy.nan)
            else:
                values.append(result[key[0]][key[1]])
        return result["cell_id"], values

    def serializeMappingJSON(results):
        possibleKeys = {
            "Singletons": [
                "CCN20230722_CLAS.assignment",
                "CCN20230722_CLAS.avg_correlation",
                "CCN20230722_CLAS.bootstrapping_probability",
                "CCN20230722_SUBC.assignment",
                "CCN20230722_SUBC.avg_correlation",
                "CCN20230722_SUBC.bootstrapping_probability",
                "CCN20230722_SUPT.assignment",
                "CCN20230722_SUPT.avg_correlation",
                "CCN20230722_SUPT.bootstrapping_probability",
                "CCN20230722_CLUS.assignment",
                "CCN20230722_CLUS.avg_correlation",
                "CCN20230722_CLUS.bootstrapping_probability",
            ],
            "Dynamic": [
                "CCN20230722_CLAS.runner_up_assignment",
                "CCN20230722_CLAS.runner_up_correlation",
                "CCN20230722_CLAS.runner_up_probability",
                "CCN20230722_SUBC.runner_up_assignment",
                "CCN20230722_SUBC.runner_up_correlation",
                "CCN20230722_SUBC.runner_up_probability",
                "CCN20230722_CLUS.runner_up_assignment",
                "CCN20230722_CLUS.runner_up_correlation",
                "CCN20230722_CLUS.runner_up_probability",
            ],
        }
        maxCount = 0
        for result in results:
            counts = max(
                [
                    len(result[key[0]][key[1]])
                    for key in [x.split(".") for x in possibleKeys["Dynamic"]]
                ]
            )
            if counts > maxCount:
                maxCount = counts
        observedKeys = possibleKeys["Singletons"]
        for name in possibleKeys["Dynamic"]:
            for i in range(maxCount + 3):
                observedKeys.append("{}-{}".format(name, i))
        data = dict()
        for result in results:
            cell, metadata = serializeHelperMappingJSON(result, observedKeys)
            data[cell] = metadata
        df = pandas.DataFrame.from_dict(data, orient="index")
        df.columns = observedKeys
        df.dropna(axis=1, how="all", inplace=True)
        return df

    printStatus(message="Add MMC Types from {}".format(csvPath[: csvPath.rfind("/")]))
    csvReport = pandas.read_csv(
        csvPath,
        sep=",",
        header=0,
        index_col=0,
        comment="#",
    )
    csvReport.index = [str(x) for x in csvReport.index]
    csvReport = csvReport[
        [
            "cluster_alias",
            "class_name",
            "subclass_name",
            "supertype_label",
            "cluster_name",
        ]
    ]
    jsonReport = json.load(open(jsonPath, "r"))
    jsonResults = serializeMappingJSON(jsonReport["results"])
    typeMapping = csvReport.merge(
        jsonResults,
        how="inner",
        left_index=True,
        right_index=True,
        validate="one_to_one",
    )
    if alt:
        typeMapping.columns = [
            "{}.alt".format(x) for x in typeMapping.columns
        ]
        adata.obs = adata.obs.merge(
            typeMapping,
            how="left",
            left_index=True,
            right_index=True,
            validate="one_to_one",
        )
    else:
        adata.obs = adata.obs.merge(
            typeMapping,
            how="left",
            left_index=True,
            right_index=True,
            validate="one_to_one",
        )
    return adata


def writeMTX(adata, path):
    if not os.path.isdir(path):
        os.mkdir(path)
    printStatus(message="Writing MTX to {}".format(path))
    scipy.io.mmwrite(open("{}/matrix.mtx".format(path), "wb"), adata.X)
    adata.obs.to_csv("{}/barcodes.tsv".format(path), sep="\t", header=True, index=True)
    adata.var.to_csv("{}/features.tsv".format(path), sep="\t", header=True, index=True)
    subprocess.run("gzip -f {}/*".format(path), shell=True)


def processSample(direntry, platform=None):
    name = direntry.name
    printStatus(message="Processing {}".format(name))
    match platform:
        case "xenium":
            adata = loadXENIUM(direntry)
            columns = adata.obs.columns
            adata.obs["volume"] = adata.obs["cell_area"]
            adata = filterAnnData(
                adata,
                lowerVolume=XENIUM_MIN_AREA,
                upperVolume=adata.obs["volume"].max(),
                lowerCounts=MIN_TRANSCRIPTS,
                upperCounts=adata.obs["total_count"].max(),
            )
            print(adata.obs.columns)
            '''
            adata.write_h5ad(
                "{}/{}.tmp.MapMyCells.h5ad".format(
                    direntry.path, direntry.name
                )
            )
           
            '''
            adata = addAllenMMC(
                adata=adata,
                csvPath="{}/typecalling/mapmycells/{}_mmc.csv".format(direntry.path, name),
                jsonPath="{}/typecalling/mapmycells/{}_mmc.json".format(direntry.path, name),
            )
            adata.raw = adata.copy()
            scanpy.pp.normalize_total(adata, target_sum=10000, inplace=True)
            scanpy.pp.log1p(adata)
            scanpy.pp.pca(adata)
            scanpy.pp.neighbors(adata)
            scanpy.tl.umap(adata)
            scanpy.tl.leiden(adata)
            printStatus(
                message="Writing AnnData to {}".format(
                    "{}/{}.h5ad".format(direntry.path, name)
                )
            )
            adata.write_h5ad("{}/{}.h5ad".format(direntry.path, direntry.name))
            writeMTX(adata, "{}/mtx".format(direntry.path))
    printStatus(message="{} complete".format(name))


def main():
    printStatus(message="Pre-Process Spatial Transcriptomics Samples")
    #merscope, xenium = getSamples()
    xenium = getSamples()
    '''
    for m in merscope:
        processSample(m, "merscope")
    '''
    for x in xenium:
        processSample(x, "xenium")
    return True


if __name__ == "__main__":
    main()
    printStatus(message="Complete")
