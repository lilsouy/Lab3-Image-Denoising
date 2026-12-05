
import os
import json
import time
import cv2
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from skimage.metrics import (
    peak_signal_noise_ratio,
    structural_similarity
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

DEVELOPMENT_CSV = "Dataset/splits/development_pairs.csv"
TEST_CSV = "Dataset/splits/test_pairs.csv"

DEVELOPMENT_ROOT = "Dataset/valid"
TEST_ROOT = "Dataset/test"

OUTPUT_ROOT = Path("outputs")
TUNING_DIR = OUTPUT_ROOT / "tuning"
IMAGES_DIR = OUTPUT_ROOT / "images"
RESULTS_DIR = OUTPUT_ROOT / "results"

# Use 4 crops from each of the 32 development scenes
CROPS_PER_SCENE = 4
RANDOM_STATE = 42

# Parameter candidates
MEDIAN_VALUES = [3, 5, 7]

GAUSSIAN_VALUES = [
    {"ksize": 3, "sigma": 0},
    {"ksize": 5, "sigma": 0},
    {"ksize": 7, "sigma": 0},
    {"ksize": 3, "sigma": 1.0},
    {"ksize": 5, "sigma": 1.0},
    {"ksize": 7, "sigma": 1.0}
]

NLM_VALUES = [25, 30, 35, 40]

# NLM fixed parameters
NLM_TEMPLATE_SIZE = 7
NLM_SEARCH_SIZE = 21

# Number of visual comparisons to save
NUM_VISUAL_COMPARISONS = 6


for folder in [TUNING_DIR, IMAGES_DIR, RESULTS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. IMAGE LOADING AND METRICS
# =========================================================

def load_pair(row, data_root):

    noisy_path = Path(data_root) / row["Noisy Image:FILE"]
    clean_path = Path(data_root) / row["Clean Image:FILE"]

    noisy = cv2.imread(str(noisy_path), cv2.IMREAD_COLOR)
    clean = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)

    if noisy is None:
        raise FileNotFoundError(f"Cannot load noisy image: {noisy_path}")

    if clean is None:
        raise FileNotFoundError(f"Cannot load clean image: {clean_path}")

    if noisy.shape != clean.shape:
        raise ValueError(
            f"Image dimension mismatch:\n"
            f"Noisy: {noisy.shape}\n"
            f"Clean: {clean.shape}"
        )

    return noisy, clean


def calculate_metrics(reference, restored):

    psnr = peak_signal_noise_ratio(
        reference,
        restored,
        data_range=255
    )

    ssim = structural_similarity(
        reference,
        restored,
        channel_axis=2,
        data_range=255
    )

    return psnr, ssim


# =========================================================
# 3. DENOISING METHODS
# =========================================================

def apply_median(noisy, parameters):

    return cv2.medianBlur(
        noisy,
        parameters["ksize"]
    )


def apply_gaussian(noisy, parameters):

    return cv2.GaussianBlur(
        noisy,
        (parameters["ksize"], parameters["ksize"]),
        parameters["sigma"]
    )


def apply_nlm(noisy, parameters):

    return cv2.fastNlMeansDenoisingColored(
        noisy,
        None,
        parameters["h"],
        parameters["h"],
        NLM_TEMPLATE_SIZE,
        NLM_SEARCH_SIZE
    )


def apply_method(method, noisy, parameters):

    if method == "Median":
        return apply_median(noisy, parameters)

    if method == "Gaussian":
        return apply_gaussian(noisy, parameters)

    if method == "NLM":
        return apply_nlm(noisy, parameters)

    raise ValueError(f"Unknown method: {method}")


# =========================================================
# 4. LOAD DEVELOPMENT AND TEST MANIFESTS
# =========================================================

print("=" * 65)
print("IMAGE DENOISING EXPERIMENT")
print("=" * 65)

development_df = pd.read_csv(DEVELOPMENT_CSV)
test_df = pd.read_csv(TEST_CSV)

required_columns = [
    "Noisy Image:FILE",
    "Clean Image:FILE",
    "Scene_ID"
]

for name, dataframe in [
    ("Development", development_df),
    ("Test", test_df)
]:
    for column in required_columns:
        if column not in dataframe.columns:
            raise ValueError(
                f"{column} is missing from {name} CSV"
            )

print("Development pairs:", len(development_df))
print("Development scenes:", development_df["Scene_ID"].nunique())

print("Test pairs:", len(test_df))
print("Test scenes:", test_df["Scene_ID"].nunique())


# Verify scene separation
development_scenes = set(development_df["Scene_ID"])
test_scenes = set(test_df["Scene_ID"])

overlap = development_scenes.intersection(test_scenes)

if overlap:
    raise RuntimeError(
        f"Scene overlap detected: {overlap}"
    )

print("Scene overlap: 0")


# =========================================================
# 5. CREATE A BALANCED TUNING SAMPLE
# =========================================================

print("\n" + "=" * 65)
print("CREATING PARAMETER TUNING SAMPLE")
print("=" * 65)

scene_counts = development_df.groupby("Scene_ID").size()

if (scene_counts < CROPS_PER_SCENE).any():
    raise ValueError(
        "Some scenes have fewer crops than CROPS_PER_SCENE"
    )

tuning_df = (
    development_df
    .groupby("Scene_ID", group_keys=False)
    .sample(
        n=CROPS_PER_SCENE,
        random_state=RANDOM_STATE
    )
    .sort_values(["Scene_ID", "Noisy Image:FILE"])
    .reset_index(drop=True)
)

tuning_df.to_csv(
    TUNING_DIR / "tuning_sample_manifest.csv",
    index=False
)

print("Scenes represented:", tuning_df["Scene_ID"].nunique())
print("Tuning image pairs:", len(tuning_df))


# =========================================================
# 6. DEFINE ALL PARAMETER CANDIDATES
# =========================================================

candidates = []

for ksize in MEDIAN_VALUES:

    candidates.append({
        "Method": "Median",
        "Config": f"Median_k{ksize}",
        "Parameters": {"ksize": ksize}
    })


for parameters in GAUSSIAN_VALUES:

    config_name = (
        f"Gaussian_k{parameters['ksize']}"
        f"_sigma{parameters['sigma']}"
    )

    candidates.append({
        "Method": "Gaussian",
        "Config": config_name,
        "Parameters": parameters
    })


for h in NLM_VALUES:

    candidates.append({
        "Method": "NLM",
        "Config": f"NLM_h{h}",
        "Parameters": {"h": h}
    })


# =========================================================
# 7. PARAMETER TUNING ON DEVELOPMENT SAMPLE
# =========================================================

print("\n" + "=" * 65)
print("PARAMETER TUNING")
print("=" * 65)

tuning_results = []

for image_number, (_, row) in enumerate(tuning_df.iterrows(), start=1):

    print(
        f"\nTuning image {image_number}/{len(tuning_df)} "
        f"| Scene: {row['Scene_ID']}"
    )

    noisy, clean = load_pair(row, DEVELOPMENT_ROOT)

    for candidate in candidates:

        method = candidate["Method"]
        config = candidate["Config"]
        parameters = candidate["Parameters"]

        start_time = time.perf_counter()

        restored = apply_method(
            method,
            noisy,
            parameters
        )

        elapsed = time.perf_counter() - start_time

        psnr, ssim = calculate_metrics(
            clean,
            restored
        )

        tuning_results.append({
            "Scene_ID": row["Scene_ID"],
            "Image_ID": row["Noisy Image:FILE"],
            "Method": method,
            "Config": config,
            "PSNR": psnr,
            "SSIM": ssim,
            "Processing_Time": elapsed
        })


# Save individual tuning results
tuning_results_df = pd.DataFrame(tuning_results)

tuning_results_df.to_csv(
    TUNING_DIR / "parameter_tuning_results.csv",
    index=False
)


# =========================================================
# 8. SUMMARIZE TUNING RESULTS
# =========================================================

tuning_summary = (
    tuning_results_df
    .groupby(["Method", "Config"])
    .agg(
        PSNR_Mean=("PSNR", "mean"),
        PSNR_Std=("PSNR", "std"),
        SSIM_Mean=("SSIM", "mean"),
        SSIM_Std=("SSIM", "std"),
        Time_Mean=("Processing_Time", "mean")
    )
    .reset_index()
)

tuning_summary = tuning_summary.round(4)

tuning_summary.to_csv(
    TUNING_DIR / "parameter_tuning_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("PARAMETER TUNING SUMMARY")
print("=" * 65)

print(
    tuning_summary.sort_values(
        ["Method", "SSIM_Mean"],
        ascending=[True, False]
    ).to_string(index=False)
)


# =========================================================
# 9. SELECT BEST PARAMETERS
# =========================================================

# Selection criterion:
# Highest mean SSIM for each denoising method.
# PSNR and processing time are also reported.

selected_parameters = {}

for method in ["Median", "Gaussian", "NLM"]:

    method_results = tuning_summary[
        tuning_summary["Method"] == method
    ].copy()

    if method_results.empty:
        raise RuntimeError(
            f"No tuning results found for {method}"
        )

    best_row = method_results.sort_values(
        ["SSIM_Mean", "PSNR_Mean"],
        ascending=False
    ).iloc[0]

    best_config = best_row["Config"]

    candidate = next(
        item for item in candidates
        if item["Config"] == best_config
    )

    selected_parameters[method] = candidate["Parameters"]

    print(f"\nSelected {method}: {best_config}")
    print("Parameters:", candidate["Parameters"])
    print("Mean PSNR:", best_row["PSNR_Mean"])
    print("Mean SSIM:", best_row["SSIM_Mean"])
    print("Mean time:", best_row["Time_Mean"])


# Save selected parameters
with open(
    RESULTS_DIR / "selected_parameters.json",
    "w"
) as file:

    json.dump(
        selected_parameters,
        file,
        indent=4
    )


# =========================================================
# 10. EVALUATION FUNCTION
# =========================================================

def evaluate_dataset(dataframe, data_root, dataset_name):

    print("\n" + "=" * 65)
    print(f"EVALUATING {dataset_name.upper()}")
    print("=" * 65)

    evaluation_results = []

    for image_number, (_, row) in enumerate(
        dataframe.iterrows(),
        start=1
    ):

        print(
            f"{dataset_name}: "
            f"{image_number}/{len(dataframe)}"
        )

        noisy, clean = load_pair(row, data_root)

        # Original noisy baseline
        methods = {
            "Original": noisy
        }

        processing_times = {
            "Original": 0.0
        }

        # Apply selected parameters
        for method in ["Median", "Gaussian", "NLM"]:

            start_time = time.perf_counter()

            restored = apply_method(
                method,
                noisy,
                selected_parameters[method]
            )

            elapsed = time.perf_counter() - start_time

            methods[method] = restored
            processing_times[method] = elapsed

        # Calculate metrics
        for method_name, restored in methods.items():

            psnr, ssim = calculate_metrics(
                clean,
                restored
            )

            evaluation_results.append({
                "Scene_ID": row["Scene_ID"],
                "Image_ID": row["Noisy Image:FILE"],
                "Method": method_name,
                "PSNR": psnr,
                "SSIM": ssim,
                "Processing_Time": processing_times[method_name]
            })

    results_df = pd.DataFrame(evaluation_results)

    # Save per-image metrics
    results_df.to_csv(
        RESULTS_DIR / f"{dataset_name}_metrics.csv",
        index=False
    )

    # Calculate mean and standard deviation
    summary = (
        results_df
        .groupby("Method")
        .agg(
            PSNR_Mean=("PSNR", "mean"),
            PSNR_Std=("PSNR", "std"),
            SSIM_Mean=("SSIM", "mean"),
            SSIM_Std=("SSIM", "std"),
            Time_Mean=("Processing_Time", "mean")
        )
        .reset_index()
        .round(4)
    )

    summary.to_csv(
        RESULTS_DIR / f"{dataset_name}_summary.csv",
        index=False
    )

    print(f"\n{dataset_name.upper()} RESULTS")
    print(summary.to_string(index=False))

    return results_df, summary


# =========================================================
# 11. EVALUATE FULL DEVELOPMENT DATASET
# =========================================================

development_results, development_summary = evaluate_dataset(
    development_df,
    DEVELOPMENT_ROOT,
    "development"
)


# =========================================================
# 12. FINAL TEST EVALUATION
# =========================================================

# Parameters have already been selected using Development.
# Test data is used only for final evaluation.

test_results, test_summary = evaluate_dataset(
    test_df,
    TEST_ROOT,
    "test"
)


# =========================================================
# 13. SAVE SIX VISUAL COMPARISONS
# =========================================================

print("\n" + "=" * 65)
print("SAVING VISUAL COMPARISONS")
print("=" * 65)

# Select one crop from six different test scenes
visual_df = (
    test_df
    .groupby("Scene_ID", group_keys=False)
    .head(1)
    .head(NUM_VISUAL_COMPARISONS)
)

for visual_number, (_, row) in enumerate(
    visual_df.iterrows(),
    start=1
):

    noisy, clean = load_pair(row, TEST_ROOT)

    median = apply_method(
        "Median",
        noisy,
        selected_parameters["Median"]
    )

    gaussian = apply_method(
        "Gaussian",
        noisy,
        selected_parameters["Gaussian"]
    )

    nlm = apply_method(
        "NLM",
        noisy,
        selected_parameters["NLM"]
    )

    images = [
        clean,
        noisy,
        median,
        gaussian,
        nlm
    ]

    titles = [
        "Clean Reference",
        "Original Noisy",
        "Median",
        "Gaussian",
        "NLM"
    ]

    plt.figure(figsize=(17, 4))

    for i, image in enumerate(images):

        plt.subplot(1, 5, i + 1)

        image_rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        plt.imshow(image_rgb)
        plt.title(titles[i])
        plt.axis("off")

    plt.suptitle(
        f"Scene: {row['Scene_ID']}",
        fontsize=12
    )

    plt.tight_layout()

    plt.savefig(
        IMAGES_DIR / f"test_comparison_{visual_number}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()


# =========================================================
# 14. SAVE FINAL EXPERIMENT INFORMATION
# =========================================================

experiment_info = {
    "Development_Pairs": len(development_df),
    "Development_Scenes": int(
        development_df["Scene_ID"].nunique()
    ),
    "Test_Pairs": len(test_df),
    "Test_Scenes": int(
        test_df["Scene_ID"].nunique()
    ),
    "Tuning_Pairs": len(tuning_df),
    "Crops_Per_Scene_For_Tuning": CROPS_PER_SCENE,
    "Random_State": RANDOM_STATE,
    "Selection_Criterion": "Highest mean SSIM on development tuning sample",
    "Selected_Parameters": selected_parameters
}

with open(
    RESULTS_DIR / "experiment_configuration.json",
    "w"
) as file:

    json.dump(
        experiment_info,
        file,
        indent=4
    )


# =========================================================
# 15. FINISH
# =========================================================

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nSelected parameters:")
print(json.dumps(selected_parameters, indent=4))

print("\nOutput folders:")
print("Tuning:", TUNING_DIR)
print("Images:", IMAGES_DIR)
print("Results:", RESULTS_DIR)

print("\nImportant result files:")
print("- parameter_tuning_results.csv")
print("- parameter_tuning_summary.csv")
print("- selected_parameters.json")
print("- development_metrics.csv")
print("- development_summary.csv")
print("- test_metrics.csv")
print("- test_summary.csv")
print("- experiment_configuration.json")
