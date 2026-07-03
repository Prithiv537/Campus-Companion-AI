"""
Campus Companion AI - Synthetic Dataset Generator

This script generates a realistic synthetic dataset for the Campus Companion AI
project. The dataset contains 500 rows of campus activity data with features
related to canteen crowd levels, library seat availability, and student
attendance risk. The data follows logical business rules with controlled
randomness to simulate real-world campus scenarios.

Output:
    - data/raw/campus_activity.csv (synthetic dataset with 500 rows)
"""

import os
import sys
import random

import numpy as np
import pandas as pd

# Add project root to Python path for consistent imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# Number of rows to generate
NUM_ROWS = 500

# Output path
OUTPUT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "raw",
    "campus_activity.csv",
)

# ---------------------------------------------------------------------------
# Column definitions and helper constants
# ---------------------------------------------------------------------------

DAYS_OF_WEEK = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

TIME_SLOTS = [
    "08:00",
    "09:00",
    "10:00",
    "11:00",
    "12:00",
    "13:00",
    "14:00",
    "15:00",
    "16:00",
    "17:00",
    "18:00",
    "19:00",
    "20:00",
]

WEATHER_CONDITIONS = ["Sunny", "Cloudy", "Rainy"]

# ---------------------------------------------------------------------------
# Data generation functions
# ---------------------------------------------------------------------------


def generate_independent_variables(n: int) -> pd.DataFrame:
    """
    Generate all independent (input) variables for the dataset.

    These are the features that influence the target variables
    (CanteenCrowd, LibraryStatus, AttendanceRisk) but are not
    derived from them.

    Args:
        n: Number of rows to generate.

    Returns:
        DataFrame with independent variable columns.
    """
    df = pd.DataFrame()

    # DayOfWeek: uniformly distributed across all 7 days
    df["DayOfWeek"] = np.random.choice(DAYS_OF_WEEK, size=n)

    # TimeSlot: uniformly distributed across all 13 time slots
    df["TimeSlot"] = np.random.choice(TIME_SLOTS, size=n)

    # Weather: weighted towards Sunny (50%), Cloudy (30%), Rainy (20%)
    df["Weather"] = np.random.choice(
        WEATHER_CONDITIONS, size=n, p=[0.50, 0.30, 0.20]
    )

    # ExamWeek: ~25% chance of being exam week
    df["ExamWeek"] = np.random.choice(["Yes", "No"], size=n, p=[0.25, 0.75])

    # LunchBreak: ~35% chance of being lunch break time
    df["LunchBreak"] = np.random.choice(["Yes", "No"], size=n, p=[0.35, 0.65])

    # ClassesJustEnded: ~30% chance that classes just ended
    df["ClassesJustEnded"] = np.random.choice(
        ["Yes", "No"], size=n, p=[0.30, 0.70]
    )

    # StudentCountNearby: realistic student counts (10-500)
    # Use a skewed distribution: more low/medium values, fewer high values
    df["StudentCountNearby"] = np.random.negative_binomial(
        n=5, p=0.03, size=n
    ).clip(10, 500)

    # LibrarySeatsAvailable: total capacity ~400, generate realistic counts
    # Mix of distributions to ensure some low values for Rule 4 testing
    # 70% from negative binomial (typical), 30% from uniform (ensures spread)
    mask = np.random.random(n) < 0.7
    lib_seats = np.empty(n, dtype=int)
    lib_seats[mask] = np.random.negative_binomial(n=10, p=0.05, size=mask.sum()).clip(0, 400)
    lib_seats[~mask] = np.random.randint(0, 400, size=(~mask).sum())
    df["LibrarySeatsAvailable"] = lib_seats.clip(0, 400)

    # AttendancePercentage: normally distributed around 78% with some spread
    attendance = np.random.normal(loc=78, scale=15, size=n).clip(0, 100)
    df["AttendancePercentage"] = np.round(attendance, 1)

    # ClassesMissed: derived inversely from attendance percentage
    # Assume ~40 total classes, missed = (100 - attendance%) * 40 / 100
    missed = ((100 - df["AttendancePercentage"]) / 100 * 40).round().astype(int)
    df["ClassesMissed"] = missed.clip(0, 40)

    # ClassesRemaining: total classes minus missed, with some randomness
    total_classes = 40
    df["ClassesRemaining"] = (total_classes - df["ClassesMissed"]).clip(0, 40)

    # PlannedLeaveDays: 0-5 days, with most students having 0-2
    df["PlannedLeaveDays"] = np.random.poisson(lam=1.0, size=n).clip(0, 5)

    return df


def generate_canteen_crowd(df: pd.DataFrame) -> pd.Series:
    """
    Generate CanteenCrowd labels based on input features and business rules.

    Rules applied:
        1. If LunchBreak=Yes AND ClassesJustEnded=Yes AND
           StudentCountNearby>250 -> usually High (90% chance)
        2. If StudentCountNearby<100 -> usually Low (85% chance)
        3. Otherwise -> probabilistic distribution (Low 30%, Medium 45%, High 25%)

    Args:
        df: DataFrame with independent variables.

    Returns:
        Series of CanteenCrowd values ('Low', 'Medium', 'High').
    """
    crowd = []

    for _, row in df.iterrows():
        # Rule 1: Peak lunch scenario -> High crowd
        if (
            row["LunchBreak"] == "Yes"
            and row["ClassesJustEnded"] == "Yes"
            and row["StudentCountNearby"] > 250
        ):
            # 90% High, 8% Medium, 2% Low (some randomness)
            crowd.append(
                np.random.choice(
                    ["High", "Medium", "Low"], p=[0.90, 0.08, 0.02]
                )
            )

        # Rule 2: Low student count -> Low crowd
        elif row["StudentCountNearby"] < 100:
            # 85% Low, 12% Medium, 3% High
            crowd.append(
                np.random.choice(
                    ["Low", "Medium", "High"], p=[0.85, 0.12, 0.03]
                )
            )

        # Default: probabilistic based on time of day
        else:
            # Adjust probabilities based on time slot
            hour = int(row["TimeSlot"].split(":")[0])

            # Peak meal hours (12:00-14:00): higher chance of Medium/High
            if 12 <= hour <= 14:
                crowd.append(
                    np.random.choice(
                        ["Low", "Medium", "High"], p=[0.15, 0.40, 0.45]
                    )
                )
            # Morning/evening: lower crowd
            elif hour < 10 or hour >= 18:
                crowd.append(
                    np.random.choice(
                        ["Low", "Medium", "High"], p=[0.60, 0.30, 0.10]
                    )
                )
            # Regular hours: balanced
            else:
                crowd.append(
                    np.random.choice(
                        ["Low", "Medium", "High"], p=[0.30, 0.45, 0.25]
                    )
                )

    return pd.Series(crowd, name="CanteenCrowd")


def generate_library_status(df: pd.DataFrame) -> pd.Series:
    """
    Generate LibraryStatus labels based on input features and business rules.

    Rules applied:
        3. If ExamWeek=Yes AND TimeSlot is 14:00-17:00 -> usually Full (85% chance)
        4. If LibrarySeatsAvailable<20 -> almost always Full (95% chance)
        5. Otherwise -> probabilistic based on seats available

    Args:
        df: DataFrame with independent variables.

    Returns:
        Series of LibraryStatus values ('Available', 'Limited', 'Full').
    """
    statuses = []

    for _, row in df.iterrows():
        hour = int(row["TimeSlot"].split(":")[0])

        # Rule 4: Very few seats available -> almost always Full
        if row["LibrarySeatsAvailable"] < 20:
            statuses.append(
                np.random.choice(
                    ["Full", "Limited", "Available"], p=[0.95, 0.04, 0.01]
                )
            )

        # Rule 3: Exam week during peak study hours -> usually Full
        elif (
            row["ExamWeek"] == "Yes"
            and 14 <= hour <= 17
        ):
            statuses.append(
                np.random.choice(
                    ["Full", "Limited", "Available"], p=[0.85, 0.12, 0.03]
                )
            )

        # Default: based on seat availability ranges
        else:
            seats = row["LibrarySeatsAvailable"]

            if seats < 50:
                # Limited seats -> mostly Limited or Full
                statuses.append(
                    np.random.choice(
                        ["Full", "Limited", "Available"],
                        p=[0.40, 0.50, 0.10],
                    )
                )
            elif seats < 150:
                # Moderate seats -> mostly Limited or Available
                statuses.append(
                    np.random.choice(
                        ["Full", "Limited", "Available"],
                        p=[0.10, 0.55, 0.35],
                    )
                )
            else:
                # Plenty of seats -> mostly Available
                statuses.append(
                    np.random.choice(
                        ["Full", "Limited", "Available"],
                        p=[0.03, 0.20, 0.77],
                    )
                )

    return pd.Series(statuses, name="LibraryStatus")


def generate_attendance_risk(df: pd.DataFrame) -> pd.Series:
    """
    Generate AttendanceRisk labels based on AttendancePercentage.

    Rules applied:
        5. If AttendancePercentage >= 90 -> almost always Safe (95% chance)
        6. If 75 <= AttendancePercentage <= 89 -> usually Warning (80% chance)
        7. If AttendancePercentage < 75 -> almost always Critical (92% chance)

    Args:
        df: DataFrame with independent variables.

    Returns:
        Series of AttendanceRisk values ('Safe', 'Warning', 'Critical').
    """
    risks = []

    for _, row in df.iterrows():
        att = row["AttendancePercentage"]

        # Rule 5: High attendance -> Safe
        if att >= 90:
            risks.append(
                np.random.choice(
                    ["Safe", "Warning", "Critical"], p=[0.95, 0.04, 0.01]
                )
            )

        # Rule 6: Moderate attendance -> Warning
        elif 75 <= att <= 89:
            risks.append(
                np.random.choice(
                    ["Safe", "Warning", "Critical"], p=[0.10, 0.80, 0.10]
                )
            )

        # Rule 7: Low attendance -> Critical
        else:  # att < 75
            risks.append(
                np.random.choice(
                    ["Safe", "Warning", "Critical"], p=[0.02, 0.06, 0.92]
                )
            )

    return pd.Series(risks, name="AttendanceRisk")


def generate_dataset(n: int = NUM_ROWS) -> pd.DataFrame:
    """
    Generate the complete synthetic campus activity dataset.

    Pipeline:
        1. Generate independent variables
        2. Generate CanteenCrowd based on rules
        3. Generate LibraryStatus based on rules
        4. Generate AttendanceRisk based on rules
        5. Assemble and return the final DataFrame

    Args:
        n: Number of rows to generate (default: 500).

    Returns:
        Complete DataFrame with all 15 columns.
    """
    print(f"Generating {n} rows of campus activity data...\n")

    # Step 1: Generate independent variables
    print("[1/4] Generating independent variables...")
    df = generate_independent_variables(n)

    # Step 2: Generate CanteenCrowd
    print("[2/4] Generating CanteenCrowd labels...")
    df["CanteenCrowd"] = generate_canteen_crowd(df)

    # Step 3: Generate LibraryStatus
    print("[3/4] Generating LibraryStatus labels...")
    df["LibraryStatus"] = generate_library_status(df)

    # Step 4: Generate AttendanceRisk
    print("[4/4] Generating AttendanceRisk labels...")
    df["AttendanceRisk"] = generate_attendance_risk(df)

    # Ensure column order matches the specification
    column_order = [
        "DayOfWeek",
        "TimeSlot",
        "Weather",
        "ExamWeek",
        "LunchBreak",
        "ClassesJustEnded",
        "StudentCountNearby",
        "LibrarySeatsAvailable",
        "AttendancePercentage",
        "ClassesMissed",
        "ClassesRemaining",
        "PlannedLeaveDays",
        "CanteenCrowd",
        "LibraryStatus",
        "AttendanceRisk",
    ]

    df = df[column_order]

    return df


def print_summary(df: pd.DataFrame) -> None:
    """
    Print a summary of the generated dataset to the console.

    Includes:
        - Confirmation message
        - Row and column counts
        - First 5 rows
        - Distribution of the three target variables

    Args:
        df: The generated DataFrame.
    """
    print("\n" + "=" * 60)
    print("Dataset generated successfully!")
    print("=" * 60)

    print(f"\nDataset Overview:")
    print(f"   Rows:    {df.shape[0]:,}")
    print(f"   Columns: {df.shape[1]}")

    print(f"\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print(f"\nTarget Variable Distributions:")
    print(f"\n   CanteenCrowd:")
    for label, count in df["CanteenCrowd"].value_counts().items():
        pct = count / len(df) * 100
        print(f"      {label:10s} -> {count:3d} ({pct:5.1f}%)")

    print(f"\n   LibraryStatus:")
    for label, count in df["LibraryStatus"].value_counts().items():
        pct = count / len(df) * 100
        print(f"      {label:10s} -> {count:3d} ({pct:5.1f}%)")

    print(f"\n   AttendanceRisk:")
    for label, count in df["AttendanceRisk"].value_counts().items():
        pct = count / len(df) * 100
        print(f"      {label:10s} -> {count:3d} ({pct:5.1f}%)")


def main() -> None:
    """
    Main entry point: generate the dataset, save to CSV, and print summary.
    """
    # Generate the full dataset
    df = generate_dataset(NUM_ROWS)

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    # Save to CSV (without index column)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nDataset saved to: {OUTPUT_PATH}")

    # Print summary statistics
    print_summary(df)


if __name__ == "__main__":
    main()