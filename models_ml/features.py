import pandas as pd
import numpy as np

# -------------------------------------------------------
# Préparation des scores et création de la variable cible
# -------------------------------------------------------

def prepare_scores(df):
    df["Team_Score"] = df["Team_Score"].astype(float)
    df["Opponent_Score"] = df["Opponent_Score"].astype(float)
    return df


def create_result_variable(df):
    """
    result = 1 (victoire), 0 (nul), -1 (défaite)
    """
    df["result"] = np.where(
        df["Team_Score"] > df["Opponent_Score"], 1,
        np.where(df["Team_Score"] < df["Opponent_Score"], -1, 0)
    )
    return df


# --------------------------
# Tri chronologique des matchs
# --------------------------

def sort_matches(df):
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values(by=["season", "Date"]).reset_index(drop=True)
    return df


# --------------------------------------------------------
# Calcul de l'historique : points_before, last5_points, etc.
# --------------------------------------------------------

def compute_team_history(df):
    df["points_gained"] = df["result"].map({1: 3, 0: 1, -1: 0})

    df["points_before"] = 0
    df["opponent_points_before"] = 0
    df["last5_points"] = 0
    df["opponent_last5_points"] = 0

    team_points = {}
    team_history = {}

    for i, row in df.iterrows():
        team = row["Team"]
        opponent = row["Opponent"]

        df.at[i, "points_before"] = team_points.get(team, 0)
        df.at[i, "opponent_points_before"] = team_points.get(opponent, 0)

        hist_team = team_history.get(team, [])
        hist_oppo = team_history.get(opponent, [])

        df.at[i, "last5_points"] = sum(hist_team[-5:])
        df.at[i, "opponent_last5_points"] = sum(hist_oppo[-5:])

        team_points[team] = team_points.get(team, 0) + row["points_gained"]
        team_points[opponent] = team_points.get(opponent, 0) + (
            0 if row["points_gained"] == 3 else 3 if row["points_gained"] == 0 else 1
        )

        team_history.setdefault(team, []).append(row["points_gained"])
        team_history.setdefault(opponent, []).append(
            0 if row["points_gained"] == 3 else 3 if row["points_gained"] == 0 else 1
        )

    return df
