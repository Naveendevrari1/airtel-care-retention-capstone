import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    df = tickets.dropna(subset=["resolution_hours"]).copy()
    city_data = (
        df[df["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    city_data.plot(kind="bar", ax=ax)

    ax.set_title(
        f"Mean Resolution Time by City: {city_data.mean():.1f} Hours"
    )
    ax.set_xlabel("City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=20)

    return fig


def chart_resolution_hist(tickets):
    values = tickets["resolution_hours"].dropna()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(values, bins=30)

    ax.set_title(
        f"Resolution Time Distribution: {len(values)} Closed Tickets"
    )
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Number of Tickets")

    return fig


def chart_corr_heatmap(features):
    numeric = features.select_dtypes(include=np.number)
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(11, 8))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)

    ax.set_title(
        f"Subscriber Feature Correlations: {len(corr.columns)} Numeric Features"
    )

    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()

    return fig
