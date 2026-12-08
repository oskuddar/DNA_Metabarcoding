#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 16 19:01:06 2026

@author: shera
"""


import pandas as pd

from benchmark_paths import OUTPUTS_DIR

df = pd.read_csv(str(OUTPUTS_DIR / "cross_validation/confusion_counts.csv"))

df = df.loc[
    (df["classifier"] == "bernoulli_nb") |
    (
        (df["classifier"] == "logistic_l2") &
        (df["solver"] == "newton-cg") &
        (df["scaling"] == "none")
    )
]

bernoulli_prediction_percent = (
    df.loc[df["classifier"].eq("bernoulli_nb")]
      # Sum counts within each repeat/fold confusion matrix
      .groupby(
          ["method", "repeat", "fold", "truth", "prediction"],
          dropna=False
      )["count"]
      .sum()
      # Include truth-prediction combinations with zero observations
      .unstack("prediction", fill_value=0)
      .stack(future_stack=True)
      .rename("count")
      .reset_index()
      # Convert counts to row percentages within each true class
      .assign(
          percent=lambda x: (
              x["count"]
              / x.groupby(
                  ["method", "repeat", "fold", "truth"],
                  dropna=False
              )["count"].transform("sum")
              * 100
          )
      )
      # Average percentages across repeat/fold
      .groupby(
          ["method", "truth", "prediction"],
          dropna=False
      )["percent"]
      .mean()
      .reset_index()
      .sort_values(["method", "truth", "prediction"])
      .reset_index(drop=True)
)


softmax_prediction_percent = (
    df.loc[df["classifier"].eq("logistic_l2")]
      # Sum counts within each repeat/fold confusion matrix
      .groupby(
          ["method", "repeat", "fold", "truth", "prediction"],
          dropna=False
      )["count"]
      .sum()
      # Include truth-prediction combinations with zero observations
      .unstack("prediction", fill_value=0)
      .stack(future_stack=True)
      .rename("count")
      .reset_index()
      # Convert counts to row percentages within each true class
      .assign(
          percent=lambda x: (
              x["count"]
              / x.groupby(
                  ["method", "repeat", "fold", "truth"],
                  dropna=False
              )["count"].transform("sum")
              * 100
          )
      )
      # Average percentages across repeat/fold
      .groupby(
          ["method", "truth", "prediction"],
          dropna=False
      )["percent"]
      .mean()
      .reset_index()
      .sort_values(["method", "truth", "prediction"])
      .reset_index(drop=True)
)
