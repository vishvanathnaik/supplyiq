"""Differentiated inventory policies per ABC-XYZ segment.

The logic planners use to defend these choices:

* **A items** tie up most of the money -> review every day, order economically
  (EOQ), and buy high service where demand is predictable (AX). For AZ the
  safety stock needed for 98% would be enormous, so we accept a slightly lower
  target and require planner review of every order.
* **C items** are cheap -> review less often (fortnightly/monthly), order larger
  lots to cut handling effort. CZ items are candidates for range review or
  make/buy-to-order rather than stocking.
* **X items** are stable -> high service is cheap; **Z items** are erratic ->
  each extra point of service costs disproportionately more safety stock.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class SegmentPolicy:
    segment: str
    name: str
    service_level: float
    review_period_days: int
    min_cover_days: int  # order at least this many days of demand (lot-size rule for cheap items)
    planner_review: bool
    guidance: str


POLICIES: dict[str, SegmentPolicy] = {p.segment: p for p in [
    SegmentPolicy("AX", "Continuous review, EOQ, tight control", 0.98, 1, 0, False,
                  "High value, stable: automate replenishment, keep safety stock lean, review parameters monthly."),
    SegmentPolicy("AY", "Continuous review, forecast-driven", 0.97, 1, 0, False,
                  "High value, variable/seasonal: rely on the seasonal forecast, pre-build ahead of peaks."),
    SegmentPolicy("AZ", "Planner-approved orders, lot-for-lot", 0.95, 1, 0, True,
                  "High value, unpredictable: every order reviewed; explore consignment/VMI or shorter lead times."),
    SegmentPolicy("BX", "Weekly review, EOQ", 0.97, 7, 0, False, "Medium value, stable: automate with weekly cycle."),
    SegmentPolicy("BY", "Weekly review, EOQ", 0.95, 7, 0, False, "Medium value, variable: weekly cycle, seasonal SS."),
    SegmentPolicy("BZ", "Weekly review, cautious service", 0.92, 7, 0, False,
                  "Medium value, erratic: moderate service target; watch for obsolescence."),
    SegmentPolicy("CX", "Fortnightly review, large lots", 0.97, 14, 28, False,
                  "Low value, stable: high service is cheap – order in bulk to minimise handling."),
    SegmentPolicy("CY", "Fortnightly review, large lots", 0.94, 14, 42, False, "Low value, variable: bulk orders."),
    SegmentPolicy("CZ", "Monthly review, minimal stock", 0.85, 28, 0, False,
                  "Low value, intermittent: candidates for range review or order-on-demand."),
]}


def policy_table() -> pd.DataFrame:
    return pd.DataFrame([p.__dict__ for p in POLICIES.values()])


def policy_for(segment: str) -> SegmentPolicy:
    return POLICIES.get(segment, POLICIES["CZ"])
