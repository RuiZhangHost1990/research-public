from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def canon(text: str) -> str:
    return re.sub(r"\s+", "", str(text)).lower()


def normalize_tunnel_number(value: object) -> str:
    text = str(value).strip()
    if text.isdigit():
        text = text.lstrip("0") or "0"
    return text


def tunnel_condition_from_state1_ratio(ratio: float) -> float:
    if pd.isna(ratio):
        return np.nan
    if ratio > 0.75:
        return 1
    if ratio > 0.50:
        return 2
    if ratio > 0.25:
        return 3
    if ratio >= 0.0:
        return 4
    return np.nan


INVENTORY_RENAME = {
    "tunnelnumber(i.1)": "Tunnel Number",
    "yearbuilt(a.1)": "Year Built",
    "yearrehabilitated(a.2)": "Year Rehabilitated",
    "adt(a.4)": "AADT",
    "adtt(a.5)": "AADTT",
    "serviceintunnel(a.8)": "Service in Tunnel",
    "nhsdesignation(c.5)": "NHS Designation",
    "strahnetdesignation(c.6)": "STRAHNET Designation",
    "functionalclassification(c.7)": "Functional Classification",
    "tunnellength(g.1)": "Tunnel Length",
    "minvertclearanceovertunnelroadway(g.2)": "Minimum Vertical Clearance",
    "roadwaywidth,curb-to-curb(g.3)": "Tunnel Width",
    "heighrestriction(l.10)": "Height Restriction",
    "heightrestriction(l.10)": "Height Restriction",
    "hazardousmaterialrestriction(l.11)": "Hazardous Material Restriction",
    "otherrestrictions(l.12)": "Other Restrictions",
    "undernavigablewaterway(n.1)": "Under Navigable Waterway",
    "navigablewaterwayclearance(n.2)": "Navigable Waterway Clearance",
    "tunnelorportalislandprotectionfromnavigation(n.3)": "Protection from Navigation",
    "tunnelshape(s.2)": "Tunnel Shape",
    "groundconditions(s.4)": "Ground Conditions",
    "complex(s.5)": "Complex",
}


ELEMENT_RENAME = {
    "tunnelnumber": "Tunnel Number",
    "elementnumber": "Element Number",
    "totalquantity": "Total Quantity",
    "conditionstate1": "Condition State 1",
    "conditionstate2": "Condition State 2",
    "conditionstate3": "Condition State 3",
    "conditionstate4": "Condition State 4",
}


def rename_inventory_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for col in df.columns:
        key = canon(col)
        if key in INVENTORY_RENAME:
            rename_map[col] = INVENTORY_RENAME[key]
    df = df.rename(columns=rename_map).copy()
    return df


def rename_element_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    for col in df.columns:
        key = canon(col)
        if key in ELEMENT_RENAME:
            rename_map[col] = ELEMENT_RENAME[key]
    df = df.rename(columns=rename_map).copy()
    return df


def build_condition_table(elements: pd.DataFrame) -> pd.DataFrame:
    elements = rename_element_columns(elements)
    elements["Tunnel Key"] = elements["Tunnel Number"].map(normalize_tunnel_number)
    elements["State 1 Ratio"] = (
        pd.to_numeric(elements["Condition State 1"], errors="coerce")
        / pd.to_numeric(elements["Total Quantity"], errors="coerce")
    )
    grouped = (
        elements.groupby("Tunnel Key", as_index=False)
        .agg(Mean_State_1_Ratio=("State 1 Ratio", "mean"))
    )
    grouped["Tunnel Condition"] = grouped["Mean_State_1_Ratio"].map(
        tunnel_condition_from_state1_ratio
    )
    return grouped[["Tunnel Key", "Mean_State_1_Ratio", "Tunnel Condition"]]


def main() -> None:
    if len(sys.argv) >= 2:
        input_file = Path(sys.argv[1])
    else:
        input_file = Path("2023NTI.xlsx")
    year_match = re.search(r"(20\d{2})", input_file.stem)
    data_year = int(year_match.group(1)) if year_match else 2023
    if len(sys.argv) >= 3:
        output_file = Path(sys.argv[2])
    else:
        output_file = Path("FinalWorking-Data-classes-csv-2023.xlsx")

    inventory = pd.read_excel(input_file, sheet_name="Inventory Items")
    elements = pd.read_excel(input_file, sheet_name="Tunnel Elements")

    inventory = rename_inventory_columns(inventory)
    inventory["Tunnel Key"] = inventory["Tunnel Number"].map(normalize_tunnel_number)

    condition_table = build_condition_table(elements)

    processed = inventory.merge(condition_table, on="Tunnel Key", how="left")
    processed.insert(0, "Data Year", data_year)
    processed["No. of years on Service"] = processed["Data Year"] - pd.to_numeric(
        processed["Year Built"], errors="coerce"
    )
    rehab = pd.to_numeric(processed["Year Rehabilitated"], errors="coerce").fillna(0)
    processed["Rehabilitated"] = (rehab != 0).astype(int)
    processed["Protection from Navigation"] = pd.to_numeric(
        processed["Protection from Navigation"], errors="coerce"
    ).fillna(0).astype(int)
    processed["Tunnel Condition"] = processed["Tunnel Condition"].astype(int)

    final_columns = [
        "Data Year",
        "Tunnel Number",
        "Year Built",
        "No. of years on Service",
        "Rehabilitated",
        "AADT",
        "AADTT",
        "Service in Tunnel",
        "NHS Designation",
        "STRAHNET Designation",
        "Functional Classification",
        "Tunnel Length",
        "Minimum Vertical Clearance",
        "Tunnel Width",
        "Height Restriction",
        "Hazardous Material Restriction",
        "Other Restrictions",
        "Under Navigable Waterway",
        "Navigable Waterway Clearance",
        "Protection from Navigation",
        "Tunnel Shape",
        "Ground Conditions",
        "Complex",
        "Tunnel Condition",
    ]

    final_df = processed[final_columns].copy()
    final_df = final_df.dropna(subset=["Tunnel Condition"]).reset_index(drop=True)
    final_df["Tunnel Condition"] = final_df["Tunnel Condition"].astype(int)

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        final_df.to_excel(writer, index=False, sheet_name="FinalWorking")

    print(f"Saved {output_file} with shape {final_df.shape}")
    print(final_df["Tunnel Condition"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
