import pickle

import duckdb
import pandas as pd


OIL_ENTITIES = (
    "RUS", "SAU", "IRN", "IRQ", "USA", "ARE", "KWT", "QAT", "VEN", "NGA",
    "CHN", "LBN", "GBR", "DEU", "FRA", "IND", "CAN", "BRA", "UKR", "TWN",
    "OMN", "TUR", "EGY", "ISR", "YEM", "MEX", "NOR", "LBY", "GUY", "COL",
    "NLD", "AUS", "SGP", "PAN", "DJI", "IDN", "VNM", "PHL", "PSE", "SYR",
    "PAK", "_OPEC", "_IEA", "_TERROR", "_INTL_ORG",
)


class GraphData:
    """Read the dated, directed event snapshots and their matching ID map."""

    def __init__(self, database, mapping):
        with mapping.open("rb") as file:
            mappings = pickle.load(file)
        self.num_entities = mappings["num_entities"]
        self.entity_labels = mappings["entity_le"].classes_
        self.relation_labels = mappings["rel_le"].classes_
        self.oil_ids = mappings["entity_le"].transform(OIL_ENTITIES)
        self.dates = sorted(
            (pd.Timestamp(str(day)), index) for index, day in mappings["idx_to_date"].items()
        )
        if not self.dates or len({day for day, _ in self.dates}) != len(self.dates):
            raise ValueError("The GDELT mappings must have unique snapshot dates")
        self.relation_ids = set()
        for index, code in enumerate(self.relation_labels):
            root = str(code)[:2]
            if root.isdecimal() and int(root) >= 10:
                self.relation_ids.add(index)
        if not self.relation_ids:
            raise ValueError("The mappings contain no CAMEO relations with root code >= 10")
        self.database = database
        self.block = None
        self.rows = {}

    def connect(self):
        return duckdb.connect(str(self.database), read_only=True, config={"threads": 1})

    def snapshot(self, connection, index):
        block = index // 128
        if block != self.block:
            first = block * 128
            rows = connection.execute(
                "SELECT time_idx, src_id, dst_id, rel_id, log_weight FROM training_ready_data "
                "WHERE time_idx >= ? AND time_idx < ?",
                [first, first + 128],
            ).df()
            self.rows = dict(iter(rows.groupby("time_idx", sort=False)))
            self.block = block
        rows = self.rows.get(index)
        if rows is not None:
            return rows.loc[rows.rel_id.isin(self.relation_ids)]
        return None
