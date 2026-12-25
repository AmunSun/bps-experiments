"""Compare replayed statistics to the paper's tables and plotting inputs."""

import json
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal
from paths import ROOT

REFERENCE = Path(__file__).resolve().parents[1] / "reference"


def check():
    for name in ("costs", "bounds", "terminal", "reference", "ball"):
        actual = pd.read_csv(ROOT / f"{name}.csv", float_precision="round_trip")
        expected = pd.read_csv(REFERENCE / f"{name}.csv", float_precision="round_trip")
        assert_frame_equal(actual, expected, check_exact=False, rtol=1e-9, atol=1e-14)
        print(f"{name}.csv: {len(actual)} rows match")

    # Table 2 prints attempts to three decimal places; other columns to one.
    table = pd.read_csv(ROOT / "table2.csv", index_col="method")
    source = (REFERENCE / "costs.tex").read_text(encoding="utf-8")
    rows = [line for line in source.splitlines() if " & " in line]
    methods = ("anchors", "window", "corrected", "smooth")
    assert len(rows) == len(methods) == len(table)
    for method, line in zip(methods, rows):
        values = table.loc[method]
        printed = [
            format(x, ",.3f" if key == "attempts" else ",.1f")
            for key, x in values.items()
        ]
        expected = line.replace("\\textbf{", "").replace("}", "").rstrip("\\")
        assert printed == expected.split(" & ")[1:], (method, printed, expected)
    print("Table 2: all 28 printed values match")

    def e2_rows(folder):
        data = json.loads((folder / "logistic.json").read_text(encoding="utf-8"))
        return pd.DataFrame(data["part2_highacc"]["rows"])

    assert_frame_equal(
        e2_rows(ROOT),
        e2_rows(REFERENCE.parent / "records"),
        check_exact=False,
        rtol=1e-11,
        atol=1e-12,
    )
    print("Table 7: E2 projected costs and measured summaries match the archive")


if __name__ == "__main__":
    check()
