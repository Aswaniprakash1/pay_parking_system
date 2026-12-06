from __future__ import annotations

import csv
import html
import json
from io import StringIO
from typing import Any, Iterable, Mapping


def _records(data: Any) -> tuple[list[str], list[dict[str, Any]]]:
    if data is None:
        return [], []
    if isinstance(data, Mapping):
        rows = [dict(data)]
    else:
        try:
            rows = [dict(row) for row in data if isinstance(row, Mapping)]
        except TypeError:
            rows = []
    columns: list[str] = []
    for row in rows:
        for key in row:
            label = str(key)
            if label not in columns:
                columns.append(label)
    return columns, rows


def records_to_csv(data: Any) -> str:
    columns, rows = _records(data)
    output = StringIO()
    writer = csv.DictWriter(output, fieldnames=columns or ["No records"])
    writer.writeheader()
    if columns:
        writer.writerows(rows)
    return output.getvalue()


def records_to_html(data: Any, max_rows: int = 200) -> str:
    columns, rows = _records(data)
    if not rows:
        return '<p class="parkai-empty-table">No records to display.</p>'
    visible = rows[:max_rows]
    head = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
    body_rows = []
    for row in visible:
        cells = []
        for column in columns:
            value = row.get(column, "")
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(value, ensure_ascii=False, default=str)
            cells.append(f"<td>{html.escape('' if value is None else str(value))}</td>")
        body_rows.append("<tr>" + "".join(cells) + "</tr>")
    note = (
        f'<p class="parkai-table-note">Showing {len(visible)} of {len(rows)} rows.</p>'
        if len(rows) > max_rows else ""
    )
    return (
        '<div style="overflow:auto;max-height:420px;border:1px solid #334155;border-radius:10px;">'
        '<table style="border-collapse:collapse;width:100%;font-size:0.88rem;">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>{note}"
    )


def render_records_table(data: Any, **_options: Any) -> None:
    import streamlit as st

    st.markdown(
        records_to_html(data),
        unsafe_allow_html=True,
    )
