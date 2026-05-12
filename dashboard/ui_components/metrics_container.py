import json
import pandas as pd
import streamlit as st
import altair as alt
from pathlib import Path
import duckdb
import sys
from matplotlib import cm

# Add root dir to sys path so local modules like tools and dashboard can be imported
root_dir = Path(__file__).parent.parent.absolute()
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from tools.metric_engine import (
    metric_3_collections_ts,
    metric_4_collections_by_dpd_all_months,
    metric_9_cohort_repayment,
    collections_time_series_from_base,
    metric_4_from_base,
    cohort_repayment_from_base,
    transition_snapshot_options_from_base,
    transition_matrices_from_base,
)


DPD_BUCKET_COLORS = {
    "Current (0 DPD)": "#2E8B57",
    "DPD 1-30": "#FFC107",
    "DPD 31-60": "#FB8C00",
    "DPD 61-90": "#F4511E",
    "DPD 90+": "#D32F2F",
}

TRANSITION_BUCKETS = [
    "Current (0 DPD)",
    "DPD 1-30",
    "DPD 31-60",
    "DPD 61-90",
    "DPD 90+",
]


def _format_month_label(month_str: str) -> str:
    parsed = pd.to_datetime(f"{month_str}-01", errors="coerce")
    return parsed.strftime("%b-%Y") if pd.notna(parsed) else month_str


def _previous_quarter_end_month(period_key: str) -> str | None:
    normalized = str(period_key).strip()
    if len(normalized) != 7:
        normalized = _format_snapshot_label(normalized)
    try:
        month_period = pd.Period(normalized, freq="M")
    except Exception:
        return None
    prev_quarter = month_period.asfreq("Q") - 1
    return prev_quarter.asfreq("M", how="end").strftime("%Y-%m")




def display_metric_3(data: dict) -> None:
    view = st.radio(
        "Select View",
        ["Monthly", "Quarterly"],
        horizontal=True,
    )

    dataset = (
        data["m3_monthly"]
        if view == "Monthly"
        else data["m3_quarterly"]
    )

    df = pd.DataFrame(
        {
            "Period": dataset["periods"],
            "EMI Due": dataset["emi_due_cr"],
            "Amount Collected": dataset["amount_collected_cr"],
            "Efficiency Rate": dataset["efficiency_rate_pct"],
        }
    )

    df["Period"] = df["Period"].astype(str)

    bars_df = df.melt(
        id_vars=["Period"],
        value_vars=["EMI Due", "Amount Collected"],
        var_name="Metric",
        value_name="Value",
    )

    bars = (
        alt.Chart(bars_df)
        .mark_bar(size=18)
        .encode(
            x=alt.X(
                "Period:N",
                title="Period",
                axis=alt.Axis(labelAngle=-45),
            ),
            xOffset="Metric:N",
            y=alt.Y(
                "Value:Q",
                title="INR Crore",
            ),
            color=alt.Color(
                "Metric:N",
                scale=alt.Scale(
                    domain=["EMI Due", "Amount Collected"],
                    range=["#4682B4", "#008080"],
                ),
                legend=alt.Legend(title=""),
            ),
            tooltip=[
                "Period",
                "Metric",
                alt.Tooltip("Value:Q", format=".2f"),
            ],
        )
        .properties(height=500)
    )

    line = (
        alt.Chart(df)
        .mark_line(
            color="#FF8C00",
            strokeWidth=3,
            point={
                "filled": True,
                "size": 60,
            },
        )
        .encode(
            x=alt.X("Period:N"),
            y=alt.Y(
                "Efficiency Rate:Q",
                title="Efficiency Rate (%)",
                axis=alt.Axis(
                    orient="right",
                    titleColor="#FF8C00",
                    labelColor="#FF8C00",
                ),
                scale=alt.Scale(domain=[0, 120]),
            ),
            tooltip=[
                "Period",
                alt.Tooltip("Efficiency Rate:Q", format=".1f"),
            ],
        )
    )

    labels_df = df.iloc[::6].copy()

    labels = (
        alt.Chart(labels_df)
        .mark_text(
            dy=-15,
            color="#FF8C00",
            fontSize=10,
            fontWeight="bold",
        )
        .encode(
            x=alt.X("Period:N"),
            y=alt.Y("Efficiency Rate:Q"),
            text=alt.Text(
                "Efficiency Rate:Q",
                format=".1f",
            ),
        )
    )

    chart = (
        alt.layer(
            bars,
            line,
            labels,
        )
        .resolve_scale(
            y="independent",
        )
        .configure_axis(
            grid=True,
        )
    )

    st.altair_chart(
        chart,
        use_container_width=True,
    )


def display_metric_3_interactive(
    session_path: Path | None,
    collections_views_path: str | None,
    collections_ts_base_path: str | None,
    fallback_monthly: dict,
    fallback_quarterly: dict,
) -> None:
    fallback_data = {
        "m3_monthly": fallback_monthly,
        "m3_quarterly": fallback_quarterly,
    }

    try:
        views_artifact_path = _resolve_session_artifact_path(
            session_path,
            collections_views_path,
            "collections_views.json",
        )
        if views_artifact_path and views_artifact_path.exists():
            views_payload = _load_collections_views_cached(
                str(views_artifact_path),
                views_artifact_path.stat().st_mtime,
            )
            if views_payload.get("m3_monthly", {}).get("periods"):
                display_metric_3(
                    {
                        "m3_monthly": views_payload.get("m3_monthly", {}),
                        "m3_quarterly": views_payload.get("m3_quarterly", {}),
                    }
                )
                return

        base_artifact_path = _resolve_session_artifact_path(
            session_path,
            collections_ts_base_path,
            "collections_time_series_base.parquet",
        )
        if base_artifact_path and base_artifact_path.exists():
            live_data = _compute_metric_3_from_base_cached(
                str(base_artifact_path),
                base_artifact_path.stat().st_mtime,
            )
            display_metric_3(live_data)
            return

    except Exception:
        pass

    db_path = session_path / "portfolio.duckdb" if session_path else None
    if not db_path or not db_path.exists():
        display_metric_3(fallback_data)
        return

    con = None
    try:
        db_path_str = str(db_path)
        db_mtime = db_path.stat().st_mtime
        con = duckdb.connect(db_path_str, read_only=True)
        available_tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "loans_clean" not in available_tables or "schedule_clean" not in available_tables:
            display_metric_3(fallback_data)
            return

        live_data = _compute_metric_3_cached(db_path_str, db_mtime)
        display_metric_3(live_data)
    except Exception:
        display_metric_3(fallback_data)
    finally:
        if con is not None:
            con.close()


def display_metric_4(data: dict) -> None:
    available_months = data.get("available_months", [])
    series = data.get("series", {})
    selectable_months = [month for month in available_months if month in series] or list(series.keys())

    if not selectable_months or not series:
        st.info("Metric 4 is unavailable for this dataset because a prior month-end DPD snapshot is required.")
        return

    default_month = data.get("default_month")
    default_index = (
        selectable_months.index(default_month)
        if default_month in selectable_months
        else len(selectable_months) - 1
    )

    selected_month = st.selectbox(
        "Reporting Month",
        options=selectable_months,
        index=default_index,
        format_func=_format_month_label,
        key="metric_4_month_selector_1",
    )

    dataset = series[selected_month]
    df = pd.DataFrame(
        {
            "DPD Bucket": dataset["buckets"],
            "Efficiency Rate (%)": dataset["efficiency_rate_pct"],
            "EMI Due (INR Cr)": dataset.get("emi_due_cr", [0.0] * len(dataset["buckets"])),
            "Amount Collected (INR Cr)": dataset.get("amount_collected_cr", [0.0] * len(dataset["buckets"])),
        }
    )
    df["label"] = df["Efficiency Rate (%)"].map(lambda value: f"{value:.1f}%")

    x_max = max(120.0, float(df["Efficiency Rate (%)"].max() or 0.0) * 1.15)

    bars = (
        alt.Chart(df)
        .mark_bar(size=28)
        .encode(
            y=alt.Y(
                "DPD Bucket:N",
                sort=dataset["buckets"],
                title="DPD Bucket",
            ),
            x=alt.X(
                "Efficiency Rate (%):Q",
                title="Collections Efficiency Rate (%)",
                scale=alt.Scale(domain=[0, x_max]),
            ),
            color=alt.Color(
                "DPD Bucket:N",
                scale=alt.Scale(
                    domain=list(DPD_BUCKET_COLORS.keys()),
                    range=list(DPD_BUCKET_COLORS.values()),
                ),
                legend=None,
            ),
            tooltip=[
                "DPD Bucket",
                alt.Tooltip("Efficiency Rate (%):Q", format=".1f"),
                alt.Tooltip("EMI Due (INR Cr):Q", format=".2f"),
                alt.Tooltip("Amount Collected (INR Cr):Q", format=".2f"),
            ],
        )
    )

    labels = (
        alt.Chart(df)
        .mark_text(
            align="left",
            baseline="middle",
            dx=6,
            color="#1F2937",
            fontSize=11,
            fontWeight="bold",
        )
        .encode(
            y=alt.Y("DPD Bucket:N", sort=dataset["buckets"]),
            x=alt.X("Efficiency Rate (%):Q"),
            text="label:N",
        )
    )

    reference_line = alt.Chart(pd.DataFrame({"threshold": [100]})).mark_rule(
        color="#6B7280",
        strokeDash=[6, 4],
        strokeWidth=2,
    ).encode(x="threshold:Q")

    chart = (
        alt.layer(bars, reference_line, labels)
        .properties(height=320)
        .configure_axis(grid=True)
    )

    st.caption(
        f"Reporting month: {_format_month_label(selected_month)}. "
        "DPD bucket is assigned using the prior month-end snapshot, per the spec."
    )
    st.altair_chart(chart, use_container_width=True)


def display_metric_4_interactive(
    session_path: Path | None,
    collections_views_path: str | None,
    collections_bucket_base_path: str | None,
    fallback_data: dict,
) -> None:
    try:
        views_artifact_path = _resolve_session_artifact_path(
            session_path,
            collections_views_path,
            "collections_views.json",
        )
        bucket_artifact_path = _resolve_session_artifact_path(
            session_path,
            collections_bucket_base_path,
            "collections_bucket_base.parquet",
        )

        views_payload = {}
        available_months: list[str] = []
        recent_views: dict = {}
        default_month = None
        if views_artifact_path and views_artifact_path.exists():
            views_payload = _load_collections_views_cached(
                str(views_artifact_path),
                views_artifact_path.stat().st_mtime,
            )
            m4_payload = views_payload.get("m4", {})
            available_months = m4_payload.get("available_months", [])
            recent_views = m4_payload.get("recent_views", {})
            default_month = m4_payload.get("default_month")

        if not available_months and bucket_artifact_path and bucket_artifact_path.exists():
            bucket_base_df = _load_collections_bucket_base_cached(
                str(bucket_artifact_path),
                bucket_artifact_path.stat().st_mtime,
            )
            if not bucket_base_df.empty:
                available_months = sorted(bucket_base_df["selected_month"].astype(str).unique().tolist())
                default_month = available_months[-1] if available_months else None

        if available_months:
            default_index = (
                available_months.index(default_month)
                if default_month in available_months
                else len(available_months) - 1
            )
            selected_month = st.selectbox(
                "Reporting Month",
                options=available_months,
                index=default_index,
                format_func=_format_month_label,
                key="metric_4_month_selector_2",
            )

            if selected_month in recent_views:
                display_metric_4(
                    {
                        "available_months": available_months,
                        "default_month": default_month,
                        "series": {selected_month: recent_views[selected_month]},
                    }
                )
                return

            cache_path = _metric_4_view_cache_path(session_path, selected_month)
            if cache_path and cache_path.exists():
                payload = _load_metric_4_view_file_cached(
                    str(cache_path),
                    cache_path.stat().st_mtime,
                )
                display_metric_4(
                    {
                        "available_months": available_months,
                        "default_month": default_month,
                        "series": {selected_month: payload},
                    }
                )
                return

            if bucket_artifact_path and bucket_artifact_path.exists():
                payload = _compute_metric_4_from_base_cached(
                    str(bucket_artifact_path),
                    bucket_artifact_path.stat().st_mtime,
                    selected_month,
                )
                _persist_metric_4_view(session_path, selected_month, payload)
                display_metric_4(
                    {
                        "available_months": available_months,
                        "default_month": default_month,
                        "series": {selected_month: payload},
                    }
                )
                return

        db_path = session_path / "portfolio.duckdb" if session_path else None
        if not db_path or not db_path.exists():
            display_metric_4(fallback_data)
            return

        con = duckdb.connect(str(db_path), read_only=True)
        available_tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "schedule_clean" not in available_tables:
            display_metric_4(fallback_data)
            return
        live_data = metric_4_collections_by_dpd_all_months(con)
        display_metric_4(live_data if live_data.get("available_months") else fallback_data)
    except Exception:
        display_metric_4(fallback_data)
    finally:
        if "con" in locals() and con is not None:
            con.close()


def _format_snapshot_label(label: str | None) -> str:
    if not label or label == "N/A":
        return "N/A"
    parsed = pd.to_datetime(label, errors="coerce")
    if pd.notna(parsed):
        return parsed.strftime("%b-%Y")
    return str(label)


def _matrix_cell_style(
    value: float,
    row_idx: int,
    col_idx: int,
    max_value: float,
) -> str:

    # Normalize value to 0-1
    intensity = 0 if max_value <= 0 else min(abs(value) / max_value, 1.0)

    # Get OrRd colormap
    cmap = cm.get_cmap("OrRd")

    # RGBA values in range 0-1
    r, g, b, _ = cmap(intensity)

    # Convert to 0-255 RGB
    red = int(r * 255)
    green = int(g * 255)
    blue = int(b * 255)

    text_color = "#111827" if intensity < 0.6 else "#FFFFFF"
    font_weight = "700" if row_idx == col_idx else "600"

    return (
        f"background-color: rgb({red}, {green}, {blue}); "
        f"color: {text_color}; font-weight: {font_weight};"
    )


def _display_transition_matrix(
    data: dict,
    *,
    value_format: str,
    value_caption: str,
) -> None:
    if not data or "matrix" not in data or "buckets" not in data:
        st.info("No data available.")
        return

    buckets = data["buckets"]
    matrix_df = pd.DataFrame(
        data["matrix"],
        index=buckets,
        columns=buckets,
    )
    matrix_df["Row Total"] = data.get("row_totals", matrix_df.sum(axis=1).round(2).tolist())
    totals_row = data.get("col_totals", matrix_df[buckets].sum(axis=0).round(2).tolist()) + [
        round(sum(data.get("row_totals", matrix_df[buckets].sum(axis=1).tolist())), 2)
    ]
    display_df = pd.concat(
        [
            matrix_df,
            pd.DataFrame([totals_row], index=["Column Total"], columns=matrix_df.columns),
        ]
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Time Window Type**")
        st.caption(data.get("window_type", "monthly").replace("_", " ").title())
    with col2:
        st.markdown("**Start Period**")
        st.caption(_format_snapshot_label(data.get("start_label")))
    with col3:
        st.markdown("**End Period**")
        st.caption(_format_snapshot_label(data.get("end_label")))

    if data.get("window_type") == "n_month_avg":
        st.caption(
            f"Averaging window: {data.get('averaging_window_months', 1)} months"
        )

    max_core_value = float(matrix_df[buckets].to_numpy().max()) if not matrix_df.empty else 0.0

    def _style_transition_matrix(df: pd.DataFrame) -> pd.DataFrame:
        styled = pd.DataFrame("", index=df.index, columns=df.columns)
        for row_pos, row_name in enumerate(df.index):
            for col_pos, col_name in enumerate(df.columns):
                if row_name == "Column Total" or col_name == "Row Total":
                    styled.loc[row_name, col_name] = (
                        "background-color: #E5E7EB; color: #111827; font-weight: 700;"
                    )
                elif col_name == "Column Total":
                    styled.loc[row_name, col_name] = (
                        "background-color: #E5E7EB; color: #111827; font-weight: 700;"
                    )
                else:
                    styled.loc[row_name, col_name] = _matrix_cell_style(
                        float(df.loc[row_name, col_name]),
                        row_pos,
                        col_pos,
                        max_core_value,
                    )
        return styled

    styled_df = (
        display_df.style
        .format(value_format)
        .apply(_style_transition_matrix, axis=None)
    )

    st.caption(value_caption)
    st.dataframe(styled_df, use_container_width=True)


def _quarter_label(snapshot_label: str) -> str:
    parsed = pd.to_datetime(snapshot_label, errors="coerce")
    if pd.isna(parsed):
        return snapshot_label
    quarter = ((parsed.month - 1) // 3) + 1
    return f"Q{quarter}-{parsed.year}"


@st.cache_data(show_spinner=False)
def _load_transition_base_cached(
    parquet_path_str: str,
    parquet_mtime: float,
) -> pd.DataFrame:
    return pd.read_parquet(parquet_path_str)


@st.cache_data(show_spinner=False)
def _load_collections_time_series_base_cached(
    parquet_path_str: str,
    parquet_mtime: float,
) -> pd.DataFrame:
    return pd.read_parquet(parquet_path_str)


@st.cache_data(show_spinner=False)
def _load_collections_bucket_base_cached(
    parquet_path_str: str,
    parquet_mtime: float,
) -> pd.DataFrame:
    return pd.read_parquet(parquet_path_str)


@st.cache_data(show_spinner=False)
def _load_cohort_repayment_base_cached(
    parquet_path_str: str,
    parquet_mtime: float,
) -> pd.DataFrame:
    return pd.read_parquet(parquet_path_str)


@st.cache_data(show_spinner=False)
def _load_transition_views_cached(
    json_path_str: str,
    json_mtime: float,
) -> dict:
    return json.loads(Path(json_path_str).read_text())


@st.cache_data(show_spinner=False)
def _load_collections_views_cached(
    json_path_str: str,
    json_mtime: float,
) -> dict:
    return json.loads(Path(json_path_str).read_text())


@st.cache_data(show_spinner=False)
def _load_cohort_repayment_view_cached(
    json_path_str: str,
    json_mtime: float,
) -> dict:
    return json.loads(Path(json_path_str).read_text())


@st.cache_data(show_spinner=False)
def _compute_transition_matrices_cached(
    parquet_path_str: str,
    parquet_mtime: float,
    window_type: str,
    selected_end: str,
    averaging_window_months: int,
) -> tuple[dict, dict, dict, dict]:
    base_df = _load_transition_base_cached(parquet_path_str, parquet_mtime)
    return transition_matrices_from_base(
        base_df,
        window_type=window_type,
        selected_end=selected_end,
        averaging_window_months=averaging_window_months,
    )


@st.cache_data(show_spinner=False)
def _compute_metric_3_from_base_cached(
    parquet_path_str: str,
    parquet_mtime: float,
) -> dict:
    base_df = _load_collections_time_series_base_cached(parquet_path_str, parquet_mtime)
    return {
        "m3_monthly": collections_time_series_from_base(base_df, granularity="monthly"),
        "m3_quarterly": collections_time_series_from_base(base_df, granularity="quarterly"),
    }


@st.cache_data(show_spinner=False)
def _compute_metric_4_from_base_cached(
    parquet_path_str: str,
    parquet_mtime: float,
    selected_month: str,
) -> dict:
    base_df = _load_collections_bucket_base_cached(parquet_path_str, parquet_mtime)
    return metric_4_from_base(base_df, selected_month=selected_month)


@st.cache_data(show_spinner=False)
def _compute_metric_9_from_base_cached(
    parquet_path_str: str,
    parquet_mtime: float,
) -> dict:
    base_df = _load_cohort_repayment_base_cached(parquet_path_str, parquet_mtime)
    return cohort_repayment_from_base(base_df)


@st.cache_data(show_spinner=False)
def _compute_metric_9_cached(
    db_path_str: str,
    db_mtime: float,
) -> dict:
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        return dict(metric_9_cohort_repayment(con, has_schedule=True))
    finally:
        con.close()


@st.cache_data(show_spinner=False)
def _compute_metric_3_cached(
    db_path_str: str,
    db_mtime: float,
) -> dict:
    con = duckdb.connect(db_path_str, read_only=True)
    try:
        return {
            "m3_monthly": dict(metric_3_collections_ts(con, granularity="monthly")),
            "m3_quarterly": dict(metric_3_collections_ts(con, granularity="quarterly")),
        }
    finally:
        con.close()


def display_metric_5(data: dict) -> None:
    _display_transition_matrix(
        data,
        value_format="{:.2f}",
        value_caption=(
            "Rows show starting DPD bucket, columns show ending DPD bucket. "
            "Values are Principal Outstanding in INR Crore."
        ),
    )


def display_metric_6(data: dict) -> None:
    _display_transition_matrix(
        data,
        value_format="{:.1f}%",
        value_caption=(
            "Rows show starting DPD bucket, columns show ending DPD bucket. "
            "Values are percentage of starting POS. Diagonal cells represent stabilisation rate."
        ),
    )


def display_metric_7(data: dict) -> None:
    is_avg_view = data.get("window_type") == "n_month_avg"
    _display_transition_matrix(
        data,
        value_format="{:.1f}" if is_avg_view else "{:.0f}",
        value_caption=(
            "Rows show starting DPD bucket, columns show ending DPD bucket. "
            "Values are loan counts."
        ),
    )


def display_metric_8(data: dict) -> None:
    _display_transition_matrix(
        data,
        value_format="{:.1f}%",
        value_caption=(
            "Rows show starting DPD bucket, columns show ending DPD bucket. "
            "Values are percentage of starting loan count."
        ),
    )


def display_metric_9(data: dict) -> None:
    cohorts = data.get("cohorts", [])
    mob_axis = data.get("mob_axis", [])
    repayment_rates = data.get("repayment_rates", {})

    if not cohorts or not mob_axis or not repayment_rates:
        st.info("Metric 9 is unavailable for this dataset.")
        return

    default_cohorts = cohorts[-6:] if len(cohorts) > 6 else cohorts
    selected_cohorts = st.multiselect(
        "Cohorts to Display",
        options=cohorts,
        default=default_cohorts,
        format_func=_format_month_label,
        key="metric_9_cohort_selector",
    )

    if not selected_cohorts:
        st.info("Select at least one cohort to display the chart.")
        return

    cohort_rows: list[dict] = []
    for cohort in selected_cohorts:
        rates = repayment_rates.get(cohort, [])
        for mob, rate in zip(mob_axis, rates):
            if rate is None:
                continue
            cohort_rows.append(
                {
                    "MOB": mob,
                    "Repayment Rate (%)": float(rate),
                    "Series": _format_month_label(cohort),
                }
            )

    if not cohort_rows:
        st.info("No repayment data available for the selected cohorts.")
        return

    cohort_df = pd.DataFrame(cohort_rows)

    line_chart = (
        alt.Chart(cohort_df)
        .mark_line(point=True, strokeWidth=3)
        .encode(
            x=alt.X("MOB:Q", title="Month on Book (MOB)"),
            y=alt.Y("Repayment Rate (%):Q", title="Cumulative Principal Repayment Rate (%)"),
            color=alt.Color("Series:N", title="Cohort"),
            tooltip=[
                alt.Tooltip("Series:N", title="Cohort"),
                alt.Tooltip("MOB:Q", format=".0f"),
                alt.Tooltip("Repayment Rate (%):Q", format=".2f"),
            ],
        )
        .properties(height=420)
    )

    chart = line_chart
    target_curve = data.get("target_curve")
    if data.get("has_target_curve") and target_curve:
        target_df = pd.DataFrame(
            {
                "MOB": mob_axis,
                "Repayment Rate (%)": target_curve,
            }
        )
        target_line = (
            alt.Chart(target_df)
            .mark_line(strokeDash=[8, 4], color="#6B7280", strokeWidth=3)
            .encode(
                x=alt.X("MOB:Q"),
                y=alt.Y("Repayment Rate (%):Q"),
                tooltip=[
                    alt.Tooltip("MOB:Q", format=".0f"),
                    alt.Tooltip("Repayment Rate (%):Q", format=".2f", title="Target Rate (%)"),
                ],
            )
        )
        chart = alt.layer(line_chart, target_line)
        st.caption("Dashed line shows the target repayment curve from the amortisation schedule.")

    st.altair_chart(chart, use_container_width=True)


def display_metric_9_interactive(
    session_path: Path | None,
    cohort_view_path: str | None,
    cohort_base_path: str | None,
    fallback_data: dict,
) -> None:
    try:
        view_artifact_path = _resolve_session_artifact_path(
            session_path,
            cohort_view_path,
            "cohort_repayment_view.json",
        )
        if view_artifact_path and view_artifact_path.exists():
            view_data = _load_cohort_repayment_view_cached(
                str(view_artifact_path),
                view_artifact_path.stat().st_mtime,
            )
            if view_data.get("cohorts"):
                display_metric_9(view_data)
                return

        base_artifact_path = _resolve_session_artifact_path(
            session_path,
            cohort_base_path,
            "cohort_repayment_base.parquet",
        )
        if base_artifact_path and base_artifact_path.exists():
            base_data = _compute_metric_9_from_base_cached(
                str(base_artifact_path),
                base_artifact_path.stat().st_mtime,
            )
            if base_data.get("cohorts"):
                display_metric_9(base_data)
                return
    except Exception:
        pass

    db_path = session_path / "portfolio.duckdb" if session_path else None
    if not db_path or not db_path.exists():
        display_metric_9(fallback_data)
        return

    con = None
    try:
        db_path_str = str(db_path)
        db_mtime = db_path.stat().st_mtime
        con = duckdb.connect(db_path_str, read_only=True)
        available_tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        required_tables = {"loans_clean", "schedule_clean"}
        if not required_tables.issubset(available_tables):
            st.warning(
                "Metric 9 cannot be rendered for this session because the session database is incomplete. "
                "This usually happens when the run failed partway through. Please switch to a successful session or rerun."
            )
            if fallback_data.get("cohorts"):
                display_metric_9(fallback_data)
            return
        live_data = _compute_metric_9_cached(db_path_str, db_mtime)
        if live_data.get("cohorts"):
            display_metric_9(live_data)
            return

        if fallback_data.get("cohorts"):
            display_metric_9(fallback_data)
            return

        st.info(
            "Metric 9 is unavailable for this session because no usable cohort payment history was found "
            "after validation."
        )
    except Exception:
        display_metric_9(fallback_data)
    finally:
        if con is not None:
            con.close()


def _render_transition_controls(
    snapshot_options: dict[str, list[str]],
) -> tuple[str, str | None, int]:
    monthly_options = snapshot_options.get("monthly", [])
    quarterly_options = snapshot_options.get("quarterly", [])
    avg_options = monthly_options

    if not monthly_options:
        return ("monthly", None, 1)

    window_type_label = st.radio(
        "Time Window Type",
        ["Monthly", "Quarterly", "N-Month Average"],
        horizontal=True,
        key="transition_window_type",
    )

    col_period, col_avg = st.columns([2, 1])
    window_type = "monthly"
    selected_end = monthly_options[-1]
    averaging_window_months = 1

    with col_period:
        if window_type_label == "Quarterly":
            if not quarterly_options:
                st.info("Quarterly view is unavailable because there are not enough quarter-end snapshots.")
                return ("quarterly", None, 1)
            selected_end = st.selectbox(
                "Period Selector",
                options=quarterly_options,
                format_func=_quarter_label,
                index=len(quarterly_options) - 1,
                key="transition_quarter_selector",
            )
            window_type = "quarterly"
        elif window_type_label == "N-Month Average":
            selected_end = st.selectbox(
                "Period Selector",
                options=avg_options,
                format_func=_format_snapshot_label,
                index=len(avg_options) - 1,
                key="transition_avg_period_selector",
            )
            window_type = "n_month_avg"
        else:
            selected_end = st.selectbox(
                "Period Selector",
                options=monthly_options,
                format_func=_format_snapshot_label,
                index=len(monthly_options) - 1,
                key="transition_month_selector",
            )

    with col_avg:
        if window_type_label == "N-Month Average":
            max_window = min(12, len(avg_options))
            averaging_window_months = st.selectbox(
                "Averaging Window",
                options=[n for n in (3, 6, 12) if n <= max_window] or list(range(1, max_window + 1)),
                index=0,
                key="transition_avg_window_selector",
            )
        else:
            st.markdown("**Averaging Window**")
            st.caption("Not applicable")

    return (window_type, selected_end, averaging_window_months)


def _resolve_session_artifact_path(
    session_path: Path | None,
    manifest_path: str | None,
    default_filename: str,
) -> Path | None:
    if session_path:
        session_candidate = session_path / "artifacts" / default_filename
        if session_candidate.exists():
            return session_candidate

    if manifest_path:
        candidate = Path(manifest_path)
        if candidate.is_absolute() and candidate.exists():
            return candidate
        repo_root = Path(__file__).resolve().parents[2]
        repo_candidate = repo_root / candidate
        if repo_candidate.exists():
            return repo_candidate

    return None


def _metric_4_view_cache_path(
    session_path: Path | None,
    selected_month: str,
) -> Path | None:
    if not session_path:
        return None
    return session_path / "artifacts" / "collections_views" / f"metric4__{selected_month}.json"


@st.cache_data(show_spinner=False)
def _load_metric_4_view_file_cached(
    json_path_str: str,
    json_mtime: float,
) -> dict:
    return json.loads(Path(json_path_str).read_text())


def _persist_metric_4_view(
    session_path: Path | None,
    selected_month: str,
    payload: dict,
) -> None:
    cache_path = _metric_4_view_cache_path(session_path, selected_month)
    if not cache_path or cache_path.exists():
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2))


def _lookup_transition_view_from_cache(
    transition_views: dict,
    *,
    window_type: str,
    selected_end: str,
    averaging_window_months: int,
) -> tuple[dict, dict, dict, dict] | None:
    recent_views = transition_views.get("recent_views", {})
    if window_type == "monthly":
        payload = recent_views.get("monthly", {}).get(selected_end)
    elif window_type == "quarterly":
        payload = recent_views.get("quarterly", {}).get(selected_end)
    else:
        payload = recent_views.get("n_month_avg", {}).get(
            f"{averaging_window_months}_{selected_end}"
        )

    if not payload:
        return None

    return (
        payload.get("m5", {}),
        payload.get("m6", {}),
        payload.get("m7", {}),
        payload.get("m8", {}),
    )


def _transition_view_cache_path(
    session_path: Path | None,
    *,
    window_type: str,
    selected_end: str,
    averaging_window_months: int,
) -> Path | None:
    if not session_path:
        return None
    safe_end = selected_end.replace("/", "-")
    if window_type == "n_month_avg":
        filename = f"{window_type}__{averaging_window_months}__{safe_end}.json"
    else:
        filename = f"{window_type}__{safe_end}.json"
    return session_path / "artifacts" / "transition_views" / filename


@st.cache_data(show_spinner=False)
def _load_transition_view_file_cached(
    json_path_str: str,
    json_mtime: float,
) -> tuple[dict, dict, dict, dict]:
    payload = json.loads(Path(json_path_str).read_text())
    return (
        payload.get("m5", {}),
        payload.get("m6", {}),
        payload.get("m7", {}),
        payload.get("m8", {}),
    )


def _persist_transition_view(
    session_path: Path | None,
    *,
    window_type: str,
    selected_end: str,
    averaging_window_months: int,
    m5: dict,
    m6: dict,
    m7: dict,
    m8: dict,
) -> None:
    cache_path = _transition_view_cache_path(
        session_path,
        window_type=window_type,
        selected_end=selected_end,
        averaging_window_months=averaging_window_months,
    )
    if not cache_path or cache_path.exists():
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "m5": m5,
                "m6": m6,
                "m7": m7,
                "m8": m8,
            },
            indent=2,
        )
    )


def display_metrics_5_and_6_interactive(
    session_path: Path | None,
    transition_artifact_path: str | None,
    transition_views_path: str | None,
    fallback_m5: dict,
    fallback_m6: dict,
    fallback_m7: dict,
    fallback_m8: dict,
) -> None:
    tab_labels = [
        "Metric 5: INR Amount",
        "Metric 6: % of POS",
        "Metric 7: Loan Count",
        "Metric 8: % of Loan Count",
    ]

    def _render_tabs(m5_data: dict, m6_data: dict, m7_data: dict, m8_data: dict) -> None:
        tabs = st.tabs(tab_labels)
        with tabs[0]:
            display_metric_5(m5_data)
        with tabs[1]:
            display_metric_6(m6_data)
        with tabs[2]:
            display_metric_7(m7_data)
        with tabs[3]:
            display_metric_8(m8_data)

    base_artifact_path = _resolve_session_artifact_path(
        session_path,
        transition_artifact_path,
        "transition_base.parquet",
    )
    views_artifact_path = _resolve_session_artifact_path(
        session_path,
        transition_views_path,
        "transition_views.json",
    )

    transition_views = {}
    snapshot_options = {"monthly": [], "quarterly": []}
    if views_artifact_path and views_artifact_path.exists():
        transition_views = _load_transition_views_cached(
            str(views_artifact_path),
            views_artifact_path.stat().st_mtime,
        )
        snapshot_options = {
            "monthly": transition_views.get("available_monthly_periods", []),
            "quarterly": transition_views.get("available_quarterly_periods", []),
        }

    if not snapshot_options["monthly"] and base_artifact_path and base_artifact_path.exists():
        transition_base_df = _load_transition_base_cached(
            str(base_artifact_path),
            base_artifact_path.stat().st_mtime,
        )
        snapshot_options = transition_snapshot_options_from_base(transition_base_df)

    if not snapshot_options["monthly"]:
        _render_tabs(fallback_m5, fallback_m6, fallback_m7, fallback_m8)
        return

    try:
        window_type, selected_end, averaging_window_months = _render_transition_controls(snapshot_options)
        if not selected_end:
            _render_tabs(fallback_m5, fallback_m6, fallback_m7, fallback_m8)
            return

        cached_view = _lookup_transition_view_from_cache(
            transition_views,
            window_type=window_type,
            selected_end=selected_end,
            averaging_window_months=averaging_window_months,
        )
        if cached_view:
            _render_tabs(*cached_view)
            return

        cache_path = _transition_view_cache_path(
            session_path,
            window_type=window_type,
            selected_end=selected_end,
            averaging_window_months=averaging_window_months,
        )
        if cache_path and cache_path.exists():
            materialized_view = _load_transition_view_file_cached(
                str(cache_path),
                cache_path.stat().st_mtime,
            )
            _render_tabs(*materialized_view)
            return

        if not base_artifact_path or not base_artifact_path.exists():
            _render_tabs(fallback_m5, fallback_m6, fallback_m7, fallback_m8)
            return

        m5_live, m6_live, m7_live, m8_live = _compute_transition_matrices_cached(
            str(base_artifact_path),
            base_artifact_path.stat().st_mtime,
            window_type,
            selected_end,
            averaging_window_months,
        )
        _persist_transition_view(
            session_path,
            window_type=window_type,
            selected_end=selected_end,
            averaging_window_months=averaging_window_months,
            m5=m5_live,
            m6=m6_live,
            m7=m7_live,
            m8=m8_live,
        )
        _render_tabs(m5_live, m6_live, m7_live, m8_live)
    except Exception:
        _render_tabs(fallback_m5, fallback_m6, fallback_m7, fallback_m8)


def display_metrics_container(
    metrics_data: dict,
    session_path: Path | None = None,
):
    m1 = metrics_data.get("m1", {})
    m2 = metrics_data.get("m2", {})
    m3_monthly = metrics_data.get("m3_monthly", {})
    m3_quarterly = metrics_data.get("m3_quarterly", {})
    m4 = metrics_data.get("m4", {})
    m4_latest = metrics_data.get("m4_latest", {})
    m5 = metrics_data.get("m5", {})
    m6 = metrics_data.get("m6", {})
    m7 = metrics_data.get("m7", {})
    m8 = metrics_data.get("m8", {})
    m9 = metrics_data.get("m9", {})
    artifacts = metrics_data.get("artifacts", {})

    # --- M1: Portfolio Snapshot ---
    st.markdown("---")
    st.markdown("## Portfolio Summary Table")
    st.markdown(f"## Snapshot Date: {m1.get('snapshot_date')}")

    m1_dict = {
        "Principal Outstanding": f"INR {m1.get('principal_outstanding_cr', 0)} Cr.",
        "Interest Outstanding": f"INR {m1.get('interest_outstanding_cr', 0)} Cr.",
        "Number of Active Loans": f"{m1.get('n_active_loans', 0)}",
        "Weighted Avg. Interest Rate": f"{m1.get('weighted_avg_interest_rate_pct', 0)} %",
        "Weighted Avg. Tenor": f"{m1.get('weighted_avg_tenor_months', 0)} months",
    }
    m1_table = pd.DataFrame({"Metrics": m1_dict.keys(), "Values": m1_dict.values()})
    m1_table["Values"] = m1_table["Values"].astype(str)

    st.table(m1_table)

    # --- M2: POS Distribution by DPD Bucket - Latest Month-End ---
    st.markdown("---")
    st.markdown("## POS Distribution by DPD Bucket")
    m2_pos_cr = m2.get("pos_cr", [])
    m2_pos_pct = m2.get("pos_pct", [])
    npl_ratio = (
        (m2_pos_cr[-1] / sum(m2_pos_cr) * 100)
        if m2_pos_cr and sum(m2_pos_cr) > 0
        else 0
    )

    if m2 and "buckets" in m2 and "pos_cr" in m2:
        df_m2 = pd.DataFrame({
                "DPD Bucket": m2["buckets"],
                "Principal Outstanding (INR)": m2["pos_cr"],
                "Percentage of Total Portfolio POS (%)": m2["pos_pct"],
            })
        colors = ['#008000', '#FFFF00', '#FFBF00', '#FFA500', '#FF0000']
        chart = alt.Chart(df_m2).mark_bar().encode(
            x=alt.X("DPD Bucket:N", title="DPD Bucket"),
            y=alt.Y("Principal Outstanding (INR):Q"),
            color=alt.Color(
                "DPD Bucket:N",
                scale=alt.Scale(range=colors),
                legend=None
            ),
            tooltip=[
                "DPD Bucket",
                "Principal Outstanding (INR)",
                "Percentage of Total Portfolio POS (%)"
            ]
        )
        st.altair_chart(chart, use_container_width=True)


    # --- M3: Overall Collections Efficienty - Time Series ---
    st.markdown("---")
    st.markdown("## Overall Collections Efficiency - Time Series")
    display_metric_3_interactive(
        session_path,
        artifacts.get("collections_views"),
        artifacts.get("collections_time_series_base"),
        m3_monthly,
        m3_quarterly,
    )

    # --- M4: Collections Efficiency by DPD Bucket ---
    st.markdown("---")
    st.markdown("## Collections Efficiency by DPD Bucket")
    if m4:
        display_metric_4_interactive(
            session_path,
            artifacts.get("collections_views"),
            artifacts.get("collections_bucket_base"),
            m4,
        )
    elif m4_latest and "buckets" in m4_latest:
        display_metric_4_interactive(
            session_path,
            artifacts.get("collections_views"),
            artifacts.get("collections_bucket_base"),
            {
                "available_months": [m4_latest.get("selected_month")],
                "default_month": m4_latest.get("selected_month"),
                "series": {
                    m4_latest.get("selected_month"): m4_latest,
                },
            },
        )
    else:
        st.info("No data available.")

    # --- M5 + M6 + M7 + M8: Transition Matrices ---
    st.markdown("---")
    st.markdown("## Transition Matrices")
    display_metrics_5_and_6_interactive(
        session_path,
        artifacts.get("transition_base"),
        artifacts.get("transition_views"),
        m5,
        m6,
        m7,
        m8,
    )

    # --- M9: Principal Repayment Rate by Cohort ---
    st.markdown("---")
    st.markdown("## Principal Repayment Rate by Cohort")
    display_metric_9_interactive(
        session_path,
        artifacts.get("cohort_repayment_view"),
        artifacts.get("cohort_repayment_base"),
        m9,
    )
            
    # with col_d:
    #     st.subheader("M9: Repayment Cohorts (Target Curve)")
    #     m9 = metrics.get("m9", {})
    #     if m9 and "target_curve" in m9:
    #         df_m9 = pd.DataFrame({"MOB": m9.get("mob_axis", []), "Repayment %": m9["target_curve"]})
    #         st.line_chart(data=df_m9, x="MOB", y="Repayment %")
                
    # st.markdown("---")
    # st.subheader("Roll Rate Transition Matrices")
    # tm_tabs = st.tabs(["M5: POS (Value)", "M6: POS (%)", "M7: Loan Count", "M8: Loan Count (%)"])
    
    # for tab, m_key in zip(tm_tabs, ["m5", "m6", "m7", "m8"]):
    #     with tab:
    #         m_data = metrics.get(m_key, {})
    #         if m_data and "matrix" in m_data:
    #             df_matrix = pd.DataFrame(m_data["matrix"], columns=m_data["buckets"], index=m_data["buckets"])
    #             st.dataframe(df_matrix.style.format("{:.2f}"))
    #         else:
    #             st.write("No data available.")
