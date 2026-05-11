import pandas as pd
import streamlit as st
import altair as alt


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


def display_metrics_container(
    metrics_data: dict
):
    m1 = metrics_data.get("m1", {})
    m2 = metrics_data.get("m2", {})
    m3_monthly = metrics_data.get("m3_monthly", {})
    m3_quarterly = metrics_data.get("m3_quarterly", {})
    m4_latest = metrics_data.get("m4_latest", {})
    m5 = metrics_data.get("m5", {})
    m6 = metrics_data.get("m6", {})
    m7 = metrics_data.get("m7", {})
    m8 = metrics_data.get("m8", {})
    m9 = metrics_data.get("m9", {})

    # --- M1: Portfolio Snapshot ---
    st.markdown("---")
    st.markdown("## Portfolio Summary Table")
    st.markdown(f"## Snapshot Date: {m1.get('snapshot_date')}")

    m1_dict = {
        "Principal Outstanding": f"INR {m1.get('principal_outstanding_cr', 0)} Cr.",
        "Interest Outstanding": f"INR {m1.get('interesting_outstanding_cr', 0)} Cr.",
        "Number of Active Loans": m1.get('n_active_loans', 0),
        "Weighted Avg. Interest Rate": m1.get('weighted_avg_interest_rate_pct', 0),
        "Weighted Avg. Tenor": m1.get('weighted_avg_interest_rate_pct', 0),
    }
    m1_table = pd.DataFrame({"Metrics": m1_dict.keys(), "Values": m1_dict.values()})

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
    display_metric_3({"m3_monthly": m3_monthly, "m3_quarterly": m3_quarterly})

    # --- M4: Collections Efficiency by DPD Bucket ---
    st.markdown("---")
    st.markdown("## Collections Efficiency by DPD Bucket")
    #     m4 = metrics.get("m4_latest", {})
    #     if m4 and "buckets" in m4 and "efficiency_rate_pct" in m4:
    #         df_m4 = pd.DataFrame({"DPD Bucket": m4["buckets"], "Efficiency %": m4["efficiency_rate_pct"]})
    #         st.bar_chart(data=df_m4, x="DPD Bucket", y="Efficiency %")
            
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