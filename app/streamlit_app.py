"""Replay app: what the model would have forecast, next to what really happened.

Run with:  uv run streamlit run app/streamlit_app.py
"""

import pandas as pd
import pydeck as pdk
import streamlit as st

from bicing.features import TZ
from bicing.tools import FIRST_DAY, LAST_DAY, Forecaster, local_text, riskiest_stations

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
RED_RGB, AMBER_RGB, BLUE_RGB = [220, 60, 61], [251, 179, 21], [37, 125, 224]
LIGHT_RGB, DARK_RGB = [182, 213, 248], [14, 61, 126]
VIEWS = {"Predicted bikes": None, "Chance of being empty": "probability_empty",
         "Chance of being full": "probability_full"}

st.set_page_config(page_title="Bicing forecast", layout="wide")


@st.cache_resource(show_spinner="Loading data...")
def load_forecaster() -> Forecaster:
    return Forecaster.from_disk()


def bike_colour(bikes: float) -> list[int]:
    if bikes < 1.5:
        return RED_RGB
    return AMBER_RGB if bikes < 5.5 else BLUE_RGB


def shade(probability: float) -> list[int]:
    return [round(a + (b - a) * probability) for a, b in zip(LIGHT_RGB, DARK_RGB)]


def station_map(snapshot: pd.DataFrame, column: str | None, selected: int) -> pdk.Deck:
    data = snapshot.dropna(subset=["lat", "lon"])
    points = pd.DataFrame({
        "station_id": data.station_id.astype(int),
        "name": data["name"],
        "lat": data.lat,
        "lon": data.lon,
        "now": data.bikes_now.astype(int),
        "predicted": data.predicted_bikes.astype(float).round(1),
        "empty": [f"{p:.0%}" for p in data.probability_empty],
        "full": [f"{p:.0%}" for p in data.probability_full],
    })
    if column is None:
        points["colour"] = [bike_colour(v) for v in data.predicted_bikes]
    else:
        points["colour"] = [shade(v) for v in data[column]]
    layers = [
        pdk.Layer("ScatterplotLayer", points, get_position="[lon, lat]", get_fill_color="colour",
                  get_radius=55, radius_min_pixels=3, pickable=True),
        # A ring marks the station shown in the chart.
        pdk.Layer("ScatterplotLayer", points[points.station_id == selected], get_position="[lon, lat]",
                  get_line_color=[20, 20, 20], stroked=True, filled=False, get_radius=120,
                  radius_min_pixels=9, line_width_min_pixels=3),
    ]
    tooltip = {"text": "{station_id}  {name}\nBikes now: {now}\nPredicted: {predicted}\n"
                       "Empty: {empty}   Full: {full}"}
    view = pdk.ViewState(latitude=41.397, longitude=2.17, zoom=11.4)
    return pdk.Deck(layers=layers, initial_view_state=view, tooltip=tooltip, map_style=None)


def risk_table(forecaster: Forecaster, at: str, minutes: int, kind: str) -> None:
    result = riskiest_stations(forecaster, at, minutes, kind=kind, top=10)
    rows = pd.DataFrame([{
        "Station": f"{s['station_id']}  {s['name']}",
        "Bikes now": s["bikes_now"],
        "Predicted bikes": s["predicted_bikes"],
        "Chance": f"{s[f'probability_{kind}']:.0%}",
        "What happened": {True: f"Became {kind}", False: f"Not {kind}", None: "No data"}[s[f"became_{kind}"]],
    } for s in result["stations"]])
    st.dataframe(rows, hide_index=True, width="stretch")


def main() -> None:
    st.title("Bicing forecast for Barcelona")
    st.caption("Replay of past moments the models never trained on. Not live data.")

    try:
        forecaster = load_forecaster()
    except FileNotFoundError as error:
        st.error(f"Missing data. Run the steps in the README first.\n\n{error}")
        return

    names = forecaster.stations["name"].sort_values()
    with st.sidebar:
        day = st.date_input("Date", value=pd.Timestamp("2026-10-20"),
                            min_value=pd.Timestamp(FIRST_DAY), max_value=pd.Timestamp(LAST_DAY))
        times = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
        clock = st.select_slider("Forecast made at", options=times, value="08:00")
        minutes = st.radio("Minutes ahead", [30, 60], horizontal=True)
        view = st.radio("Map colour", list(VIEWS))
        station = st.selectbox("Station for the chart", names.index,
                               index=names.index.get_loc(31) if 31 in names.index else 0,
                               format_func=lambda i: f"{i}  {names[i]}")
    at = f"{day:%Y-%m-%d} {clock}"

    try:
        snapshot = forecaster.snapshot(at, minutes)
    except (ValueError, FileNotFoundError) as error:
        st.error(str(error))
        return

    st.subheader(f"Forecast for {local_text(snapshot.target_time.iloc[0])}")
    if view == "Predicted bikes":
        legend = [(RED_RGB, "0-1 bikes"), (AMBER_RGB, "2-5 bikes"), (BLUE_RGB, "6 or more")]
        dots = "&emsp;".join(f"<span style='color:rgb{tuple(c)}'>●</span> {text}" for c, text in legend)
        st.markdown(f"{dots}&emsp;(predicted, rounded)", unsafe_allow_html=True)
    else:
        st.markdown(f"{view}: darker blue means more likely.")
    st.pydeck_chart(station_map(snapshot, VIEWS[view], station))

    st.subheader(f"{station}  {names[station]}")
    row = snapshot[snapshot.station_id == station]
    if row.empty:
        st.info("This station has no data at the chosen time.")
    else:
        row = row.iloc[0]
        columns = st.columns(5)
        columns[0].metric("Bikes now", int(row.bikes_now))
        columns[1].metric("Predicted", f"{row.predicted_bikes:.1f}")
        columns[2].metric("Actual", "-" if pd.isna(row.actual_bikes) else int(row.actual_bikes))
        columns[3].metric("Chance empty", f"{row.probability_empty:.0%}")
        columns[4].metric("Chance full", f"{row.probability_full:.0%}")

    try:
        history = forecaster.station_day(station, f"{day:%Y-%m-%d}", minutes)
    except ValueError as error:
        st.info(str(error))
    else:
        # Plot each forecast at the time it was about, so the lines are directly comparable.
        series = pd.DataFrame({
            "Time": history.target_time.dt.tz_convert(TZ).dt.tz_localize(None),
            "Actual": history.actual_bikes,
            "Model": history.predicted_bikes,
            "Same as now": history.bikes_now,
        })
        st.line_chart(series, x="Time", y=["Actual", "Model", "Same as now"],
                      color=[BLUE, ORANGE, GREY], y_label="Bikes")
        known = series.dropna(subset=["Actual"])
        if len(known):
            model_error = (known.Model - known.Actual).abs().mean()
            same_error = (known["Same as now"] - known.Actual).abs().mean()
            st.caption(f"Average error for this station on this day: model {model_error:.2f} bikes, "
                       f"same as now {same_error:.2f} bikes. One station and day can differ from the overall result.")

    st.subheader("Stations most at risk")
    st.caption("Stations already empty (or full) are left out.")
    empty_tab, full_tab = st.tabs(["Becoming empty", "Becoming full"])
    with empty_tab:
        risk_table(forecaster, at, minutes, "empty")
    with full_tab:
        risk_table(forecaster, at, minutes, "full")


main()
