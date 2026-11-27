import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    return Path, go, make_subplots, mo, np, pd


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # OSRS: real growth or a hype train?

    Reddit keeps saying that Old School RuneScape has never been healthier.
    This notebook tests a different hypothesis: **player-count records are driven
    by big releases, but the core player base has stopped growing.** Players board
    the hype train for each release, then leave until the next one.

    Outline:

    1. Build a clean weekly series from 2013 to today.
    2. Look at what everyone sees: the peaks.
    3. Strip out the peaks and look at the **floor**.
    4. Measure **volatility** year by year.
    5. Measure what **remains** after each major release.
    """)
    return


@app.cell
def _(Path):
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    OSRS_CSV = PROJECT_ROOT / "data" / "raw" / "osrs" / "osrs_global-2026-11-02.csv"
    RELEASES_CSV = PROJECT_ROOT / "data" / "external" / "releases.csv"
    return OSRS_CSV, RELEASES_CSV


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Data

    Two sources have to be stitched together:

    - **misplaceditems** (Feb 2013 → Oct 2025): weekly average of players online.
    - **osrsplayercount** (Oct 2025 → Nov 2026): one sample every 5 minutes.

    The 5-minute samples contain near-zero values (maintenance, outages, scraper
    failures). A sample is dropped when it falls below half the median of the
    previous 24 hours. Weeks with less than one day's worth of samples are dropped
    too, because their average would depend too much on which hours were sampled.

    ⚠️ The two sources do not overlap, so we cannot directly check that they
    measure the same thing. Levels are consistent on both sides of the junction
    (~140-150k), and the junction is marked on the charts.
    """)
    return


@app.cell
def _(OSRS_CSV, pd):
    raw = pd.read_csv(OSRS_CSV, parse_dates=["timestamp"])
    raw["timestamp"] = raw["timestamp"].dt.tz_convert(None)

    # Historical source: weekly average
    _hist = (
        raw.query("source == 'misplaceditems' and stat == 'avg'")
        .set_index("timestamp")["count"]
        .sort_index()
    )

    # Native source: 5-minute samples, cleaned of outages
    _native = raw.query("source == 'native'").set_index("timestamp")["count"].sort_index()
    _outage = _native < 0.5 * _native.rolling("1D").median()
    native_clean = _native[~_outage]

    # The historical source labels each week by its start date: do the same here
    # (pandas labels a week by its end by default, which would shift everything by a week).
    _weekly = native_clean.resample("W-WED", label="left", closed="left")
    _coverage_days = _weekly.count() * 5 / 60 / 24
    _native_weekly = _weekly.mean().where(_coverage_days >= 1)
    _native_weekly = _native_weekly[_native_weekly.index > _hist.index.max()]

    JUNCTION = _hist.index.max()

    weekly = (
        pd.concat(
            [
                _hist.to_frame("players").assign(source="misplaceditems"),
                _native_weekly.to_frame("players").assign(source="osrsplayercount"),
            ]
        )
        .rename_axis("week")
        .sort_index()
    )

    cleaning_summary = {
        "native samples": len(_native),
        "samples dropped (outages)": int(_outage.sum()),
        "native weeks dropped (coverage < 1 day)": int(
            (_coverage_days[_coverage_days.index > JUNCTION] < 1).sum()
        ),
        "total weeks": int(weekly["players"].notna().sum()),
        "source junction": JUNCTION.date(),
    }
    cleaning_summary
    return JUNCTION, weekly


@app.cell
def _(RELEASES_CSV, pd):
    releases = pd.read_csv(RELEASES_CSV, parse_dates=["date", "end_date"])
    MAJOR = ["skill", "raid", "expansion", "quest", "leagues", "platform"]
    major_releases = releases[releases["category"].isin(MAJOR)].reset_index(drop=True)
    major_releases
    return (major_releases,)


@app.cell
def _():
    # Shared palette for every chart
    INK = "#1f2430"
    MUTED = "#8a8f98"
    SERIES = "#3b6ea5"
    FLOOR = "#d1495b"
    LEAGUES = "#edae49"
    GRID = "rgba(0,0,0,0.06)"

    def style(fig, title, subtitle=None, height=480):
        text = f"<b>{title}</b>"
        if subtitle:
            text += f"<br><span style='font-size:13px;color:{MUTED}'>{subtitle}</span>"
        fig.update_layout(
            title=dict(text=text, x=0, xanchor="left", font=dict(size=20, color=INK)),
            template="simple_white",
            height=height,
            margin=dict(l=60, r=30, t=90, b=50),
            hovermode="x unified",
            legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
            font=dict(family="Inter, Helvetica, Arial, sans-serif", color=INK),
        )
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
        return fig

    return FLOOR, INK, LEAGUES, MUTED, SERIES, style


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. What Reddit sees

    The full picture, with Leagues (temporary game modes) highlighted in yellow.
    """)
    return


@app.cell
def _(INK, JUNCTION, LEAGUES, MUTED, SERIES, go, major_releases, pd, style, weekly):
    fig_overview = go.Figure()

    for _, _r in major_releases.query("category == 'leagues'").iterrows():
        fig_overview.add_vrect(
            x0=_r["date"], x1=_r["end_date"], fillcolor=LEAGUES, opacity=0.25, line_width=0
        )

    fig_overview.add_trace(
        go.Scatter(
            x=weekly.index,
            y=weekly["players"],
            mode="lines",
            line=dict(color=SERIES, width=1.8),
            name="Players online (weekly average)",
            hovertemplate="%{y:,.0f}",
        )
    )

    # League number above each band
    _leagues = major_releases.query("category == 'leagues'").reset_index(drop=True)
    for _i, _r in _leagues.iterrows():
        fig_overview.add_annotation(
            x=_r["date"] + (_r["end_date"] - _r["date"]) / 2, y=1.0, yref="paper",
            text=f"L{_i + 1}", showarrow=False, yanchor="bottom",
            font=dict(size=11, color="#b07d1e"),
        )

    # Arrow to the peak that follows each notable non-League event
    _s = weekly["players"]
    _events = [
        ("2018-10-30", "Mobile launch", -40),
        # External context (not in the wiki calendar): first lockdowns
        ("2020-03-16", "Covid lockdowns", -30),
        ("2025-07-23", "Varlamore: Final Dawn", -25),
        ("2025-11-19", "Sailing", -25),
    ]
    for _date, _label, _ay in _events:
        _d = pd.Timestamp(_date)
        _win = _s[_d : _d + pd.Timedelta(weeks=10)]
        fig_overview.add_annotation(
            x=_win.idxmax(), y=_win.max(), text=_label, showarrow=True, arrowhead=0,
            arrowcolor=MUTED, ax=-30, ay=_ay, font=dict(size=11, color=INK),
            xanchor="right",
        )
        fig_overview.add_vline(x=_d, line=dict(color=MUTED, width=1, dash="dot"), opacity=0.5)

    fig_overview.add_vline(x=JUNCTION, line=dict(color=MUTED, dash="dash", width=1))
    fig_overview.add_annotation(
        x=JUNCTION, y=0.02, yref="paper", text="data source change",
        showarrow=False, textangle=-90, xanchor="right", yanchor="bottom",
        font=dict(size=10, color=MUTED),
    )
    style(
        fig_overview,
        "A new record with every big release",
        "OSRS players online, weekly average · yellow: Leagues (L1 to L6) · "
        "dotted: release date",
    )
    fig_overview.update_layout(showlegend=False, margin=dict(t=110))
    fig_overview
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The floor

    The **floor** is the rolling 10th percentile over a centred 52-week window: the
    level the population drops below only 10% of the time. It ignores the peaks and
    describes the players who are there all year round.
    """)
    return


@app.cell
def _(weekly):
    floor = (
        weekly["players"].rolling(52, center=True, min_periods=26).quantile(0.10).rename("floor")
    )
    return (floor,)


@app.cell
def _(FLOOR, JUNCTION, MUTED, SERIES, floor, go, style, weekly):
    fig_floor = go.Figure()
    fig_floor.add_trace(
        go.Scatter(
            x=weekly.index, y=weekly["players"], mode="lines", name="Weekly average",
            line=dict(color=SERIES, width=1), opacity=0.45, hovertemplate="%{y:,.0f}",
        )
    )
    fig_floor.add_trace(
        go.Scatter(
            x=floor.index, y=floor, mode="lines", name="Floor (10th percentile, 52 weeks)",
            line=dict(color=FLOOR, width=3), hovertemplate="%{y:,.0f}",
        )
    )
    fig_floor.add_vline(x=JUNCTION, line=dict(color=MUTED, dash="dot", width=1))
    style(
        fig_floor,
        "The peaks keep rising, the floor no longer follows",
        "OSRS players online · the floor has been flat since 2024",
    )
    fig_floor
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Volatility

    For each year: the ratio between the highest and lowest week, and the
    coefficient of variation (standard deviation / mean). If players come and go
    with each release, both indicators go up.
    """)
    return


@app.cell
def _(floor, weekly):
    yearly = (
        weekly.assign(floor=floor)
        .groupby(weekly.index.year)
        .agg(
            mean=("players", "mean"),
            max_week=("players", "max"),
            min_week=("players", "min"),
            cv=("players", lambda s: s.std() / s.mean()),
            floor=("floor", "median"),
            weeks=("players", "count"),
        )
        .rename_axis("year")
    )
    yearly["max_over_min"] = yearly["max_week"] / yearly["min_week"]
    # 2013: launch year, not comparable
    yearly = yearly.loc[2014:]
    yearly.round(2)
    return (yearly,)


@app.cell
def _(FLOOR, SERIES, go, make_subplots, style, yearly):
    fig_vol = make_subplots(
        rows=1, cols=2, subplot_titles=("Highest week / lowest week", "Coefficient of variation"),
        horizontal_spacing=0.1,
    )
    _colors = [FLOOR if y >= 2025 else SERIES for y in yearly.index]
    fig_vol.add_trace(
        go.Bar(x=yearly.index, y=yearly["max_over_min"], marker_color=_colors,
               hovertemplate="%{y:.2f}", showlegend=False),
        row=1, col=1,
    )
    fig_vol.add_trace(
        go.Bar(x=yearly.index, y=yearly["cv"], marker_color=_colors,
               hovertemplate="%{y:.2f}", showlegend=False),
        row=1, col=2,
    )
    style(
        fig_vol,
        "Since 2025, the player count has been yo-yoing",
        "Gap between the best and worst week of the year, and week-to-week dispersion",
        height=420,
    )
    fig_vol.update_layout(hovermode="closest")
    fig_vol
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What remains after each release

    For each major release:

    - **level before**: median of the 4 weeks before the release;
    - **peak**: best week within the following 10 weeks;
    - **level at +12 and +20 weeks**, expressed as a change from the level before.

    A positive change at +12 weeks means the release grew the game.
    A negative change means the population fell back **below** its pre-release level.
    Limitation: seasonality is not adjusted for.
    """)
    return


@app.cell
def _(major_releases, pd, weekly):
    def _level_at(series, date, weeks, half_window=1):
        _start = date + pd.Timedelta(weeks=weeks - half_window)
        _end = date + pd.Timedelta(weeks=weeks + half_window)
        _window = series[_start:_end]
        return _window.mean() if _window.notna().any() else float("nan")

    _s = weekly["players"]
    _rows = []
    for _, _r in major_releases.iterrows():
        _d = _r["date"]
        _before = _s[_d - pd.Timedelta(weeks=4) : _d - pd.Timedelta(days=1)].median()
        _after = _s[_d : _d + pd.Timedelta(weeks=10)]
        if pd.isna(_before) or _after.dropna().empty:
            continue
        _rows.append(
            {
                "date": _d,
                "release": _r["name"],
                "category": _r["category"],
                "before": _before,
                "peak": _after.max(),
                "weeks_to_peak": (_after.idxmax() - _d).days // 7,
                "peak_change": _after.max() / _before - 1,
                "change_+12w": _level_at(_s, _d, 12) / _before - 1,
                "change_+20w": _level_at(_s, _d, 20) / _before - 1,
            }
        )
    impact = pd.DataFrame(_rows)
    _display = impact.copy()
    _display["date"] = _display["date"].dt.date
    for _col in ["before", "peak"]:
        _display[_col] = _display[_col].round(-2).astype(int)
    for _col in ["peak_change", "change_+12w", "change_+20w"]:
        _display[_col] = _display[_col].map(lambda v: "—" if pd.isna(v) else f"{v:+.0%}")
    _display
    return (impact,)


@app.cell
def _(FLOOR, LEAGUES, MUTED, SERIES, go, impact, style):
    _df = impact.dropna(subset=["change_+12w"]).copy()
    _df["label"] = _df["release"].str.split(" \\(").str[0] + " · " + _df["date"].dt.year.astype(str)
    _colors = {"leagues": LEAGUES, "skill": FLOOR}

    fig_impact = go.Figure()
    for _, _r in _df.iterrows():
        _c = _colors.get(_r["category"], SERIES)
        fig_impact.add_trace(
            go.Scatter(
                x=[_r["peak_change"], _r["change_+12w"]], y=[_r["label"]] * 2,
                mode="lines", line=dict(color=_c, width=2), showlegend=False, hoverinfo="skip",
            )
        )
    fig_impact.add_trace(
        go.Scatter(
            x=_df["peak_change"], y=_df["label"], mode="markers", name="Change at peak",
            marker=dict(color="white", size=10, line=dict(color=MUTED, width=2)),
            hovertemplate="peak: %{x:+.0%}<extra></extra>",
        )
    )
    fig_impact.add_trace(
        go.Scatter(
            x=_df["change_+12w"], y=_df["label"], mode="markers", name="12 weeks later",
            marker=dict(color=[_colors.get(c, SERIES) for c in _df["category"]], size=10),
            hovertemplate="+12 weeks: %{x:+.0%}<extra></extra>",
        )
    )
    fig_impact.add_vline(x=0, line=dict(color=MUTED, width=1))
    style(
        fig_impact,
        "What goes up with the hype comes back down",
        "Change from the pre-release level · yellow: Leagues · red: Sailing",
        height=max(480, 28 * len(_df)),
    )
    fig_impact.update_xaxes(tickformat="+.0%", showgrid=True)
    fig_impact.update_yaxes(autorange="reversed", showgrid=False)
    fig_impact.update_layout(hovermode="closest")
    fig_impact
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Every League, the same story

    Each League is aligned on its launch week, with the pre-launch level set to 100.
    """)
    return


@app.cell
def _(LEAGUES, MUTED, go, major_releases, np, pd, style, weekly):
    _s = weekly["players"]
    _leagues = major_releases.query("category == 'leagues'")
    _n = len(_leagues)

    fig_leagues = go.Figure()
    for _i, (_, _r) in enumerate(_leagues.iterrows()):
        _d = _r["date"]
        _before = _s[_d - pd.Timedelta(weeks=4) : _d - pd.Timedelta(days=1)].median()
        _win = _s[_d - pd.Timedelta(weeks=6) : _d + pd.Timedelta(weeks=26)]
        _x = np.round((_win.index - _d).days / 7)
        _last = _i == _n - 1
        fig_leagues.add_trace(
            go.Scatter(
                x=_x, y=100 * _win / _before, mode="lines",
                name=f"{_r['name'].split(' (')[0]} · {_d.year}",
                line=dict(
                    color=LEAGUES if _last else MUTED,
                    width=3.5 if _last else 1.2,
                ),
                opacity=1 if _last else 0.35 + 0.1 * _i,
                hovertemplate="%{y:.0f}",
            )
        )
    fig_leagues.add_hline(y=100, line=dict(color=MUTED, dash="dot", width=1))
    style(
        fig_leagues,
        "Each League climbs higher, and falls just as low",
        "Players online, index 100 = 4 weeks before launch",
    )
    fig_leagues.update_xaxes(title="weeks since launch", zeroline=False)
    fig_leagues
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Next steps

    - Adjust for seasonality (STL decomposition) before measuring retention.
    - Detect trend breaks in the floor (`ruptures`).
    - Understand the January 2026 peak, which tops out two months after Sailing.
    - With the per-world data: isolate League players and look at P2P/F2P and regions.
    """)
    return


if __name__ == "__main__":
    app.run()
