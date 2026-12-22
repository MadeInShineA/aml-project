import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    from pathlib import Path
    import numpy as np

    import neurokit2 as nk
    import plotly.graph_objects as go
    from scipy import signal
    from plotly.subplots import make_subplots as make_subplots

    return Path, go, make_subplots, mo, nk, np, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Define the different constants
    """)


@app.cell
def _(Path):
    datasets_empty_dict = {
        "chest": None,
        "wrist_acc": None,
        "wrist_bvp": None,
        "wrist_eda_temp": None,
    }

    data_path = Path("./data/loaded")
    preprocessed_path = Path("./data/preprocessed")

    CHEST_HZ: int = 700
    WRIST_ACC_HZ: int = 32
    WRIST_BVP_HZ: int = 64
    SLOW_HZ: int = 4

    LABEL_NAMES: dict[int, str] = {
        1: "baseline",
        2: "stress",
        3: "amusement",
        4: "meditation",
    }
    LABEL_COLORS: dict[int, str] = {
        1: "#4c9be8",
        2: "#e8604c",
        3: "#f2c14e",
        4: "#5bb974",
    }
    SERIES_COLORS: dict[str, str] = {"chest": "#1f1f1f", "wrist": "#7b3fbf"}

    ZOOM_S: float = 30.0
    TREND_WINDOW_S: float = 30.0  # moving average window, centred
    TREND_STEP_S: float = 5.0  # moving average evaluated every TREND_STEP_S
    return (
        CHEST_HZ,
        LABEL_COLORS,
        LABEL_NAMES,
        SERIES_COLORS,
        TREND_STEP_S,
        TREND_WINDOW_S,
        WRIST_ACC_HZ,
        WRIST_BVP_HZ,
        ZOOM_S,
        data_path,
        datasets_empty_dict,
        preprocessed_path,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load the different parquet files
    """)


@app.cell
def _(Path, pl):
    def load_datasets(
        datasets: dict[str, None | pl.DataFrame], data_path: Path
    ) -> dict[str, pl.DataFrame]:

        res = {}
        for dataset_name, dataset in datasets.items():
            res[dataset_name] = pl.read_parquet(
                data_path / f"{dataset_name}.parquet"
            )
        return res

    return (load_datasets,)


@app.cell
def _(data_path, datasets_empty_dict, load_datasets, mo):
    datasets_dict = load_datasets(datasets_empty_dict, data_path)

    mo.ui.tabs(
        {
            name: mo.vstack(
                [
                    mo.md(f"Shape: **{df.shape[0]:,} × {df.shape[1]}**"),
                    df.head(),
                ]
            )
            for name, df in datasets_dict.items()
        }
    )
    return (datasets_dict,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Split the data into continuous segments
    """)


@app.cell
def _(
    CHEST_HZ: int,
    LABEL_COLORS: dict[int, str],
    LABEL_NAMES: dict[int, str],
    go,
    pl,
):
    def find_segments(chest: pl.DataFrame) -> pl.DataFrame:
        return (
            chest.sort("subject_id", "time_s")
            .with_columns(
                (
                    (
                        pl.col("time_s").diff().over("subject_id")
                        > 1.5 / CHEST_HZ
                    )
                    | (pl.col("label").diff().over("subject_id") != 0)
                )
                .fill_null(True)
                .cum_sum()
                .over("subject_id")
                .alias("segment_id")
            )
            .group_by("subject_id", "segment_id")
            .agg(
                pl.col("label").first(),
                pl.col("time_s").min().alias("t_start"),
                pl.col("time_s").max().alias("t_end"),
            )
            .sort("subject_id", "t_start")
        )

    def assign_segments(
        df: pl.DataFrame, segments: pl.DataFrame
    ) -> pl.DataFrame:
        """Add `segment_id` to every row that falls inside a segment."""
        return (
            df.sort("time_s")
            .join_asof(
                segments.select(
                    "subject_id", "segment_id", "t_start", "t_end"
                ).sort("t_start"),
                left_on="time_s",
                right_on="t_start",
                by="subject_id",
                check_sortedness=False,
            )
            .filter(pl.col("time_s") <= pl.col("t_end") + 0.5)
            .drop("t_start", "t_end")
            .sort("subject_id", "time_s")
        )

    def add_conditions(
        fig: go.Figure,
        segments: pl.DataFrame,
        subject_id: str,
        row=None,
        col=None,
    ) -> go.Figure:
        """Shade each segment of a subject with its condition colour, with a legend."""
        subject_segments = segments.filter(pl.col("subject_id") == subject_id)
        for i, label in enumerate(sorted(subject_segments["label"].unique())):
            # vrects have no legend entry: add an empty trace per condition
            fig.add_scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(
                    symbol="square",
                    size=12,
                    color=LABEL_COLORS[label],
                    opacity=0.4,
                ),
                name=LABEL_NAMES[label],
                legendgroup="condition",
                legendgrouptitle_text="Condition" if i == 0 else None,
            )
        for seg in subject_segments.iter_rows(named=True):
            fig.add_vrect(
                x0=seg["t_start"],
                x1=seg["t_end"],
                fillcolor=LABEL_COLORS[seg["label"]],
                opacity=0.15,
                line_width=0,
                layer="below",
                row=row,
                col=col,
            )
        return fig

    return add_conditions, assign_segments, find_segments


@app.cell
def _(assign_segments, datasets_dict, find_segments):
    segments = find_segments(datasets_dict["chest"])
    chest = assign_segments(datasets_dict["chest"], segments)
    wrist_acc = assign_segments(datasets_dict["wrist_acc"], segments)
    wrist_bvp = assign_segments(datasets_dict["wrist_bvp"], segments)
    wrist_eda_temp = assign_segments(datasets_dict["wrist_eda_temp"], segments)
    return chest, segments, wrist_acc, wrist_bvp


@app.cell
def _(segments):
    SUBJECTS: list[str] = sorted(
        segments["subject_id"].unique().to_list(), key=lambda s: int(s[1:])
    )
    return (SUBJECTS,)


@app.cell
def _(LABEL_COLORS: dict[int, str], LABEL_NAMES: dict[int, str], go, pl):
    def plot_segments(
        segments: pl.DataFrame, subjects: list[str]
    ) -> go.Figure:
        fig = go.Figure()
        for label, name in LABEL_NAMES.items():
            d = segments.filter(pl.col("label") == label)
            fig.add_bar(
                y=d["subject_id"],
                x=d["t_end"] - d["t_start"],
                base=d["t_start"],
                orientation="h",
                name=name,
                marker_color=LABEL_COLORS[label],
                customdata=d.select(
                    "t_start",
                    "t_end",
                    ((pl.col("t_end") - pl.col("t_start")) / 60).alias(
                        "minutes"
                    ),
                ),
                hovertemplate="%{y} · "
                + name
                + "<br>start %{customdata[0]:.0f} s · end %{customdata[1]:.0f} s"
                + "<br>%{customdata[2]:.1f} min<extra></extra>",
            )
        fig.update_layout(
            title="Segments per subject",
            barmode="overlay",
            xaxis_title="time (s)",
            yaxis=dict(categoryorder="array", categoryarray=subjects[::-1]),
            template="plotly_white",
            height=450,
        )
        return fig

    return (plot_segments,)


@app.cell
def _(SUBJECTS: list[str], plot_segments, segments):
    plot_segments(segments, SUBJECTS)


@app.cell(hide_code=True)
def _(TREND_STEP_S: float, TREND_WINDOW_S: float, ZOOM_S: float, mo):
    mo.md(rf"""
    ## Plotting helpers for ACC and beats

    Functions shared by the checks of `acc` and `beats` below. They only prepare and draw figures; nothing here changes the data that is saved.

    - `name_segments`: names each segment after its condition (numbered when a condition occurs twice, e.g. "meditation 2") and places a {ZOOM_S:g} s (`ZOOM_S`) window centred on its middle ({ZOOM_S / 2:g} s before and after).
    - `add_segment_menu`: a Plotly dropdown that shows one segment at a time. It runs in the browser, so it also works in the HTML export.
    - `stacked_figure`: subplots stacked on a shared x axis, with their axis titles.
    - `median_stats` and `plot_segment_medians`: median and interquartile range per segment and device.
    - `moving_average_stats` and `plot_moving_average`: {TREND_WINDOW_S:g} s (`TREND_WINDOW_S`) centred moving average per device, evaluated every {TREND_STEP_S:g} s (`TREND_STEP_S`), never across segments.
    """)


@app.cell
def _(
    LABEL_NAMES: dict[int, str],
    TREND_STEP_S: float,
    TREND_WINDOW_S: float,
    ZOOM_S: float,
    add_conditions,
    go,
    make_subplots,
    np,
    pl,
    segments,
):
    def name_segments(segments: pl.DataFrame) -> pl.DataFrame:
        """Name every segment after its condition, numbered when a condition
        occurs more than once in a recording (e.g. "meditation 2"), and add
        the start of a ZOOM_S window centred in the segment."""
        named = segments.sort("subject_id", "t_start").with_columns(
            pl.col("label").replace_strict(LABEL_NAMES).alias("name"),
            pl.int_range(1, pl.len() + 1)
            .over("subject_id", "label")
            .alias("k"),
        )
        repeated = named.filter(pl.col("k") > 1)["label"].unique().to_list()
        return named.with_columns(
            pl.when(pl.col("label").is_in(repeated))
            .then(pl.format("{} {}", "name", "k"))
            .otherwise("name")
            .alias("segment_name"),
            pl.max_horizontal(
                pl.col("t_start"),
                (pl.col("t_start") + pl.col("t_end") - ZOOM_S) / 2,
            ).alias("zoom_start"),
        ).drop("name", "k")

    def add_segment_menu(
        fig: go.Figure,
        traces_per_segment: dict[str, list[int]],
        active: str,
        n_subplots: int = 1,
    ) -> go.Figure:
        """Plotly dropdown that shows the traces of one segment at a time.
        It runs in the browser, so it also works in the HTML export."""
        names = list(traces_per_segment)
        active_i = names.index(active) if active in names else 0
        autorange = {
            f"{axis}{i if i > 1 else ''}.autorange": True
            for axis in ("xaxis", "yaxis")
            for i in range(1, n_subplots + 1)
        }
        for i, trace in enumerate(fig.data):
            trace.visible = i in traces_per_segment[names[active_i]]
        fig.update_layout(
            updatemenus=[
                dict(
                    buttons=[
                        dict(
                            label=name,
                            method="update",
                            args=[
                                {
                                    "visible": [
                                        i in idx for i in range(len(fig.data))
                                    ]
                                },
                                autorange,
                            ],
                        )
                        for name, idx in traces_per_segment.items()
                    ],
                    active=active_i,
                    direction="down",
                    x=1,
                    xanchor="right",
                    y=1.02,
                    yanchor="bottom",
                )
            ],
            margin=dict(t=90),
        )
        return fig

    def stacked_figure(columns: dict[str, str], x_title: str) -> go.Figure:
        """One subplot per column, sharing the x axis. `columns` maps each
        column to its y-axis title; only the bottom subplot gets `x_title`."""
        fig = make_subplots(
            rows=len(columns), cols=1, shared_xaxes=True, vertical_spacing=0.06
        )
        for row, y_title in enumerate(columns.values(), start=1):
            fig.update_yaxes(title_text=y_title, row=row, col=1)
        fig.update_xaxes(title_text=x_title, row=len(columns), col=1)
        return fig

    def plot_segment_medians(
        stats: pl.DataFrame,
        colors: dict[str, str],
        columns: dict[str, str],
        title: str,
    ) -> go.Figure:
        """Median and interquartile range per segment and device, one subplot
        per column. `stats` has one row per segment and `device`, with
        `segment_name`, `t_start` and `<column>_median`, `<column>_q25`,
        `<column>_q75`. `columns` maps each column to its y-axis title."""
        fig = stacked_figure(columns, "segment")
        order = (
            stats.sort("t_start")["segment_name"]
            .unique(maintain_order=True)
            .to_list()
        )
        for device, color in colors.items():
            d = stats.filter(pl.col("device") == device).sort("t_start")
            for row, column in enumerate(columns, start=1):
                median = d[f"{column}_median"]
                fig.add_scatter(
                    x=d["segment_name"],
                    y=median,
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=d[f"{column}_q75"] - median,
                        arrayminus=median - d[f"{column}_q25"],
                        thickness=1.5,
                        width=6,
                    ),
                    mode="markers",  # segments are separate: no line between them
                    marker=dict(color=color, size=9),
                    name=device,
                    legendgroup=device,
                    showlegend=row == 1,
                    row=row,
                    col=1,
                )
        fig.update_xaxes(categoryorder="array", categoryarray=order)
        fig.update_layout(
            template="plotly_white",
            height=220 * len(columns) + 150,
            title=f"{title}, median per segment (bars: 25th to 75th percentile)",
            scattermode="group",  # devices side by side instead of on top
            scattergap=0.6,
        )
        return fig

    def median_stats(df: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
        """Median and quartiles of `columns` per subject, segment and device."""
        return (
            df.group_by("subject_id", "segment_id", "device")
            .agg(
                *(pl.col(c).median().alias(f"{c}_median") for c in columns),
                *(pl.col(c).quantile(0.25).alias(f"{c}_q25") for c in columns),
                *(pl.col(c).quantile(0.75).alias(f"{c}_q75") for c in columns),
            )
            .join(
                named_segments.select(
                    "subject_id", "segment_id", "segment_name", "t_start"
                ),
                on=["subject_id", "segment_id"],
            )
        )

    def _moving_average(
        t: np.ndarray, y: np.ndarray, at: np.ndarray, window_s: float
    ) -> np.ndarray:
        """Mean of the `y` samples within `window_s` centred on each time of
        `at`, using cumulative sums (`t` sorted). NaN where the window is empty."""
        lo = np.searchsorted(t, at - window_s / 2, side="left")
        hi = np.searchsorted(t, at + window_s / 2, side="right")
        csum = np.concatenate([[0.0], np.cumsum(y)])
        n = hi - lo
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, (csum[hi] - csum[lo]) / n, np.nan)

    def moving_average_stats(
        df: pl.DataFrame, columns: list[str]
    ) -> pl.DataFrame:
        """Moving average (TREND_WINDOW_S, centred) of `columns`, per subject,
        segment and device, every TREND_STEP_S. Windows never cross segments."""
        out = []
        for (subject, segment, device), part in df.sort("time_s").group_by(
            ["subject_id", "segment_id", "device"], maintain_order=True
        ):
            t = part["time_s"].to_numpy()
            at = np.arange(t[0], t[-1] + 1e-9, TREND_STEP_S)
            out.append(
                pl.DataFrame(
                    {
                        "time_s": at,
                        **{
                            c: _moving_average(
                                t, part[c].to_numpy(), at, TREND_WINDOW_S
                            )
                            for c in columns
                        },
                    }
                ).with_columns(
                    pl.lit(subject).alias("subject_id"),
                    pl.lit(segment).alias("segment_id"),
                    pl.lit(device).alias("device"),
                )
            )
        return pl.concat(out)

    def plot_moving_average(
        stats: pl.DataFrame,
        subject_id: str,
        colors: dict[str, str],
        columns: dict[str, str],
        title: str,
    ) -> go.Figure:
        """Moving average over time per device, one subplot per column
        (`columns` maps each column to its y-axis title); the line breaks
        between segments."""
        fig = stacked_figure(columns, "time (s)")
        d = stats.filter(pl.col("subject_id") == subject_id)
        for device, color in colors.items():
            parts = d.filter(pl.col("device") == device).partition_by(
                "segment_id", maintain_order=True
            )
            for row, column in enumerate(columns, start=1):
                # NaN between segments so the line breaks at gaps
                x = np.concatenate(
                    [np.append(p["time_s"].to_numpy(), np.nan) for p in parts]
                    or [[]]
                )
                y = np.concatenate(
                    [np.append(p[column].to_numpy(), np.nan) for p in parts]
                    or [[]]
                )
                fig.add_scatter(
                    x=x,
                    y=y.astype(np.float32),
                    mode="lines",
                    line=dict(color=color, width=1.5),
                    name=device,
                    legendgroup=device,
                    showlegend=row == 1,
                    row=row,
                    col=1,
                )
        add_conditions(fig, segments, subject_id, row="all", col=1)
        fig.update_layout(
            template="plotly_white",
            height=220 * len(columns) + 150,
            title=f"{title}, moving average ({TREND_WINDOW_S:.0f} s, centred)",
        )
        return fig

    named_segments = name_segments(segments)
    return (
        add_segment_menu,
        median_stats,
        moving_average_stats,
        named_segments,
        plot_moving_average,
        plot_segment_medians,
        stacked_figure,
    )


@app.cell(hide_code=True)
def _(CHEST_HZ: int, WRIST_ACC_HZ: int, mo):
    mo.md(rf"""
    ## ACC at native rate

    Chest and wrist ACC are kept at their native rates ({CHEST_HZ} Hz (`CHEST_HZ`) and {WRIST_ACC_HZ} Hz (`WRIST_ACC_HZ`)), in g, with no filtering. Both devices go into one long table with a `device` column and the axes renamed to `acc_x`, `acc_y` and `acc_z`.
    """)


@app.cell
def _(chest, pl, segments, wrist_acc):
    def build_acc(
        chest: pl.DataFrame, wrist_acc: pl.DataFrame
    ) -> pl.DataFrame:
        """Chest and wrist ACC in one long table, one row per native sample.
        `label` is the label of the segment, as in `beats`."""
        return (
            pl.concat(
                [
                    df.select(
                        "subject_id",
                        "segment_id",
                        pl.lit(device).alias("device"),
                        "time_s",
                        *(
                            pl.col(f"{device}_acc_{axis}").alias(f"acc_{axis}")
                            for axis in "xyz"
                        ),
                    )
                    for device, df in (("chest", chest), ("wrist", wrist_acc))
                ]
            )
            .join(
                segments.select("subject_id", "segment_id", "label"),
                on=["subject_id", "segment_id"],
                how="left",
            )
            .select(
                "subject_id",
                "segment_id",
                "label",
                "device",
                "time_s",
                "acc_x",
                "acc_y",
                "acc_z",
            )
        )

    acc = build_acc(chest, wrist_acc)
    acc.head()
    return (acc,)


@app.cell(hide_code=True)
def _(
    ACC_PLOT_BIN_S: float,
    CHEST_HZ: int,
    TREND_WINDOW_S: float,
    WRIST_ACC_HZ: int,
    ZOOM_S: float,
    mo,
):
    mo.md(rf"""
    ### Check `acc`

    **Overview**: mean of each axis per {ACC_PLOT_BIN_S:g} s (`ACC_PLOT_BIN_S`) bin, for both devices, one tab per subject. Below it, never across segments: the moving average ({TREND_WINDOW_S:g} s (`TREND_WINDOW_S`), centred, from the bin means) and the median per segment (from the native samples, bars from the 25th to the 75th percentile), so trends and orientation changes between conditions are easy to compare. Chest and wrist should cover the same segments, stay within a few g, and show movement at the same moments.

    **Native samples**: {ZOOM_S:g} s (`ZOOM_S`) of the acceleration magnitude centred on the middle of a segment ({ZOOM_S / 2:g} s before and after), one marker per sample. Pick the segment with the dropdown in the figure, and zoom with Plotly. The chest has {CHEST_HZ} samples per second (`CHEST_HZ`) and the wrist {WRIST_ACC_HZ} (`WRIST_ACC_HZ`).
    """)


@app.cell
def _(
    CHEST_HZ: int,
    SERIES_COLORS: dict[str, str],
    WRIST_ACC_HZ: int,
    ZOOM_S: float,
    acc,
    add_conditions,
    add_segment_menu,
    go,
    median_stats,
    named_segments,
    np,
    pl,
    segments,
    stacked_figure,
):
    ACC_PLOT_BIN_S: float = 2.0

    acc_segment_stats = median_stats(acc, ["acc_x", "acc_y", "acc_z"])

    acc_binned = (
        acc.with_columns(
            (
                (pl.col("time_s") / ACC_PLOT_BIN_S).floor() * ACC_PLOT_BIN_S
                + ACC_PLOT_BIN_S / 2  # bin centre
            ).alias("time_s")
        )
        .group_by("subject_id", "segment_id", "device", "time_s")
        .agg(pl.col("acc_x", "acc_y", "acc_z").mean())
        .sort("subject_id", "device", "time_s")
    )

    def _gaps_as_breaks(d: pl.DataFrame) -> pl.DataFrame:
        """Insert an empty row between segments so lines do not bridge gaps."""
        return pl.concat(
            [
                pl.concat([part, part.clear(1)])  # clear(1): one row of nulls
                for part in d.partition_by("segment_id", maintain_order=True)
            ]
        )

    def plot_acc_overview(subject_id: str) -> go.Figure:
        fig = stacked_figure(
            {f"acc_{axis}": f"acc_{axis} (g)" for axis in "xyz"}, "time (s)"
        )
        d = acc_binned.filter(pl.col("subject_id") == subject_id)
        for device, color in SERIES_COLORS.items():
            dev = _gaps_as_breaks(d.filter(pl.col("device") == device))
            for row, axis in enumerate("xyz", start=1):
                fig.add_scatter(
                    x=dev["time_s"].to_numpy(),
                    y=dev[f"acc_{axis}"].to_numpy().astype(np.float32),
                    mode="lines",
                    line=dict(color=color, width=1),
                    name=device,
                    legendgroup=device,
                    showlegend=row == 1,
                    row=row,
                    col=1,
                )
        add_conditions(fig, segments, subject_id, row="all", col=1)
        fig.update_layout(
            template="plotly_white",
            height=810,
            title=f"ACC, mean per {ACC_PLOT_BIN_S:.0f} s bin",
        )
        return fig

    def plot_acc_native(subject_id: str) -> go.Figure:
        fig = go.Figure()
        traces: dict[str, list[int]] = {}
        for seg in named_segments.filter(
            pl.col("subject_id") == subject_id
        ).iter_rows(named=True):
            d = acc.filter(
                (pl.col("subject_id") == subject_id)
                & (pl.col("segment_id") == seg["segment_id"])
                & pl.col("time_s").is_between(
                    seg["zoom_start"], seg["zoom_start"] + ZOOM_S
                )
            ).with_columns(
                (
                    pl.col("acc_x") ** 2
                    + pl.col("acc_y") ** 2
                    + pl.col("acc_z") ** 2
                )
                .sqrt()
                .alias("magnitude")
            )
            first = len(fig.data)
            for device, color in SERIES_COLORS.items():
                dev = d.filter(pl.col("device") == device)
                # evenly spaced samples: x0 and dx instead of an x array,
                # and float32 values, keep the figure small
                fig.add_scatter(
                    x0=dev["time_s"].min(),
                    dx=1 / (CHEST_HZ if device == "chest" else WRIST_ACC_HZ),
                    y=dev["magnitude"].to_numpy().astype(np.float32),
                    mode="lines+markers",
                    line=dict(color=color, width=1),
                    marker=dict(
                        color=color, size=3 if device == "chest" else 6
                    ),
                    name=f"{device} ({dev.height / ZOOM_S:.0f} samples/s)",
                )
            traces[seg["segment_name"]] = list(range(first, len(fig.data)))
        add_segment_menu(fig, traces, active="baseline")
        fig.update_layout(
            template="plotly_white",
            height=400,
            title=f"ACC magnitude at native rate, {ZOOM_S:.0f} s around the middle of the segment",
            xaxis_title="time (s)",
            yaxis_title="magnitude (g)",
        )
        return fig

    return (
        ACC_PLOT_BIN_S,
        acc_binned,
        acc_segment_stats,
        plot_acc_native,
        plot_acc_overview,
    )


@app.cell
def _(
    SERIES_COLORS: dict[str, str],
    SUBJECTS: list[str],
    acc_binned,
    acc_segment_stats,
    mo,
    moving_average_stats,
    pl,
    plot_acc_overview,
    plot_moving_average,
    plot_segment_medians,
):
    _axes = ["acc_x", "acc_y", "acc_z"]
    _titles = {axis: f"{axis} (g)" for axis in _axes}
    # from the 2 s bin means: same mean, far fewer samples than the raw ACC
    acc_moving_average = moving_average_stats(acc_binned, _axes)
    mo.ui.tabs(
        {
            subject: mo.vstack(
                [
                    plot_acc_overview(subject),
                    plot_moving_average(
                        acc_moving_average,
                        subject,
                        SERIES_COLORS,
                        _titles,
                        "ACC",
                    ),
                    plot_segment_medians(
                        acc_segment_stats.filter(
                            pl.col("subject_id") == subject
                        ),
                        SERIES_COLORS,
                        _titles,
                        "ACC",
                    ),
                ]
            )
            for subject in SUBJECTS
        }
    )


@app.cell
def _(SUBJECTS: list[str], mo, plot_acc_native):
    mo.ui.tabs({subject: plot_acc_native(subject) for subject in SUBJECTS})


@app.cell(hide_code=True)
def _(
    CHEST_HZ: int,
    MAX_HR_BPM: float,
    MIN_HR_BPM: float,
    MIN_SEGMENT_S: float,
    WRIST_BVP_HZ: int,
    mo,
):
    mo.md(rf"""
    ## Detect heartbeats

    Chest ECG and wrist BVP are cleaned and searched for beats **independently**, one continuous segment at a time, so that filters never run across a gap or a condition change. Segments shorter than {MIN_SEGMENT_S:g} s (`MIN_SEGMENT_S`) are skipped.

    - **ECG** ({CHEST_HZ} Hz, `CHEST_HZ`): `nk.ecg_clean` (NeuroKit method: 0.5 Hz high-pass and 50 Hz notch), then R-peaks with `nk.ecg_peaks`.
    - **BVP** ({WRIST_BVP_HZ} Hz, `WRIST_BVP_HZ`): `nk.ppg_clean` (Elgendi method: 0.5–8 Hz band-pass), then systolic peaks with `nk.ppg_findpeaks`.

    NeuroKit's artefact correction is turned off: beats are not moved or removed, they are only flagged. For every beat:

    - **`ibi_s`**: time since the previous beat of the same segment (empty for the first beat), and **`hr_bpm`** = 60 / `ibi_s`.
    - **`artifact`**: why the `ibi_s` of this row cannot be trusted; empty when it can.
    - **`is_valid`**: true when `artifact` is empty, i.e. `ibi_s` is the time between two correctly detected beats.

    `ibi_s` is always the time from the *previous* peak to *this* peak, so it is wrong as soon as either of the two peaks is wrong. Example: real beats at 0, 1, 2 and 3 s (60 bpm), plus a noise peak at 1.4 s detected as a beat:

    | `time_s` | `ibi_s` | `hr_bpm` | `artifact` | why |
    |---|---|---|---|---|
    | 1.0 | 1.0 | 60 | | correct |
    | 1.4 | 0.4 | 150 | `extra` | this peak is noise |
    | 2.0 | 0.6 | 100 | `after_extra` | real peak, but its interval starts at the noise peak |
    | 3.0 | 1.0 | 60 | | correct |

    So a wrong peak invalidates its own row **and** the next row.

    Nothing is corrected here: `beats` keeps every detected peak with its flag, and corrections are left to the next notebook, where they can be chosen per analysis:

    - `after_extra` can be **recomputed exactly**: drop the `extra` rows and take the time difference again within each subject, device and segment. In the example, the 2.0 s row then gets `ibi_s` = 1.0 s (60 bpm), measured from the last real peak.
    - `ectopic` / `after_ectopic` cannot: an ectopic peak is a real but premature beat, and HRV uses only intervals between normal beats, so these intervals are usually left out.
    - `longshort` / `after_longshort` and `missed` could only be estimated (moving or inserting a peak by interpolation), not measured.

    Two published rules set `artifact`, applied per device and segment:

    1. **Physiological range** (`implausible`): the heart rate must lie between {MIN_HR_BPM:g} bpm (`MIN_HR_BPM`) and {MAX_HR_BPM:g} bpm (`MAX_HR_BPM`), i.e. an IBI between {60 / MAX_HR_BPM:.2f} s and {60 / MIN_HR_BPM:.2f} s. This is the heart-rate feasibility range of Orphanidou et al. (2015) for ECG and PPG. They apply it to the mean heart rate of 10 s windows; here it is applied to every beat, which is stricter. The WESAD subjects are 24 to 35 years old (mean 27.5, from the `S*_readme.txt` files), so their age-predicted maximum heart rate is about 184 to 191 bpm (208 − 0.7 × age; Tanaka et al., 2001). That is slightly above 180 bpm, but the protocol involves no physical exercise (sitting, standing, talking), so a heart rate above 180 bpm is far more likely a detection error than a real beat.
    2. **Kubios beat classification** (`ectopic`, `missed`, `extra`, `longshort`) of Lipponen & Tarvainen (2019), with `nk.signal_fixpeaks(method="kubios")` and NeuroKit's default parameters. It looks at the difference between consecutive IBIs and at the deviation of each IBI from the median of the 11 surrounding IBIs. Both are compared with a threshold that **adapts to the recording**: α × the quartile deviation over the 91 surrounding beats, with α = 5.2 as in the paper, so a naturally variable heart rate is not flagged. The pattern of the differences then tells the artefact type:
        - `extra`: two short intervals that add up to the local median, i.e. this peak is noise that was detected as a beat;
        - `ectopic`: a short interval followed by a long one (or the reverse), i.e. this peak comes too early or too late, e.g. a premature beat;
        - `longshort`: this peak makes an interval too long or too short without one of the patterns above;
        - `after_extra`, `after_ectopic`, `after_longshort`: the beat after one of these peaks, whose interval starts from the wrong peak;
        - `missed`: an interval about twice the local median, i.e. a beat was not detected just before this one. Here no peak is wrong, only this interval, so the next beat stays valid. The same holds for `implausible`.

    The first beat of each segment has no IBI, so it gets `artifact = "no_ibi"`. In the first rule, the fixed range only catches impossible values, and the second rule catches single wrong beats in an otherwise regular rhythm. During strong movement, wrist BVP can be noise for long stretches: the Kubios threshold then widens, so some of those beats may still pass. Judging whole windows (e.g. with the template matching of Orphanidou et al., 2015) is part of the window-level quality control downstream.

    References:

    - Lipponen, J. A., & Tarvainen, M. P. (2019). A robust algorithm for heart rate variability time series artefact correction using novel beat classification. *Journal of Medical Engineering & Technology*, 43(3), 173–181. doi:10.1080/03091902.2019.1640306
    - Orphanidou, C., et al. (2015). Signal-quality indices for the electrocardiogram and photoplethysmogram: derivation and applications to wireless monitoring. *IEEE Journal of Biomedical and Health Informatics*, 19(3), 832–838. doi:10.1109/JBHI.2014.2338351
    - Tanaka, H., Monahan, K. D., & Seals, D. R. (2001). Age-predicted maximal heart rate revisited. *Journal of the American College of Cardiology*, 37(1), 153–156. PMID 11153730
    """)


@app.cell
def _():
    MIN_SEGMENT_S: float = 10.0  # shorter segments are too short to filter
    MIN_HR_BPM: float = 40.0  # Orphanidou et al. (2015)
    MAX_HR_BPM: float = 180.0  # Orphanidou et al. (2015)
    MIN_IBI_S: float = 60 / MAX_HR_BPM
    MAX_IBI_S: float = 60 / MIN_HR_BPM
    return MAX_HR_BPM, MAX_IBI_S, MIN_HR_BPM, MIN_IBI_S, MIN_SEGMENT_S


@app.cell
def _(
    CHEST_HZ: int,
    MAX_IBI_S: float,
    MIN_IBI_S: float,
    MIN_SEGMENT_S: float,
    WRIST_BVP_HZ: int,
    nk,
    np,
    pl,
):
    def clean_cardiac(raw: np.ndarray, device: str) -> np.ndarray:
        """Cleaned ECG (NeuroKit method) or BVP (Elgendi method)."""
        if device == "ECG":
            return nk.ecg_clean(raw, sampling_rate=CHEST_HZ, method="neurokit")
        return nk.ppg_clean(raw, sampling_rate=WRIST_BVP_HZ, method="elgendi")

    def find_beats(clean: np.ndarray, device: str) -> np.ndarray:
        """Indices of the beats in a cleaned ECG or BVP segment."""
        if device == "ECG":
            _, info = nk.ecg_peaks(
                clean,
                sampling_rate=CHEST_HZ,
                method="neurokit",
                correct_artifacts=False,
            )
            return np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
        info = nk.ppg_findpeaks(
            clean, sampling_rate=WRIST_BVP_HZ, method="elgendi"
        )
        return np.asarray(info["PPG_Peaks"], dtype=np.int64)

    def kubios_artifacts(peaks: np.ndarray, rate: int) -> list[str | None]:
        """Kubios class of every beat (Lipponen & Tarvainen, 2019), None when
        the beat is normal. For extra, ectopic and longshort, index i is the
        wrong peak itself; for missed, it is the beat after the gap."""
        labels: list[str | None] = [None] * len(peaks)
        if len(peaks) < 4:  # the method needs a few intervals
            return labels
        info, _ = nk.signal_fixpeaks(
            peaks, sampling_rate=rate, iterative=False, method="kubios"
        )
        for kind in ("ectopic", "missed", "extra", "longshort"):
            for i in info[kind]:
                labels[i] = labels[i] or kind
        return labels

    def detect_beat_times(
        df: pl.DataFrame, column: str, device: str, rate: int
    ) -> pl.DataFrame:
        """Time and Kubios class of every beat, segment by segment."""
        out = []
        for part in df.partition_by("subject_id", "segment_id"):
            if part.height < MIN_SEGMENT_S * rate:
                continue
            peaks = find_beats(
                clean_cardiac(part[column].to_numpy(), device), device
            )
            out.append(
                part[peaks]
                .select(
                    "subject_id",
                    "segment_id",
                    pl.lit(device).alias("device"),
                    "time_s",
                )
                .with_columns(
                    pl.Series(
                        "kubios",
                        kubios_artifacts(peaks, rate),
                        dtype=pl.String,
                    )
                )
            )
        return pl.concat(out)

    def add_ibi_and_flags(beats: pl.DataFrame) -> pl.DataFrame:
        """Per-beat IBI, instantaneous heart rate, artefact type and validity."""
        group = ["subject_id", "device", "segment_id"]
        ibi = pl.col("ibi_s")
        return (
            beats.sort(*group, "time_s")
            .with_columns(pl.col("time_s").diff().over(group).alias("ibi_s"))
            .with_columns(
                (60 / ibi).alias("hr_bpm"),
                # Kubios labels the wrong peak itself for extra, ectopic and
                # longshort, so the interval after that peak is wrong too
                pl.when(ibi.is_null())
                .then(pl.lit("no_ibi"))
                .when(~ibi.is_between(MIN_IBI_S, MAX_IBI_S))
                .then(pl.lit("implausible"))
                .when(pl.col("kubios").is_not_null())
                .then(pl.col("kubios"))
                .when(
                    pl.col("kubios")
                    .shift(1)
                    .over(group)
                    .is_in(["extra", "ectopic", "longshort"])
                )
                .then(
                    pl.format(
                        "after_{}", pl.col("kubios").shift(1).over(group)
                    )
                )
                .alias("artifact"),
            )
            .with_columns(pl.col("artifact").is_null().alias("is_valid"))
            .drop("kubios")
        )

    return add_ibi_and_flags, clean_cardiac, detect_beat_times


@app.cell
def _(
    CHEST_HZ: int,
    WRIST_BVP_HZ: int,
    add_ibi_and_flags,
    chest,
    detect_beat_times,
    pl,
    segments,
    wrist_bvp,
):
    beats = (
        add_ibi_and_flags(
            pl.concat(
                [
                    detect_beat_times(chest, "chest_ecg", "ECG", CHEST_HZ),
                    detect_beat_times(
                        wrist_bvp, "wrist_bvp", "BVP", WRIST_BVP_HZ
                    ),
                ]
            )
        )
        .join(
            segments.select("subject_id", "segment_id", "label"),
            on=["subject_id", "segment_id"],
            how="left",
        )
        .select(
            "subject_id",
            "segment_id",
            "label",
            "device",
            "time_s",
            "ibi_s",
            "hr_bpm",
            "artifact",
            "is_valid",
        )
        .sort("subject_id", "device", "time_s")
    )
    beats.head()
    return (beats,)


@app.cell(hide_code=True)
def _(
    BEAT_CONTEXT_S: float,
    HR_AGREEMENT_BIN_S: float,
    TREND_WINDOW_S: float,
    ZOOM_S: float,
    mo,
):
    mo.md(rf"""
    ### Check `beats`

    One tab per subject in each of the two tab sets below: heart rate and ECG vs BVP first, then the detected beats (in their own cell, because marimo limits the size of one cell's output).

    1. **Heart rate**: instantaneous heart rate of every beat of both devices. Dots are valid beats, crosses invalid ones. Below it, computed on the valid beats only and never across segments: the moving average ({TREND_WINDOW_S:g} s (`TREND_WINDOW_S`), centred) and the median per segment (bars from the 25th to the 75th percentile).
    2. **ECG vs BVP**: median heart rate of the valid beats per {HR_AGREEMENT_BIN_S:g} s (`HR_AGREEMENT_BIN_S`) bin, BVP against ECG. Points should sit close to the dashed identity line. Diamonds are the median per condition.
    3. **Detected beats**: {ZOOM_S:g} s (`ZOOM_S`) of cleaned ECG and BVP centred on the middle of a segment ({ZOOM_S / 2:g} s before and after), with the detected beats. The signal is cleaned with {BEAT_CONTEXT_S:g} s (`BEAT_CONTEXT_S`) of extra signal on each side, so the filter edges stay out of view. Pick the segment with the dropdown in the figure, and zoom with Plotly. Every R-peak and every BVP systolic peak should have a marker. Crosses are beats flagged as invalid.
    """)


@app.cell
def _(
    CHEST_HZ: int,
    LABEL_COLORS: dict[int, str],
    LABEL_NAMES: dict[int, str],
    SERIES_COLORS: dict[str, str],
    WRIST_BVP_HZ: int,
    ZOOM_S: float,
    add_conditions,
    add_segment_menu,
    chest,
    clean_cardiac,
    go,
    named_segments,
    np,
    pl,
    segments,
    stacked_figure,
    wrist_bvp,
):
    BEAT_CONTEXT_S: float = (
        30.0  # cleaned around the zoom to avoid filter edges
    )
    HR_AGREEMENT_BIN_S: float = 10.0

    def plot_detected_beats(beats: pl.DataFrame, subject_id: str) -> go.Figure:
        fig = stacked_figure(
            {
                "ECG": "cleaned chest ECG (mV)",
                "BVP": "cleaned wrist BVP (a.u.)",
            },
            "time (s)",
        )
        traces: dict[str, list[int]] = {}
        for seg in named_segments.filter(
            pl.col("subject_id") == subject_id
        ).iter_rows(named=True):
            t0 = seg["zoom_start"]
            first = len(fig.data)
            for row, (device, df, column, color) in enumerate(
                (
                    ("ECG", chest, "chest_ecg", SERIES_COLORS["chest"]),
                    ("BVP", wrist_bvp, "wrist_bvp", SERIES_COLORS["wrist"]),
                ),
                start=1,
            ):
                context = df.filter(
                    (pl.col("subject_id") == subject_id)
                    & (pl.col("segment_id") == seg["segment_id"])
                    & pl.col("time_s").is_between(
                        t0 - BEAT_CONTEXT_S, t0 + ZOOM_S + BEAT_CONTEXT_S
                    )
                )
                window = context.with_columns(
                    pl.Series(
                        "clean",
                        clean_cardiac(context[column].to_numpy(), device),
                    )
                ).filter(pl.col("time_s").is_between(t0, t0 + ZOOM_S))
                marks = (
                    beats.filter(
                        (pl.col("subject_id") == subject_id)
                        & (pl.col("device") == device)
                        & pl.col("time_s").is_between(t0, t0 + ZOOM_S)
                    )
                    .sort("time_s")
                    .join_asof(
                        window.select("time_s", "clean"),
                        on="time_s",
                        strategy="nearest",
                    )
                )
                # evenly spaced samples: x0 and dx instead of an x array,
                # and float32 values, keep the figure small
                fig.add_scatter(
                    x0=window["time_s"].min(),
                    dx=1 / (CHEST_HZ if device == "ECG" else WRIST_BVP_HZ),
                    y=window["clean"].to_numpy().astype(np.float32),
                    mode="lines",
                    line=dict(color=color, width=1),
                    name=device,
                    row=row,
                    col=1,
                )
                for valid, symbol in ((True, "circle"), (False, "x")):
                    m = marks.filter(pl.col("is_valid") == valid)
                    fig.add_scatter(
                        x=m["time_s"],
                        y=m["clean"],
                        mode="markers",
                        marker=dict(color=color, size=8, symbol=symbol),
                        name=f"{device} beat ({'valid' if valid else 'invalid'})",
                        text=m["artifact"].fill_null("valid").to_list(),
                        hovertemplate="%{x:.2f} s · %{text}<extra></extra>",
                        row=row,
                        col=1,
                    )
            traces[seg["segment_name"]] = list(range(first, len(fig.data)))
        add_segment_menu(fig, traces, active="stress", n_subplots=2)
        fig.update_layout(
            template="plotly_white",
            height=590,
            title=f"Detected beats, {ZOOM_S:.0f} s around the middle of the segment",
        )
        return fig

    def plot_hr_agreement(beats: pl.DataFrame, subject_id: str) -> go.Figure:
        binned = (
            beats.filter(
                (pl.col("subject_id") == subject_id) & pl.col("is_valid")
            )
            .with_columns(
                (pl.col("time_s") / HR_AGREEMENT_BIN_S).floor().alias("bin")
            )
            .group_by("segment_id", "label", "bin")
            .agg(
                pl.col("hr_bpm")
                .filter(pl.col("device") == "ECG")
                .median()
                .alias("ECG"),
                pl.col("hr_bpm")
                .filter(pl.col("device") == "BVP")
                .median()
                .alias("BVP"),
            )
            .drop_nulls()
        )
        fig = go.Figure()
        for label, name in LABEL_NAMES.items():
            d = binned.filter(pl.col("label") == label)
            if d.height:
                fig.add_scatter(
                    x=d["ECG"],
                    y=d["BVP"],
                    mode="markers",
                    marker=dict(
                        color=LABEL_COLORS[label], size=5, opacity=0.7
                    ),
                    name=name,
                    legendgroup="condition",
                    legendgrouptitle_text="Condition",
                )
        medians = binned.group_by("label").agg(pl.col("ECG", "BVP").median())
        for r in medians.sort("label").iter_rows(named=True):
            fig.add_scatter(
                x=[r["ECG"]],
                y=[r["BVP"]],
                mode="markers",
                marker=dict(
                    color=LABEL_COLORS[r["label"]],
                    size=16,
                    symbol="diamond",
                    line=dict(color="black", width=1.5),
                ),
                name=f"{LABEL_NAMES[r['label']]} median",
                legendgroup="condition median",
                legendgrouptitle_text="Condition median",
            )
        fig.add_scatter(
            x=[40, 160],
            y=[40, 160],
            mode="lines",
            line=dict(color="grey", dash="dash"),
            name="identity",
        )
        fig.update_layout(
            template="plotly_white",
            height=500,
            title=(
                f"BVP vs ECG heart rate, median of the valid beats per "
                f"{HR_AGREEMENT_BIN_S:.0f} s bin"
            ),
            xaxis=dict(
                title="ECG heart rate (bpm)", range=[40, 160], autorange=False
            ),
            yaxis=dict(
                title="BVP heart rate (bpm)", range=[40, 160], autorange=False
            ),
        )
        return fig

    def plot_heart_rate(beats: pl.DataFrame, subject_id: str) -> go.Figure:
        fig = go.Figure()
        d = beats.filter(pl.col("subject_id") == subject_id)
        for device, color in (
            ("ECG", SERIES_COLORS["chest"]),
            ("BVP", SERIES_COLORS["wrist"]),
        ):
            dev = d.filter(pl.col("device") == device)
            valid = dev.filter(pl.col("is_valid"))
            invalid = dev.filter(
                ~pl.col("is_valid") & pl.col("hr_bpm").is_not_null()
            )
            fig.add_scatter(
                x=valid["time_s"].to_numpy(),
                y=valid["hr_bpm"].to_numpy().astype(np.float32),
                mode="markers",
                marker=dict(color=color, size=3),
                name=f"{device} valid",
                legendgroup=device,
            )
            fig.add_scatter(
                x=invalid["time_s"].to_numpy(),
                y=invalid["hr_bpm"].clip(0, 220).to_numpy().astype(np.float32),
                mode="markers",
                marker=dict(color=color, size=5, symbol="x"),
                name=f"{device} invalid ({invalid.height / max(dev.height, 1):.1%})",
                legendgroup=device,
            )
        add_conditions(fig, segments, subject_id)
        fig.update_layout(
            template="plotly_white",
            height=430,
            title="Instantaneous heart rate of every beat",
            xaxis_title="time (s)",
            yaxis=dict(title="heart rate (bpm)", range=[30, 220]),
        )
        return fig

    return (
        BEAT_CONTEXT_S,
        HR_AGREEMENT_BIN_S,
        plot_detected_beats,
        plot_heart_rate,
        plot_hr_agreement,
    )


@app.cell
def _(
    SERIES_COLORS: dict[str, str],
    SUBJECTS: list[str],
    beats,
    median_stats,
    mo,
    moving_average_stats,
    pl,
    plot_heart_rate,
    plot_hr_agreement,
    plot_moving_average,
    plot_segment_medians,
):
    _valid = beats.filter("is_valid")
    _colors = {"ECG": SERIES_COLORS["chest"], "BVP": SERIES_COLORS["wrist"]}
    _titles = {"hr_bpm": "heart rate (bpm)"}
    hr_segment_stats = median_stats(_valid, ["hr_bpm"])
    hr_moving_average = moving_average_stats(_valid, ["hr_bpm"])
    mo.ui.tabs(
        {
            subject: mo.vstack(
                [
                    plot_heart_rate(beats, subject),
                    plot_moving_average(
                        hr_moving_average,
                        subject,
                        _colors,
                        _titles,
                        "Heart rate of the valid beats",
                    ),
                    plot_segment_medians(
                        hr_segment_stats.filter(
                            pl.col("subject_id") == subject
                        ),
                        _colors,
                        _titles,
                        "Heart rate of the valid beats",
                    ),
                    plot_hr_agreement(beats, subject),
                ]
            )
            for subject in SUBJECTS
        }
    )


@app.cell
def _(SUBJECTS: list[str], beats, mo, plot_detected_beats):
    mo.ui.tabs(
        {subject: plot_detected_beats(beats, subject) for subject in SUBJECTS}
    )


@app.cell(hide_code=True)
def _(SUMMARY_BIN_S: float, mo):
    mo.md(rf"""
    ## All subjects

    The checks above look at one subject at a time. This section pools all subjects to compare the two devices: first the ACC, then the heartbeats, and at the end one table with the main numbers per condition. Most measures are computed per {SUMMARY_BIN_S:g} s bin (`SUMMARY_BIN_S`). Nothing here changes the data that is saved.

    **Activity** is the standard deviation of the ACC magnitude within a bin, in g: about 0.002 g for a still device, about 0.1 g for a lot of movement.
    """)


@app.cell
def _(
    CHEST_HZ: int,
    LABEL_COLORS: dict[int, str],
    LABEL_NAMES: dict[int, str],
    SERIES_COLORS: dict[str, str],
    SUBJECTS: list[str],
    WRIST_ACC_HZ: int,
    go,
    make_subplots,
    np,
    pl,
):
    from plotly.colors import sample_colorscale as _sample_colorscale

    SUMMARY_BIN_S: float = 10.0
    MIN_BIN_FILL: float = 0.5  # ACC bins with fewer samples are dropped
    MIN_GROUP_BINS: int = (
        30  # movement-group points from fewer bins are hidden
    )
    ARTIFACTS: list[str] = [
        "no_ibi",
        "implausible",
        "ectopic",
        "after_ectopic",
        "extra",
        "after_extra",
        "longshort",
        "after_longshort",
        "missed",
    ]
    _subject_order = pl.Enum(SUBJECTS)
    _conditions = list(LABEL_NAMES.values())

    def beat_summary(beats: pl.DataFrame) -> pl.DataFrame:
        """One row per subject and device: counts, share valid, median HR."""
        return (
            beats.group_by("subject_id", "device")
            .agg(
                pl.len().alias("n_beats"),
                (pl.col("is_valid").mean() * 100).round(1).alias("valid_%"),
                pl.col("hr_bpm")
                .filter("is_valid")
                .median()
                .round(1)
                .alias("median_hr_bpm"),
                *(
                    (pl.col("artifact") == kind).sum().alias(kind)
                    for kind in ARTIFACTS
                ),
            )
            .sort(pl.col("subject_id").cast(_subject_order), "device")
        )

    def hr_bins(beats: pl.DataFrame) -> pl.DataFrame:
        """Median heart rate of the valid beats per SUMMARY_BIN_S bin, with
        one column per device; only bins where both devices have beats."""
        return (
            beats.filter("is_valid")
            .with_columns(
                (pl.col("time_s") / SUMMARY_BIN_S).floor().alias("bin")
            )
            .group_by("subject_id", "segment_id", "label", "bin")
            .agg(
                *(
                    pl.col("hr_bpm")
                    .filter(pl.col("device") == device)
                    .median()
                    .alias(device)
                    for device in ("ECG", "BVP")
                )
            )
            .drop_nulls()
            .with_columns(
                (pl.col("BVP") - pl.col("ECG")).alias("diff"),
                ((pl.col("BVP") + pl.col("ECG")) / 2).alias("mean"),
            )
        )

    def agreement_table(bins: pl.DataFrame) -> pl.DataFrame:
        """Bland–Altman bias, limits of agreement and MAE, overall and per
        condition."""

        def _metrics(d: pl.DataFrame, name: str) -> dict:
            bias, sd = d["diff"].mean(), d["diff"].std()
            return {
                "condition": name,
                "n_bins": d.height,
                "bias_bpm": round(bias, 2),
                "loa_low_bpm": round(bias - 1.96 * sd, 2),
                "loa_high_bpm": round(bias + 1.96 * sd, 2),
                "mae_bpm": round(d["diff"].abs().mean(), 2),
            }

        rows = [_metrics(bins, "all")] + [
            _metrics(bins.filter(pl.col("label") == label), name)
            for label, name in LABEL_NAMES.items()
            if bins.filter(pl.col("label") == label).height > 1
        ]
        return pl.DataFrame(rows)

    def plot_bland_altman(bins: pl.DataFrame) -> go.Figure:
        """Bland–Altman plot of the binned heart rates, one panel per
        condition with its own bias and limits of agreement, and a dotted
        guide line where BVP gives half the ECG heart rate (every second
        beat missed at the wrist)."""
        conditions = list(LABEL_NAMES.items())
        stats = {}
        for label, _name in conditions:
            diff = bins.filter(pl.col("label") == label)["diff"]
            stats[label] = (diff.mean(), diff.std())
        titles = [
            f"{name}: bias {stats[label][0]:+.1f}, "
            f"LoA {stats[label][0] - 1.96 * stats[label][1]:+.1f} to "
            f"{stats[label][0] + 1.96 * stats[label][1]:+.1f} bpm"
            for label, name in conditions
        ]
        fig = make_subplots(
            rows=2,
            cols=2,
            shared_xaxes=True,
            shared_yaxes=True,
            subplot_titles=titles,
            vertical_spacing=0.1,
            horizontal_spacing=0.04,
        )
        x_lo, x_hi = bins["mean"].min(), bins["mean"].max()
        for k, (label, name) in enumerate(conditions):
            row, col = k // 2 + 1, k % 2 + 1
            d = bins.filter(pl.col("label") == label).with_columns(
                (pl.col("bin") * SUMMARY_BIN_S / 60).alias("start_min"),
                (pl.col("BVP") / pl.col("ECG")).alias("ratio"),
            )
            # BVP = ECG / 2 -> diff = -ECG/2, mean = 3/4 ECG -> diff = -2/3 mean
            fig.add_scatter(
                x=[x_lo, x_hi],
                y=[-2 / 3 * x_lo, -2 / 3 * x_hi],
                mode="lines",
                line=dict(color="grey", width=1, dash="dot"),
                name="BVP = ½ ECG (every 2nd beat missed)",
                legendgroup="half",
                showlegend=k == 0,
                hovertemplate="BVP = ½ ECG: every second beat missed<extra></extra>",
                row=row,
                col=col,
            )
            fig.add_scatter(
                x=d["mean"].to_numpy().astype(np.float32),
                y=d["diff"].to_numpy().astype(np.float32),
                customdata=d.select(
                    "subject_id",
                    "segment_id",
                    "start_min",
                    "ECG",
                    "BVP",
                    "ratio",
                ).rows(),
                mode="markers",
                marker=dict(color=LABEL_COLORS[label], size=4, opacity=0.45),
                name=name,
                showlegend=False,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> · "
                    + name
                    + " (segment %{customdata[1]})"
                    + f"<br>{SUMMARY_BIN_S:g} s bin starting at %{{customdata[2]:.1f}} min"
                    + "<br>ECG %{customdata[3]:.1f} bpm · BVP %{customdata[4]:.1f} bpm"
                    + "<br>BVP − ECG %{y:+.1f} bpm · BVP / ECG %{customdata[5]:.2f}"
                    + "<extra></extra>"
                ),
                row=row,
                col=col,
            )
            bias, sd = stats[label]
            for y, dash in (
                (bias, "solid"),
                (bias - 1.96 * sd, "dash"),
                (bias + 1.96 * sd, "dash"),
            ):
                fig.add_hline(
                    y=y,
                    line=dict(color="black", width=1, dash=dash),
                    row=row,
                    col=col,
                )
        # legend entries for the reference lines (shapes have none)
        for name, color, dash in (
            ("0 = BVP and ECG agree", "#bbbbbb", "solid"),
            ("bias (mean difference)", "black", "solid"),
            ("95 % limits of agreement (bias ± 1.96 SD)", "black", "dash"),
        ):
            fig.add_scatter(
                x=[None],
                y=[None],
                mode="lines",
                line=dict(color=color, width=1, dash=dash),
                name=name,
            )
        fig.update_xaxes(
            title_text="mean of ECG and BVP heart rate (bpm)", row=2
        )
        fig.update_yaxes(title_text="BVP − ECG (bpm)", col=1)
        fig.update_yaxes(
            zeroline=True, zerolinecolor="#bbbbbb", zerolinewidth=1
        )
        fig.update_layout(
            template="plotly_white",
            height=750,
            title=(
                f"Bland–Altman, BVP vs ECG heart rate per condition, all subjects "
                f"({SUMMARY_BIN_S:.0f} s bins of valid beats)"
            ),
            legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
            margin=dict(t=110),
        )
        return fig

    def plot_condition_heatmap(
        values: pl.DataFrame,
        devices: list[str],
        value: str,
        title: str,
        colorbar_title: str,
        fmt: str,
    ) -> go.Figure:
        """Subjects × conditions heatmap, one panel per device. `values` has
        one row per subject, device and label, with the column `value`.
        Cells are drawn as SVG rectangles instead of a Plotly heatmap trace,
        which showed wrong colours in our browser (the heatmap trace is
        painted through a canvas)."""
        fig = make_subplots(
            rows=1,
            cols=len(devices),
            shared_yaxes=True,
            subplot_titles=devices,
        )
        zmax = values[value].max() or 1.0
        lookup = {
            (r["device"], r["subject_id"], r["label"]): r[value]
            for r in values.iter_rows(named=True)
        }
        for col, device in enumerate(devices, start=1):
            xs, ys, texts, zs = [], [], [], []
            for yi, subject in enumerate(SUBJECTS):
                for xi, (label, condition) in enumerate(LABEL_NAMES.items()):
                    v = lookup.get((device, subject, label))
                    if v is None:
                        continue
                    level = min(max(v / zmax, 0.0), 1.0)
                    fig.add_shape(
                        type="rect",
                        x0=xi - 0.5,
                        x1=xi + 0.5,
                        y0=yi - 0.5,
                        y1=yi + 0.5,
                        fillcolor=_sample_colorscale("Reds", [level])[0],
                        line=dict(color="white", width=1),
                        layer="below",
                        row=1,
                        col=col,
                    )
                    xs.append(xi)
                    ys.append(yi)
                    zs.append(v)
                    texts.append(
                        f"<span style='color:{'white' if level > 0.6 else 'black'}'>"
                        f"{format(v, fmt)}</span>"
                    )
            fig.add_scatter(
                x=xs,
                y=ys,
                mode="text",
                text=texts,
                customdata=[
                    [SUBJECTS[y], _conditions[x], z]
                    for x, y, z in zip(xs, ys, zs)
                ],
                hovertemplate="%{customdata[0]} · %{customdata[1]}<br>"
                + "%{customdata[2]:.3g}<extra>"
                + device
                + "</extra>",
                showlegend=False,
                row=1,
                col=col,
            )
            fig.update_xaxes(
                tickvals=list(range(len(_conditions))),
                ticktext=_conditions,
                range=[-0.5, len(_conditions) - 0.5],
                showgrid=False,
                zeroline=False,
                title_text="condition",
                row=1,
                col=col,
            )
        # invisible trace that only carries the colour bar
        fig.add_scatter(
            x=[None],
            y=[None],
            mode="markers",
            marker=dict(
                colorscale="Reds",
                cmin=0,
                cmax=zmax,
                color=[0],
                showscale=True,
                colorbar=dict(title=colorbar_title),
            ),
            showlegend=False,
            hoverinfo="skip",
        )
        fig.update_yaxes(
            tickvals=list(range(len(SUBJECTS))),
            ticktext=SUBJECTS,
            range=[len(SUBJECTS) - 0.5, -0.5],  # first subject on top
            showgrid=False,
            zeroline=False,
        )
        fig.update_yaxes(title_text="subject", col=1)
        fig.update_layout(
            template="plotly_white",
            height=150 + 30 * len(SUBJECTS),
            title=title,
        )
        return fig

    def invalid_share(beats: pl.DataFrame) -> pl.DataFrame:
        """Share of invalid beats (%) per subject, device and condition."""
        return beats.group_by("subject_id", "device", "label").agg(
            ((~pl.col("is_valid")).mean() * 100).alias("invalid_%")
        )

    def hr_medians(beats: pl.DataFrame) -> pl.DataFrame:
        """Median heart rate of the valid beats per subject, device and
        condition."""
        return (
            beats.filter("is_valid")
            .group_by("subject_id", "device", "label")
            .agg(pl.col("hr_bpm").median())
        )

    def per_condition_table(
        values: pl.DataFrame, value: str, unit: str
    ) -> pl.DataFrame:
        """Numbers behind a per-subject plot: for each device and condition,
        the median, minimum and maximum over the subjects (with who has the
        minimum and maximum), and the median over the subjects of their
        change from their own baseline. `values` has one row per subject,
        device and label, with the column `value`."""
        baseline = values.filter(pl.col("label") == 1).select(
            "subject_id", "device", pl.col(value).alias("_baseline")
        )
        return (
            values.join(baseline, on=["subject_id", "device"], how="left")
            .with_columns(
                (pl.col(value) - pl.col("_baseline")).alias("_change")
            )
            .group_by("device", "label")
            .agg(
                pl.len().alias("n_subjects"),
                pl.col(value).median().alias(f"median ({unit})"),
                pl.col(value).min().alias(f"min ({unit})"),
                pl.col("subject_id")
                .sort_by(value)
                .first()
                .alias("min subject"),
                pl.col(value).max().alias(f"max ({unit})"),
                pl.col("subject_id")
                .sort_by(value)
                .last()
                .alias("max subject"),
                pl.col("_change")
                .median()
                .alias(f"median change vs baseline ({unit})"),
            )
            .sort("device", "label")
            .with_columns(
                pl.col("label").replace_strict(LABEL_NAMES).alias("condition"),
                pl.selectors.float().round(4),
            )
            .select(
                "device",
                "condition",
                pl.exclude("device", "label", "condition"),
            )
        )

    def plot_hr_per_condition(beats: pl.DataFrame) -> go.Figure:
        medians = hr_medians(beats)
        fig = make_subplots(
            rows=1, cols=2, shared_yaxes=True, subplot_titles=("ECG", "BVP")
        )
        for col, (device, color) in enumerate(
            (("ECG", SERIES_COLORS["chest"]), ("BVP", SERIES_COLORS["wrist"])),
            start=1,
        ):
            d = medians.filter(pl.col("device") == device)
            for subject in SUBJECTS:
                s = d.filter(pl.col("subject_id") == subject).sort("label")
                fig.add_scatter(
                    x=s["label"].replace_strict(LABEL_NAMES),
                    y=s["hr_bpm"],
                    mode="lines+markers",
                    line=dict(color=color, width=1),
                    marker=dict(color=color, size=5),
                    opacity=0.35,
                    name=subject,
                    legendgroup=subject,
                    showlegend=False,
                    hovertemplate=subject
                    + " · %{x}: %{y:.1f} bpm<extra></extra>",
                    row=1,
                    col=col,
                )
            across = (
                d.group_by("label")
                .agg(pl.col("hr_bpm").median())
                .sort("label")
            )
            fig.add_scatter(
                x=across["label"].replace_strict(LABEL_NAMES),
                y=across["hr_bpm"],
                mode="lines+markers",
                line=dict(color=color, width=4),
                marker=dict(color=color, size=10),
                name=f"{device}, median of the subjects",
                row=1,
                col=col,
            )
        fig.update_xaxes(
            categoryorder="array",
            categoryarray=_conditions,
            title_text="condition",
        )
        fig.update_yaxes(title_text="median heart rate (bpm)", col=1)
        fig.update_layout(
            template="plotly_white",
            height=450,
            title="Median heart rate of the valid beats per condition, one line per subject",
        )
        return fig

    def acc_activity(acc: pl.DataFrame) -> pl.DataFrame:
        """Standard deviation of the ACC magnitude per SUMMARY_BIN_S bin,
        per subject, segment and device. Bins less than MIN_BIN_FILL full
        are dropped."""
        rate = (
            pl.when(pl.col("device") == "chest")
            .then(CHEST_HZ)
            .otherwise(WRIST_ACC_HZ)
        )
        return (
            acc.with_columns(
                (
                    pl.col("acc_x") ** 2
                    + pl.col("acc_y") ** 2
                    + pl.col("acc_z") ** 2
                )
                .sqrt()
                .alias("magnitude"),
                (pl.col("time_s") / SUMMARY_BIN_S).floor().alias("bin"),
            )
            .group_by("subject_id", "segment_id", "label", "device", "bin")
            .agg(
                pl.col("magnitude").std().alias("activity_g"),
                pl.len().alias("n"),
                rate.first().alias("rate"),
            )
            .filter(
                pl.col("n") >= MIN_BIN_FILL * pl.col("rate") * SUMMARY_BIN_S
            )
            .drop("n", "rate")
        )

    def movement_groups(
        activity: pl.DataFrame, beats: pl.DataFrame
    ) -> pl.DataFrame:
        """One row per 10 s bin with its wrist activity, its number of BVP
        beats and valid BVP beats, and its movement group: 1 for the 10 %
        stillest bins … 10 for the 10 % most active."""
        counts = (
            beats.filter(pl.col("device") == "BVP")
            .with_columns(
                (pl.col("time_s") / SUMMARY_BIN_S).floor().alias("bin")
            )
            .group_by("subject_id", "segment_id", "bin")
            .agg(
                pl.len().alias("n_beats"),
                pl.col("is_valid").sum().alias("n_valid"),
            )
        )
        return (
            activity.filter(pl.col("device") == "wrist")
            .join(counts, on=["subject_id", "segment_id", "bin"], how="inner")
            .with_columns(
                # rank-based groups 1-10, robust to tied activity values
                (
                    (pl.col("activity_g").rank("ordinal") - 1) * 10 // pl.len()
                    + 1
                ).alias("group")
            )
        )

    def _per_group(part: pl.DataFrame) -> pl.DataFrame:
        """Share of valid BVP beats per movement group; groups from fewer
        than MIN_GROUP_BINS bins are dropped."""
        return (
            part.group_by("group")
            .agg(
                (
                    pl.col("n_valid").sum() / pl.col("n_beats").sum() * 100
                ).alias("valid_%"),
                pl.len().alias("n_bins"),
            )
            .filter(pl.col("n_bins") >= MIN_GROUP_BINS)
            .sort("group")
        )

    def _group_ranges(d: pl.DataFrame) -> pl.DataFrame:
        """Activity range of each movement group (same for every condition)."""
        return (
            d.group_by("group")
            .agg(
                pl.col("activity_g").min().alias("lo"),
                pl.col("activity_g").max().alias("hi"),
            )
            .sort("group")
        )

    def movement_table(d: pl.DataFrame) -> pl.DataFrame:
        """Numbers behind the movement plot: per movement group, its activity
        range, its number of bins and the share of valid BVP beats, overall
        and per condition (empty when under MIN_GROUP_BINS bins)."""
        table = (
            _group_ranges(d)
            .join(_per_group(d), on="group", how="left")
            .rename(
                {
                    "lo": "activity from (g)",
                    "hi": "activity to (g)",
                    "n_bins": "bins",
                    "valid_%": "valid all (%)",
                }
            )
        )
        for label, name in LABEL_NAMES.items():
            c = _per_group(d.filter(pl.col("label") == label)).select(
                "group",
                pl.col("n_bins").alias(f"bins {name}"),
                pl.col("valid_%").alias(f"valid {name} (%)"),
            )
            table = table.join(c, on="group", how="left")
        return table.with_columns(pl.selectors.float().round(4)).rename(
            {"group": "movement group"}
        )

    def plot_movement_vs_bvp(d: pl.DataFrame) -> go.Figure:
        """Share of valid BVP beats per movement group, one panel per
        condition with all conditions in grey as a reference. `d` comes from
        `movement_groups`."""
        rho = d.select(
            pl.corr(
                "activity_g",
                pl.col("n_valid") / pl.col("n_beats"),
                method="spearman",
            )
        ).item()

        ranges = _group_ranges(d)
        ticktext = [
            f"{r['group']}<br>{r['lo']:.3f}–{r['hi']:.3f}"
            for r in ranges.iter_rows(named=True)
        ]

        overall = _per_group(d).join(ranges, on="group")
        hover = (
            "<br>movement group %{x}: %{customdata[1]:.3f}–%{customdata[2]:.3f} g"
            "<br>valid %{y:.1f} %<br>%{customdata[0]} bins<extra></extra>"
        )
        conditions = list(LABEL_NAMES.items())
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=[name for _, name in conditions],
            vertical_spacing=0.14,
            horizontal_spacing=0.06,
        )
        for k, (label, name) in enumerate(conditions):
            row, col = k // 2 + 1, k % 2 + 1
            # all conditions as a light reference in every panel
            fig.add_scatter(
                x=overall["group"].to_list(),
                y=overall["valid_%"].to_list(),
                customdata=overall.select("n_bins", "lo", "hi").rows(),
                mode="lines+markers",
                line=dict(color="#bbbbbb", width=2),
                marker=dict(color="#bbbbbb", size=5),
                name="all conditions",
                legendgroup="all",
                showlegend=k == 0,
                hovertemplate="all conditions" + hover,
                row=row,
                col=col,
            )
            c = _per_group(d.filter(pl.col("label") == label)).join(
                ranges, on="group"
            )
            fig.add_scatter(
                x=c["group"].to_list(),
                y=c["valid_%"].to_list(),
                customdata=c.select("n_bins", "lo", "hi").rows(),
                mode="lines+markers",
                line=dict(color=LABEL_COLORS[label], width=2.5),
                marker=dict(color=LABEL_COLORS[label], size=8),
                name=name,
                showlegend=False,
                hovertemplate=name + hover,
                row=row,
                col=col,
            )
        # Same fixed ranges on every panel instead of shared (matched) axes:
        # with matched axes and a fixed range, this figure rendered empty.
        # Numbers only on the ticks (ranges are in the hover and the note).
        y_values = [v for t in fig.data for v in (t.y or []) if v is not None]
        y_pad = 1.0
        fig.update_xaxes(tickvals=list(range(1, 11)), range=[0.5, 10.5])
        fig.update_yaxes(range=[min(y_values) - y_pad, max(y_values) + y_pad])
        fig.add_annotation(
            text=(
                "wrist movement group (1 = stillest 10 % of bins … "
                "10 = most active 10 %)<br><sub>activity range per group (g): "
                + " · ".join(t.replace("<br>", ": ") for t in ticktext[:5])
                + "<br>"
                + " · ".join(t.replace("<br>", ": ") for t in ticktext[5:])
                + "</sub>"
            ),
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.08,
            yanchor="top",
            showarrow=False,
        )
        fig.update_yaxes(title_text="valid BVP beats (%)", col=1)
        fig.update_layout(
            template="plotly_white",
            height=750,
            title=(
                "Valid BVP beats by amount of wrist movement, per condition, "
                f"all subjects ({SUMMARY_BIN_S:.0f} s bins, Spearman ρ = {rho:.2f})"
            ),
            legend=dict(orientation="h", y=-0.2, x=0.5, xanchor="center"),
            margin=dict(t=110, b=140),
        )
        return fig

    def condition_table(
        activity: pl.DataFrame,
        pairs: pl.DataFrame,
        beats: pl.DataFrame,
        bins: pl.DataFrame,
    ) -> pl.DataFrame:
        """Main numbers per condition, all subjects pooled: one row per
        metric, one column per condition and a last column over all
        conditions. `pairs` comes from `activity_pairs`, `bins` from
        `hr_bins`. Artefact shares are in % of all beats of the device;
        `after_*` counts with its type."""

        def _metrics(
            a: pl.DataFrame,
            pr: pl.DataFrame,
            b: pl.DataFrame,
            hb: pl.DataFrame,
        ) -> dict[str, float | None]:
            m: dict[str, float | None] = {
                "data (hours)": a.filter(pl.col("device") == "wrist").height
                * SUMMARY_BIN_S
                / 3600,
                "chest activity, median (g)": a.filter(
                    pl.col("device") == "chest"
                )["activity_g"].median(),
                "wrist activity, median (g)": a.filter(
                    pl.col("device") == "wrist"
                )["activity_g"].median(),
                "chest vs wrist activity, Spearman ρ": pr.select(
                    pl.corr("chest", "wrist", method="spearman")
                ).item(),
            }
            for device in ("ECG", "BVP"):
                db = b.filter(pl.col("device") == device)
                n = max(db.height, 1)
                m[f"{device} beats"] = db.height
                m[f"{device} median heart rate of valid beats (bpm)"] = (
                    db.filter("is_valid")["hr_bpm"].median()
                )
                m[f"{device} valid beats (%)"] = 100 * db["is_valid"].sum() / n
                for kind in (
                    "implausible",
                    "missed",
                    "extra",
                    "ectopic",
                    "longshort",
                ):
                    kinds = (
                        [kind]
                        if kind in ("implausible", "missed")
                        else [kind, f"after_{kind}"]
                    )
                    m[f"{device} {kind} (%)"] = (
                        100 * db["artifact"].is_in(kinds).sum() / n
                    )
            m["ECG vs BVP heart rate, Spearman ρ"] = hb.select(
                pl.corr("ECG", "BVP", method="spearman")
            ).item()
            m["BVP − ECG heart rate, bias (bpm)"] = hb["diff"].mean()
            m["BVP − ECG heart rate, mean absolute error (bpm)"] = (
                hb["diff"].abs().mean()
            )
            return m

        columns = {
            name: _metrics(
                activity.filter(pl.col("label") == label),
                pairs.filter(pl.col("label") == label),
                beats.filter(pl.col("label") == label),
                bins.filter(pl.col("label") == label),
            )
            for label, name in LABEL_NAMES.items()
        }
        columns["all"] = _metrics(activity, pairs, beats, bins)
        metrics = list(columns["all"])
        return pl.DataFrame(
            {
                "metric": metrics,
                **{
                    name: [
                        None if v[k] is None else round(float(v[k]), 4)
                        for k in metrics
                    ]
                    for name, v in columns.items()
                },
            }
        )

    def activity_pairs(activity: pl.DataFrame) -> pl.DataFrame:
        """Chest and wrist activity side by side, one row per 10 s bin where
        both devices have enough samples."""
        return (
            activity.group_by("subject_id", "segment_id", "label", "bin")
            .agg(
                *(
                    pl.col("activity_g")
                    .filter(pl.col("device") == device)
                    .first()
                    .alias(device)
                    for device in ("chest", "wrist")
                )
            )
            .drop_nulls()
        )

    def activity_correlation(pairs: pl.DataFrame) -> pl.DataFrame:
        """Spearman correlation of chest and wrist activity over the 10 s
        bins, per subject and condition."""
        return (
            pairs.group_by("subject_id", "label")
            .agg(pl.corr("chest", "wrist", method="spearman").alias("rho"))
            .with_columns(pl.lit("chest vs wrist").alias("device"))
        )

    def chest_wrist_table(pairs: pl.DataFrame) -> pl.DataFrame:
        """Numbers behind the chest vs wrist scatter, per condition and over
        all conditions: number of segments, median chest and wrist activity
        of the segments, median wrist / chest ratio, share of segments where
        the wrist moves more, and Spearman ρ of chest and wrist over the bins."""
        segments = pairs.group_by("subject_id", "segment_id", "label").agg(
            pl.col("chest", "wrist").median()
        )

        def _row(seg: pl.DataFrame, bins: pl.DataFrame, name: str) -> dict:
            return {
                "condition": name,
                "segments": seg.height,
                "chest median (g)": seg["chest"].median(),
                "wrist median (g)": seg["wrist"].median(),
                "wrist / chest, median": (
                    seg["wrist"] / seg["chest"]
                ).median(),
                "segments wrist > chest (%)": 100
                * (seg["wrist"] > seg["chest"]).mean(),
                "bins": bins.height,
                "Spearman ρ over bins": bins.select(
                    pl.corr("chest", "wrist", method="spearman")
                ).item(),
            }

        rows = [
            _row(
                segments.filter(pl.col("label") == label),
                pairs.filter(pl.col("label") == label),
                name,
            )
            for label, name in LABEL_NAMES.items()
        ] + [_row(segments, pairs, "all")]
        return pl.DataFrame(rows).with_columns(pl.selectors.float().round(4))

    def plot_chest_vs_wrist_activity(pairs: pl.DataFrame) -> go.Figure:
        """Median chest against median wrist activity, one point per subject
        and segment, coloured by condition."""
        rho = pairs.select(pl.corr("chest", "wrist", method="spearman")).item()
        medians = pairs.group_by("subject_id", "segment_id", "label").agg(
            pl.col("chest", "wrist").median()
        )
        fig = go.Figure()
        for label, name in LABEL_NAMES.items():
            d = medians.filter(pl.col("label") == label)
            fig.add_scatter(
                x=d["chest"],
                y=d["wrist"],
                customdata=d["subject_id"],
                mode="markers",
                marker=dict(color=LABEL_COLORS[label], size=10, opacity=0.85),
                name=name,
                legendgroup="condition",
                legendgrouptitle_text="Condition",
                hovertemplate="%{customdata} · "
                + name
                + "<br>chest %{x:.4f} g<br>wrist %{y:.4f} g<extra></extra>",
            )
        lo = min(medians["chest"].min(), medians["wrist"].min())
        hi = max(medians["chest"].max(), medians["wrist"].max())
        fig.add_scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line=dict(color="grey", dash="dash"),
            name="identity",
        )
        fig.update_layout(
            template="plotly_white",
            height=500,
            title=(
                "Chest vs wrist activity, median per subject and segment "
                f"(Spearman ρ over all {SUMMARY_BIN_S:.0f} s bins = {rho:.2f})"
            ),
            xaxis=dict(
                title="chest activity: SD of the ACC magnitude (g)", type="log"
            ),
            yaxis=dict(
                title="wrist activity: SD of the ACC magnitude (g)", type="log"
            ),
        )
        return fig

    return (
        MIN_GROUP_BINS,
        SUMMARY_BIN_S,
        acc_activity,
        activity_correlation,
        activity_pairs,
        agreement_table,
        beat_summary,
        chest_wrist_table,
        condition_table,
        hr_bins,
        hr_medians,
        invalid_share,
        movement_groups,
        movement_table,
        per_condition_table,
        plot_bland_altman,
        plot_chest_vs_wrist_activity,
        plot_condition_heatmap,
        plot_hr_per_condition,
        plot_movement_vs_bvp,
    )


@app.cell(hide_code=True)
def _(SUMMARY_BIN_S: float, mo):
    mo.md(rf"""
    ### ACC: chest vs wrist

    1. **Activity per condition**: median activity per subject and condition, for chest and wrist.
    2. **Chest vs wrist activity**: one point per subject and segment, the median activity of the chest against the wrist (log scales, dashed identity line). Points above the line mean the wrist moves more than the chest.
    3. **Correlation of chest and wrist activity**: per subject and condition, the Spearman correlation of chest and wrist activity over the {SUMMARY_BIN_S:g} s bins. Close to 1 when both devices see the same movements (e.g. the whole body moves), close to 0 when the wrist moves on its own (gestures, typing). Negative values are shown as white.

    Under each plot, a table gives its numbers. For the heatmaps and the heart rate per condition, it is per device and condition: the median, minimum and maximum over the subjects (with which subject), and the median over the subjects of their change from their own baseline. The chest vs wrist table gives per condition the number of segments, the median chest and wrist activity, the median wrist / chest ratio, the share of segments where the wrist moves more, and the Spearman ρ over the bins.
    """)


@app.cell
def _(acc, acc_activity):
    activity = acc_activity(acc)
    return (activity,)


@app.cell
def _(
    SUMMARY_BIN_S: float,
    activity,
    mo,
    per_condition_table,
    pl,
    plot_condition_heatmap,
):
    _medians = activity.group_by("subject_id", "device", "label").agg(
        pl.col("activity_g").median()
    )
    mo.vstack(
        [
            plot_condition_heatmap(
                _medians,
                ["chest", "wrist"],
                "activity_g",
                f"Median activity per subject and condition (SD of the ACC magnitude per {SUMMARY_BIN_S:.0f} s bin)",
                "activity (g)",
                ".3f",
            ),
            per_condition_table(_medians, "activity_g", "g"),
        ]
    )


@app.cell
def _(activity, activity_pairs):
    activity_by_bin = activity_pairs(activity)
    return (activity_by_bin,)


@app.cell
def _(activity_by_bin, chest_wrist_table, mo, plot_chest_vs_wrist_activity):
    mo.vstack(
        [
            plot_chest_vs_wrist_activity(activity_by_bin),
            chest_wrist_table(activity_by_bin),
        ]
    )


@app.cell
def _(
    activity_by_bin,
    activity_correlation,
    mo,
    per_condition_table,
    plot_condition_heatmap,
):
    _rho = activity_correlation(activity_by_bin)
    mo.vstack(
        [
            plot_condition_heatmap(
                _rho,
                ["chest vs wrist"],
                "rho",
                "Spearman correlation of chest and wrist activity per subject and condition",
                "Spearman ρ",
                ".2f",
            ),
            per_condition_table(_rho, "rho", "ρ"),
        ]
    )


@app.cell(hide_code=True)
def _(
    MAX_HR_BPM: float,
    MIN_GROUP_BINS: int,
    MIN_HR_BPM: float,
    SUMMARY_BIN_S: float,
    mo,
):
    mo.md(rf"""
    ### Heartbeats: ECG vs BVP

    1. **Beat summary**: per subject and device, the number of beats, the share of valid beats, the count of each `artifact` type and the median heart rate of the valid beats.
    2. **Invalid beats per condition**: share of invalid beats per subject and condition, for ECG and BVP. A high share for BVP and not for ECG means the wrist signal, not the heart, is the problem.
    3. **Bland–Altman, BVP vs ECG**: for every {SUMMARY_BIN_S:g} s bin where both devices have valid beats, the difference of their median heart rates (BVP − ECG) against their mean, one panel per condition. The solid line is the bias of the condition, the dashed lines its limits of agreement; the values are in the panel title. The table gives the bias (mean difference), the 95 % limits of agreement (bias ± 1.96 SD) and the mean absolute error, overall and per condition (Bland & Altman, 1986). Hover a point to see the subject, segment, bin start time, both heart rates and their ratio.
       - **Half heart rate**: during stress, a cloud of points lies far below 0, between 0 and the dotted line where BVP gives half the ECG heart rate. There, the wrist misses beats: on the dotted line it detects only every second beat of the bin (each interval doubled); between the line and 0, it misses some of them. These beats stay `is_valid`: the intervals are consistently long rather than abrupt, so Kubios does not flag them, and half of a stress heart rate is still inside {MIN_HR_BPM:g}–{MAX_HR_BPM:g} bpm (`MIN_HR_BPM`–`MAX_HR_BPM`). A beat-level check cannot catch this; it must be handled downstream, e.g. by window-level QC against ECG or by dropping high-movement windows.
       - **Diagonal stripes** (slope −2) come from the 64 Hz BVP sampling: its intervals change in steps of 1/64 s, so its heart rate takes a limited set of values, and a fixed BVP value with a changing ECG value moves a point along a line of slope −2.
    4. **Heart rate per condition**: median heart rate of the valid beats per subject and condition, one line per subject, for ECG and BVP. Heart rate is expected to rise during stress for most subjects.
    5. **Wrist movement vs BVP quality**: all {SUMMARY_BIN_S:g} s bins are sorted by wrist activity and cut into ten movement groups with the same number of bins, from 1 (the 10 % stillest bins) to 10 (the 10 % most active); the x axis shows the group and its activity range in g. Each point is the share of valid BVP beats among all beats of a group; there is one panel per condition, with all conditions together in light grey as a reference. Points built from fewer than {MIN_GROUP_BINS} bins (`MIN_GROUP_BINS`) are hidden, because so few bins give noisy shares. A falling line means that movement spoils the wrist signal. The title gives the Spearman correlation between activity and the share of valid beats per bin.

    Under each plot, a table gives its numbers (same per-condition table as above for the invalid beats and the heart rate per condition; for the movement plot, one row per movement group with its activity range, its number of bins and its share of valid BVP beats, overall and per condition).

    Reference: Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*, 327(8476), 307–310.
    """)


@app.cell
def _(beat_summary, beats):
    beat_summary(beats)


@app.cell
def _(beats, invalid_share, mo, per_condition_table, plot_condition_heatmap):
    _invalid = invalid_share(beats)
    mo.vstack(
        [
            plot_condition_heatmap(
                _invalid,
                ["ECG", "BVP"],
                "invalid_%",
                "Share of invalid beats per subject and condition",
                "invalid (%)",
                ".0f",
            ),
            per_condition_table(_invalid, "invalid_%", "%"),
        ]
    )


@app.cell
def _(beats, hr_bins):
    heart_rate_bins = hr_bins(beats)
    return (heart_rate_bins,)


@app.cell
def _(agreement_table, heart_rate_bins, mo, plot_bland_altman):
    mo.vstack(
        [plot_bland_altman(heart_rate_bins), agreement_table(heart_rate_bins)]
    )


@app.cell
def _(beats, hr_medians, mo, per_condition_table, plot_hr_per_condition):
    mo.vstack(
        [
            plot_hr_per_condition(beats),
            per_condition_table(hr_medians(beats), "hr_bpm", "bpm"),
        ]
    )


@app.cell
def _(
    activity,
    beats,
    mo,
    movement_groups,
    movement_table,
    plot_movement_vs_bvp,
):
    _groups = movement_groups(activity, beats)
    mo.vstack([plot_movement_vs_bvp(_groups), movement_table(_groups)])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Summary per condition

    One number per condition and metric, all subjects pooled, and a last column over all conditions:

    - **Data and movement**: hours of data, median chest and wrist activity, and the Spearman correlation of chest and wrist activity over the bins.
    - **Per device (ECG, BVP)**: number of beats, median heart rate of the valid beats, share of valid beats and of each artefact type, in % of all beats of the device (`after_*` counted with its type; the small remainder is the first beat of each segment, `no_ibi`).
    - **ECG vs BVP**: Spearman correlation of their median heart rates over the bins, Bland–Altman bias (BVP − ECG) and mean absolute error.
    """)


@app.cell
def _(activity, activity_by_bin, beats, condition_table, heart_rate_bins):
    condition_table(activity, activity_by_bin, beats, heart_rate_bins)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Save and validate `acc` and `beats`

    Both tables are saved to `data/preprocessed/`, then read back from disk and checked. `acc` is large, so it is checked lazily instead of being compared row by row.
    """)


@app.cell
def _(acc, beats, preprocessed_path):
    preprocessed_path.mkdir(parents=True, exist_ok=True)
    acc_path = preprocessed_path / "acc.parquet"
    beats_path = preprocessed_path / "beats.parquet"
    acc.write_parquet(acc_path)
    beats.write_parquet(beats_path)
    return acc_path, beats_path


@app.cell
def _(
    CHEST_HZ: int,
    MAX_IBI_S: float,
    MIN_IBI_S: float,
    WRIST_ACC_HZ: int,
    acc,
    acc_path,
    beats,
    beats_path,
    pl,
    segments,
):
    # reading the paths returned by the save cell makes marimo run it first
    saved_acc = pl.scan_parquet(acc_path)
    saved_beats = pl.read_parquet(beats_path)
    cardiac_checks: dict[str, bool] = {}

    # acc
    cardiac_checks["acc: same schema and row count as in memory"] = (
        saved_acc.collect_schema() == acc.schema
        and saved_acc.select(pl.len()).collect().item() == acc.height
    )
    cardiac_checks["acc: only chest and wrist devices"] = set(
        saved_acc.select(pl.col("device").unique()).collect()["device"]
    ) == {"chest", "wrist"}
    cardiac_checks["acc: no null or NaN"] = not (
        saved_acc.select(
            pl.any_horizontal(
                pl.all().is_null().any(),
                pl.col("acc_x", "acc_y", "acc_z").is_nan().any(),
            )
        )
        .collect()
        .item()
    )
    cardiac_checks["acc: label equals the label of the segment"] = (
        saved_acc.join(
            pl.LazyFrame(segments).select(
                "subject_id", "segment_id", pl.col("label").alias("label_seg")
            ),
            on=["subject_id", "segment_id"],
            how="left",
        )
        .select((pl.col("label") == pl.col("label_seg")).all())
        .collect()
        .item()
    )
    acc_steps = (
        saved_acc.select(
            "device",
            pl.col("time_s")
            .diff()
            .over("subject_id", "device", "segment_id")
            .alias("dt"),
        )
        .drop_nulls()
        .group_by("device")
        .agg(pl.col("dt").min().alias("lo"), pl.col("dt").max().alias("hi"))
        .collect()
    )
    acc_step = {"chest": 1 / CHEST_HZ, "wrist": 1 / WRIST_ACC_HZ}
    cardiac_checks["acc: native spacing inside each segment"] = all(
        abs(row["lo"] - acc_step[row["device"]]) < 1e-6
        and abs(row["hi"] - acc_step[row["device"]]) < 1e-6
        for row in acc_steps.iter_rows(named=True)
    )

    # beats
    cardiac_checks["beats: round trip equals in-memory frame"] = (
        saved_beats.equals(beats)
    )
    cardiac_checks["beats: only ECG and BVP devices"] = set(
        saved_beats["device"].unique()
    ) == {"ECG", "BVP"}
    cardiac_checks["beats: every subject has beats from both devices"] = (
        saved_beats.group_by("subject_id").agg(pl.col("device").n_unique())[
            "device"
        ]
        == 2
    ).all()
    cardiac_checks["beats: times strictly increasing per segment"] = (
        saved_beats.select(
            (
                pl.col("time_s")
                .diff()
                .over("subject_id", "device", "segment_id")
                > 0
            )
            .fill_null(True)
            .all()
        ).item()
    )
    cardiac_checks[
        "beats: IBI missing only on the first beat of a segment"
    ] = saved_beats.select(
        (
            pl.col("ibi_s").is_null()
            == (
                pl.int_range(pl.len()).over(
                    "subject_id", "device", "segment_id"
                )
                == 0
            )
        ).all()
    ).item()
    cardiac_checks["beats: hr_bpm = 60 / ibi_s"] = saved_beats.select(
        ((pl.col("hr_bpm") * pl.col("ibi_s") - 60).abs() < 1e-9)
        .fill_null(True)
        .all()
    ).item()
    cardiac_checks["beats: is_valid exactly when artifact is empty"] = (
        saved_beats.select(
            (pl.col("is_valid") == pl.col("artifact").is_null()).all()
        ).item()
    )
    cardiac_checks["beats: only known artifact labels"] = set(
        saved_beats["artifact"].drop_nulls().unique()
    ) <= {
        "no_ibi",
        "implausible",
        "ectopic",
        "missed",
        "extra",
        "longshort",
        "after_ectopic",
        "after_extra",
        "after_longshort",
    }
    cardiac_checks["beats: valid beats have a plausible IBI"] = (
        saved_beats.filter("is_valid")
        .select(pl.col("ibi_s").is_between(MIN_IBI_S, MAX_IBI_S).all())
        .item()
    )
    in_segment = saved_beats.join(
        segments, on=["subject_id", "segment_id"], how="left", suffix="_seg"
    )
    cardiac_checks["beats: every beat lies inside its segment, same label"] = (
        in_segment.select(
            (
                (pl.col("time_s") >= pl.col("t_start"))
                & (pl.col("time_s") <= pl.col("t_end") + 0.5)
                & (pl.col("label") == pl.col("label_seg"))
            ).all()
        ).item()
    )

    cardiac_failed = [name for name, ok in cardiac_checks.items() if not ok]
    assert not cardiac_failed, f"Failed checks: {cardiac_failed}"
    pl.DataFrame(
        {
            "check": list(cardiac_checks),
            "passed": list(cardiac_checks.values()),
        }
    )


@app.cell
def _(beats, pl):
    beats.group_by("device").agg(
        pl.len().alias("n_beats"),
        pl.col("is_valid").mean().alias("share_valid"),
        pl.col("hr_bpm").filter("is_valid").median().alias("median_hr_bpm"),
    )


if __name__ == "__main__":
    app.run()
