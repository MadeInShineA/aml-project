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

    return Path, go, mo, np, pl, signal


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
    processed_path = Path("./data/processed")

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
    return (
        CHEST_HZ,
        LABEL_COLORS,
        LABEL_NAMES,
        WRIST_ACC_HZ,
        data_path,
        datasets_empty_dict,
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
def _(CHEST_HZ: int, LABEL_COLORS: dict[int, str], go, pl):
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
        """Shade each segment of a subject with its condition colour."""
        for seg in segments.filter(
            pl.col("subject_id") == subject_id
        ).iter_rows(named=True):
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

    return assign_segments, find_segments


@app.cell
def _(assign_segments, datasets_dict, find_segments):
    segments = find_segments(datasets_dict["chest"])
    chest = assign_segments(datasets_dict["chest"], segments)
    wrist_acc = assign_segments(datasets_dict["wrist_acc"], segments)
    wrist_bvp = assign_segments(datasets_dict["wrist_bvp"], segments)
    wrist_eda_temp = assign_segments(datasets_dict["wrist_eda_temp"], segments)
    return chest, segments, wrist_acc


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
def _(mo):
    mo.md(r"""
    ## Check that the devices are aligned
    """)


@app.cell
def _(WRIST_ACC_HZ: int, go, np, pl, signal):
    def acc_grid(chest: pl.DataFrame, wrist_acc: pl.DataFrame) -> pl.DataFrame:
        """ACC magnitude and 1 s activity of both devices on a common 32 Hz grid.

        The magnitude √(x²+y²+z²) ignores sensor orientation. Activity (std of the
        magnitude over 1 s) captures movement bursts and is used for alignment.

        Returns:
            One row per subject and grid step `k` (time = k / 32 s) with
            `chest/wrist_acc_mag` and `chest/wrist_activity`.
        """

        def magnitude(prefix: str) -> pl.Expr:
            return (
                pl.col(f"{prefix}_acc_x") ** 2
                + pl.col(f"{prefix}_acc_y") ** 2
                + pl.col(f"{prefix}_acc_z") ** 2
            ).sqrt()

        grid = (
            (pl.col("time_s") * WRIST_ACC_HZ).floor().cast(pl.Int64).alias("k")
        )
        return (
            chest.select(
                "subject_id",
                "segment_id",
                "label",
                grid,
                magnitude("chest").alias("chest_acc_mag"),
            )
            .group_by("subject_id", "segment_id", "label", "k")
            .agg(pl.col("chest_acc_mag").mean())
            .join(
                wrist_acc.select(
                    "subject_id",
                    grid,
                    magnitude("wrist").alias("wrist_acc_mag"),
                )
                .group_by("subject_id", "k")
                .agg(pl.col("wrist_acc_mag").mean()),
                on=["subject_id", "k"],
            )
            .sort("subject_id", "k")
            .with_columns(
                (pl.col("k") / WRIST_ACC_HZ).alias("time_s"),
                *(
                    pl.col(f"{d}_acc_mag")
                    .rolling_std(WRIST_ACC_HZ, center=True)
                    .over("subject_id", "segment_id")
                    .alias(f"{d}_activity")
                    for d in ("chest", "wrist")
                ),
            )
        )

    def cross_correlation(
        sub: pl.DataFrame, max_lag_s: float = 10.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """Correlation between wrist and chest activity for shifts of ±max_lag_s.

        Aligned clocks peak at lag 0; a positive lag means the wrist is late.
        Gaps between segments are filled with 0 so they don't count.

        Args:
            sub: rows of `acc_grid` for one subject.

        Returns:
            (lags in seconds, correlation at each lag).
        """
        sub = sub.drop_nulls(["chest_activity", "wrist_activity"])
        k = sub["k"].to_numpy() - sub["k"].min()
        series = {}
        for d in ("chest", "wrist"):
            v = sub[f"{d}_activity"].to_numpy()
            x = np.zeros(k.max() + 1)
            x[k] = (v - v.mean()) / v.std()
            series[d] = x
        corr = signal.correlate(
            series["wrist"], series["chest"], mode="full", method="fft"
        ) / len(sub)
        lags = (
            signal.correlation_lags(
                len(series["wrist"]), len(series["chest"]), mode="full"
            )
            / WRIST_ACC_HZ
        )
        keep = np.abs(lags) <= max_lag_s
        return lags[keep], corr[keep]

    def plot_cross_correlation(
        xcorr: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> go.Figure:
        """One correlation-vs-lag curve per subject; each should peak at 0 s."""
        fig = go.Figure()
        for subject_id, (lags, corr) in xcorr.items():
            fig.add_scatter(x=lags, y=corr, mode="lines", name=subject_id)
        fig.add_vline(x=0, line_dash="dot")
        fig.update_layout(
            title="Wrist vs chest movement: correlation vs lag",
            xaxis_title="lag (s), + = wrist late",
            yaxis_title="correlation",
            template="plotly_white",
            height=400,
        )
        return fig

    return acc_grid, cross_correlation, plot_cross_correlation


@app.cell
def _(
    SUBJECTS: list[str],
    acc_grid,
    chest,
    cross_correlation,
    np,
    pl,
    wrist_acc,
):
    acc = acc_grid(chest, wrist_acc)
    xcorr = {
        _s: cross_correlation(acc.filter(pl.col("subject_id") == _s))
        for _s in SUBJECTS
    }
    alignment = pl.DataFrame(
        [
            {
                "subject_id": _s,
                "best_lag_s": float(_l[np.argmax(_c)]),
                "peak_r": float(_c.max()),
            }
            for _s, (_l, _c) in xcorr.items()
        ]
    )
    alignment
    return (xcorr,)


@app.cell
def _(plot_cross_correlation, xcorr):
    plot_cross_correlation(xcorr)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    All the subjects except S3 appear to have their motions quite aligned, this should be looked further
    """)


if __name__ == "__main__":
    app.run()
