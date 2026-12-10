import marimo

__generated_with = "0.25.2"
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

    return Path, go, mo, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Define the different constants
    """)
    return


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
        data_path,
        datasets_empty_dict,
        processed_path,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load the different parquet files
    """)
    return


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
    return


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Assign segments to signals
    """)
    return


@app.cell
def _(assign_segments, datasets_dict, find_segments):
    segments = find_segments(datasets_dict["chest"])
    chest = assign_segments(datasets_dict["chest"], segments)
    wrist_acc = assign_segments(datasets_dict["wrist_acc"], segments)
    wrist_bvp = assign_segments(datasets_dict["wrist_bvp"], segments)
    wrist_eda_temp = assign_segments(datasets_dict["wrist_eda_temp"], segments)
    return chest, segments, wrist_acc, wrist_bvp, wrist_eda_temp


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Respiration
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clean the chest respiration signal
    """)
    return


@app.cell
def _(chest, pl):
    resp_input = chest.select(
        "subject_id", "segment_id", "time_s", pl.col("chest_resp").alias("resp")
    )
    resp_clean = None
    return resp_input, resp_clean


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Detect inspiration and expiration onsets
    """)
    return


@app.cell
def _(resp_clean):
    resp_for_onsets = resp_clean
    inspiration_onsets = None
    expiration_onsets = None
    return expiration_onsets, inspiration_onsets, resp_for_onsets


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Pair onsets into valid breath cycles
    """)
    return


@app.cell
def _(expiration_onsets, inspiration_onsets):
    onsets_for_pairing = (inspiration_onsets, expiration_onsets)
    breath_cycles = None
    return breath_cycles, onsets_for_pairing


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Compute interval, breathing rate, amplitude, and inspiration/expiration durations
    """)
    return


@app.cell
def _(breath_cycles):
    cycles_for_metrics = breath_cycles
    breaths = None
    return breaths, cycles_for_metrics


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Save breaths
    """)
    return


@app.cell
def _(breaths, processed_path):
    breaths_to_save = breaths
    breaths_path = processed_path / "breaths.parquet"
    return breaths_path, breaths_to_save


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Compute RVT from the cleaned respiration signal
    """)
    return


@app.cell
def _(resp_clean):
    resp_for_rvt = resp_clean
    rvt = None
    return resp_for_rvt, rvt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Put cleaned respiration and RVT on a 4 Hz grid
    """)
    return


@app.cell
def _(resp_clean, rvt):
    resp_for_grid = resp_clean
    rvt_for_grid = rvt
    rsp = None
    return resp_for_grid, rsp, rvt_for_grid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Save and validate rsp
    """)
    return


@app.cell
def _(processed_path, rsp):
    rsp_to_save = rsp
    rsp_path = processed_path / "rsp.parquet"
    rsp_validation = None
    return rsp_path, rsp_to_save, rsp_validation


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
    return


if __name__ == "__main__":
    app.run()
