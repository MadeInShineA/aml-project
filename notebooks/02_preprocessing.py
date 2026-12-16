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

    return Path, go, mo, nk, pl


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Define the different constants
    """)


@app.cell
def _(mo):
    datasets_empty_dict = {
        "chest": None,
        "wrist_acc": None,
        "wrist_bvp": None,
        "wrist_eda_temp": None,
    }

    project_data_path = mo.notebook_dir().parent / "data"
    data_path = project_data_path / "processed"
    processed_path = project_data_path / "processed"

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


@app.cell
def _(Path, pl):
    def load_datasets(
        datasets: dict[str, None | pl.DataFrame], data_path: Path
    ) -> dict[str, pl.DataFrame]:

        res = {}
        for dataset_name, dataset in datasets.items():
            parquet_path = data_path / f"{dataset_name}.parquet"
            if not parquet_path.exists():
                raise FileNotFoundError(
                    f"Missing {parquet_path}. Run notebooks/01_load_data.py first "
                    "to create the processed Parquet files."
                )
            res[dataset_name] = pl.read_parquet(parquet_path)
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Assign segments to signals
    """)


@app.cell
def _(assign_segments, datasets_dict, find_segments):
    segments = find_segments(datasets_dict["chest"])
    chest = assign_segments(datasets_dict["chest"], segments)
    wrist_acc = assign_segments(datasets_dict["wrist_acc"], segments)
    wrist_bvp = assign_segments(datasets_dict["wrist_bvp"], segments)
    wrist_eda_temp = assign_segments(datasets_dict["wrist_eda_temp"], segments)
    return chest, segments


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Respiration
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clean the chest respiration signal
    """)


@app.cell
def _(CHEST_HZ: int, chest, nk, pl):
    resp_input = chest.select(
        "subject_id", "segment_id", "time_s", pl.col("chest_resp").alias("resp")
    )
    cleaned_parts = []
    for _, resp_segment in resp_input.sort("time_s").group_by(
        "subject_id", "segment_id", maintain_order=True
    ):
        cleaned = nk.rsp_clean(resp_segment["resp"].to_numpy(), sampling_rate=CHEST_HZ)
        cleaned_parts.append(
            resp_segment.with_columns(pl.Series("resp", cleaned))
        )
    resp_clean = pl.concat(cleaned_parts) if cleaned_parts else resp_input
    return resp_clean, resp_input


@app.cell
def _(go, pl, resp_clean, resp_input):
    clean_check_subject = resp_clean["subject_id"][0]
    clean_check_segment = resp_clean.filter(
        pl.col("subject_id") == clean_check_subject
    )["segment_id"][0]
    clean_check_raw = resp_input.filter(
        (pl.col("subject_id") == clean_check_subject)
        & (pl.col("segment_id") == clean_check_segment)
    ).head(5000)
    clean_check_filtered = resp_clean.filter(
        (pl.col("subject_id") == clean_check_subject)
        & (pl.col("segment_id") == clean_check_segment)
    ).head(5000)
    clean_check_fig = go.Figure()
    clean_check_fig.add_scatter(x=clean_check_raw["time_s"], y=clean_check_raw["resp"], name="Raw")
    clean_check_fig.add_scatter(x=clean_check_filtered["time_s"], y=clean_check_filtered["resp"], name="Cleaned")
    clean_check_fig.update_layout(title=f"Respiration cleaning · {clean_check_subject} · segment {clean_check_segment}", xaxis_title="Time (s)", yaxis_title="Respiration")
    clean_check_fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Detect inspiration and expiration onsets
    """)


@app.cell
def _(CHEST_HZ: int, nk, pl, resp_clean):
    resp_for_onsets = resp_clean
    inspiration_rows = []
    expiration_rows = []

    # NeuroKit2 marks troughs as inspiration onsets and peaks as expiration
    # onsets. Process each continuous segment independently so gaps are never
    # interpreted as part of a breath.
    for (subject_id, segment_id), onset_segment in resp_for_onsets.sort("time_s").group_by(
        "subject_id", "segment_id", maintain_order=True
    ):
        resp_values = onset_segment["resp"].to_numpy()
        if len(resp_values) < CHEST_HZ:
            continue
        onset_info = nk.rsp_findpeaks(
            resp_values, sampling_rate=CHEST_HZ, method="khodadad2018"
        )
        resp_peaks = onset_info["RSP_Peaks"]
        resp_troughs = onset_info["RSP_Troughs"]
        resp_times = onset_segment["time_s"].to_numpy()
        for sample_idx in resp_troughs:
            inspiration_rows.append((subject_id, segment_id, float(resp_times[sample_idx]), float(resp_values[sample_idx])))
        for sample_idx in resp_peaks:
            expiration_rows.append((subject_id, segment_id, float(resp_times[sample_idx]), float(resp_values[sample_idx])))

    onset_schema = {
        "subject_id": pl.String,
        "segment_id": pl.Int64,
        "time_s": pl.Float64,
        "resp": pl.Float64,
    }
    inspiration_onsets = pl.DataFrame(inspiration_rows, schema=onset_schema, orient="row")
    expiration_onsets = pl.DataFrame(expiration_rows, schema=onset_schema, orient="row")
    return expiration_onsets, inspiration_onsets, resp_for_onsets


@app.cell
def _(
    CHEST_HZ: int,
    expiration_onsets,
    go,
    inspiration_onsets,
    pl,
    resp_for_onsets,
):
    onset_check_subject = resp_for_onsets["subject_id"][0]
    onset_check_segment = resp_for_onsets.filter(
        pl.col("subject_id") == onset_check_subject
    )["segment_id"][0]
    onset_check_signal = resp_for_onsets.filter(
        (pl.col("subject_id") == onset_check_subject)
        & (pl.col("segment_id") == onset_check_segment)
    ).head(60 * CHEST_HZ)
    onset_check_start = onset_check_signal["time_s"][0]
    onset_check_end = onset_check_signal["time_s"][-1]
    onset_check_fig = go.Figure()
    onset_check_preview = onset_check_signal.gather_every(10)
    onset_check_fig.add_scatter(
        x=onset_check_preview["time_s"],
        y=onset_check_preview["resp"],
        mode="lines",
        name="Cleaned respiration",
    )
    for onset_table, onset_name, onset_color in (
        (inspiration_onsets, "Inspiration", "#2ca02c"),
        (expiration_onsets, "Expiration", "#d62728"),
    ):
        onset_check_points = onset_table.filter(
            (pl.col("subject_id") == onset_check_subject)
            & (pl.col("segment_id") == onset_check_segment)
            & pl.col("time_s").is_between(onset_check_start, onset_check_end)
        )
        onset_check_fig.add_scatter(x=onset_check_points["time_s"], y=onset_check_points["resp"], mode="markers", name=onset_name, marker_color=onset_color)
    onset_check_fig.update_layout(title=f"Detected onsets · {onset_check_subject} · segment {onset_check_segment}", xaxis_title="Time (s)", yaxis_title="Respiration")
    onset_check_fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Pair onsets into valid breath cycles
    """)


@app.cell
def _(expiration_onsets, inspiration_onsets, pl):
    _keys = ["subject_id", "segment_id"]
    _inspirations = (
        inspiration_onsets.rename({"time_s": "inspiration_s", "resp": "inspiration_resp"})
        .sort("inspiration_s")
        .with_columns(
            pl.col("inspiration_s").shift(-1).over(_keys).alias("next_inspiration_s"),
            pl.col("inspiration_resp").shift(-1).over(_keys).alias("next_inspiration_resp"),
        )
        .drop_nulls("next_inspiration_s")
    )
    _expirations = (
        expiration_onsets.rename({"time_s": "expiration_s", "resp": "expiration_resp"})
        .sort("expiration_s")
        .with_columns(
            pl.col("expiration_s").shift(-1).over(_keys).alias("next_expiration_s")
        )
    )
    # The first expiration must lie inside the cycle, and the second outside it.
    paired_breath_cycles = (
        _inspirations.join_asof(
            _expirations,
            left_on="inspiration_s",
            right_on="expiration_s",
            by=_keys,
            strategy="forward",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .filter(
            (pl.col("expiration_s") < pl.col("next_inspiration_s"))
            & (
                pl.col("next_expiration_s").is_null()
                | (pl.col("next_expiration_s") >= pl.col("next_inspiration_s"))
            )
        )
        .drop("next_expiration_s")
        .sort(*_keys, "inspiration_s")
    )
    return (paired_breath_cycles,)


@app.cell
def _(go, mo, paired_breath_cycles, pl):
    if paired_breath_cycles.is_empty():
        _cycle_preview = mo.md("No valid breathing cycles detected.")
    else:
        _subject, _segment = paired_breath_cycles.select(
            "subject_id", "segment_id"
        ).row(0)
        _cycles = paired_breath_cycles.filter(
            (pl.col("subject_id") == _subject) & (pl.col("segment_id") == _segment)
        ).head(10)
        _cycle_labels = [str(i) for i in range(1, _cycles.height + 1)]
        _cycle_fig = go.Figure()
        _cycle_fig.add_bar(
            x=_cycle_labels,
            y=_cycles["expiration_s"] - _cycles["inspiration_s"],
            name="Inspiration",
            marker_color="#2ca02c",
        )
        _cycle_fig.add_bar(
            x=_cycle_labels,
            y=_cycles["next_inspiration_s"] - _cycles["expiration_s"],
            name="Expiration",
            marker_color="#d62728",
        )
        _cycle_fig.update_layout(
            title=f"Breathing cycles · {_subject} · segment {_segment}",
            barmode="stack",
            xaxis_title="Cycle",
            yaxis_title="Duration (s)",
        )
        _cycle_fig.update_xaxes(type="category")
        _cycle_preview = mo.vstack([
            mo.md(f"**{paired_breath_cycles.height:,} valid cycles in total**"),
            _cycle_fig,
        ])
    _cycle_preview


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Compute interval, breathing rate, amplitude, and inspiration/expiration durations
    """)


@app.cell
def _(paired_breath_cycles, pl):
    breaths = paired_breath_cycles.with_columns(
        (pl.col("next_inspiration_s") - pl.col("inspiration_s")).alias("interval_s"),
        (pl.col("expiration_resp") - pl.col("inspiration_resp")).alias("amplitude"),
        (pl.col("expiration_s") - pl.col("inspiration_s")).alias("inspiration_duration_s"),
        (pl.col("next_inspiration_s") - pl.col("expiration_s")).alias("expiration_duration_s"),
    ).with_columns(
        (60 / pl.col("interval_s")).alias("breathing_rate_bpm"),
    )
    return (breaths,)


@app.cell
def _(breaths, mo, pl):
    if breaths.is_empty():
        _metrics_preview = mo.md("No valid cycles to summarize.")
    else:
        _interval, _rate, _amplitude, _inspiration, _expiration = breaths.select(
            pl.col(
                "interval_s", "breathing_rate_bpm", "amplitude",
                "inspiration_duration_s", "expiration_duration_s",
            ).median()
        ).row(0)
        _metrics_preview = mo.md(f"""
        **Median values across {breaths.height:,} cycles**

        - Time between inspiration onsets: **{_interval:.2f} s**
        - Breathing rate: **{_rate:.1f} breaths/min**
        - Trough-to-peak amplitude: **{_amplitude:.2f}** (signal units)
        - Inspiration duration: **{_inspiration:.2f} s**
        - Expiration duration: **{_expiration:.2f} s**
        """)
    _metrics_preview


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Save breaths
    """)


@app.cell
def _(breaths, mo, processed_path):
    breaths_path = processed_path / "breaths.parquet"
    processed_path.mkdir(parents=True, exist_ok=True)
    breaths.write_parquet(breaths_path, compression="zstd")
    mo.md(f"**{breaths.height:,} cycles saved** to `{breaths_path}`.")
    return (breaths_path,)


@app.cell
def _(breaths, breaths_path, mo, pl):
    _saved_breaths = pl.scan_parquet(breaths_path)
    _breath_count = _saved_breaths.select(pl.len()).collect().item()
    if _saved_breaths.collect_schema() != breaths.schema or _breath_count != breaths.height:
        raise ValueError("Breaths export does not match the source schema or row count.")
    mo.md(f"**Verified breaths.parquet:** {_breath_count:,} rows and matching schema.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Compute RVT from the cleaned respiration signal
    """)


@app.cell
def _(breaths, pl, processed_path):
    from tqdm import tqdm as _tqdm

    rvt_export_path = processed_path / "rvt_by_cycle.parquet"
    with _tqdm(total=2, desc="Compute and save RVT", unit="step") as _progress:
        respiration_rvt = breaths.select(
            "subject_id",
            "segment_id",
            pl.col("expiration_s").alias("time_s"),
            (pl.col("amplitude") / pl.col("interval_s")).alias("rvt"),
        ).filter(pl.col("rvt").is_finite())
        _progress.update()

        processed_path.mkdir(parents=True, exist_ok=True)
        _temporary_path = rvt_export_path.with_suffix(".tmp")
        respiration_rvt.write_parquet(_temporary_path)
        _temporary_path.replace(rvt_export_path)
        _progress.update()
    return respiration_rvt, rvt_export_path


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    RVT (*Respiratory Volume per Time*) combines breath amplitude and breathing rate.
    For each cycle, we divide the trough-to-peak amplitude by the cycle duration.
    We assign that value to the start of expiration and interpolate between cycles on the 4 Hz grid.
    The chest belt measures chest movement, so RVT is expressed in belt signal units per second.
    """)


@app.cell
def _(breaths, go, mo, pl, respiration_rvt, rvt_export_path):
    _saved_count = pl.scan_parquet(rvt_export_path).select(pl.len()).collect().item()
    if _saved_count != respiration_rvt.height:
        raise ValueError(
            f"RVT export has {_saved_count:,} rows, expected {respiration_rvt.height:,}."
        )
    if respiration_rvt.is_empty():
        _rvt_preview = mo.md("No finite RVT values available.")
    else:
        _subject, _segment = respiration_rvt.select("subject_id", "segment_id").row(0)
        _cycles = respiration_rvt.filter(
            (pl.col("subject_id") == _subject) & (pl.col("segment_id") == _segment)
        ).sort("time_s").head(30)
        _rvt_preview = go.Figure(go.Scatter(
            x=_cycles["time_s"], y=_cycles["rvt"], mode="lines+markers",
        ))
        _rvt_preview.update_layout(
            title=f"RVT per breath · {_subject} · segment {_segment}",
            xaxis_title="Expiration onset (s)",
            yaxis_title="RVT (belt signal units/s)",
        )
    mo.vstack([
        _rvt_preview,
        mo.md(f"**{_saved_count:,} / {breaths.height:,} input cycles saved and verified.**"),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Put cleaned respiration and RVT on a 4 Hz grid
    """)


@app.cell
def _(pl, resp_clean, respiration_rvt):
    import numpy as _np
    from tqdm import tqdm as _tqdm

    _keys = ["subject_id", "segment_id"]
    # Average the cleaned samples in each quarter-second bin.
    _resp_grid = (
        resp_clean.with_columns(
            ((pl.col("time_s") * 4).floor() / 4).alias("time_s")
        )
        .group_by(*_keys, "time_s")
        .agg(pl.col("resp").mean())
        .sort(*_keys, "time_s")
    )
    _anchors = respiration_rvt.sort("time_s").partition_by(_keys, as_dict=True)
    _grid_parts = []
    _grid_groups = _resp_grid.group_by(_keys, maintain_order=True)
    _group_count = _resp_grid.select(pl.struct(*_keys).n_unique()).item()
    for _key, _grid_segment in _tqdm(
        _grid_groups, total=_group_count, desc="Build 4 Hz grid", unit="segment"
    ):
        _cycle_rvt = _anchors.get(_key)
        _grid_rvt = pl.lit(None, dtype=pl.Float64).alias("rvt")
        if _cycle_rvt is not None:
            _grid_rvt = pl.Series(
                "rvt",
                _np.interp(
                    _grid_segment["time_s"].to_numpy(),
                    _cycle_rvt["time_s"].to_numpy(),
                    _cycle_rvt["rvt"].to_numpy(),
                    left=_np.nan,
                    right=_np.nan,
                ),
            ).fill_nan(None)
        _grid_parts.append(_grid_segment.with_columns(_grid_rvt))
    rsp = (
        pl.concat(_grid_parts)
        if _grid_parts
        else _resp_grid.with_columns(pl.lit(None, dtype=pl.Float64).alias("rvt"))
    )
    return (rsp,)


@app.cell
def _(go, mo, pl, rsp):
    from plotly.subplots import make_subplots as _make_subplots

    if rsp.is_empty():
        _grid_preview = mo.md("No 4 Hz samples to plot.")
    else:
        _with_rvt = rsp.filter(pl.col("rvt").is_not_null())
        _subject, _segment, _start = (
            _with_rvt if not _with_rvt.is_empty() else rsp
        ).select("subject_id", "segment_id", "time_s").row(0)
        _window = rsp.filter(
            (pl.col("subject_id") == _subject)
            & (pl.col("segment_id") == _segment)
            & pl.col("time_s").is_between(_start, _start + 60, closed="left")
        ).sort("time_s")
        _grid_preview = _make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            subplot_titles=("Cleaned respiration", "RVT"),
        )
        for _row, _column in enumerate(("resp", "rvt"), start=1):
            _grid_preview.add_trace(
                go.Scatter(
                    x=_window["time_s"],
                    y=_window[_column],
                    mode="lines+markers",
                    marker={"size": 3},
                ),
                row=_row,
                col=1,
            )
        _grid_preview.update_yaxes(title_text="Belt signal units", row=1, col=1)
        _grid_preview.update_yaxes(title_text="Belt signal units/s", row=2, col=1)
        _grid_preview.update_xaxes(title_text="Time (s)", row=2, col=1)
        _grid_preview.update_layout(
            title=f"4 Hz grid · {_subject} · segment {_segment}",
            height=500,
            showlegend=False,
        )
        _grid_preview = mo.ui.plotly(_grid_preview)
    _grid_preview


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Save and validate rsp
    """)


@app.cell
def _(processed_path, rsp):
    rsp_path = processed_path / "rsp.parquet"
    processed_path.mkdir(parents=True, exist_ok=True)
    _temporary_path = rsp_path.with_suffix(".tmp")
    rsp.write_parquet(_temporary_path, compression="zstd")
    _temporary_path.replace(rsp_path)
    return (rsp_path,)


@app.cell
def _(mo, pl, rsp, rsp_path):
    _saved_rsp = pl.scan_parquet(rsp_path)
    if _saved_rsp.collect_schema() != rsp.schema:
        raise ValueError("RSP export does not match the source schema.")
    _rsp_check = _saved_rsp.select(
        pl.len().alias("rows"),
        pl.struct("subject_id", "segment_id", "time_s").n_unique().alias("unique_rows"),
        (pl.col("time_s") * 4 % 1 == 0).fill_null(False).all().alias("on_grid"),
        pl.col("rvt").count().alias("rvt_rows"),
    ).collect().row(0, named=True)
    if (
        _rsp_check["rows"] != rsp.height
        or _rsp_check["unique_rows"] != _rsp_check["rows"]
        or not _rsp_check["on_grid"]
    ):
        raise ValueError("RSP export has a row count mismatch, duplicate keys, or off-grid times.")
    mo.md(
        f"**Verified rsp.parquet:** {_rsp_check['rows']:,} rows on the 4 Hz grid, "
        f"{_rsp_check['rvt_rows']:,} with RVT."
    )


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


if __name__ == "__main__":
    app.run()
