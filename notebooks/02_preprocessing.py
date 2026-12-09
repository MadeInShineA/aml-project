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

    return Path, go, mo, nk, np, pl, signal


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
    return (
        CHEST_HZ,
        LABEL_COLORS,
        LABEL_NAMES,
        SERIES_COLORS,
        SLOW_HZ,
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

    return add_conditions, assign_segments, find_segments


@app.cell
def _(assign_segments, datasets_dict, find_segments):
    segments = find_segments(datasets_dict["chest"])
    chest = assign_segments(datasets_dict["chest"], segments)
    wrist_acc = assign_segments(datasets_dict["wrist_acc"], segments)
    wrist_bvp = assign_segments(datasets_dict["wrist_bvp"], segments)
    wrist_eda_temp = assign_segments(datasets_dict["wrist_eda_temp"], segments)
    return chest, segments, wrist_eda_temp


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
    ## EDA, temperature and EMG on the 4 Hz grid

    The wrist E4 records EDA and temperature at 4 Hz, whereas the chest RespiBAN records everything at 700 Hz. The chest EDA, temperature and EMG envelope are put on the timestamps of the wrist samples, so the two devices can be compared row by row.

    - **EDA and temperature** are averaged over the 0.25 s window centred on each wrist timestamp. The average acts as the anti-aliasing filter.
    - **EMG** is a zero-mean oscillation, so averaging it would give ~0. It is first high-pass filtered (removes drift and motion artefacts), then rectified, then averaged over the same windows. This gives the mean absolute value, i.e. the envelope.
    - Sensor dropouts (samples where the chest outputs all zeros) are ignored, and windows covered by less than half of their chest samples are dropped.
    """)


@app.cell
def _():
    EDA_LOWPASS_HZ: float = 1.0  # EDA is slow; keeps what the 4 Hz grid can hold
    EMG_HIGHPASS_HZ: float = 20.0
    MIN_WINDOW_FILL: float = 0.5
    SCR_MIN_AMPLITUDE: float = 0.01  # µS, usual lower bound for a valid SCR
    return EDA_LOWPASS_HZ, EMG_HIGHPASS_HZ, MIN_WINDOW_FILL, SCR_MIN_AMPLITUDE


@app.cell
def _(
    CHEST_HZ: int,
    EMG_HIGHPASS_HZ: float,
    MIN_WINDOW_FILL: float,
    SLOW_HZ: int,
    np,
    pl,
    signal,
):
    def chest_to_slow_grid(chest: pl.DataFrame) -> pl.DataFrame:
        """Chest EDA, temperature and EMG envelope on 4 Hz grid timestamps."""
        step = 1 / SLOW_HZ
        min_samples = MIN_WINDOW_FILL * CHEST_HZ * step
        hp = signal.butter(
            4, EMG_HIGHPASS_HZ, btype="highpass", fs=CHEST_HZ, output="sos"
        )
        binned = []
        for part in chest.partition_by("subject_id", "segment_id"):
            # Dropouts: the sensor briefly outputs all zeros (EDA 0, temperature
            # -273.15 °C, EMG at its rail). Those samples are ignored.
            valid = ((part["chest_eda"] > 0) & (part["chest_temp"] > -200)).to_numpy()
            emg = part["chest_emg"].to_numpy()
            if not valid.all():
                idx = np.arange(len(emg))
                emg = np.interp(idx, idx[valid], emg[valid])
            envelope = np.abs(signal.sosfiltfilt(hp, emg))
            binned.append(
                part.select(
                    "subject_id",
                    "segment_id",
                    "chest_eda",
                    "chest_temp",
                    ((pl.col("time_s") / step).round() * step).alias("time_s"),
                )
                .with_columns(pl.Series("chest_emg_env", envelope))
                .filter(pl.Series(valid))
                .group_by("subject_id", "segment_id", "time_s")
                .agg(
                    pl.col("chest_eda", "chest_temp", "chest_emg_env").mean(),
                    pl.len().alias("n"),
                )
                .filter(pl.col("n") >= min_samples)
                .drop("n")
            )
        return pl.concat(binned)

    return (chest_to_slow_grid,)


@app.cell
def _(chest, chest_to_slow_grid, pl, wrist_eda_temp):
    chest_slow = chest_to_slow_grid(chest)

    slow_grid = (
        wrist_eda_temp.with_columns(pl.col("time_s").round(3))
        .join(
            chest_slow.with_columns(pl.col("time_s").round(3)),
            on=["subject_id", "segment_id", "time_s"],
            how="inner",
        )
        .sort("subject_id", "time_s")
    )
    return (slow_grid,)


@app.cell(hide_code=True)
def _(mo, slow_grid, wrist_eda_temp):
    mo.md(
        f"""
        The grid has **{slow_grid.height:,}** rows. {wrist_eda_temp.height - slow_grid.height:,} of the {wrist_eda_temp.height:,} wrist samples were dropped because the chest has no (or too little) data around them.
        """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Clean and decompose the EDA

    Each EDA signal is cleaned **independently**, one continuous segment at a time, so that filters never run across a gap or a condition change:

    1. A zero-phase low-pass Butterworth filter (order 4, 1 Hz). NeuroKit's `eda_clean` cannot be used because its 3 Hz cut-off lies above the 2 Hz Nyquist frequency of the grid.
    2. A tonic/phasic split with NeuroKit's `eda_phasic` (high-pass method, 0.05 Hz cut-off). `phasic` is the fast part (SCRs). NeuroKit filters the tonic part separately, so `tonic` is set to `clean - phasic` to make the two components add up exactly. cvxEDA would need the optional `cvxopt` dependency.
    """)


@app.cell
def _(EDA_LOWPASS_HZ: float, SLOW_HZ: int, nk, pl, signal, slow_grid):
    def clean_and_decompose(
        grid: pl.DataFrame, device: str, column: str
    ) -> pl.DataFrame:
        lp = signal.butter(
            4, EDA_LOWPASS_HZ, btype="lowpass", fs=SLOW_HZ, output="sos"
        )
        out = []
        for part in grid.partition_by("subject_id", "segment_id"):
            raw = part[column].to_numpy()
            # sosfiltfilt needs a minimum length; shorter segments stay unfiltered
            clean = signal.sosfiltfilt(lp, raw) if len(raw) > 30 else raw
            phasic = nk.eda_phasic(clean, sampling_rate=SLOW_HZ, method="highpass")[
                "EDA_Phasic"
            ].to_numpy()
            out.append(
                part.select("subject_id", "segment_id", "time_s").with_columns(
                    pl.Series(f"{device}_eda_clean", clean),
                    pl.Series(f"{device}_eda_tonic", clean - phasic),
                    pl.Series(f"{device}_eda_phasic", phasic),
                )
            )
        return pl.concat(out)

    eda_chest = clean_and_decompose(slow_grid, "chest", "chest_eda")
    eda_wrist = clean_and_decompose(slow_grid, "wrist", "wrist_eda")
    return eda_chest, eda_wrist


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Combine into `eda_temp_emg`
    """)


@app.cell
def _(eda_chest, eda_wrist, pl, slow_grid):
    KEYS = ["subject_id", "segment_id", "time_s"]
    eda_temp_emg = (
        slow_grid.select(*KEYS, "label", "chest_temp", "wrist_temp", "chest_emg_env")
        .join(eda_chest, on=KEYS, how="inner", validate="1:1")
        .join(eda_wrist, on=KEYS, how="inner", validate="1:1")
        .select(
            "subject_id",
            "segment_id",
            "label",
            "time_s",
            pl.col("^chest_eda_.*$"),
            pl.col("^wrist_eda_.*$"),
            "chest_temp",
            "wrist_temp",
            "chest_emg_env",
        )
        .sort("subject_id", "time_s")
    )
    eda_temp_emg.head()
    return (eda_temp_emg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Detect SCRs

    SCRs are detected on the **phasic** component of each device with `scipy.signal.find_peaks` (NeuroKit's `eda_peaks` thresholds relative to the maximum of the signal, which would make the threshold depend on the segment). For every peak:

    - **onset**: left base of the peak, i.e. the lowest point before the peak that is not interrupted by a higher one.
    - **amplitude**: phasic value at the peak minus the value at the onset. Peaks below `SCR_MIN_AMPLITUDE` are ignored.
    - **half-recovery time**: first moment after the peak where the phasic signal fell back by half of the amplitude (linear interpolation between samples). Empty if the next SCR starts, or the segment ends, before that happens.
    - **area**: integral (trapezoid rule, µS·s) of the phasic signal above its onset level, from onset to half-recovery. Empty when there is no half-recovery.
    """)


@app.cell
def _(SCR_MIN_AMPLITUDE: float, np, pl, signal):
    def detect_scrs(
        time_s: np.ndarray, phasic: np.ndarray, min_amplitude: float
    ) -> list[dict]:
        peaks, props = signal.find_peaks(phasic, prominence=min_amplitude)
        onsets = props["left_bases"]
        rows = []
        for i, (peak, onset) in enumerate(zip(peaks, onsets)):
            amplitude = phasic[peak] - phasic[onset]
            half_level = phasic[onset] + amplitude / 2
            # the response may not be over when the next one starts
            stop = peaks[i + 1] if i + 1 < len(peaks) else len(phasic)
            below = np.flatnonzero(phasic[peak:stop] <= half_level)
            recovery_time = area = None
            if below.size:
                k = peak + below[0]  # first sample at or under the half level
                if k == peak:
                    t_half = time_s[peak]
                else:
                    frac = (phasic[k - 1] - half_level) / (
                        phasic[k - 1] - phasic[k]
                    )
                    t_half = time_s[k - 1] + frac * (time_s[k] - time_s[k - 1])
                recovery_time = float(t_half)
                t_seg = np.append(time_s[onset : k], t_half)
                y_seg = np.append(phasic[onset : k], half_level) - phasic[onset]
                area = float(np.trapezoid(y_seg, t_seg))
            rows.append(
                {
                    "onset_time_s": float(time_s[onset]),
                    "peak_time_s": float(time_s[peak]),
                    "recovery_time_s": recovery_time,
                    "amplitude": float(amplitude),
                    "area": area,
                }
            )
        return rows

    def detect_all_scrs(eda_temp_emg: pl.DataFrame) -> pl.DataFrame:
        rows = []
        for device in ("chest", "wrist"):
            for (subject, segment), part in eda_temp_emg.group_by(
                ["subject_id", "segment_id"], maintain_order=True
            ):
                label = part["label"][0]
                for scr in detect_scrs(
                    part["time_s"].to_numpy(),
                    part[f"{device}_eda_phasic"].to_numpy(),
                    SCR_MIN_AMPLITUDE,
                ):
                    rows.append(
                        {
                            "subject_id": subject,
                            "segment_id": segment,
                            "label": label,
                            "device": device,
                            **scr,
                        }
                    )
        return pl.DataFrame(
            rows,
            schema={
                "subject_id": pl.String,
                "segment_id": pl.UInt32,
                "label": pl.Int8,
                "device": pl.String,
                "onset_time_s": pl.Float64,
                "peak_time_s": pl.Float64,
                "recovery_time_s": pl.Float64,
                "amplitude": pl.Float64,
                "area": pl.Float64,
            },
        ).sort("subject_id", "device", "onset_time_s")

    return (detect_all_scrs,)


@app.cell
def _(detect_all_scrs, eda_temp_emg):
    scrs = detect_all_scrs(eda_temp_emg)
    scrs.head()
    return (scrs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Look at the result

    Cleaned EDA (top) and phasic component (bottom) of both devices for one subject, with the detected SCR peaks and the condition of each segment.
    """)


@app.cell
def _(SUBJECTS: list[str], mo):
    subject_picker = mo.ui.dropdown(SUBJECTS, value=SUBJECTS[0], label="Subject")
    subject_picker
    return (subject_picker,)


@app.cell
def _(
    SERIES_COLORS: dict[str, str],
    add_conditions,
    eda_temp_emg,
    go,
    pl,
    scrs,
    segments,
    subject_picker,
):
    from plotly.subplots import make_subplots

    def plot_eda_scrs(subject: str) -> go.Figure:
        d = eda_temp_emg.filter(pl.col("subject_id") == subject)
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=("Clean EDA (µS)", "Phasic EDA (µS) and SCR peaks"),
            vertical_spacing=0.08,
        )
        for device, color in SERIES_COLORS.items():
            for row, kind in ((1, "clean"), (2, "phasic")):
                fig.add_scattergl(
                    x=d["time_s"],
                    y=d[f"{device}_eda_{kind}"],
                    name=device,
                    legendgroup=device,
                    showlegend=row == 1,
                    line=dict(color=color, width=1),
                    row=row,
                    col=1,
                )
            peaks = scrs.filter(
                (pl.col("subject_id") == subject) & (pl.col("device") == device)
            ).sort("peak_time_s").join_asof(
                d.select("time_s", f"{device}_eda_phasic").sort("time_s"),
                left_on="peak_time_s",
                right_on="time_s",
                strategy="nearest",
            )
            fig.add_scattergl(
                x=peaks["peak_time_s"],
                y=peaks[f"{device}_eda_phasic"],
                mode="markers",
                name=f"{device} SCR",
                legendgroup=device,
                marker=dict(color=color, symbol="triangle-down", size=7),
                row=2,
                col=1,
            )
        add_conditions(fig, segments, subject, row="all", col=1)
        fig.update_layout(
            template="plotly_white", height=600, xaxis2_title="time (s)"
        )
        return fig

    plot_eda_scrs(subject_picker.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Save and validate

    `eda_temp_emg` and `scrs` are saved to `data/preprocessed/`, then read back from disk and checked.
    """)


@app.cell
def _(eda_temp_emg, preprocessed_path, scrs):
    preprocessed_path.mkdir(parents=True, exist_ok=True)
    eda_temp_emg.write_parquet(preprocessed_path / "eda_temp_emg.parquet")
    scrs.write_parquet(preprocessed_path / "scrs.parquet")


@app.cell
def _(
    SCR_MIN_AMPLITUDE: float,
    SLOW_HZ: int,
    eda_temp_emg,
    np,
    pl,
    preprocessed_path,
    scrs,
):
    saved_grid = pl.read_parquet(preprocessed_path / "eda_temp_emg.parquet")
    saved_scrs = pl.read_parquet(preprocessed_path / "scrs.parquet")
    checks: dict[str, bool] = {}

    # eda_temp_emg
    checks["eda_temp_emg: round trip equals in-memory frame"] = saved_grid.equals(
        eda_temp_emg
    )
    checks["eda_temp_emg: no null or NaN"] = (
        saved_grid.null_count().sum_horizontal().item() == 0
        and not any(saved_grid.select(pl.col(pl.Float64).is_nan().any()).row(0))
    )
    checks["eda_temp_emg: one row per subject and timestamp"] = (
        saved_grid.select("subject_id", "time_s").is_duplicated().sum() == 0
    )
    steps = saved_grid.select(
        pl.col("time_s").diff().over("subject_id", "segment_id").alias("dt")
    )["dt"].drop_nulls()
    checks["eda_temp_emg: 0.25 s spacing inside each segment"] = bool(
        np.allclose(steps.to_numpy(), 1 / SLOW_HZ)
    )
    checks["eda_temp_emg: clean = tonic + phasic (both devices)"] = all(
        saved_grid.select(
            (
                pl.col(f"{d}_eda_clean")
                - pl.col(f"{d}_eda_tonic")
                - pl.col(f"{d}_eda_phasic")
            )
            .abs()
            .max()
            < 1e-6
        ).item()
        for d in ("chest", "wrist")
    )
    checks["eda_temp_emg: EDA > 0 and EMG envelope >= 0"] = (
        saved_grid.select(
            (pl.col("chest_eda_clean").min() > 0)
            & (pl.col("wrist_eda_clean").min() > 0)
            & (pl.col("chest_emg_env").min() >= 0)
        ).item()
    )
    checks["eda_temp_emg: temperatures between 20 and 45 °C"] = (
        saved_grid.select(
            pl.min_horizontal("chest_temp", "wrist_temp").min().alias("lo") > 20,
            pl.max_horizontal("chest_temp", "wrist_temp").max().alias("hi") < 45,
        )
        .row(0)
        == (True, True)
    )

    # scrs
    checks["scrs: round trip equals in-memory frame"] = saved_scrs.equals(scrs)
    checks["scrs: only chest and wrist devices"] = set(
        saved_scrs["device"].unique()
    ) == {"chest", "wrist"}
    checks["scrs: onset <= peak < half-recovery"] = saved_scrs.select(
        (
            (pl.col("onset_time_s") <= pl.col("peak_time_s"))
            & (
                pl.col("recovery_time_s").is_null()
                | (pl.col("peak_time_s") < pl.col("recovery_time_s"))
            )
        ).all()
    ).item()
    checks["scrs: amplitude >= minimum"] = (
        saved_scrs["amplitude"].min() >= SCR_MIN_AMPLITUDE
    )
    checks["scrs: area >= 0 and only missing without half-recovery"] = (
        saved_scrs.select(
            (pl.col("area").is_null() == pl.col("recovery_time_s").is_null())
            & (pl.col("area").fill_null(0) >= 0)
        )
        .to_series()
        .all()
    )
    checks["scrs: no duplicated response"] = (
        saved_scrs.select("subject_id", "device", "peak_time_s").is_duplicated().sum()
        == 0
    )
    in_range = saved_scrs.join(
        saved_grid.group_by("subject_id", "segment_id").agg(
            pl.col("time_s").min().alias("t0"), pl.col("time_s").max().alias("t1")
        ),
        on=["subject_id", "segment_id"],
        how="left",
    )
    checks["scrs: every response lies inside its segment"] = in_range.select(
        (
            (pl.col("onset_time_s") >= pl.col("t0"))
            & (pl.col("peak_time_s") <= pl.col("t1"))
        ).all()
    ).item()

    failed = [name for name, ok in checks.items() if not ok]
    assert not failed, f"Failed checks: {failed}"
    pl.DataFrame(
        {"check": list(checks), "passed": list(checks.values())}
    )


@app.cell
def _(pl, scrs):
    scrs.group_by("device").agg(
        pl.len().alias("n_scrs"),
        pl.col("amplitude").median().alias("median_amplitude"),
        pl.col("area").median().alias("median_area"),
        pl.col("recovery_time_s").is_null().mean().alias("share_without_recovery"),
    )


if __name__ == "__main__":
    app.run()
