import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import kagglehub
    import polars as pl
    from pathlib import Path
    import pickle
    import shutil
    import tempfile
    import numpy as np
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.offline import get_plotlyjs_version as plotly_js_version

    return (
        Path,
        go,
        kagglehub,
        mo,
        np,
        pickle,
        pio,
        pl,
        plotly_js_version,
        shutil,
        tempfile,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Load data

    Load the raw WESAD data and save it as 4 Parquet files, one per sampling rate, in `data/processed/`.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Download the dataset
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Download WESAD from Kaggle into `data/WESAD`, skipped if it's already there.
    """)


@app.cell
def _(Path, kagglehub, mo, shutil, tempfile):
    def download_wasf_dataset() -> Path:
        # pyrefly: ignore[missing-attribute]
        data_dir = mo.notebook_dir().parent / "data"

        # If the data doesn't exist
        if not (data_dir / "WESAD").exists():
            # Create a temporaty directory where to download the data (so kaggle doesn't complain about non-empty dir)
            with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
                kagglehub.dataset_download(
                    "mohamedasem318/wesad-full-dataset",
                    output_dir=tmp,
                )

                # Move only the subject data to /data/WESAD
                shutil.move(Path(tmp) / "WESAD", data_dir / "WESAD")

            dataset_path: Path = data_dir / "WESAD"

        dataset_path: Path = data_dir / "WESAD"
        return dataset_path

    return (download_wasf_dataset,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Loading functions
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Signals and sampling rates, per the [dataset documentation](https://archive.ics.uci.edu/dataset/465/wearable+stress+and+affect+detection):

    | Signals | Sampling rate |
    |---|---:|
    | Chest ACC (3-axis), ECG, EMG, EDA, temperature, respiration, labels | 700 Hz |
    | Wrist ACC (3-axis) | 32 Hz |
    | Wrist BVP | 64 Hz |
    | Wrist EDA, temperature | 4 Hz |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Labels

    Per section II.3 of `data/WESAD/wesad_readme.pdf`, `label` is the study protocol condition, sampled at 700 Hz and aligned with the chest device:

    | ID | Condition |
    |---:|---|
    | 0 | not defined / transient |
    | 1 | baseline |
    | 2 | stress |
    | 3 | amusement |
    | 4 | meditation |
    | 5, 6, 7 | should be ignored |

    We keep only **1 (baseline), 2 (stress), 3 (amusement) and 4 (meditation)**. The protocol itself is described in Section 3.3 of [Schmidt et al. 2018](https://doi.org/10.1145/3242969.3242985).

    The wrist signals are already synchronised with the chest in `SX.pkl` and all start at `t = 0`, so each wrist sample gets the chest label at the same time.

    ### Units

    | Signal | Unit in `SX.pkl` | Conversion |
    |---|---|---|
    | Chest ACC | g | none |
    | Chest ECG, EMG | mV | none |
    | Chest EDA | μS | none |
    | Chest temperature | °C | none |
    | Chest respiration | % | none |
    | Wrist ACC | 1/64 g | divide by 64 → g |
    | Wrist BVP | arbitrary (PPG) | none |
    | Wrist EDA | μS | none |
    | Wrist temperature | °C | none |

    Readme section II.1 gives the raw-to-SI formulas for the chest signals. In `SX.pkl` they're already applied, so we don't apply them again.

    Wrist ACC is still in raw counts from −128 to 127. Per readme section II.2, one count is 1/64 g, so dividing by 64 gives g.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Load one subject into 4 Polars DataFrames, one per sampling rate. Each has a `time_s` and a `label` column and keeps only labels 1, 2 and 3.
    """)


@app.cell
def _(Path, np, pickle, pl):
    CHEST_RATE: float = 700.0
    KEPT_LABELS: tuple[int, ...] = (1, 2, 3, 4)
    WRIST_ACC_UNITS_PER_G: float = 64.0

    def _labels_at_rate(
        labels: np.ndarray, n_rows: int, sampling_rate: float
    ) -> np.ndarray:
        """Pick the 700 Hz chest label at each sample time of a slower signal."""
        idx = (np.arange(n_rows) * (CHEST_RATE / sampling_rate)).astype(
            np.int64
        )
        return labels[np.minimum(idx, len(labels) - 1)]

    def _as_1d(values: np.ndarray) -> np.ndarray:
        """Convert a one-channel signal to shape (n,)."""
        values = np.asarray(values)

        if values.ndim == 1:
            return values

        if values.ndim == 2 and values.shape[1] == 1:
            return values[:, 0]

        raise ValueError(
            f"Expected a one-channel signal with shape (n,) or (n, 1), "
            f"got {values.shape}"
        )

    def _make_frame(
        signals: dict[str, np.ndarray],
        sampling_rate: float,
        subject_id: str,
    ) -> pl.DataFrame:
        """Create one DataFrame for signals sharing a sampling rate."""
        lengths = {name: len(signal) for name, signal in signals.items()}

        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Cannot combine unequal signal lengths: {lengths}"
            )

        n_rows = next(iter(lengths.values()))

        df = pl.DataFrame(
            {
                "time_s": np.arange(n_rows, dtype=np.float64) / sampling_rate,
                **signals,
            }
        )

        return (
            df.with_columns(
                pl.lit(subject_id).alias("subject_id"),
                pl.col("label").cast(pl.Int8),
            )
            .filter(pl.col("label").is_in(KEPT_LABELS))
            .select(["subject_id", "time_s", *signals.keys()])
        )

    def _wrist_frame(
        signals: dict[str, np.ndarray],
        labels: np.ndarray,
        sampling_rate: float,
        subject_id: str,
    ) -> pl.DataFrame:
        n_rows = len(next(iter(signals.values())))
        return _make_frame(
            {
                "label": _labels_at_rate(labels, n_rows, sampling_rate),
                **signals,
            },
            sampling_rate=sampling_rate,
            subject_id=subject_id,
        )

    def load_subject(
        data_path: Path, subject_id: str
    ) -> dict[str, pl.DataFrame]:
        with open(data_path / subject_id / f"{subject_id}.pkl", "rb") as f:
            data = pickle.load(f, encoding="latin1")

        chest = data["signal"]["chest"]
        wrist = data["signal"]["wrist"]
        labels = _as_1d(data["label"])

        durations = {
            "chest": len(data["signal"]["chest"]["ECG"]) / 700,
            "wrist_acc": len(data["signal"]["wrist"]["ACC"]) / 32,
            "wrist_bvp": len(data["signal"]["wrist"]["BVP"]) / 64,
            "wrist_eda": len(data["signal"]["wrist"]["EDA"]) / 4,
        }

        if len(set(durations.values())) != 1:
            raise ValueError(
                f"{subject_id}: signal durations differ: {durations}"
            )

        chest_acc = np.asarray(chest["ACC"])
        wrist_acc = np.asarray(wrist["ACC"]) / WRIST_ACC_UNITS_PER_G

        chest_df = _make_frame(
            {
                "label": labels,
                "chest_acc_x": chest_acc[:, 0],
                "chest_acc_y": chest_acc[:, 1],
                "chest_acc_z": chest_acc[:, 2],
                "chest_ecg": _as_1d(chest["ECG"]),
                "chest_emg": _as_1d(chest["EMG"]),
                "chest_eda": _as_1d(chest["EDA"]),
                "chest_temp": _as_1d(chest["Temp"]),
                "chest_resp": _as_1d(chest["Resp"]),
            },
            sampling_rate=700.0,
            subject_id=subject_id,
        )

        wrist_acc_df = _wrist_frame(
            {
                "wrist_acc_x": wrist_acc[:, 0],
                "wrist_acc_y": wrist_acc[:, 1],
                "wrist_acc_z": wrist_acc[:, 2],
            },
            labels,
            sampling_rate=32.0,
            subject_id=subject_id,
        )

        wrist_bvp_df = _wrist_frame(
            {
                "wrist_bvp": _as_1d(wrist["BVP"]),
            },
            labels,
            sampling_rate=64.0,
            subject_id=subject_id,
        )

        wrist_eda_temp_df = _wrist_frame(
            {
                "wrist_eda": _as_1d(wrist["EDA"]),
                "wrist_temp": _as_1d(wrist["TEMP"]),
            },
            labels,
            sampling_rate=4.0,
            subject_id=subject_id,
        )

        return {
            "chest": chest_df,
            "wrist_acc": wrist_acc_df,
            "wrist_bvp": wrist_bvp_df,
            "wrist_eda_temp": wrist_eda_temp_df,
        }

    return (load_subject,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Load every subject and concatenate them into the same 4 DataFrames.
    """)


@app.cell
def _(Path, load_subject, pl):
    def load_datasets(
        dataset_path: Path,
    ) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:

        subject_ids: list[str] = sorted(
            (
                p.name
                for p in Path(dataset_path).iterdir()
                if p.is_dir()
                and p.name.startswith("S")
                and (p / f"{p.name}.pkl").exists()
            ),
            key=lambda s: int(s[1:]),
        )

        frames: dict[str, list[pl.DataFrame]] = {
            "chest": [],
            "wrist_acc": [],
            "wrist_bvp": [],
            "wrist_eda_temp": [],
        }

        for subject_id in subject_ids:
            subject = load_subject(Path(dataset_path), subject_id)
            for name, df in subject.items():
                frames[name].append(df)

        chest_df: pl.DataFrame = pl.concat(frames["chest"], how="vertical")
        wrist_acc_df: pl.DataFrame = pl.concat(
            frames["wrist_acc"], how="vertical"
        )
        wrist_bvp_df: pl.DataFrame = pl.concat(
            frames["wrist_bvp"], how="vertical"
        )
        wrist_eda_temp_df: pl.DataFrame = pl.concat(
            frames["wrist_eda_temp"], how="vertical"
        )

        return chest_df, wrist_acc_df, wrist_bvp_df, wrist_eda_temp_df

    return (load_datasets,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Save the 4 DataFrames as Parquet files in `data/processed/`.
    """)


@app.cell
def _(Path, pl):
    def save_datasets(datasets: dict[str, pl.DataFrame], output_path: Path):

        for name, df in datasets.items():
            df.write_parquet(
                output_path / f"{name}.parquet", compression="zstd"
            )

    return (save_datasets,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load and cache the raw data

    Reads the cached Parquet files if all 4 exist, otherwise rebuilds them from the raw pickles.
    """)


@app.cell
def _(download_wasf_dataset):
    dataset_path = download_wasf_dataset()
    return (dataset_path,)


@app.cell
def _(Path, dataset_path):
    loaded_dir: Path = Path(dataset_path).parent / "loaded"

    loaded_dir.mkdir(parents=True, exist_ok=True)

    dataset_names: tuple[str, ...] = (
        "chest",
        "wrist_acc",
        "wrist_bvp",
        "wrist_eda_temp",
    )

    loaded_exists: bool = all(
        (loaded_dir / f"{name}.parquet").exists() for name in dataset_names
    )
    return dataset_names, loaded_dir, loaded_exists


@app.cell
def _(
    dataset_names: tuple[str, ...],
    dataset_path,
    load_datasets,
    loaded_dir: "Path",
    loaded_exists: bool,
    pl,
    save_datasets,
):
    if loaded_exists:
        datasets = {
            name: pl.read_parquet(loaded_dir / f"{name}.parquet")
            for name in dataset_names
        }
    else:
        chest_df, wrist_acc_df, wrist_bvp_df, wrist_eda_temp_df = (
            load_datasets(dataset_path)
        )

        datasets = {
            "chest": chest_df,
            "wrist_acc": wrist_acc_df,
            "wrist_bvp": wrist_bvp_df,
            "wrist_eda_temp": wrist_eda_temp_df,
        }

        save_datasets(datasets, loaded_dir)
    return (datasets,)


@app.cell
def _(datasets, mo):
    mo.ui.tabs(
        {
            name: mo.vstack(
                [
                    mo.md(f"Shape: **{df.shape[0]:,} × {df.shape[1]}**"),
                    df.head(),
                ]
            )
            for name, df in datasets.items()
        }
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Plot the signals

    One tab per subject, with the condition (`label`) as background. Only labels 1, 2 and 3 are kept, so the gaps are the parts of the recording that were dropped. Wrist ACC is already converted to g.

    Tick the signals to show in each tab. Zoom and pan in a plot (double-click to reset): every plot follows the same time range. Hover to read values. This all runs in the browser, so it also works in the HTML export. Each signal is drawn as a min/max band per time bin, so short peaks (ECG beats, movements) aren't lost. To see more detail, for example single heartbeats, narrow the time window with the slider, which recomputes the bins.
    """)


@app.cell
def _(np, pl):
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

    # row title -> (unit, [(dataset name, column, device)])
    PLOT_ROWS: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
        **{
            f"Chest ACC {axis}": (
                "g",
                [("chest", f"chest_acc_{axis}", "chest")],
            )
            for axis in "xyz"
        },
        **{
            f"Wrist ACC {axis}": (
                "g",
                [("wrist_acc", f"wrist_acc_{axis}", "wrist")],
            )
            for axis in "xyz"
        },
        "Chest ECG": ("mV", [("chest", "chest_ecg", "chest")]),
        "Wrist BVP": ("a.u.", [("wrist_bvp", "wrist_bvp", "wrist")]),
        "Chest EDA": ("μS", [("chest", "chest_eda", "chest")]),
        "Wrist EDA": ("μS", [("wrist_eda_temp", "wrist_eda", "wrist")]),
        "Temperature": (
            "°C",
            [
                ("chest", "chest_temp", "chest"),
                ("wrist_eda_temp", "wrist_temp", "wrist"),
            ],
        ),
        "Chest respiration": ("%", [("chest", "chest_resp", "chest")]),
        "Chest EMG": ("mV", [("chest", "chest_emg", "chest")]),
    }

    def binned(
        df: pl.DataFrame,
        columns: list[str],
        t0: float,
        t1: float,
        n_bins: int,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Min and max of `columns` per subject and time bin over [t0, t1].

        Returns {subject_id: {"<col>_lo": array, "<col>_hi": array}}, each array
        of length `n_bins`. Bins with no samples (dropped labels) are NaN, so
        the plot shows a gap.
        """
        width = (t1 - t0) / n_bins
        agg = (
            df.filter(pl.col("time_s").is_between(t0, t1))
            .with_columns(
                ((pl.col("time_s") - t0) / width)
                .floor()
                .clip(0, n_bins - 1)
                .cast(pl.Int32)
                .alias("bin")
            )
            .group_by("subject_id", "bin")
            .agg(
                *(pl.col(c).min().alias(f"{c}_lo") for c in columns),
                *(pl.col(c).max().alias(f"{c}_hi") for c in columns),
            )
        )
        out: dict[str, dict[str, np.ndarray]] = {}
        for (subject_id,), part in agg.partition_by(
            "subject_id", as_dict=True
        ).items():
            idx = part["bin"].to_numpy()
            out[subject_id] = {}
            for c in columns:
                for side in ("lo", "hi"):
                    arr = np.full(n_bins, np.nan, dtype=np.float32)
                    arr[idx] = part[f"{c}_{side}"].to_numpy()
                    out[subject_id][f"{c}_{side}"] = arr
        return out

    return LABEL_COLORS, LABEL_NAMES, PLOT_ROWS, SERIES_COLORS, binned


@app.cell
def _(datasets, mo):
    plot_max_time_s: int = int(datasets["chest"]["time_s"].max()) + 1

    plot_time_range = mo.ui.range_slider(
        start=0,
        stop=plot_max_time_s,
        step=1,
        value=[0, plot_max_time_s],
        label="Time window (s)",
        full_width=True,
        show_value=True,
    )
    plot_time_range
    return (plot_time_range,)


@app.cell(hide_code=True)
def _(
    LABEL_COLORS: dict[int, str],
    LABEL_NAMES: dict[int, str],
    PLOT_ROWS: dict[str, tuple[str, list[tuple[str, str, str]]]],
    SERIES_COLORS: dict[str, str],
    binned,
    datasets,
    go,
    mo,
    np,
    pio,
    plot_time_range,
    plotly_js_version,
):
    N_BINS: int = 1000
    PLOTLY_JS_URL: str = (
        f"https://cdn.plot.ly/plotly-{plotly_js_version()}.min.js"
    )

    def label_runs(
        labels: np.ndarray, t0: float, width: float
    ) -> list[tuple[float, float, int]]:
        """Contiguous runs of the same label as (start_s, end_s, label)."""
        runs = []
        start = 0
        for i in range(1, len(labels) + 1):
            if i == len(labels) or not (
                labels[i] == labels[start]
                or (np.isnan(labels[i]) and np.isnan(labels[start]))
            ):
                if not np.isnan(labels[start]):
                    runs.append(
                        (
                            t0 + start * width,
                            t0 + i * width,
                            int(labels[start]),
                        )
                    )
                start = i
        return runs

    def signal_figure(
        title: str,
        subject_id: str,
        bins: dict[str, dict[str, dict[str, np.ndarray]]],
        runs: list[tuple[float, float, int]],
        t0: float,
        t1: float,
    ) -> go.Figure:
        """One signal of one subject, as a min/max band over time."""
        width = (t1 - t0) / N_BINS
        unit, series = PLOT_ROWS[title]
        fig = go.Figure()
        for name, col, device in series:
            d = bins[name].get(subject_id)
            if d is None:
                continue
            # Interleave min and max so one line traces the band
            y = np.empty(2 * N_BINS, dtype=np.float32)
            y[0::2] = d[f"{col}_lo"]
            y[1::2] = d[f"{col}_hi"]
            fig.add_trace(
                go.Scatter(
                    x0=t0,
                    dx=width / 2,
                    y=y,
                    mode="lines",
                    line=dict(color=SERIES_COLORS[device], width=1),
                    name=device,
                    hovertemplate=f"%{{y:.4g}} {unit}<extra>{device}</extra>",
                )
            )
        for a, b, lab in runs:
            fig.add_vrect(
                x0=a,
                x1=b,
                fillcolor=LABEL_COLORS[lab],
                opacity=0.2,
                line_width=0,
                layer="below",
            )
        fig.update_layout(
            title=dict(text=title, x=0, xanchor="left", font_size=13),
            xaxis=dict(
                range=[t0, t1], title_text="time (s)", title_standoff=4
            ),
            yaxis_title_text=unit,
            margin=dict(l=60, r=20, t=30, b=35),
            template="plotly_white",
            showlegend=len(series) > 1,
            legend=dict(orientation="h", x=1, xanchor="right", y=1.15),
            hovermode="closest",
        )
        return fig

    def subject_page(subject_id: str, figures: dict[str, go.Figure]) -> str:
        """Standalone HTML page: a checkbox per signal and one plot per signal.

        Everything runs in the browser, so it stays interactive in the HTML
        export: checked signals share the available height, and zooming one
        plot zooms all the others to the same time range.
        """
        titles = list(figures)
        figs_json = (
            "[" + ",".join(pio.to_json(f) for f in figures.values()) + "]"
        )
        checkboxes = "".join(
            f'<label><input type="checkbox" data-i="{i}" checked> {t}</label>'
            for i, t in enumerate(titles)
        )
        legend = "".join(
            f'<span><i style="background:{LABEL_COLORS[l]}"></i>{l} {n}</span>'
            for l, n in LABEL_NAMES.items()
        ) + "".join(
            f'<span><i style="background:{c};height:3px"></i>{d}</span>'
            for d, c in SERIES_COLORS.items()
        )
        return f"""<!doctype html>
    <html><head><meta charset="utf-8">
    <script src="{PLOTLY_JS_URL}"></script>
    <style>
      html, body {{ margin: 0; height: 100%; font: 13px system-ui, sans-serif; background: #fff; color: #222; }}
      body {{ display: flex; flex-direction: column; }}
      .bar {{ padding: 6px 8px; border-bottom: 1px solid #ddd; display: flex; flex-direction: column; gap: 6px; }}
      .row {{ display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: center; }}
      .row label {{ cursor: pointer; white-space: nowrap; }}
      .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
      .legend i {{ display: inline-block; width: 14px; height: 10px; opacity: .6; }}
      button {{ font: inherit; padding: 1px 8px; cursor: pointer; }}
      #plots {{ flex: 1; overflow-y: auto; display: flex; flex-direction: column; }}
    </style></head>
    <body>
      <div class="bar">
        <div class="row"><b>Subject {subject_id}</b>
          <button id="all">All</button><button id="none">None</button>{checkboxes}</div>
        <div class="row legend">{legend}</div>
      </div>
      <div id="plots"></div>
    <script>
    const FIGS = {figs_json};
    const box = document.getElementById("plots");
    const MIN_HEIGHT = 170;

    // Checked signals share the visible height, but never get smaller than MIN_HEIGHT
    function plotHeight(nVisible) {{
      return Math.max(MIN_HEIGHT, Math.floor(box.clientHeight / Math.max(nVisible, 1)));
    }}

    const h0 = plotHeight(FIGS.length);
    const divs = FIGS.map(f => {{
      const d = document.createElement("div");
      box.appendChild(d);
      Plotly.newPlot(d, f.data, {{...f.layout, height: h0}}, {{responsive: true, displaylogo: false}});
      return d;
    }});

    // Keep the time axis of every plot in sync
    let xUpdate = null, syncing = false;
    divs.forEach(d => d.on("plotly_relayout", ev => {{
      if (syncing) return;
      let upd = null;
      if (ev["xaxis.range[0]"] !== undefined) upd = {{"xaxis.range": [ev["xaxis.range[0]"], ev["xaxis.range[1]"]]}};
      else if (ev["xaxis.range"]) upd = {{"xaxis.range": ev["xaxis.range"]}};
      else if (ev["xaxis.autorange"]) upd = {{"xaxis.autorange": true}};
      if (!upd) return;
      xUpdate = upd;
      syncing = true;
      Promise.all(divs.filter(o => o !== d && o.style.display !== "none")
        .map(o => Plotly.relayout(o, upd))).finally(() => {{ syncing = false; }});
    }}));

    // Show only the checked signals, and let them share the height
    const boxes = [...document.querySelectorAll("input[data-i]")];
    function refresh() {{
      boxes.forEach(b => {{
        const d = divs[+b.dataset.i];
        const show = b.checked;
        const wasHidden = d.style.display === "none";
        d.style.display = show ? "" : "none";
        if (show && wasHidden && xUpdate) {{ syncing = true; Plotly.relayout(d, xUpdate).finally(() => {{ syncing = false; }}); }}
      }});
      const visible = divs.filter(d => d.style.display !== "none");
      const h = plotHeight(visible.length);
      visible.forEach(d => Plotly.relayout(d, {{height: h}}));
    }}
    window.addEventListener("resize", refresh);
    boxes.forEach(b => b.addEventListener("change", refresh));
    document.getElementById("all").onclick = () => {{ boxes.forEach(b => b.checked = true); refresh(); }};
    document.getElementById("none").onclick = () => {{ boxes.forEach(b => b.checked = false); refresh(); }};
    </script>
    </body></html>"""

    _t0, _t1 = plot_time_range.value
    _columns: dict[str, list[str]] = {"chest": ["label"]}
    for _title, (_, _series) in PLOT_ROWS.items():
        for _name, _col, _ in _series:
            _columns.setdefault(_name, []).append(_col)
    _bins = {
        _name: binned(datasets[_name], _cols, _t0, _t1, N_BINS)
        for _name, _cols in _columns.items()
    }
    _width = (_t1 - _t0) / N_BINS

    def subject_tab(subject_id: str):
        runs = label_runs(_bins["chest"][subject_id]["label_lo"], _t0, _width)
        figures = {
            title: signal_figure(title, subject_id, _bins, runs, _t0, _t1)
            for title in PLOT_ROWS
        }
        return mo.iframe(subject_page(subject_id, figures), height="1100px")

    mo.ui.tabs(
        {
            subject_id: subject_tab(subject_id)
            for subject_id in sorted(_bins["chest"], key=lambda s: int(s[1:]))
        }
    )


if __name__ == "__main__":
    app.run()
