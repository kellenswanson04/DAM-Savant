"""Reusable Stuff+ scorer for raw Trackman / bullpen CSVs.

Train the model once with ``model-builder.py``. After that, score any
Trackman-style file the same way pitcher reports use xwOBA:

    from stuff_plus import add_stuff_plus
    df = add_stuff_plus(df)

Or:

    from stuff_plus import load_stuff_plus_model
    model = load_stuff_plus_model()
    df['StuffPlus'] = model.predict(df)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'stuff-plus-model.pkl'
DEFAULT_HANDED_MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'stuff-vs-handed.pkl'

STUFF_FEATURES = [
    'RelSpeed',
    'SpinRate',
    'SpinAxis',
    'Extension',
    'a_horz',
    'a_vert',
    'RelHeight',
    'RelSide',
    'SpeedDiff',
    'HBreakDiff',
    'VBreakDiff',
]

KINEMATIC_COLUMNS = ['vx0', 'vy0', 'vz0', 'ax0', 'ay0', 'az0']
DIFF_COLUMNS = ['SpeedDiff', 'HBreakDiff', 'VBreakDiff']

AUTO_FASTBALL_TYPES = {'Four-Seam', 'Sinker', 'Cutter'}
TAGGED_FASTBALL_TYPES = {
    'Fastball',
    'FourSeamFastBall',
    'Four-Seam',
    'FourSeam',
    'TwoSeamFastBall',
    'Two-Seam',
    'OneSeamFastball',
    'Cutter',
    'Sinker',
}


def transform_accelerations(vx, vy, vz, ax, ay, az):
    """Location-adjusted tangential / horizontal / vertical acceleration."""
    vx = np.asarray(vx, dtype=float)
    vy = np.asarray(vy, dtype=float)
    vz = np.asarray(vz, dtype=float)
    ax = np.asarray(ax, dtype=float)
    ay = np.asarray(ay, dtype=float)
    az = np.asarray(az, dtype=float)

    v_mag = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
    safe = np.isfinite(v_mag) & (v_mag > 0)

    tang_x = np.divide(vx, v_mag, out=np.full_like(v_mag, np.nan), where=safe)
    tang_y = np.divide(vy, v_mag, out=np.full_like(v_mag, np.nan), where=safe)
    tang_z = np.divide(vz, v_mag, out=np.full_like(v_mag, np.nan), where=safe)

    horz_x = -tang_y
    horz_y = tang_x
    horz_z = np.zeros_like(tang_x)
    horz_mag = np.sqrt(horz_x ** 2 + horz_y ** 2 + horz_z ** 2)
    horz_safe = np.isfinite(horz_mag) & (horz_mag > 0)
    horz_x = np.divide(horz_x, horz_mag, out=np.full_like(horz_mag, np.nan), where=horz_safe)
    horz_y = np.divide(horz_y, horz_mag, out=np.full_like(horz_mag, np.nan), where=horz_safe)
    horz_z = np.divide(horz_z, horz_mag, out=np.full_like(horz_mag, np.nan), where=horz_safe)

    vert_x = tang_y * horz_z - tang_z * horz_y
    vert_y = tang_z * horz_x - tang_x * horz_z
    vert_z = tang_x * horz_y - tang_y * horz_x

    a_tang = ax * tang_x + ay * tang_y + az * tang_z
    a_horz = ax * horz_x + ay * horz_y + az * horz_z
    a_vert = ax * vert_x + ay * vert_y + az * vert_z
    return a_tang, a_horz, a_vert


def _pitcher_group_keys(df: pd.DataFrame) -> pd.Series:
    if 'PitcherId' in df.columns and df['PitcherId'].notna().any():
        keys = df['PitcherId'].copy()
        if keys.isna().any() and 'Pitcher' in df.columns:
            keys = keys.where(keys.notna(), df['Pitcher'])
        return keys
    if 'Pitcher' in df.columns:
        return df['Pitcher']
    raise ValueError('Stuff+ needs PitcherId or Pitcher to compute fastball differentials.')


def _fastball_mask(df: pd.DataFrame) -> pd.Series:
    # Match training: AutoPitchType is the source of truth when present.
    if 'AutoPitchType' in df.columns and df['AutoPitchType'].notna().any():
        return df['AutoPitchType'].astype(str).str.strip().isin(AUTO_FASTBALL_TYPES)
    if 'TaggedPitchType' in df.columns:
        return df['TaggedPitchType'].astype(str).str.strip().isin(TAGGED_FASTBALL_TYPES)
    return pd.Series(False, index=df.index)


def _pitch_type_column(df: pd.DataFrame) -> str | None:
    if 'AutoPitchType' in df.columns and df['AutoPitchType'].notna().any():
        return 'AutoPitchType'
    if 'TaggedPitchType' in df.columns:
        return 'TaggedPitchType'
    return None


def add_stuff_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a_horz/a_vert and fastball differentials when a raw Trackman file is missing them."""
    out = df.copy()

    need_accelerations = (
        'a_horz' not in out.columns
        or 'a_vert' not in out.columns
        or out[['a_horz', 'a_vert']].isna().all().any()
    )
    if need_accelerations:
        missing = [col for col in KINEMATIC_COLUMNS if col not in out.columns]
        if missing:
            raise ValueError(
                'Stuff+ needs a_horz/a_vert or Trackman kinematics '
                f'{KINEMATIC_COLUMNS}. Missing: {missing}'
            )
        _, a_horz, a_vert = transform_accelerations(
            out['vx0'].to_numpy(),
            out['vy0'].to_numpy(),
            out['vz0'].to_numpy(),
            out['ax0'].to_numpy(),
            out['ay0'].to_numpy(),
            out['az0'].to_numpy(),
        )
        out['a_horz'] = a_horz
        out['a_vert'] = a_vert

    have_diffs = set(DIFF_COLUMNS).issubset(out.columns)
    if have_diffs and out[DIFF_COLUMNS].notna().any().all():
        return out

    out['_stuff_pitcher'] = _pitcher_group_keys(out).to_numpy()
    type_col = _pitch_type_column(out)
    fastballs = out.loc[_fastball_mask(out)]

    if type_col and not fastballs.empty:
        fastball_counts = (
            fastballs.groupby(['_stuff_pitcher', type_col], dropna=False)
            .size()
            .reset_index(name='Count')
            .sort_values(['_stuff_pitcher', 'Count'], ascending=[True, False])
            .drop_duplicates(subset='_stuff_pitcher', keep='first')
        )
        primary_fastballs = fastballs.merge(
            fastball_counts[['_stuff_pitcher', type_col]],
            on=['_stuff_pitcher', type_col],
            how='inner',
        )
    else:
        primary_fastballs = fastballs

    if primary_fastballs.empty:
        out['AvgFastballSpeed'] = np.nan
        out['AvgFastballHAcc'] = np.nan
        out['AvgFastballVAcc'] = np.nan
    else:
        fb_averages = (
            primary_fastballs.groupby('_stuff_pitcher', dropna=False)
            .agg(
                AvgFastballSpeed=('RelSpeed', 'mean'),
                AvgFastballHAcc=('a_horz', 'mean'),
                AvgFastballVAcc=('a_vert', 'mean'),
            )
        )
        out['AvgFastballSpeed'] = out['_stuff_pitcher'].map(fb_averages['AvgFastballSpeed'])
        out['AvgFastballHAcc'] = out['_stuff_pitcher'].map(fb_averages['AvgFastballHAcc'])
        out['AvgFastballVAcc'] = out['_stuff_pitcher'].map(fb_averages['AvgFastballVAcc'])

    speed_valid = out['RelSpeed'].notna()
    if speed_valid.any():
        max_speed_index = (
            out.loc[speed_valid]
            .groupby('_stuff_pitcher', dropna=False)['RelSpeed']
            .idxmax()
            .dropna()
        )
        fastest = (
            out.loc[max_speed_index, ['_stuff_pitcher', 'RelSpeed', 'a_horz', 'a_vert']]
            .drop_duplicates(subset='_stuff_pitcher', keep='first')
            .set_index('_stuff_pitcher')
        )
        out['AvgFastballSpeed'] = out['AvgFastballSpeed'].fillna(out['_stuff_pitcher'].map(fastest['RelSpeed']))
        out['AvgFastballHAcc'] = out['AvgFastballHAcc'].fillna(out['_stuff_pitcher'].map(fastest['a_horz']))
        out['AvgFastballVAcc'] = out['AvgFastballVAcc'].fillna(out['_stuff_pitcher'].map(fastest['a_vert']))

    out['SpeedDiff'] = out['RelSpeed'] - out['AvgFastballSpeed']
    out['HBreakDiff'] = out['a_horz'] - out['AvgFastballHAcc']
    out['VBreakDiff'] = out['a_vert'] - out['AvgFastballVAcc']
    return out.drop(columns=['_stuff_pitcher'])


class StuffPlusModel:
    """One-file Stuff+ model: feature prep + xRV model + 100/10 scaling."""

    def __init__(self, pipeline, xrv_mean, xrv_std, features=None):
        self.pipeline = pipeline
        self.xrv_mean = float(xrv_mean)
        self.xrv_std = float(xrv_std)
        self.features = list(features or STUFF_FEATURES)

    def to_stuff_plus(self, pred_xrv):
        pred_xrv = np.asarray(pred_xrv, dtype=float)
        return 100.0 + ((self.xrv_mean - pred_xrv) / self.xrv_std) * 10.0

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return add_stuff_features(df)

    def predict_xrv(self, df: pd.DataFrame) -> np.ndarray:
        prepared = self.prepare(df)
        result = np.full(len(prepared), np.nan, dtype=float)
        valid = prepared[self.features].notna().all(axis=1)
        if valid.any():
            result[valid.to_numpy()] = self.pipeline.predict(prepared.loc[valid, self.features])
        return result

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Pitch-level Stuff+. Rows missing model features stay NaN."""
        return self.to_stuff_plus(self.predict_xrv(df))

    def add_stuff_plus(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = self.prepare(df)
        result = prepared.copy()
        valid = result[self.features].notna().all(axis=1)
        result['pred_xRV'] = np.nan
        result['StuffPlus'] = np.nan
        if valid.any():
            pred_xrv = self.pipeline.predict(result.loc[valid, self.features])
            result.loc[valid, 'pred_xRV'] = pred_xrv
            result.loc[valid, 'StuffPlus'] = self.to_stuff_plus(pred_xrv)
        return result


def save_stuff_plus_model(model: StuffPlusModel, path=None) -> Path:
    path = Path(path or DEFAULT_MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_stuff_plus_model(path=None) -> StuffPlusModel:
    path = Path(path or DEFAULT_MODEL_PATH)
    payload = joblib.load(path)
    if isinstance(payload, StuffPlusModel):
        return payload
    if isinstance(payload, dict) and str(payload.get('kind', '')).startswith('stuff-plus'):
        return StuffPlusModel(
            pipeline=payload['pipeline'],
            xrv_mean=payload['xrv_mean'],
            xrv_std=payload['xrv_std'],
            features=payload.get('features'),
        )
    raise ValueError(
        f'{path} is not a bundled Stuff+ model. Re-run Building/model-builder.py '
        'or stuff_plus.bundle_legacy_model().'
    )


def add_stuff_plus(df: pd.DataFrame, model_path=None) -> pd.DataFrame:
    """Load the bundled model and attach pred_xRV + StuffPlus columns."""
    model = load_stuff_plus_model(model_path)
    return model.add_stuff_plus(df)


def bundle_legacy_model(pipeline_path, stats_path, output_path=None) -> Path:
    """Wrap an older pipeline pickle + mean/std JSON into one Stuff+ file."""
    pipeline = joblib.load(pipeline_path)
    with open(stats_path, 'r', encoding='utf-8') as handle:
        stats = json.load(handle)
    model = StuffPlusModel(
        pipeline=pipeline,
        xrv_mean=stats['mean'],
        xrv_std=stats['std'],
    )
    return save_stuff_plus_model(model, output_path)


class StuffVsHandedModel:
    """Score the same pitch vs LHH and vs RHH using the platoon Stuff+ models."""

    def __init__(self, left_pipeline, right_pipeline, xrv_mean, xrv_std, features=None):
        self.left_pipeline = left_pipeline
        self.right_pipeline = right_pipeline
        self.xrv_mean = float(xrv_mean)
        self.xrv_std = float(xrv_std)
        self.features = list(features or STUFF_FEATURES)

    def to_stuff_plus(self, pred_xrv):
        pred_xrv = np.asarray(pred_xrv, dtype=float)
        return 100.0 + ((self.xrv_mean - pred_xrv) / self.xrv_std) * 10.0

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return add_stuff_features(df)

    def _score_side(self, prepared: pd.DataFrame, pipeline):
        pred_xrv = np.full(len(prepared), np.nan, dtype=float)
        stuff_plus = np.full(len(prepared), np.nan, dtype=float)
        valid = prepared[self.features].notna().all(axis=1)
        if valid.any():
            preds = pipeline.predict(prepared.loc[valid, self.features])
            pred_xrv[valid.to_numpy()] = preds
            stuff_plus[valid.to_numpy()] = self.to_stuff_plus(preds)
        return pred_xrv, stuff_plus

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return pitch-level Stuff+ vs LHH and vs RHH."""
        scored = self.add_stuff_plus(df)
        return scored[['pred_xRV_vs_LHH', 'StuffPlus_vs_LHH', 'pred_xRV_vs_RHH', 'StuffPlus_vs_RHH']]

    def add_stuff_plus(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = self.prepare(df)
        vs_lhh_xrv, vs_lhh = self._score_side(prepared, self.left_pipeline)
        vs_rhh_xrv, vs_rhh = self._score_side(prepared, self.right_pipeline)
        result = prepared.copy()
        result['pred_xRV_vs_LHH'] = vs_lhh_xrv
        result['StuffPlus_vs_LHH'] = vs_lhh
        result['pred_xRV_vs_RHH'] = vs_rhh_xrv
        result['StuffPlus_vs_RHH'] = vs_rhh
        return result


def save_stuff_vs_handed_model(model: StuffVsHandedModel, path=None) -> Path:
    path = Path(path or DEFAULT_HANDED_MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_stuff_vs_handed_model(path=None) -> StuffVsHandedModel:
    path = Path(path or DEFAULT_HANDED_MODEL_PATH)
    payload = joblib.load(path)
    if isinstance(payload, StuffVsHandedModel):
        return payload
    raise ValueError(f'{path} is not a Stuff+ vs-handedness model.')


def add_stuff_plus_vs_handed(df: pd.DataFrame, model_path=None) -> pd.DataFrame:
    model = load_stuff_vs_handed_model(model_path)
    return model.add_stuff_plus(df)


def bundle_handed_models(left_pipeline_path, right_pipeline_path, stats_path, output_path=None) -> Path:
    """Wrap LHH/RHH pipelines onto the same 100/10 Stuff+ scale as the main model."""
    left_pipeline = joblib.load(left_pipeline_path)
    right_pipeline = joblib.load(right_pipeline_path)
    with open(stats_path, 'r', encoding='utf-8') as handle:
        stats = json.load(handle)
    model = StuffVsHandedModel(
        left_pipeline=left_pipeline,
        right_pipeline=right_pipeline,
        xrv_mean=stats['mean'],
        xrv_std=stats['std'],
    )
    return save_stuff_vs_handed_model(model, output_path)
