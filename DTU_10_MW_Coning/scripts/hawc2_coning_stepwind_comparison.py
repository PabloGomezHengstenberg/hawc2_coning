"""Compare fixed-coning HAWC2 HAWC_BINARY step-wind simulations.
Place in scripts/our_scripts/. Inputs in project res/ are read-only.
Install: pip install wetb numpy pandas matplotlib
"""
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'res'
PLOT_DIR = RES / 'plots_coning_stepwind'
ANGLES = np.arange(-2.0, 0.01, 0.5)
PATTERN = 'DTU_10MW_RWT_cone_fix_{angle:.1f}_stepwind'

# Verify against the new .htc files: inherited from previous step-wind script.
START = 100.0
STEP_DURATION = 40.0
WIND_LEVELS = np.arange(4., 26.)
AVERAGE_LAST = 25.0  # seconds; initial 15 s excluded from mean curves
V_RATED = 11.4
BLADE = 1  # representative blade; verify root output location/frame
# HAWC2 .sel channel numbers (1-based), only needed if automatic matching fails.
CHANNEL_OVERRIDE = {}  # e.g. {'flap': 24, 'edge': 25}

# Internal units: MW, MNm, MN, rpm, deg, m/s, m, s.
LABELS = {'wind':'Wind speed [m/s]', 'power':'Electrical power [MW]',
          'aero_power':'Aerodynamic power [MW]', 'flap':'Flapwise root moment [MNm]',
          'edge':'Edgewise root moment [MNm]', 'rotor':'Rotor speed [rpm]',
          'pitch':'Pitch angle [deg]', 'thrust':'Rotor thrust [MN]',
          'clearance':'Tower clearance [m]', 'tower':'Tower-base fore-aft moment [MNm]'}
FACTORS = {'time':{'s':1}, 'wind':{'m/s':1},
           'power':{'w':1e-6,'kw':1e-3,'mw':1},
           'aero_power':{'w':1e-6,'kw':1e-3,'mw':1},
           'flap':{'nm':1e-6,'knm':1e-3,'mnm':1},
           'edge':{'nm':1e-6,'knm':1e-3,'mnm':1},
           'tower':{'nm':1e-6,'knm':1e-3,'mnm':1},
           'rotor':{'rad/s':60/(2*np.pi),'rpm':1,'deg/s':1/6},
           'pitch':{'rad':180/np.pi,'deg':1,'degree':1,'degrees':1},
           'thrust':{'n':1e-6,'kn':1e-3,'mn':1}, 'clearance':{'m':1}}
REQUIRED = ['time','wind','power','flap','edge','rotor','pitch']
OPTIONAL = ['aero_power','thrust','clearance','tower']


def text(x):
    return x.decode('utf-8', errors='replace').strip() if isinstance(x, bytes) else str(x).strip()


def norm(x):
    return ' '.join(text(x).lower().split())


def match_root(d, axis, body):
    # Standard HAWC2 blade main-body frame: Mx flapwise, My edgewise.
    # Explicitly require the requested body, root node or a root label, and frame.
    return (re.search(r'moment\s*m'+axis+r'\b', d) is not None
            and re.search(r'mbdy\s*:\s*'+body+r'\b', d) is not None
            and re.search(r'coo\s*:\s*'+body+r'\b', d) is not None
            and (re.search(r'node\s*(?:nr|rn)\s*:\s*1\b', d) is not None
                 or re.search(r'\broot\b', d) is not None))


def select_channel(meta, key):
    if key in CHANNEL_OVERRIDE:
        i = int(CHANNEL_OVERRIDE[key])-1
        if not 0 <= i < len(meta):
            raise ValueError(f'Invalid override for {key}')
        return i
    body = f'blade{BLADE}'
    predicates = {
        'time': lambda n,d: n=='time' or d=='time',
        'wind': lambda n,d: 'free wind speed abs_vhor' in d,
        'power': lambda n,d: 'pelec' in d and 'inpvec' in d,
        'aero_power': lambda n,d: 'aero rotor power' in d,
        'flap': lambda n,d: match_root(d,'x',body),
        'edge': lambda n,d: match_root(d,'y',body),
        'rotor': lambda n,d: 'rotor speed' in d and 'filtered' not in d and 'error' not in d,
        'pitch': lambda n,d: f'pitch{BLADE} angle' in d and 'speed' not in d,
        'thrust': lambda n,d: 'aero rotor thrust' in d,
        'clearance': lambda n,d: 'bltip tow min d' in d,
        'tower': lambda n,d: (match_root(d,'x','tower') and 'nodenr' in d
                             and re.search(r'nodenr\s*:\s*1\b', d) is not None),
    }
    hits = [i for i,(n,d) in enumerate(zip(meta.Name,meta.Description))
            if predicates[key](norm(n),norm(d))]
    if len(hits)==1:
        return hits[0]
    msg = f'{key}: {len(hits)} matching channels; check channel list and CHANNEL_OVERRIDE.'
    if key in REQUIRED:
        raise ValueError(msg + f' Candidate channel numbers: {[i+1 for i in hits]}')
    warnings.warn(msg)
    return None


def factor(key, unit, desc):
    u = norm(unit).replace(' ','').replace('*','').replace('·','')
    if u in ('','-','[-]'):
        # Some DLL outputs put their physical unit in the description.
        bracket = re.findall(r'\[([^]]+)\]', norm(desc))
        if bracket:
            u = bracket[-1].replace(' ','')
    if u not in FACTORS[key]:
        raise ValueError(f'{key}: unsupported unit {unit!r}; inspect {desc!r}')
    return FACTORS[key][u]


def load(angle):
    from wetb.hawc2.Hawc2io import ReadHawc2
    base = RES / PATTERN.format(angle=angle)
    for suffix in ('.sel','.dat'):
        if not Path(str(base)+suffix).is_file():
            # Path.with_suffix alone would remove the decimal in the case name.
            raise FileNotFoundError(str(base)+suffix)
    reader = ReadHawc2(str(base), ReadOnly=1)
    names, units, desc = reader.ChInfo
    meta = pd.DataFrame({'Channel':np.arange(1,len(names)+1),
                         'Name':list(map(text,names)), 'Unit':list(map(text,units)),
                         'Description':list(map(text,desc))})
    meta.to_csv(PLOT_DIR / f'channels_{angle:+.1f}.csv', index=False)
    selected, chosen = {}, []
    for key in REQUIRED+OPTIONAL:
        i = select_channel(meta,key)
        if i is None:
            continue
        try:
            scale = factor(key,meta.Unit[i],meta.Description[i])
        except ValueError as exc:
            if key in REQUIRED:
                raise
            warnings.warn(str(exc))
            continue
        selected[key] = (i,scale)
        chosen.append({'key':key, **meta.iloc[i].to_dict()})
    pd.DataFrame(chosen).to_csv(PLOT_DIR/f'used_channels_{angle:+.1f}.csv',index=False)
    arr = np.asarray(reader([i for i,scale in selected.values()]))
    if arr.ndim != 2 or arr.shape[1]!=len(selected):
        raise ValueError(f'{base}: data/channel shape mismatch {arr.shape}')
    data = {key:arr[:,j]*scale for j,(key,(i,scale)) in enumerate(selected.items())}
    # The int16 time channel can have repeated values due to quantization.
    # Use the reader's uniform time grid when it agrees with recorded time
    # within the quantization precision; otherwise reject ambiguous timing.
    raw_t = data['time']
    header_t = np.asarray(reader.t, dtype=float)
    if not np.all(np.isfinite(raw_t)) or np.any(np.diff(raw_t)<0):
        raise ValueError(f'{base}: invalid time channel')
    time_scale = abs(reader.ScaleFactor[selected['time'][0]]) if hasattr(reader,'ScaleFactor') else 0.
    if (header_t.shape==raw_t.shape and np.all(np.diff(header_t)>0)
        and np.max(np.abs(header_t-raw_t)) <= max(1e-6,1.1*time_scale)):
        data['time'] = header_t
    elif not np.all(np.diff(raw_t)>0):
        raise ValueError(f'{base}: quantized time disagrees with header; inspect time origin')
    t = data['time']
    for key,y in data.items():
        if not np.all(np.isfinite(y)):
            raise ValueError(f'{base}: non-finite data in {key}')
    print(f'{angle:+.1f}°: {len(t)} samples, {t[0]:.2f}–{t[-1]:.2f} s')
    return data


def metrics(angle, data, keys):
    t = data['time']
    dt = np.median(np.diff(t))
    rows = []
    for j,V in enumerate(WIND_LEVELS):
        a = START+j*STEP_DURATION
        b = a+STEP_DURATION
        full = (t>=a)&(t<b)
        settled = (t>=b-AVERAGE_LAST)&(t<b)
        if t[0]>a+1.5*dt or t[-1]<b-1.5*dt or settled.sum()<2:
            warnings.warn(f'{angle:+.1f}°, {V:g} m/s: incomplete plateau; omitted')
            continue
        ts = t[settled]
        rev = np.trapezoid(np.abs(data['rotor'][settled])/60,ts)
        row = dict(coning_deg=angle, wind_speed=V, step_start_s=a,
                   step_end_s=b, averaging_start_s=b-AVERAGE_LAST,
                   samples=int(settled.sum()), revolutions=rev,
                   short_window=bool(rev<2))
        for k in keys:
            y = data[k][settled]
            yf = data[k][full]
            row.update({f'{k}_mean':np.mean(y), f'{k}_mean_abs':np.mean(np.abs(y)),
                        f'{k}_std':np.std(y), f'{k}_min':np.min(y), f'{k}_max':np.max(y),
                        f'{k}_peak_abs':np.max(np.abs(y)), f'{k}_p2p':np.ptp(y),
                        f'{k}_step_min':np.min(yf), f'{k}_step_max':np.max(yf),
                        f'{k}_step_peak_abs':np.max(np.abs(yf))})
        row['wind_error'] = row['wind_mean']-V
        rows.append(row)
    return pd.DataFrame(rows)


def plot_series(cases, keys):
    fig, axes = plt.subplots(len(keys),1,figsize=(14,2.4*len(keys)),sharex=True,squeeze=False)
    for ax,k in zip(axes[:,0],keys):
        for angle,d in cases.items():
            mask = (d['time']>=START)&(d['time']<=START+len(WIND_LEVELS)*STEP_DURATION)
            ax.plot(d['time'][mask],d[k][mask],label=f'{angle:+.1f}°',lw=.8)
        ax.set_ylabel(LABELS[k]); ax.grid(alpha=.3)
    axes[0,0].legend(ncol=len(cases),fontsize=8)
    axes[-1,0].set_xlabel('Time [s]')
    fig.suptitle('HAWC2 step-wind time series'); fig.tight_layout()
    fig.savefig(PLOT_DIR/'time_series.png',dpi=180)
    plt.close(fig)


def plot_curves(rows, panels, filename, title):
    ncols = 2 if len(panels)>1 else 1
    nrows = int(np.ceil(len(panels)/ncols))
    fig, axes = plt.subplots(nrows,ncols,figsize=(13,3.8*nrows),squeeze=False)
    for ax,(col,ylabel) in zip(axes.flat,panels):
        for angle in ANGLES:
            # Reindex to show missing plateaus as gaps, not interpolated values.
            d = rows[rows.coning_deg==angle].set_index('wind_speed').reindex(WIND_LEVELS)
            ax.plot(d.index,d[col],'-o',ms=3,label=f'{angle:+.1f}°')
        ax.axvline(V_RATED,color='grey',ls=':',lw=1)
        ax.set(xlabel='Nominal wind speed [m/s]',ylabel=ylabel)
        ax.grid(alpha=.3)
    for ax in list(axes.flat)[len(panels):]: ax.set_visible(False)
    axes.flat[0].legend(ncol=2,fontsize=8)
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(PLOT_DIR/filename,dpi=180); plt.close(fig)


def relative_metrics(rows, keys):
    ref = rows[rows.coning_deg==0].set_index('wind_speed')
    out = rows[['coning_deg','wind_speed']].copy()
    for key in keys:
        # Use mean absolute loads, not a signed mean that can cancel cycles.
        col = f'{key}_mean_abs' if key in ('flap','edge','thrust','tower') else f'{key}_mean'
        baseline = rows.wind_speed.map(ref[col]).to_numpy()
        values = rows[col].to_numpy()
        out[f'{key}_reduction_pct'] = np.divide(100*(baseline-values), baseline,
            out=np.full(len(rows),np.nan),where=np.abs(baseline)>1e-8)
    return out


def main():
    if not 0<AVERAGE_LAST<=STEP_DURATION:
        raise ValueError('Check averaging duration')
    PLOT_DIR.mkdir(parents=True,exist_ok=True)
    cases = {a:load(a) for a in ANGLES}
    keys = [k for k in LABELS if all(k in d for d in cases.values())]
    excluded = [k for k in OPTIONAL if k not in keys]
    if excluded: print('Optional channels not available in all cases:',excluded)
    rows = pd.concat([metrics(a,d,keys) for a,d in cases.items()],ignore_index=True)
    if rows.empty or not (rows.coning_deg==0).any():
        raise ValueError('No complete reference wind-speed plateaus')
    rows.to_csv(PLOT_DIR/'by_wind_step.csv',index=False)
    print(f'Short averaging windows (<2 revolutions): {rows.short_window.sum()}/{len(rows)}')
    print('Maximum measured vs nominal mean wind difference [m/s]:',rows.wind_error.abs().max())
    plot_series(cases,keys)
    plot_curves(rows,[(f'{k}_mean',LABELS[k]) for k in keys if k!='wind'],
                'mean_curves.png','Mean operating curves (late-step windows)')
    loads = [k for k in ('flap','edge','thrust','tower') if k in keys]
    plot_curves(rows,[(f'{k}_peak_abs','Settled peak magnitude: '+LABELS[k]) for k in loads],
                'settled_peak_loads.png','Maximum absolute loads in averaging window')
    plot_curves(rows,[(f'{k}_p2p','Peak-to-peak '+LABELS[k]) for k in loads],
                'cyclic_load_range.png','Settled peak-to-peak load ranges')
    plot_curves(rows,[(f'{k}_std','Std. dev. '+LABELS[k]) for k in loads],
                'load_std.png','Settled load fluctuations')
    plot_curves(rows,[(f'{k}_step_peak_abs','Full-step peak magnitude: '+LABELS[k]) for k in loads],
                'transient_peak_loads.png','Maximum absolute load including transient response')
    compare_keys = [k for k in ('power','aero_power','flap','edge','thrust','tower') if k in keys]
    rel = relative_metrics(rows,compare_keys)
    rel.to_csv(PLOT_DIR/'relative_to_0deg.csv',index=False)
    plot_curves(rel,[(f'{k}_reduction_pct',k+' reduction [%]') for k in compare_keys],
                'relative_reductions.png','Relative to 0° (positive = reduction)')
    if 'clearance' in keys:
        plot_curves(rows,[('clearance_min','Settled minimum clearance [m]'),
                          ('clearance_step_min','Full-step minimum clearance [m]')],
                    'minimum_clearance.png','Minimum instantaneous clearance')
    print('Saved results in',PLOT_DIR)


if __name__=='__main__':
    main()
