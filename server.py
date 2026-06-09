from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
import os

app = Flask(__name__)
CORS(app)

BASE = os.path.dirname(os.path.abspath(__file__))

RAW_COLS = [
    'duration', 'protocol_type', 'service', 'flag',
    'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
    'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
    'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
    'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
    'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
    'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate', 'label', 'difficulty',
]
CAT_COLS = ['protocol_type', 'service', 'flag']

MULTI_MAP = {
    'normal': 'normal',
    'neptune': 'Dos', 'smurf': 'Dos', 'pod': 'Dos', 'teardrop': 'Dos',
    'back': 'Dos', 'land': 'Dos', 'apache2': 'Dos', 'udpstorm': 'Dos',
    'processtable': 'Dos', 'mailbomb': 'Dos',
    'satan': 'Probe', 'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe',
    'mscan': 'Probe', 'saint': 'Probe',
    'guess_passwd': 'R2L', 'ftp_write': 'R2L', 'imap': 'R2L', 'phf': 'R2L',
    'multihop': 'R2L', 'warezmaster': 'R2L', 'warezclient': 'R2L', 'spy': 'R2L',
    'xlock': 'R2L', 'xsnoop': 'R2L', 'snmpgetattack': 'R2L', 'named': 'R2L',
    'sendmail': 'R2L', 'httptunnel': 'R2L', 'snmpguess': 'R2L',
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'rootkit': 'U2R',
    'perl': 'U2R', 'sqlattack': 'U2R', 'xterm': 'U2R', 'ps': 'U2R',
}

state = {
    'bin_cols': None, 'multi_cols': None,
    'bin_scaler': None, 'multi_scaler': None,
    'bin_classes': None, 'multi_classes': None,
    'models': {},
}


def _find_label_col(df):
    for c in ['label', 'class', 'target']:
        if c in df.columns:
            return c
    return df.columns[-1]


def _align(X_ohe, cols):
    out = X_ohe.copy()
    for c in cols:
        if c not in out.columns:
            out[c] = 0.0
    return out[cols]


def load_all():
    from sklearn.preprocessing import StandardScaler, LabelEncoder

    train_path = os.path.join(BASE, 'datasets', 'KDDTrain+.txt')
    bin_csv    = os.path.join(BASE, 'datasets', 'bin_data.csv')
    multi_csv  = os.path.join(BASE, 'datasets', 'multi_data.csv')

    print("Reading raw training data …")
    raw = pd.read_csv(train_path, header=None, names=RAW_COLS)
    raw = raw.drop('difficulty', axis=1)
    raw['label'] = raw['label'].str.strip().str.rstrip('.')

    X_raw = raw.drop('label', axis=1)
    X_ohe = pd.get_dummies(X_raw, columns=CAT_COLS)

    # ── Binary ───────────────────────────────────────────────────────────────
    # The CSVs contain extra label-encoded columns (intrusion, abnormal, normal,
    # Dos, Probe, R2L, U2R) that were NOT model features — exclude them.
    BIN_SKIP   = {'Unnamed: 0', 'intrusion', 'abnormal', 'normal', 'label'}
    MULTI_SKIP = {'Unnamed: 0', 'intrusion', 'Dos', 'Probe', 'R2L', 'U2R', 'normal', 'label'}

    print("Setting up binary pipeline …")
    bdf = pd.read_csv(bin_csv, nrows=3)
    bin_feat_cols = [c for c in bdf.columns if c not in BIN_SKIP]
    state['bin_cols'] = bin_feat_cols
    print(f'  binary feature cols: {len(bin_feat_cols)}')   # should be 93

    # Classes: LabelEncoder sorts alphabetically → 0=abnormal, 1=normal
    state['bin_classes'] = ['abnormal', 'normal']

    X_b = _align(X_ohe, bin_feat_cols)
    sc_b = StandardScaler()
    sc_b.fit(X_b)
    state['bin_scaler'] = sc_b

    # ── Multi ─────────────────────────────────────────────────────────────────
    print("Setting up multi-class pipeline …")
    mdf = pd.read_csv(multi_csv, nrows=3)
    multi_feat_cols = [c for c in mdf.columns if c not in MULTI_SKIP]
    state['multi_cols'] = multi_feat_cols
    print(f'  multi feature cols: {len(multi_feat_cols)}')  # should be 93

    # Classes: LabelEncoder sorts alphabetically → 0=Dos,1=Probe,2=R2L,3=U2R,4=normal
    state['multi_classes'] = ['Dos', 'Probe', 'R2L', 'U2R', 'normal']

    X_m = _align(X_ohe, multi_feat_cols)
    sc_m = StandardScaler()
    sc_m.fit(X_m)
    state['multi_scaler'] = sc_m

    # ── sklearn models ────────────────────────────────────────────────────────
    # Compatibility shim: old pickles reference sklearn.neighbors._dist_metrics
    # which was reorganised in sklearn 1.x. Re-expose it under the old name.
    import sys
    try:
        import sklearn.neighbors._dist_metrics  # noqa: already exists on old versions
    except ModuleNotFoundError:
        try:
            from sklearn.neighbors import _dist_metrics as _dm
            sys.modules.setdefault('sklearn.neighbors._dist_metrics', _dm)
        except Exception:
            pass
    try:
        import sklearn.neighbors.dist_metrics  # noqa
    except Exception:
        pass

    print("Loading sklearn models …")
    for name in ['lsvm', 'qsvm', 'knn', 'lda', 'qda']:
        for task in ['binary', 'multi']:
            p = os.path.join(BASE, 'models', f'{name}_{task}.pkl')
            if not os.path.exists(p):
                continue
            try:
                with open(p, 'rb') as f:
                    m = pickle.load(f)
                # sklearn's Cython layer looks for _probA/_probB (old private names)
                # but the loaded pickle exposes probA_/probB_ (new public names).
                # Bridge both directions so predict() and decision_function() work.
                pa = m.__dict__.get('probA_', m.__dict__.get('_probA'))
                pb = m.__dict__.get('probB_', m.__dict__.get('_probB'))
                if pa is not None:
                    m.__dict__['_probA'] = pa
                    m.__dict__['_probB'] = pb
                if pa is not None and '_probA' not in m.__dict__:
                    m.__dict__['probA_'] = pa
                    m.__dict__['probB_'] = pb
                state['models'][f'{name}_{task}'] = m
                print(f'  loaded {name}_{task}')
            except Exception as e:
                print(f'  skipped {name}_{task}: {e}')

    # ── Keras models ──────────────────────────────────────────────────────────
    try:
        from tensorflow import keras
        keras_cfgs = [
            ('mlp_binary',  'models/mlp_binary.json', 'weights/mlp_binary.h5'),
            ('mlp_multi',   'models/mlp_multi.json',  'weights/mlp_multi.h5'),
            ('lstm_binary', 'models/lst_binary.json', 'weights/lst_binary.h5'),
            ('ae_binary',   'models/ae_binary.json',  'weights/ae_binary.h5'),
            ('ae_multi',    'models/ae_multi.json',   'weights/ae_multi.h5'),
        ]
        for key, jp, wp in keras_cfgs:
            jp_f = os.path.join(BASE, jp)
            wp_f = os.path.join(BASE, wp)
            if os.path.exists(jp_f) and os.path.exists(wp_f):
                with open(jp_f) as jf:
                    m = keras.models.model_from_json(jf.read())
                m.load_weights(wp_f)
                state['models'][key] = m
                print(f'  loaded {key}')
    except Exception as e:
        print(f'  Warning: Keras models skipped — {e}')

    print(f'\nReady — {len(state["models"])} model(s) loaded.\n')


def preprocess(raw_dict, task):
    df = pd.DataFrame([raw_dict])
    for c in df.columns:
        if c not in CAT_COLS:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
    df = pd.get_dummies(df, columns=[c for c in CAT_COLS if c in df.columns])
    cols   = state['bin_cols']   if task == 'binary' else state['multi_cols']
    scaler = state['bin_scaler'] if task == 'binary' else state['multi_scaler']
    X = _align(df, cols)
    return scaler.transform(X)


def _is_sklearn(model):
    return type(model).__module__.startswith('sklearn')


def run_model(X, key, task):
    model = state['models'].get(key)
    if model is None:
        return None
    classes = state['bin_classes'] if task == 'binary' else state['multi_classes']
    try:
        if _is_sklearn(model):
            if hasattr(model, 'predict_proba'):
                try:
                    proba  = model.predict_proba(X)[0]
                    idx    = int(np.argmax(proba))
                    prob_d = {c: round(float(p) * 100, 1) for c, p in zip(classes, proba)}
                    return {'label': classes[idx],
                            'confidence': round(float(proba[idx]) * 100, 1),
                            'probabilities': prob_d}
                except AttributeError:
                    pass  # old sklearn pickle missing internal attrs — fall through to predict()
            # sklearn without usable predict_proba (SVM version mismatch, etc.)
            pred  = int(model.predict(X)[0])
            label = classes[pred] if pred < len(classes) else str(pred)
            try:
                scores = model.decision_function(X)[0]
                raw_conf = float(np.max(np.abs(scores))) if hasattr(scores, '__len__') else abs(float(scores))
                conf = round(min(raw_conf * 15, 99.9), 1)
            except Exception:
                conf = None
            return {'label': label, 'confidence': conf, 'probabilities': {}}
        # ── Keras model ──────────────────────────────────────────────────────
        X_in = X.reshape(X.shape[0], 1, X.shape[1]) if 'lstm' in key else X
        out  = model.predict(X_in, verbose=0)[0]
        if task == 'binary':
            p1     = float(out[0]) if hasattr(out, '__len__') else float(out)
            idx    = 1 if p1 >= 0.5 else 0
            prob_d = {classes[0]: round((1 - p1) * 100, 1),
                      classes[1]: round(p1 * 100, 1)}
            conf   = prob_d[classes[idx]]
        else:
            idx    = int(np.argmax(out))
            prob_d = {c: round(float(p) * 100, 1) for c, p in zip(classes, out)}
            conf   = round(float(out[idx]) * 100, 1)
        return {'label': classes[idx], 'confidence': conf, 'probabilities': prob_d}
    except Exception as e:
        return {'label': 'error', 'confidence': None, 'error': str(e)}


@app.route('/predict', methods=['POST'])
def predict():
    raw = request.json.get('features', {})
    try:
        X_bin   = preprocess(raw, 'binary')
        X_multi = preprocess(raw, 'multi')
    except Exception as e:
        return jsonify({'error': f'Preprocessing failed: {e}'}), 400

    binary, multi = {}, {}
    for name in ['lsvm', 'qsvm', 'knn', 'lda', 'qda']:
        r = run_model(X_bin,   f'{name}_binary', 'binary')
        if r: binary[name] = r
        r = run_model(X_multi, f'{name}_multi',  'multi')
        if r: multi[name]  = r
    for name in ['mlp', 'ae']:
        r = run_model(X_bin,   f'{name}_binary', 'binary')
        if r: binary[name] = r
        r = run_model(X_multi, f'{name}_multi',  'multi')
        if r: multi[name]  = r
    r = run_model(X_bin, 'lstm_binary', 'binary')
    if r: binary['lstm'] = r

    return jsonify({'binary': binary, 'multi': multi})


@app.route('/')
def index():
    return send_file(os.path.join(BASE, 'dashboard.html'))


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'models_loaded': len(state['models']),
        'model_keys': list(state['models'].keys()),
        'binary_classes': state['bin_classes'],
        'multi_classes':  state['multi_classes'],
    })


if __name__ == '__main__':
    load_all()
    app.run(host='0.0.0.0', port=5000, debug=False)
