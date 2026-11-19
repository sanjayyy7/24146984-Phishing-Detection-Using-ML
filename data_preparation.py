"""Data preparation."""
from __future__ import annotations
from settings import Counter, DATA_DIR, GroupShuffleSplit, PHISHING_WORDS, PHI_MAX_ROWS, Path, SEED, arff, math, np, pd, platform, re, sys, train_test_split, urlsplit



def locate_file(dataset: str) -> Path:

    files = [p for p in DATA_DIR.rglob('*') if p.is_file()]

    if dataset == 'phiusiil':

        preferred = [p for p in files if p.suffix.lower() == '.csv' and

                     ('phiusiil' in p.name.lower() or 'phishing_url' in p.name.lower())]

        if preferred:

            return sorted(preferred, key=lambda p: len(str(p)))[0]

        raise FileNotFoundError('PhiUSIIL CSV not found in datasets/.')

    arffs = [p for p in files if p.suffix.lower() == '.arff']

    preferred = [p for p in arffs if 'train' in p.name.lower() or 'phish' in p.name.lower()]

    if preferred:

        return preferred[0]

    if arffs:

        return arffs[0]

    raise FileNotFoundError('UCI Phishing Websites ARFF not found in datasets/.')


def entropy(value: str) -> float:

    if not value:

        return 0.0

    counts = Counter(value)

    return -sum((n / len(value)) * math.log2(n / len(value)) for n in counts.values())


def url_features(raw: str) -> dict[str, float]:

    url = str(raw).strip()

    try:

        parsed = urlsplit(url if '://' in url else 'http://' + url)

        host = (parsed.hostname or '').lower()

        path = parsed.path or ''

        query = parsed.query or ''

    except ValueError:

        host, path, query = '', '', ''

    lower = url.lower()

    return {

        'url_length': len(url),

        'hostname_length': len(host),

        'path_length': len(path),

        'query_length': len(query),

        'dot_count': url.count('.'),

        'hyphen_count': url.count('-'),

        'slash_count': url.count('/'),

        'digit_count': sum(ch.isdigit() for ch in url),

        'at_count': url.count('@'),

        'question_count': url.count('?'),

        'equal_count': url.count('='),

        'percent_count': url.count('%'),

        'underscore_count': url.count('_'),

        'subdomain_proxy': max(0, host.count('.') - 1),

        'uses_https': int(lower.startswith('https://')),

        'host_is_ipv4': int(bool(re.fullmatch(r'(?:\d{1,3}.){3}\d{1,3}', host))),

        'suspicious_word_count': sum(word in lower for word in PHISHING_WORDS),

        'url_entropy': entropy(url),

    }


def hostname(url: str) -> str:

    try:

        parsed = urlsplit(url if '://' in url else 'http://' + url)

        host = (parsed.hostname or '').lower().rstrip('.')

        return host if host else 'malformed:' + url

    except ValueError:

        return 'malformed:' + url


def registered_domain(host: str) -> str:

    """Best-effort registered-domain extraction; NOT a full PSL implementation."""

    try:

        import tldextract

        ext = tldextract.extract(host)

        return f"{ext.domain}.{ext.suffix}" if ext.suffix else (ext.domain or host)

    except ImportError:

        parts = host.split('.')

        if len(parts) >= 2:

            return '.'.join(parts[-2:])

        return host


def load_phiusiil() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:

    path = locate_file('phiusiil')

    df = pd.read_csv(path, low_memory=False)

    colmap = {str(c).strip().lower(): c for c in df.columns}

    if 'url' not in colmap or 'label' not in colmap:

        raise ValueError(f'PhiUSIIL requires URL and label columns. Found: {list(df.columns)[:15]}')

    df = df[[colmap['url'], colmap['label']]].rename(

        columns={colmap['url']: 'URL', colmap['label']: 'label'})

    df['label'] = pd.to_numeric(df['label'], errors='coerce')

    df = df.dropna(subset=['URL', 'label'])

    df = df[df['label'].isin([0, 1])].copy()

    df['URL'] = df['URL'].astype(str).str.strip()

    df = df[df['URL'].ne('')].drop_duplicates(subset='URL').reset_index(drop=True)

    if PHI_MAX_ROWS is not None and len(df) > PHI_MAX_ROWS:

        _, df = train_test_split(df, test_size=PHI_MAX_ROWS, stratify=df['label'],

                                 random_state=SEED)

        df = df.reset_index(drop=True)

    y = (df['label'] == 0).astype(int).rename('is_phishing')

    hosts = df['URL'].map(hostname)

    groups = hosts.rename('hostname_group')

    reg_domains = hosts.map(registered_domain).rename('registered_domain')

    X = pd.DataFrame([url_features(u) for u in df['URL']], dtype=float)

    return X, y, groups, reg_domains


def load_phishing_websites() -> tuple[pd.DataFrame, pd.Series, None, None]:

    path = locate_file('websites')

    raw, _ = arff.loadarff(str(path))

    df = pd.DataFrame(raw)

    for col in df.select_dtypes(include=['object']).columns:

        df[col] = df[col].map(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)

    target = next((c for c in df.columns if c.lower() in ('result', 'class', 'label')), None)

    if target is None:

        raise ValueError(f'Cannot find class/Result column in ARFF. Columns: {list(df.columns)}')

    y_raw = pd.to_numeric(df[target], errors='coerce')

    if not set(y_raw.dropna().unique()).issubset({-1, 1}):

        raise ValueError(f'Unexpected Phishing Websites class labels: {y_raw.unique()}')

    X = df.drop(columns=[target]).apply(pd.to_numeric, errors='coerce')

    valid = y_raw.notna() & X.notna().all(axis=1)

    X = X.loc[valid].reset_index(drop=True).astype(float)

    y = (y_raw.loc[valid].reset_index(drop=True) == -1).astype(int).rename('is_phishing')

    combined = X.copy()

    combined['target'] = y

    conflicts = combined.groupby(list(X.columns))['target'].nunique()

    conflict_keys = conflicts[conflicts > 1]

    if len(conflict_keys):

        print(f'  Note: {len(conflict_keys)} feature patterns have conflicting labels; '

              f'retaining these rows.')

    keep = ~combined.duplicated()

    return X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True), None, None


def group_split(X, y, groups, test_size, seed):

    splitter = GroupShuffleSplit(n_splits=30, test_size=test_size, random_state=seed)

    candidates = []

    for tr, te in splitter.split(X, y, groups):

        if y.iloc[tr].nunique() < 2 or y.iloc[te].nunique() < 2:

            continue

        balance = abs(y.iloc[tr].mean() - y.iloc[te].mean())

        size_diff = abs(len(te) / len(y) - test_size)

        candidates.append((balance + size_diff, tr, te))

    if not candidates:

        raise ValueError('Cannot create a host-disjoint split with both classes.')

    _, tr, te = min(candidates, key=lambda t: t[0])

    return tr, te


def software_provenance() -> dict:

    return {

        'python_version': sys.version.split()[0],

        'platform': platform.platform(),

        'processor': platform.processor() or 'unknown',

        'machine': platform.machine(),

        'numpy_version': np.__version__,

        'pandas_version': pd.__version__,

        'scikit_learn_version': __import__('sklearn').__version__,

        'xgboost_version': __import__('xgboost').__version__,

    }
