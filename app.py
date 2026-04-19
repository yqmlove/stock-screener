"""
A股选股工具 - Flask 后端
数据来源: baostock（TCP长连接，无限速，稳定）
缓存策略: 当天首次下载后写 pickle，后续直接读本地
"""

from flask import Flask, render_template, request, jsonify, Response, stream_with_context
import akshare as ak
import baostock as bs
import pandas as pd
import numpy as np
import json, time, threading, pickle, logging, atexit, multiprocessing as _mp
import sys, os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from collections import OrderedDict

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s %(message)s',
                    datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

app = Flask(__name__)

# ─── baostock 全局连接（单一 TCP 长连接，用锁序列化访问）──────────────────────
_bs_lock = threading.Lock()

def _bs_login():
    lg = bs.login()
    if lg.error_code != '0':
        log.error(f'baostock login failed: {lg.error_msg}')
    else:
        log.info('baostock connected')

# 只在主进程中建立全局连接；子进程（multiprocessing worker）会自行登录
if _mp.current_process().name == 'MainProcess':
    _bs_login()
    atexit.register(bs.logout)

CACHE_DIR = Path(__file__).parent / 'cache'
CACHE_DIR.mkdir(exist_ok=True)
TODAY = datetime.today().strftime('%Y%m%d')   # 仅用于日志/展示

# ─── 内存缓存（LRU，最多 800 条，防止云端 512MB 内存溢出）──────────────────────
_MEM_MAX = int(os.environ.get('MEM_MAX', '800'))
_mem: OrderedDict[str, pd.DataFrame] = OrderedDict()
_mem_lock = threading.Lock()

def _mem_set(key: str, df: pd.DataFrame):
    """写入内存缓存，超出上限时淘汰最旧的条目"""
    with _mem_lock:
        if key in _mem:
            _mem.move_to_end(key)
        _mem[key] = df
        while len(_mem) > _MEM_MAX:
            _mem.popitem(last=False)

# ─── 多进程上下文：Linux 用 fork（COW 共享内存，省一半内存），其他用 spawn ───
_MP_CTX = _mp.get_context('fork' if sys.platform == 'linux' else 'spawn')

# ─── 并行下载 worker 数：云端建议 2，本地可调高 ──────────────────────────────
_NUM_WORKERS = int(os.environ.get('NUM_WORKERS', '2' if sys.platform == 'linux' else '8'))

# ─── 股票池内存缓存 ─────────────────────────────────────────────────────────
_pool_cache: dict[str, tuple] = {}


# ─── 磁盘缓存 (pickle) ────────────────────────────────────────────────────────
# 文件名不含日期，缓存跨天持久复用；通过数据内最新日期判断是否需要增量更新

def _cache_path(code: str, period: str) -> Path:
    return CACHE_DIR / f"{code}_{period}.pkl"


def _data_is_fresh(df: pd.DataFrame) -> bool:
    """判断 daily_raw 是否已包含最新交易数据，不需要再增量拉取"""
    if df is None or len(df) == 0:
        return False
    last: pd.Timestamp = df['date'].max()
    today = pd.Timestamp.today().normalize()
    days_old = (today - last).days
    weekday = today.weekday()   # 0=周一 … 6=周日
    # 周末/节假日容忍度：最多允许 3 个自然日的空缺（覆盖周末+1天假）
    threshold = 4 if weekday in (0, 1) else 3
    return days_old <= threshold


def _load_cache(code: str, period: str) -> pd.DataFrame | None:
    key = f'{code}_{period}'
    df = _mem.get(key)
    if df is not None:
        return df
    p = _cache_path(code, period)
    if p.exists():
        try:
            with open(p, 'rb') as f:
                df = pickle.load(f)
            if df is not None and len(df) > 0:
                _mem_set(key, df)
            return df
        except Exception:
            p.unlink(missing_ok=True)
    return None


def _save_cache(code: str, period: str, df: pd.DataFrame):
    try:
        with open(_cache_path(code, period), 'wb') as f:
            pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)
        _mem_set(f'{code}_{period}', df)
    except Exception as e:
        log.warning(f'cache save fail {code}/{period}: {e}')


def clean_old_cache():
    """删除超过 30 天未修改的缓存文件（基于文件 mtime）"""
    cutoff = datetime.today().timestamp() - 30 * 86400
    for f in CACHE_DIR.glob('*.pkl'):
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink(missing_ok=True)
        except Exception:
            pass

# ─── 技术指标计算 ─────────────────────────────────────────────────────────────

def calc_macd(close: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd_hist = 2 * (dif - dea)
    return dif, dea, macd_hist


def calc_kdj(high: pd.Series, low: pd.Series, close: pd.Series, n=9):
    low_n  = low.rolling(n, min_periods=1).min()
    high_n = high.rolling(n, min_periods=1).max()
    rsv = (close - low_n) / (high_n - low_n + 1e-9) * 100
    k = rsv.ewm(com=2, adjust=False).mean()
    d = k.ewm(com=2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def calc_rsi(close: pd.Series, period=14):
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs = avg_g / (avg_l + 1e-9)
    return 100 - 100 / (1 + rs)


def calc_boll(close: pd.Series, n=20, k=2):
    ma    = close.rolling(n).mean()
    std   = close.rolling(n).std()
    upper = ma + k * std
    lower = ma - k * std
    return upper, ma, lower

# ─── 数据获取 ─────────────────────────────────────────────────────────────────

def _bs_prefix(code: str) -> str:
    """把 6 位代码转成 baostock 格式 sh.600519 / sz.000001"""
    if code.startswith(('60', '68', '90')):
        return 'sh.' + code
    return 'sz.' + code


def _resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    """日线 → 周线（周五收盘，取最高最低，成交量加总）"""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    rule = 'W-FRI'
    agg = {
        'open':   'first',
        'high':   'max',
        'low':    'min',
        'close':  'last',
        'volume': 'sum',
    }
    if 'change_pct' in df.columns:
        # 周涨跌幅 = (周末收盘 - 周初开盘) / 周初开盘 * 100
        weekly = df.resample(rule).agg(agg)
        weekly['change_pct'] = (weekly['close'] - weekly['open']) / weekly['open'].replace(0, np.nan) * 100
    else:
        weekly = df.resample(rule).agg(agg)
        weekly['change_pct'] = 0.0
    weekly.dropna(subset=['close'], inplace=True)
    weekly.reset_index(inplace=True)
    return weekly


def _resample_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """日线 → 月线"""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    agg = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
    monthly = df.resample('ME').agg(agg)
    monthly['change_pct'] = (monthly['close'] - monthly['open']) / monthly['open'].replace(0, np.nan) * 100
    monthly.dropna(subset=['close'], inplace=True)
    monthly.reset_index(inplace=True)
    return monthly


def fetch_hist(code: str, period: str) -> pd.DataFrame | None:
    """
    优先读缓存；缓存不存在则用新浪日线接口下载并重采样。
    period: 'daily' | 'weekly' | 'monthly'
    """
    cached = _load_cache(code, period)
    if cached is not None and len(cached) >= 30:
        return cached

    # 用日线缓存作为基础（避免重复下载）
    daily_df = _load_cache(code, 'daily_raw')
    if daily_df is None or len(daily_df) < 30:
        daily_df = _fetch_daily_raw(code)
        if daily_df is not None:
            _save_cache(code, 'daily_raw', daily_df)

    if daily_df is None or len(daily_df) < 30:
        return None

    if period == 'daily':
        result = daily_df.tail(365).reset_index(drop=True)
    elif period == 'weekly':
        result = _resample_weekly(daily_df)
    elif period == 'monthly':
        result = _resample_monthly(daily_df)
    else:
        result = daily_df

    if len(result) < 30:
        return None

    _save_cache(code, period, result)
    return result


def _fetch_daily_raw(code: str, existing: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """
    从 baostock 下载日线数据，支持增量更新。
    existing: 已有缓存 DataFrame；若提供则只拉取缺失的日期，大幅减少数据量。
    """
    prefix = _bs_prefix(code)
    fields = 'date,open,high,low,close,volume'
    end    = datetime.today().strftime('%Y-%m-%d')

    if existing is not None and len(existing) >= 30:
        # 增量模式：从上次最后交易日的下一天开始
        last_date = existing['date'].max()
        start = (last_date + timedelta(days=1)).strftime('%Y-%m-%d')
        if start > end:
            return existing   # 已经是最新，无需请求
    else:
        # 全量模式：拉取 3 年历史
        existing = None
        start = (datetime.today() - timedelta(days=365 * 3)).strftime('%Y-%m-%d')

    for attempt in range(3):
        try:
            with _bs_lock:
                rs = bs.query_history_k_data_plus(
                    prefix, fields,
                    start_date=start, end_date=end,
                    frequency='d', adjustflag='2'
                )
                if rs.error_code != '0':
                    raise Exception(f'baostock error: {rs.error_msg}')
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())

            # 增量模式允许 0 行（周末/节假日无新数据）
            if existing is None and len(rows) < 30:
                return None

            if rows:
                new_df = pd.DataFrame(rows, columns=fields.split(','))
                new_df['date'] = pd.to_datetime(new_df['date'])
                for col in ('open', 'high', 'low', 'close', 'volume'):
                    new_df[col] = pd.to_numeric(new_df[col], errors='coerce')
                new_df = new_df[new_df['close'].notna() & (new_df['close'] > 0)]

                if existing is not None:
                    df = pd.concat([existing, new_df], ignore_index=True)
                    df = df.drop_duplicates('date').sort_values('date').reset_index(drop=True)
                else:
                    df = new_df.reset_index(drop=True)
            else:
                df = existing   # 无新数据（周末/假日），直接用旧数据

            df['change_pct'] = df['close'].pct_change() * 100
            return df

        except Exception as e:
            log.warning(f'fetch_daily_raw {code} attempt {attempt}: {e}')
            if attempt < 2:
                time.sleep(1)
                with _bs_lock:
                    bs.logout()
                    bs.login()
    return None

# ─── 股票池 ───────────────────────────────────────────────────────────────────

def _cons(symbol: str) -> dict:
    """从指数成分获取 {code: name}，失败返回 {}"""
    try:
        df = ak.index_stock_cons(symbol=symbol)
        code_col = next((c for c in df.columns if '代码' in c), df.columns[0])
        name_col = next((c for c in df.columns if '名称' in c), None)
        codes = df[code_col].astype(str).str.zfill(6).tolist()
        names = df[name_col].tolist() if name_col else codes
        return dict(zip(codes, names))
    except Exception:
        return {}


def _all_a_shares() -> dict:
    """
    获取全部上市 A 股（~5200 只）。
    优先使用 baostock.query_stock_basic（type=1 股票，status=1 上市中），
    失败时降级为多指数拼凑（约 2500 只）。
    """
    try:
        with _bs_lock:
            rs = bs.query_stock_basic(code_name='')
            rows = []
            while rs.next():
                rows.append(rs.get_row_data())
        # fields: code, code_name, ipoDate, outDate, type, status
        # type=1 股票；status=1 上市中
        nd = {}
        for r in rows:
            code_bs, name, _, _, typ, status = r[0], r[1], r[2], r[3], r[4], r[5]
            if typ != '1' or status != '1':
                continue
            # baostock 格式 sh.600519 → 600519
            code = code_bs.split('.')[1]
            nd[code] = name
        if len(nd) > 100:
            log.info(f'全部A股（baostock query_stock_basic）: {len(nd)} 只')
            return nd
    except Exception as e:
        log.warning(f'query_stock_basic 失败: {e}，降级为多指数拼凑')

    # 降级：多个指数成分合并（约 2500 只）
    nd = {}
    for sym in ['000300', '000905', '000852', '399102', '000688']:
        nd.update(_cons(sym))
    log.info(f'全部A股（多指数拼凑）: {len(nd)} 只')
    return nd


def get_stock_pool(pool: str) -> tuple[list, dict]:
    # ── 内存缓存：同一 pool 只查询一次，后续直接返回 ──────────────────────────
    if pool in _pool_cache:
        return _pool_cache[pool]

    INDEX_MAP = {
        'hs300':  '000300',
        'zz500':  '000905',
        'zz1000': '000852',
        'cyb':    '399102',
        'kcb':    '000688',
    }

    if pool in INDEX_MAP:
        nd = _cons(INDEX_MAP[pool])
        if nd:
            result = list(nd.keys()), nd
            _pool_cache[pool] = result
            return result
        return [], {}

    # 全市场：直接拉全部 A 股名单
    nd = _all_a_shares()
    if not nd:
        return [], {}

    if pool == 'sh_main':
        codes = [c for c in nd if c.startswith(('60', '68', '90'))]
    elif pool == 'sz_main':
        codes = [c for c in nd if c.startswith(('00', '20', '30'))]
    else:
        codes = list(nd.keys())

    result = codes, nd
    _pool_cache[pool] = result
    return result

# ─── 条件判断 ─────────────────────────────────────────────────────────────────

def evaluate(df: pd.DataFrame, conditions: list[str]) -> tuple[bool, dict]:
    if df is None or len(df) < 30:
        return False, {}

    c = df['close'].astype(float)
    h = df['high'].astype(float)
    l = df['low'].astype(float)
    v = df['volume'].astype(float)

    dif, dea, macd_hist = calc_macd(c)
    k, d, j = calc_kdj(h, l, c)
    rsi  = calc_rsi(c)
    ma5  = c.rolling(5).mean()
    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60, min_periods=30).mean()
    vol5 = v.rolling(5).mean()
    boll_u, boll_m, boll_l = calc_boll(c)

    def f(s, i=-1): return float(s.iloc[i])

    COND_MAP = {
        'macd_golden_cross': lambda: f(dif,-2) < f(dea,-2) and f(dif,-1) > f(dea,-1),
        'macd_dead_cross':   lambda: f(dif,-2) > f(dea,-2) and f(dif,-1) < f(dea,-1),
        'macd_dif_pos':      lambda: f(dif) > 0,
        'macd_dif_neg':      lambda: f(dif) < 0,
        'macd_hist_pos':     lambda: f(macd_hist) > 0,
        'macd_hist_neg':     lambda: f(macd_hist) < 0,
        'macd_hist_grow':    lambda: f(macd_hist) > f(macd_hist,-2) > 0,
        'kdj_golden_cross':  lambda: f(k,-2) < f(d,-2) and f(k,-1) > f(d,-1),
        'kdj_dead_cross':    lambda: f(k,-2) > f(d,-2) and f(k,-1) < f(d,-1),
        'kdj_oversold':      lambda: f(k) < 20,
        'kdj_overbought':    lambda: f(k) > 80,
        'rsi_oversold':      lambda: f(rsi) < 30,
        'rsi_overbought':    lambda: f(rsi) > 70,
        'rsi_mid_cross':     lambda: f(rsi,-2) < 50 <= f(rsi,-1),
        'price_above_ma20':  lambda: f(c) > f(ma20),
        'price_below_ma20':  lambda: f(c) < f(ma20),
        'price_cross_ma20':  lambda: f(c,-2) < f(ma20,-2) and f(c,-1) > f(ma20,-1),
        'ma5_above_ma20':    lambda: f(ma5) > f(ma20),
        'ma5_cross_ma20':    lambda: f(ma5,-2) < f(ma20,-2) and f(ma5,-1) > f(ma20,-1),
        'ma10_cross_ma60':   lambda: f(ma10,-2) < f(ma60,-2) and f(ma10,-1) > f(ma60,-1),
        'price_below_boll_lower': lambda: f(c) < f(boll_l),
        'price_above_boll_upper': lambda: f(c) > f(boll_u),
        'boll_narrow':       lambda: (f(boll_u) - f(boll_l)) / (abs(f(boll_m)) + 1e-9) < 0.1,
        'volume_surge':      lambda: f(v) > f(vol5) * 2,
        'volume_shrink':     lambda: f(v) < f(vol5) * 0.5,
        'rising_3day':       lambda: f(c,-1) > f(c,-2) > f(c,-3),
        'falling_3day':      lambda: f(c,-1) < f(c,-2) < f(c,-3),
        'new_high_20':       lambda: f(c) >= float(c.rolling(20).max().iloc[-1]),
        'new_low_20':        lambda: f(c) <= float(c.rolling(20).min().iloc[-1]),
    }

    for cond in conditions:
        fn = COND_MAP.get(cond)
        if fn is None:
            continue
        try:
            if not fn():
                return False, {}
        except Exception:
            return False, {}

    chg = float(df['change_pct'].iloc[-1]) if 'change_pct' in df.columns else 0.0
    if pd.isna(chg):
        chg = 0.0

    return True, {
        'close':      round(f(c), 3),
        'change_pct': round(chg, 2),
        'dif':        round(f(dif), 4),
        'dea':        round(f(dea), 4),
        'macd':       round(f(macd_hist), 4),
        'k':          round(f(k), 2),
        'd':          round(f(d), 2),
        'j':          round(f(j), 2),
        'rsi':        round(f(rsi), 2),
        'ma5':        round(f(ma5), 3),
        'ma20':       round(f(ma20), 3),
    }

# ─── 并行下载 Worker（必须是顶层函数，才能被 multiprocessing 序列化）──────────

def _download_batch(args: tuple):
    """
    子进程 worker：建立独立 baostock 连接，增量下载一批股票日线并写入缓存。
    - 有缓存且数据新鲜 → 直接复用，不联网
    - 有缓存但数据陈旧 → 只拉取缺失日期（增量，极快）
    - 无缓存            → 全量下载 3 年历史
    返回 (ok_count, fail_count, results_dict{code: df})
    """
    codes, cache_dir_str = args

    import warnings
    warnings.filterwarnings('ignore')

    import baostock as _bs
    import pandas as _pd
    import pickle as _pkl
    import time as _time
    from pathlib import Path as _Path
    from datetime import datetime as _dt, timedelta as _td

    cache_dir = _Path(cache_dir_str)
    end = _dt.today().strftime('%Y-%m-%d')
    today_ts = _pd.Timestamp.today().normalize()
    fields = 'date,open,high,low,close,volume'

    def _prefix(code):
        return ('sh.' if code.startswith(('60', '68', '90')) else 'sz.') + code

    def _cache_p(code):
        return cache_dir / f"{code}_daily_raw.pkl"   # 不含日期，跨天复用

    def _load_existing(code):
        cp = _cache_p(code)
        if cp.exists():
            try:
                with open(cp, 'rb') as fh:
                    df = _pkl.load(fh)
                if df is not None and len(df) >= 30:
                    return df
            except Exception:
                pass
        return None

    def _is_fresh(df):
        last = df['date'].max()
        days_old = (today_ts - last).days
        wd = today_ts.weekday()
        threshold = 4 if wd in (0, 1) else 3
        return days_old <= threshold

    def _save(code, df):
        try:
            with open(_cache_p(code), 'wb') as fh:
                _pkl.dump(df, fh, protocol=_pkl.HIGHEST_PROTOCOL)
        except Exception:
            pass

    def _parse_rows(rows):
        df = _pd.DataFrame(rows, columns=fields.split(','))
        df['date'] = _pd.to_datetime(df['date'])
        for col in ('open', 'high', 'low', 'close', 'volume'):
            df[col] = _pd.to_numeric(df[col], errors='coerce')
        return df[df['close'].notna() & (df['close'] > 0)].reset_index(drop=True)

    # 登录
    lg = _bs.login()
    if lg.error_code != '0':
        _bs.logout()
        return 0, len(codes), {}

    ok, fail, results = 0, 0, {}

    for code in codes:
        existing = _load_existing(code)

        # 1. 已有新鲜缓存 → 直接复用
        if existing is not None and _is_fresh(existing):
            results[code] = existing
            ok += 1
            continue

        # 2. 确定下载起始日期
        if existing is not None:
            last_date = existing['date'].max()
            start = (last_date + _td(days=1)).strftime('%Y-%m-%d')
            if start > end:
                results[code] = existing
                ok += 1
                continue
        else:
            start = (_dt.today() - _td(days=365 * 3)).strftime('%Y-%m-%d')

        # 3. 网络下载（增量 or 全量），最多重试 3 次
        for attempt in range(3):
            try:
                rs = _bs.query_history_k_data_plus(
                    _prefix(code), fields,
                    start_date=start, end_date=end,
                    frequency='d', adjustflag='2'
                )
                if rs.error_code != '0':
                    raise Exception(rs.error_msg)
                rows = []
                while rs.next():
                    rows.append(rs.get_row_data())

                if rows:
                    new_df = _parse_rows(rows)
                    if existing is not None:
                        df = _pd.concat([existing, new_df], ignore_index=True)
                        df = df.drop_duplicates('date').sort_values('date').reset_index(drop=True)
                    else:
                        df = new_df
                else:
                    # 周末/节假日无新数据
                    df = existing

                if df is None or len(df) < 30:
                    fail += 1
                    break

                df['change_pct'] = df['close'].pct_change() * 100
                _save(code, df)
                results[code] = df
                ok += 1
                break

            except Exception as e:
                if attempt < 2:
                    _time.sleep(1)
                    _bs.logout()
                    _bs.login()
                else:
                    fail += 1

    _bs.logout()
    return ok, fail, results


# ─── 任务管理 ─────────────────────────────────────────────────────────────────

tasks: dict = {}


def run_task(task_id: str, codes: list, names: dict, conditions: list, period: str):
    task = tasks[task_id]
    task.update(status='running', total=len(codes), processed=0,
                results=[], fetch_ok=0, fetch_fail=0)
    log.info(f'Task {task_id}: {len(codes)} stocks, period={period}, conds={conditions}')

    # ── 阶段1a：缓存检查（三档分流）─────────────────────────────────────────────
    # fresh_mem   → 内存命中且数据新鲜，直接用
    # fresh_disk  → 磁盘有文件且数据新鲜，load_and_eval 懒加载
    # need_update → 内存/磁盘有旧数据，worker 会做增量更新（只拉取缺失日期）
    # need_full   → 无任何缓存，worker 全量下载 3 年历史
    cache_map: dict[str, pd.DataFrame] = {}
    need_download = []   # 包含 need_update + need_full，worker 内部自动区分
    fresh_mem = fresh_disk = stale = no_cache = 0

    for code in codes:
        p = _cache_path(code, 'daily_raw')
        if p.exists():
            # ★ 统一用 mtime 判断是否需要更新
            # mtime 由 worker 在下载/增量补全后写入，哪怕节假日无新数据也会刷新
            # 这样能避免"数据日期陈旧但已经处理过"的股票被反复触发下载
            mtime    = p.stat().st_mtime
            age_days = (datetime.today().timestamp() - mtime) / 86400
            if age_days <= 4:
                # 文件是近期处理过的，直接复用
                if _mem.get(f'{code}_daily_raw') is not None:
                    fresh_mem += 1   # 内存有，最快
                else:
                    fresh_disk += 1  # 磁盘有，懒加载
            else:
                need_download.append(code)   # 文件较旧，触发增量下载
                stale += 1
        else:
            need_download.append(code)       # 无缓存，全量下载
            no_cache += 1

    log.info(f'  fresh_mem={fresh_mem}, fresh_disk={fresh_disk}, '
             f'stale(update)={stale}, no_cache(full)={no_cache}')

    if need_download:
        # ── 并行下载：小批次 + 多 worker，进度实时滚动
        # NUM_WORKERS 由启动时根据平台自动设置（Linux云端=2，本地=8）
        # 可通过环境变量 NUM_WORKERS 覆盖
        NUM_WORKERS = _NUM_WORKERS
        BATCH_SIZE  = 20
        batches     = [need_download[i:i + BATCH_SIZE]
                       for i in range(0, len(need_download), BATCH_SIZE)]
        batch_args  = [(b, str(CACHE_DIR)) for b in batches]

        log.info(f'  {len(need_download)} stocks → {len(batches)} batches × {BATCH_SIZE}, '
                 f'{NUM_WORKERS} workers')

        try:
            with ProcessPoolExecutor(max_workers=NUM_WORKERS,
                                     mp_context=_MP_CTX) as exe:
                futures_map = {exe.submit(_download_batch, a): a for a in batch_args}
                for fut in as_completed(futures_map):
                    if task.get('cancelled'):
                        for f in futures_map:
                            f.cancel()
                        break
                    try:
                        ok, fail, batch_results = fut.result()
                        task['fetch_ok']   += ok
                        task['fetch_fail'] += fail
                        task['processed']  += ok + fail
                        cache_map.update(batch_results)
                        log.info(f'  batch done: ok={ok} fail={fail} '
                                 f'total_processed={task["processed"]}/{len(need_download)}')
                    except Exception as e:
                        log.warning(f'  batch error: {e}')
                        # 统计这批全部失败
                        n = len(futures_map[fut][0])
                        task['fetch_fail'] += n
                        task['processed']  += n
        except Exception as e:
            # multiprocessing 不可用时降级为串行
            log.warning(f'ProcessPoolExecutor failed ({e}), falling back to serial')
            for code in need_download:
                if task.get('cancelled'):
                    break
                df = _fetch_daily_raw(code)
                if df is not None:
                    _save_cache(code, 'daily_raw', df)
                    cache_map[code] = df
                    task['fetch_ok'] += 1
                else:
                    task['fetch_fail'] += 1
                task['processed'] += 1

    # ── 阶段2：加载 + 评估 合并流水线（as_completed，结果即时出现）─────────────
    # 对有缓存的股票：线程内懒加载 pickle + 立即评估，无需提前全量加载
    # 对已下载的股票：直接从 cache_map 取 DataFrame + 立即评估
    need_download_set = set(need_download)

    def load_and_eval(code):
        # 1. 始终先加载原始日线（内存 → cache_map → 磁盘）
        #    原因：无论筛选周期是日/周/月，都需要用日线的涨跌幅展示在结果列表
        #    以保持与 K 线图 tooltip（日K）一致
        raw = _mem.get(f'{code}_daily_raw')
        if raw is None:
            raw = cache_map.get(code)
            if raw is not None:
                _mem_set(f'{code}_daily_raw', raw)   # 回写 _mem，下次直接命中
            else:
                raw = _load_cache(code, 'daily_raw')
        if raw is None or len(raw) < 30:
            return code, False, {}

        # 2. 从日线取当日涨跌幅（始终使用日K 口径，与 K 线图保持一致）
        daily_chg = None
        if 'change_pct' in raw.columns:
            v = raw['change_pct'].iloc[-1]
            if not pd.isna(v):
                daily_chg = round(float(v), 2)

        # 3. 确定评估用的 df（利用 _mem 缓存避免重复 resample）
        if period == 'daily':
            df = raw.tail(365).reset_index(drop=True)
        elif period == 'weekly':
            df = _mem.get(f'{code}_weekly')
            if df is None or len(df) < 30:
                df = _resample_weekly(raw)
                _mem_set(f'{code}_weekly', df)
        elif period == 'monthly':
            df = _mem.get(f'{code}_monthly')
            if df is None or len(df) < 30:
                df = _resample_monthly(raw)
                _mem_set(f'{code}_monthly', df)
        else:
            df = raw

        if len(df) < 30:
            return code, False, {}
        matched, inds = evaluate(df, conditions)

        # 4. 用日线涨跌幅覆盖周期涨跌幅，消除筛选列表与 K 线图 tooltip 的数值差异
        if matched and daily_chg is not None:
            inds['change_pct'] = daily_chg
        return code, matched, inds

    with ThreadPoolExecutor(max_workers=16) as exe:
        futures = {exe.submit(load_and_eval, code): code for code in codes}
        for future in as_completed(futures):
            if task.get('cancelled'):
                break
            code = futures[future]
            try:
                _, matched, inds = future.result()
                if matched:
                    name = names.get(code, code)
                    log.info(f'  HIT: {code} {name}')
                    task['results'].append({'code': code, 'name': name, **inds})
            except Exception as e:
                log.warning(f'  evaluate error {code}: {e}')
            if code not in need_download_set:
                task['processed'] += 1

    log.info(f'Task {task_id} done: {len(task["results"])} matched, '
             f'fetch_ok={task["fetch_ok"]}, fail={task["fetch_fail"]}')
    task['status'] = 'done'

# ─── Flask 路由 ───────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/screen', methods=['POST'])
def start_screen():
    body       = request.get_json()
    pool       = body.get('pool', 'hs300')
    conditions = body.get('conditions', [])
    period     = body.get('period', 'weekly')

    if not conditions:
        return jsonify(error='请至少选择一个选股条件'), 400

    codes, names = get_stock_pool(pool)
    if not codes:
        return jsonify(error='获取股票列表失败，请检查网络'), 500

    # 清理旧缓存（非阻塞）
    threading.Thread(target=clean_old_cache, daemon=True).start()

    task_id = f"{int(time.time()*1000)}"
    tasks[task_id] = {}

    t = threading.Thread(target=run_task,
                         args=(task_id, codes, names, conditions, period),
                         daemon=True)
    t.start()

    return jsonify(task_id=task_id, total=len(codes))


@app.route('/api/progress/<task_id>')
def progress(task_id):
    def generate():
        while True:
            task = tasks.get(task_id)
            if not task:
                yield f"data: {json.dumps({'error': 'not found'})}\n\n"
                return

            total     = task.get('total', 0)
            processed = task.get('processed', 0)
            payload   = {
                'status':       task.get('status', 'starting'),
                'total':        total,
                'processed':    processed,
                'matched':      len(task.get('results', [])),
                'fetch_ok':     task.get('fetch_ok', 0),
                'fetch_fail':   task.get('fetch_fail', 0),
                'pct':          round(processed / max(total, 1) * 100, 1),
            }
            if task.get('status') == 'done':
                payload['results'] = task.get('results', [])
                yield f"data: {json.dumps(payload)}\n\n"
                return

            yield f"data: {json.dumps(payload)}\n\n"
            time.sleep(0.8)

    return Response(stream_with_context(generate()),
                    mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


@app.route('/api/cancel/<task_id>', methods=['POST'])
def cancel(task_id):
    if task_id in tasks:
        tasks[task_id]['cancelled'] = True
    return jsonify(ok=True)


@app.route('/api/cache_status')
def cache_status():
    all_files = list(CACHE_DIR.glob('*.pkl'))
    today_files = [f for f in all_files if f.stem.endswith(TODAY)]
    return jsonify(today=len(today_files), total=len(all_files),
                   size_mb=round(sum(f.stat().st_size for f in all_files) / 1e6, 1))


@app.route('/api/kline/<code>/<period>')
def kline(code: str, period: str):
    """返回 K 线图所需的全量数据（最近 N 根）"""
    if period not in ('daily', 'weekly', 'monthly'):
        return jsonify(error='invalid period'), 400

    df = fetch_hist(code, period)
    if df is None or len(df) < 5:
        return jsonify(error='数据获取失败'), 500

    df = df.copy()
    df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')

    c  = df['close'].astype(float)
    h  = df['high'].astype(float)
    lo = df['low'].astype(float)
    o  = df['open'].astype(float)
    v  = df['volume'].astype(float)

    dif, dea, macd_bar = calc_macd(c)
    k_val, d_val, j_val = calc_kdj(h, lo, c)
    ma5  = c.rolling(5).mean()
    ma10 = c.rolling(10).mean()
    ma20 = c.rolling(20).mean()
    ma60 = c.rolling(60, min_periods=30).mean()

    # 涨跌幅 = (今日收盘 - 昨日收盘) / 昨日收盘 × 100
    chg_pct = c.pct_change() * 100

    def to_list(s):
        return [round(x, 3) if pd.notna(x) else None for x in s]

    def to_list2(s):   # 涨跌幅保留两位小数
        return [round(x, 2) if pd.notna(x) else None for x in s]

    # 只返回最近 500 根，避免数据量太大
    n = 500
    return jsonify(
        dates   = df['date'].tolist()[-n:],
        ohlcv   = list(zip(
            to_list(o)[-n:], to_list(c)[-n:],
            to_list(lo)[-n:], to_list(h)[-n:]
        )),
        volume  = to_list(v)[-n:],
        close   = to_list(c)[-n:],
        chg_pct = to_list2(chg_pct)[-n:],
        ma5     = to_list(ma5)[-n:],
        ma10    = to_list(ma10)[-n:],
        ma20    = to_list(ma20)[-n:],
        ma60    = to_list(ma60)[-n:],
        dif     = to_list(dif)[-n:],
        dea     = to_list(dea)[-n:],
        macd    = to_list(macd_bar)[-n:],
        k       = to_list(k_val)[-n:],
        d       = to_list(d_val)[-n:],
        j       = to_list(j_val)[-n:],
    )


import re as _re, requests as _requests

_SINA_HEADERS = {
    'Referer': 'https://finance.sina.com.cn',
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
}

# ─── 股票搜索数据库（内存缓存）────────────────────────────────────────────────
_stock_db: dict[str, str] = {}        # code -> name
_stock_pinyin: dict[str, str] = {}    # code -> 拼音缩写（如 GFZQ）

def _name_to_abbr(name: str) -> str:
    """汉字名称 → 拼音首字母缩写，如 '广发证券' → 'GFZQ'"""
    try:
        from pypinyin import lazy_pinyin
        return ''.join(p[0].upper() for p in lazy_pinyin(name) if p)
    except Exception:
        return ''

def _ensure_stock_db():
    if _stock_db:
        return
    for sym in ['000300', '000905', '000852', '399102', '000688']:
        nd = _cons(sym)
        _stock_db.update(nd)
        for code, name in nd.items():
            _stock_pinyin[code] = _name_to_abbr(name)


@app.route('/api/pool_codes/<pool>')
def pool_codes(pool: str):
    """返回指定股票池的代码+名称列表"""
    codes, names = get_stock_pool(pool)
    return jsonify([{'code': c, 'name': names.get(c, c)} for c in codes])


@app.route('/api/search')
def search_stocks():
    """按代码前缀或名称子串搜索股票（最多20条）"""
    q = request.args.get('q', '').strip()
    if len(q) < 1:
        return jsonify([])
    _ensure_stock_db()
    results = []
    qu = q.upper()
    ql = q.lower()
    for code, name in _stock_db.items():
        abbr = _stock_pinyin.get(code, '')
        if code.startswith(q) or ql in name.lower() or abbr.startswith(qu) or abbr == qu:
            results.append({'code': code, 'name': name})
        if len(results) >= 20:
            break
    return jsonify(results)


@app.route('/api/market_snapshot', methods=['POST'])
def market_snapshot():
    """批量获取新浪实时行情（最多500只）"""
    codes = request.get_json(force=True).get('codes', [])[:500]
    if not codes:
        return jsonify([])
    symbols = [('sh' if c.startswith(('60','68','90')) else 'sz') + c for c in codes]
    results = []
    for i in range(0, len(symbols), 150):
        batch = symbols[i:i+150]
        try:
            r = _requests.get(
                f'https://hq.sinajs.cn/list={",".join(batch)}',
                headers=_SINA_HEADERS, timeout=8
            )
            r.encoding = 'gbk'
            for line in r.text.strip().split('\n'):
                m = _re.match(r'var hq_str_(\w+)="([^"]*)"', line)
                if not m:
                    continue
                sym, data = m.group(1), m.group(2)
                fields = data.split(',')
                if len(fields) < 10 or not fields[0]:
                    continue
                yc = float(fields[2]) if fields[2] else 0
                pr = float(fields[3]) if fields[3] else 0
                chg_pct = round((pr - yc) / yc * 100, 2) if yc else 0
                results.append({
                    'code':       sym[2:],
                    'name':       fields[0],
                    'price':      fields[3],
                    'change_pct': chg_pct,
                    'open':       fields[1],
                    'high':       fields[4],
                    'low':        fields[5],
                    'volume':     fields[8],
                    'amount':     fields[9],
                })
        except Exception as e:
            log.warning(f'market_snapshot batch {i}: {e}')
    return jsonify(results)


@app.route('/api/realtime/<code>')
def realtime_quote(code: str):
    """实时五档盘口（新浪行情接口，纯文本无需JS）"""
    try:
        prefix = 'sh' if code.startswith(('60','68','90')) else 'sz'
        symbol = f'{prefix}{code}'
        r = _requests.get(
            f'https://hq.sinajs.cn/list={symbol}',
            headers=_SINA_HEADERS, timeout=5
        )
        r.encoding = 'gbk'
        m = _re.search(r'"([^"]+)"', r.text)
        if not m or not m.group(1).strip(','):
            return jsonify(error='暂无数据（非交易时间或代码错误）'), 404
        fields = m.group(1).split(',')
        if len(fields) < 32:
            return jsonify(error=f'数据格式异常 ({len(fields)} 字段)'), 500

        data = {
            'name':    fields[0],
            'open':    fields[1],
            'yclose':  fields[2],
            'price':   fields[3],
            'high':    fields[4],
            'low':     fields[5],
            'volume':  fields[8],   # 手（股/100）
            'amount':  fields[9],   # 元
            'date':    fields[30],
            'time':    fields[31],
            # 五档买盘 buy1..buy5 (vol, price)
            'b1p': fields[11], 'b1v': fields[10],
            'b2p': fields[13], 'b2v': fields[12],
            'b3p': fields[15], 'b3v': fields[14],
            'b4p': fields[17], 'b4v': fields[16],
            'b5p': fields[19], 'b5v': fields[18],
            # 五档卖盘 sell1..sell5 (vol, price)
            'a1p': fields[21], 'a1v': fields[20],
            'a2p': fields[23], 'a2v': fields[22],
            'a3p': fields[25], 'a3v': fields[24],
            'a4p': fields[27], 'a4v': fields[26],
            'a5p': fields[29], 'a5v': fields[28],
        }
        return jsonify(data)
    except Exception as e:
        log.warning(f'realtime {code}: {e}')
        return jsonify(error=str(e)), 500


if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 8080))
    print("=" * 50)
    print(f"  A股选股工具已启动  port={port}")
    print(f"  http://127.0.0.1:{port}")
    print("=" * 50)
    app.run(host='0.0.0.0', debug=False, port=port, threaded=True)
