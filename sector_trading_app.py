"""
섹터 상관관계 자동 거래 분석기
반도체 / 방산 / 원유 / 금 — 4개 섹터 상관관계 기반 거래 신호
"""

import streamlit as st
import pandas as pd
import numpy as np
import FinanceDataReader as fdr
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ────────────────────────────────────────────
# 설정
# ────────────────────────────────────────────
SECTORS = {
    "반도체": {"color": "#185FA5", "emoji": "💾"},
    "방산":   {"color": "#534AB7", "emoji": "🛡️"},
    "원유":   {"color": "#D85A30", "emoji": "🛢️"},
    "금":     {"color": "#BA7517", "emoji": "🥇"},
}

TICKERS = {
    "반도체": {"domestic": "005930", "global": "SOXX"},  # 삼성전자, SOXX
    "방산":   {"domestic": "012450", "global": "ITA"},   # 한화에어로, ITA
    "원유":   {"domestic": None,     "global": "CL=F"},  # WTI 원유 선물
    "금":     {"domestic": None,     "global": "GC=F"},  # 금 선물
}

# ────────────────────────────────────────────
# 데이터 수집
# ────────────────────────────────────────────
@st.cache_data(ttl=900)  # 15분 캐시
def get_market_data(days: int = 90) -> pd.DataFrame:
    end   = datetime.now()
    start = end - timedelta(days=days)
    s, e  = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    frames = {}

    # 국내 (FinanceDataReader)
    for sector, t in TICKERS.items():
        if t["domestic"]:
            try:
                frames[sector] = fdr.DataReader(t["domestic"], s, e)["Close"]
            except Exception:
                pass

    # 해외 (yfinance)
    global_tickers = [t["global"] for t in TICKERS.values() if t["global"]]
    try:
        raw = yf.download(global_tickers, start=s, end=e, progress=False)["Close"]
        if isinstance(raw, pd.Series):
            raw = raw.to_frame()
        for sector, t in TICKERS.items():
            gtick = t["global"]
            if gtick and gtick in raw.columns and sector not in frames:
                frames[sector] = raw[gtick]
    except Exception:
        pass

    df = pd.DataFrame(frames)
    df = df.ffill().dropna()
    return df


# ────────────────────────────────────────────
# 분석 엔진
# ────────────────────────────────────────────
def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    return df.pct_change().dropna()


def compute_correlation(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    recent = returns.tail(window)
    return recent.corr()


def compute_rolling_correlation(returns: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """모든 섹터 쌍의 롤링 상관계수"""
    pairs = {}
    cols = returns.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            pairs[f"{a}↔{b}"] = returns[a].rolling(window).corr(returns[b])
    return pd.DataFrame(pairs).dropna()


def generate_signals(df: pd.DataFrame, corr: pd.DataFrame,
                     threshold_pct: float, corr_threshold: float) -> dict:
    """
    핵심 로직:
    1. 최근 N일 대비 섹터 변동률 계산
    2. 변동률이 threshold 초과한 섹터 감지
    3. 상관계수가 corr_threshold 이하인 반대 방향 섹터에 신호 생성
    """
    recent_chg = (df.iloc[-1] / df.iloc[-5] - 1) * 100  # 최근 5일 변동률
    signals = {}

    for sector in df.columns:
        chg = recent_chg[sector]
        direction = None
        strength = abs(chg)

        if chg > threshold_pct:
            direction = "UP"
        elif chg < -threshold_pct:
            direction = "DOWN"

        triggered_by = []
        action = "관망"
        reason = f"변동 {chg:+.1f}% — 임계값 미달"

        if direction:
            # 음의 상관 섹터 찾기
            for other in df.columns:
                if other == sector:
                    continue
                c = corr.loc[sector, other]
                if c < -corr_threshold:
                    triggered_by.append((other, c))

            if triggered_by:
                if direction == "UP":
                    action = "매도 신호"
                    reason = f"{sector} {chg:+.1f}% 강세 → 음상관 섹터 역방향"
                else:
                    action = "매수 신호"
                    reason = f"{sector} {chg:+.1f}% 약세 → 음상관 반등 기대"

        signals[sector] = {
            "change": chg,
            "action": action,
            "reason": reason,
            "strength": min(strength / 5, 1.0),  # 0~1 정규화
            "triggered_by": triggered_by,
        }

    return signals


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_zscore(series: pd.Series, window: int = 20) -> pd.Series:
    m = series.rolling(window).mean()
    s = series.rolling(window).std()
    return (series - m) / s.replace(0, np.nan)


# ────────────────────────────────────────────
# 차트 함수
# ────────────────────────────────────────────
def plot_normalized(df: pd.DataFrame) -> go.Figure:
    norm = df / df.iloc[0] * 100
    fig  = go.Figure()
    for col in norm.columns:
        clr = SECTORS[col]["color"]
        fig.add_trace(go.Scatter(
            x=norm.index, y=norm[col], name=col,
            line=dict(color=clr, width=2),
            hovertemplate=f"<b>{col}</b><br>%{{x|%Y-%m-%d}}<br>기준대비: %{{y:.1f}}<extra></extra>"
        ))
    fig.update_layout(
        title="섹터별 상대 수익률 (기준=100)",
        height=360, margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", y=-0.15),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    )
    return fig


def plot_correlation_heatmap(corr: pd.DataFrame) -> go.Figure:
    labels = corr.columns.tolist()
    z      = corr.values

    text = [[f"{v:.2f}" for v in row] for row in z]
    colorscale = [
        [0.0, "#D85A30"], [0.35, "#F0997B"], [0.5, "#f5f5f5"],
        [0.65, "#9FE1CB"], [1.0, "#1D9E75"]
    ]
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, text=text,
        texttemplate="%{text}", textfont=dict(size=14, color="white"),
        colorscale=colorscale, zmin=-1, zmax=1,
        showscale=True,
        colorbar=dict(title="상관계수", len=0.8)
    ))
    fig.update_layout(
        title="섹터 간 상관계수 매트릭스",
        height=380, margin=dict(l=0, r=0, t=40, b=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def plot_rolling_corr(rolling: pd.DataFrame, top_n: int = 3) -> go.Figure:
    # 변동성 큰 상위 N쌍만 표시
    top_pairs = rolling.std().nlargest(top_n).index.tolist()
    colors    = ["#185FA5", "#D85A30", "#1D9E75", "#BA7517"]
    fig = go.Figure()
    for i, pair in enumerate(top_pairs):
        fig.add_trace(go.Scatter(
            x=rolling.index, y=rolling[pair].round(2),
            name=pair, line=dict(color=colors[i % len(colors)], width=1.8),
        ))
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title="롤링 상관계수 추이 (20일 이동)",
        height=320, margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", y=-0.2),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[-1.1, 1.1], showgrid=True, gridcolor="rgba(128,128,128,0.15)"),
        xaxis=dict(showgrid=False)
    )
    return fig


def plot_rsi_zscore(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, cols=2, subplot_titles=list(df.columns))
    pos = [(1,1),(1,2),(2,1),(2,2)]
    for idx, col in enumerate(df.columns):
        r, c   = pos[idx]
        rsi    = compute_rsi(df[col]).dropna()
        clr    = SECTORS[col]["color"]
        fig.add_trace(go.Scatter(x=rsi.index, y=rsi.round(1), name=col,
                                 line=dict(color=clr, width=2), showlegend=False), row=r, col=c)
        fig.add_hline(y=70, line_dash="dot", line_color="red",   opacity=0.5, row=r, col=c)
        fig.add_hline(y=30, line_dash="dot", line_color="green", opacity=0.5, row=r, col=c)
    fig.update_layout(
        title="섹터별 RSI (14일)", height=420,
        margin=dict(l=0, r=0, t=50, b=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig


# ────────────────────────────────────────────
# UI
# ────────────────────────────────────────────
def signal_color(action: str) -> str:
    if "매수" in action: return "normal"
    if "매도" in action: return "inverse"
    return "off"


def main():
    st.set_page_config(page_title="섹터 상관관계 트레이더", layout="wide", page_icon="📊")

    st.title("📊 섹터 상관관계 자동 거래 분석기")
    st.caption("반도체 · 방산 · 원유 · 금 — 4개 섹터의 상관관계를 실시간 분석하여 거래 신호를 생성합니다.")

    # ── 사이드바 설정
    with st.sidebar:
        st.header("⚙️ 전략 파라미터")
        days         = st.slider("분석 기간 (일)",         30, 180, 90)
        corr_window  = st.slider("상관계수 계산 기간 (일)", 10, 60,  30)
        signal_pct   = st.slider("신호 임계값 (%)",        0.5, 5.0, 2.0, step=0.5)
        corr_thresh  = st.slider("최소 음상관 계수",       0.3, 0.9, 0.5, step=0.1)
        st.divider()
        st.caption("신호 임계값: 최근 5일 대비 이 % 이상 움직인 섹터에서 반대 신호 생성")
        st.caption("최소 음상관 계수: 이 값보다 강한 음의 상관이 있어야 신호 발동")
        run = st.button("🚀 분석 실행", type="primary", use_container_width=True)

    if not run:
        st.info("👈 사이드바에서 파라미터를 설정하고 **분석 실행** 버튼을 눌러주세요.")
        return

    with st.spinner("📡 시장 데이터 수집 중..."):
        try:
            df = get_market_data(days)
        except Exception as e:
            st.error(f"데이터 수집 실패: {e}")
            return

    if df.empty or len(df) < 10:
        st.error("데이터가 충분하지 않습니다. 기간을 늘려보세요.")
        return

    returns     = compute_returns(df)
    corr        = compute_correlation(returns, corr_window)
    rolling_c   = compute_rolling_correlation(returns, 20)
    signals     = generate_signals(df, corr, signal_pct, corr_thresh)

    # ── 탭 구성
    tab1, tab2, tab3, tab4 = st.tabs(["🎯 거래 신호", "📈 섹터 현황", "🔗 상관관계 분석", "📐 기술 지표"])

    # ── Tab 1: 거래 신호
    with tab1:
        st.subheader("현재 거래 신호")
        cols = st.columns(4)
        for i, (sector, sig) in enumerate(signals.items()):
            icon  = SECTORS[sector]["emoji"]
            chg   = sig["change"]
            act   = sig["action"]
            delta = f"{chg:+.2f}%"
            cols[i].metric(
                label=f"{icon} {sector}",
                value=act,
                delta=delta,
                delta_color=signal_color(act)
            )

        st.divider()
        st.subheader("신호 상세")
        for sector, sig in signals.items():
            icon = SECTORS[sector]["emoji"]
            act  = sig["action"]
            clr  = "#1D9E75" if "매수" in act else ("#D85A30" if "매도" in act else "#888")
            with st.container():
                c1, c2, c3, c4 = st.columns([1.5, 1, 1, 4])
                c1.markdown(f"**{icon} {sector}**")
                c2.markdown(f"<span style='color:{clr};font-weight:600'>{act}</span>", unsafe_allow_html=True)
                c3.markdown(f"`{sig['change']:+.2f}%`")
                c4.caption(sig["reason"])
                if sig["triggered_by"]:
                    pairs_str = ", ".join([f"{o} (r={c:.2f})" for o, c in sig["triggered_by"]])
                    st.caption(f"  └ 연관 섹터: {pairs_str}")

        st.divider()
        st.subheader("신호 생성 로직")
        st.markdown("""
| 단계 | 내용 |
|------|------|
| ① 변동 감지 | 최근 5일 대비 각 섹터 수익률 계산 |
| ② 임계값 초과 | 설정된 % 이상 움직인 섹터 탐지 |
| ③ 상관관계 조회 | 상관계수 매트릭스에서 음상관 섹터 검색 |
| ④ 신호 발생 | 음상관 섹터에 반대 방향 매수/매도 신호 생성 |
| ⑤ 리스크 체크 | RSI 과매수/과매도 구간 필터 적용 (추가 가능) |
        """)

    # ── Tab 2: 섹터 현황
    with tab2:
        c1, c2, c3, c4 = st.columns(4)
        for col, (sector, _) in zip([c1,c2,c3,c4], SECTORS.items()):
            if sector in df.columns:
                latest = df[sector].iloc[-1]
                chg    = (df[sector].iloc[-1] / df[sector].iloc[-2] - 1) * 100
                col.metric(f"{SECTORS[sector]['emoji']} {sector}", f"{latest:,.1f}",
                           delta=f"{chg:+.2f}% (1일)")

        st.plotly_chart(plot_normalized(df), use_container_width=True)

        st.subheader("최근 20일 수익률")
        recent_ret = (df.tail(20) / df.tail(20).iloc[0] - 1) * 100
        st.dataframe(
            recent_ret.tail(5).round(2).style.background_gradient(cmap="RdYlGn", axis=None),
            use_container_width=True
        )

    # ── Tab 3: 상관관계 분석
    with tab3:
        st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)
        st.plotly_chart(plot_rolling_corr(rolling_c), use_container_width=True)

        st.subheader("핵심 상관관계 해석")
        pairs_info = []
        sectors_list = list(df.columns)
        for i in range(len(sectors_list)):
            for j in range(i+1, len(sectors_list)):
                a, b = sectors_list[i], sectors_list[j]
                c    = corr.loc[a, b]
                rel  = "강한 음" if c < -0.6 else ("약한 음" if c < 0 else ("약한 양" if c < 0.6 else "강한 양"))
                pairs_info.append({"섹터 A": a, "섹터 B": b, "상관계수": round(c, 3), "관계": rel})
        st.dataframe(pd.DataFrame(pairs_info).sort_values("상관계수"), use_container_width=True)

    # ── Tab 4: 기술 지표
    with tab4:
        st.plotly_chart(plot_rsi_zscore(df), use_container_width=True)

        st.subheader("Z-Score (가격 평균 이탈도)")
        zdf = pd.DataFrame({col: compute_zscore(df[col]).round(2) for col in df.columns}).tail(20)
        st.dataframe(
            zdf.style.background_gradient(cmap="RdYlGn", axis=None, vmin=-2, vmax=2),
            use_container_width=True
        )
        st.caption("Z-Score > +2: 과매수 구간 / Z-Score < -2: 과매도 구간")

    st.divider()
    st.caption(f"마지막 업데이트: {datetime.now().strftime('%Y-%m-%d %H:%M')} | 데이터: FinanceDataReader + yfinance | 본 앱은 투자 참고용이며 투자 권유가 아닙니다.")


if __name__ == "__main__":
    main()
