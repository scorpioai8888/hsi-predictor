import streamlit as st
import yfinance as yf
import akshare as ak
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# 頁面設定
# ---------------------------------------------------------
st.set_page_config(
    page_title="恒生指數 AI 分析與預測系統",
    page_icon="📈",
    layout="wide"
)

st.title("📈 恒生指數 (HSI) 多維度分析與 AI 預測系統")
st.caption("整合：港股技術指標 • 宏觀匯率/債息 • 港股通北水 • 中國製造業 PMI • XGBoost 預測與回測")

# ---------------------------------------------------------
# 側邊欄設定
# ---------------------------------------------------------
st.sidebar.header("⚙️ 參數設定")
lookback_years = st.sidebar.slider("歷史數據年期 (Years)", 2, 5, 3)
predict_horizon = st.sidebar.selectbox("預測未來交易日數 (Horizon)", [1, 3, 5, 10], index=2)
fee_pct = st.sidebar.number_input("單邊交易手續費 (%)", min_value=0.0, max_value=1.0, value=0.10, step=0.05)

# ---------------------------------------------------------
# 數據抓取與快取
# ---------------------------------------------------------
@st.cache_data(ttl=3600)
def load_market_data(years: int):
    period_str = f"{years}y"
    tickers = {
        "HSI": "^HSI",
        "DXY": "DX-Y.NYB",
        "US10Y": "^TNX",
        "CNH": "CNH=X"
    }
    
    # 抓取恒指 OHLCV
    hsi = yf.download(tickers["HSI"], period=period_str, progress=False)
    if isinstance(hsi.columns, pd.MultiIndex):
        hsi.columns = hsi.columns.get_level_values(0)
    hsi = hsi[["Open", "High", "Low", "Close", "Volume"]].copy()
    hsi.index = pd.to_datetime(hsi.index).tz_localize(None)
    
    # 抓取其他宏觀指標
    df = hsi.copy()
    for name, ticker in tickers.items():
        if name == "HSI":
            continue
        try:
            tmp = yf.download(ticker, period=period_str, progress=False)
            if isinstance(tmp.columns, pd.MultiIndex):
                tmp.columns = tmp.columns.get_level_values(0)
            tmp.index = pd.to_datetime(tmp.index).tz_localize(None)
            df[name] = tmp["Close"].reindex(df.index).ffill()
        except Exception:
            df[name] = np.nan

    # 抓取港股通（南向資金 / 北水）歷史數據
    try:
        sb = ak.stock_hsgt_hist_em(symbol="南向资金")
        sb = sb.rename(columns={"日期": "Date", "当日成交净买额": "Southbound_Net"})
        sb["Date"] = pd.to_datetime(sb["Date"])
        sb = sb.set_index("Date")[["Southbound_Net"]]
        sb["Southbound_Net"] = pd.to_numeric(sb["Southbound_Net"], errors="coerce")
        df["Southbound_Net"] = sb["Southbound_Net"].reindex(df.index).fillna(0.0)
    except Exception:
        df["Southbound_Net"] = 0.0

    # 抓取中國官方製造業 PMI
    try:
        pmi = ak.macro_china_pmi_yearly()
        if "日期" in pmi.columns and "今值" in pmi.columns:
            pmi["Date"] = pd.to_datetime(pmi["日期"])
            pmi["CN_PMI"] = pd.to_numeric(pmi["今值"], errors="coerce")
            pmi = pmi.dropna(subset=["Date", "CN_PMI"]).sort_values("Date").set_index("Date")[["CN_PMI"]]
            df["CN_PMI"] = pmi["CN_PMI"].reindex(df.index, method="ffill").ffill().bfill()
        else:
            df["CN_PMI"] = 50.0
    except Exception:
        df["CN_PMI"] = 50.0

    return df.dropna(subset=["Close"])

# ---------------------------------------------------------
# 計算技術指標與特徵工程
# ---------------------------------------------------------
def add_features(df: pd.DataFrame, horizon: int):
    data = df.copy()
    
    # 均線與偏離率
    data["SMA_20"] = data["Close"].rolling(20).mean()
    data["SMA_60"] = data["Close"].rolling(60).mean()
    data["Dist_SMA20"] = (data["Close"] / data["SMA_20"]) - 1
    
    # RSI (14)
    delta = data["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    data["RSI_14"] = 100 - (100 / (1 + rs))
    
    # MACD
    ema12 = data["Close"].ewm(span=12, adjust=False).mean()
    ema26 = data["Close"].ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()
    data["MACD_Hist"] = data["MACD"] - data["MACD_Signal"]
    
    # 動能與波幅
    data["Ret_1d"] = data["Close"].pct_change(1)
    data["Ret_5d"] = data["Close"].pct_change(5)
    data["Vol_20d"] = data["Ret_1d"].rolling(20).std() * np.sqrt(252)
    
    # 宏觀變化
    data["DXY_Chg5d"] = data["DXY"].pct_change(5)
    data["US10Y_Chg5d"] = data["US10Y"].diff(5)
    data["CNH_Chg5d"] = data["CNH"].pct_change(5)
    
    # 北水累計
    data["SB_5d"] = data["Southbound_Net"].rolling(5).sum()
    data["SB_20d"] = data["Southbound_Net"].rolling(20).sum()
    
    # 目標變量：未來 horizon 日是否上升
    data["Future_Ret"] = data["Close"].shift(-horizon) / data["Close"] - 1
    data["Target"] = (data["Future_Ret"] > 0).astype(int)
    
    return data

# ---------------------------------------------------------
# 執行載入與計算
# ---------------------------------------------------------
with st.spinner("正在抓取恒指、北水、宏觀匯率及中國 PMI 數據..."):
    raw_df = load_market_data(lookback_years)
    feat_df = add_features(raw_df, predict_horizon)

latest = feat_df.iloc[-1]

# 頂部關鍵指標卡
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("恒生指數", f"{latest['Close']:,.0f}", f"{latest['Ret_1d']*100:+.2f}%")
c2.metric("單日北水淨流入", f"{latest['Southbound_Net']:+.2f} 億", f"5日: {latest['SB_5d']:+.1f} 億")
c3.metric("離岸人民幣 (USD/CNH)", f"{latest['CNH']:.4f}", f"5日: {latest['CNH_Chg5d']*100:+.2f}%")
c4.metric("美債10年孳息率", f"{latest['US10Y']:.2f}%", f"5日: {latest['US10Y_Chg5d']:+.2f}")
c5.metric("中國製造業 PMI", f"{latest['CN_PMI']:.1f}", "擴張" if latest["CN_PMI"] >= 50 else "收縮")

# ---------------------------------------------------------
# 分頁展示
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs(["📊 技術圖表與北水", "🌍 宏觀與經濟指標", "🤖 XGBoost AI 預測與回測"])

with tab1:
    st.subheader("恒生指數 K 線圖 & 北水每日淨流入")
    plot_df = feat_df.tail(180)
    
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.7, 0.3],
        subplot_titles=("恒生指數 (HSI) 與均線", "港股通南向資金 (北水) 每日淨流入 (億元)")
    )
    fig.add_trace(go.Candlestick(
        x=plot_df.index, open=plot_df["Open"], high=plot_df["High"],
        low=plot_df["Low"], close=plot_df["Close"], name="HSI"
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["SMA_20"], name="SMA 20", line=dict(color="orange", width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["SMA_60"], name="SMA 60", line=dict(color="blue", width=1.5)), row=1, col=1)
    
    colors = ["#00B050" if v >= 0 else "#FF4B4B" for v in plot_df["Southbound_Net"]]
    fig.add_trace(go.Bar(x=plot_df.index, y=plot_df["Southbound_Net"], name="北水淨流入", marker_color=colors), row=2, col=1)
    
    fig.update_layout(height=620, xaxis_rangeslider_visible=False, template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("宏觀匯率、美債息與中國製造業 PMI")
    m_df = feat_df.tail(365)
    col_a, col_b = st.columns(2)
    with col_a:
        fig_dxy = go.Figure()
        fig_dxy.add_trace(go.Scatter(x=m_df.index, y=m_df["CNH"], name="USD/CNH", line=dict(color="#1f77b4")))
        fig_dxy.update_layout(title="離岸人民幣匯率 (USD/CNH)", height=350, template="plotly_white")
        st.plotly_chart(fig_dxy, use_container_width=True)
    with col_b:
        fig_pmi = go.Figure()
        fig_pmi.add_trace(go.Scatter(x=m_df.index, y=m_df["CN_PMI"], name="CN PMI", line=dict(color="#2ca02c")))
        fig_pmi.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="榮枯線 50")
        fig_pmi.update_layout(title="中國官方製造業 PMI", height=350, template="plotly_white")
        st.plotly_chart(fig_pmi, use_container_width=True)

with tab3:
    st.subheader(f"XGBoost 預測未來 {predict_horizon} 個交易日趨勢與歷史回測")
    feature_cols = [
        "Dist_SMA20", "RSI_14", "MACD_Hist", "Ret_1d", "Ret_5d", "Vol_20d",
        "DXY_Chg5d", "US10Y_Chg5d", "CNH_Chg5d", "Southbound_Net", "SB_5d", "SB_20d", "CN_PMI"
    ]
    model_df = feat_df.dropna(subset=feature_cols + ["Target", "Future_Ret"]).copy()
    
    if len(model_df) < 120:
        st.warning("可用訓練數據不足，請於側邊欄增加歷史數據年期。")
    else:
        split_idx = int(len(model_df) * 0.75)
        train_df = model_df.iloc[:split_idx]
        test_df = model_df.iloc[split_idx:].copy()
        
        model = XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="logloss"
        )
        model.fit(train_df[feature_cols], train_df["Target"])
        
        # 樣本外預測
        preds = model.predict(test_df[feature_cols])
        acc = accuracy_score(test_df["Target"], preds)
        
        # 最新一日預測
        latest_X = feat_df[feature_cols].iloc[[-1]].fillna(0)
        latest_prob = model.predict_proba(latest_X)[0][1]
        signal_text = "看升 (Bullish) 📈" if latest_prob >= 0.5 else "看跌 (Bearish) 📉"
        
        k1, k2, k3 = st.columns(3)
        k1.metric(f"最新 {predict_horizon} 日預測訊號", signal_text)
        k2.metric("AI 上升機率預測", f"{latest_prob*100:.1f}%")
        k3.metric("測試集準確率 (Accuracy)", f"{acc*100:.1f}%")
        
        # 簡易回測 (扣手續費)
        test_df["Signal"] = preds
        test_df["Trade"] = test_df["Signal"].diff().abs().fillna(0)
        fee = fee_pct / 100.0
        test_df["Next_1d_Ret"] = test_df["Close"].pct_change().shift(-1).fillna(0)
        test_df["Strat_Ret"] = test_df["Signal"] * test_df["Next_1d_Ret"] - test_df["Trade"] * fee
        
        test_df["BH_Equity"] = (1 + test_df["Next_1d_Ret"]).cumprod()
        test_df["Strat_Equity"] = (1 + test_df["Strat_Ret"]).cumprod()
        
        # 最大回撤
        strat_peak = test_df["Strat_Equity"].cummax()
        max_dd = ((test_df["Strat_Equity"] / strat_peak) - 1).min()
        
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Scatter(x=test_df.index, y=test_df["BH_Equity"], name="買入持有 (Buy & Hold)", line=dict(color="gray", dash="dot")))
        fig_bt.add_trace(go.Scatter(x=test_df.index, y=test_df["Strat_Equity"], name="AI 策略淨值 (扣手續費)", line=dict(color="#FF4B4B", width=2)))
        fig_bt.update_layout(
            title=f"樣本外回測累計收益對比 (策略最大回撤: {max_dd*100:.2f}%)",
            height=400, template="plotly_white", yaxis_title="累計淨值 (初始=1.0)"
        )
        st.plotly_chart(fig_bt, use_container_width=True)
        
        # 特徵重要性
        imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
        fig_imp = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#1f77b4"))
        fig_imp.update_layout(title="XGBoost 特徵重要性 (Feature Importance)", height=400, template="plotly_white")
        st.plotly_chart(fig_imp, use_container_width=True)
