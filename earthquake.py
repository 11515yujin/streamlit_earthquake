import streamlit as st
import pandas as pd
import joblib
import folium
from streamlit_folium import st_folium
from folium.plugins import MarkerCluster
import plotly.express as px

# 1. 페이지 설정
st.set_page_config(page_title="NEO AI-Quake Monitor", layout="wide", initial_sidebar_state="expanded")

st.markdown("<h1 style='text-align: center; color: #FF4B4B; font-weight: bold;'>🌋 NEO AI-QUAKE MONITOR</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #7A7A7A; font-size: 18px;'>🗺️ 지도 위를 클릭하여 실시간 AI 지진 위험도를 진단하세요</p>", unsafe_allow_html=True)
st.markdown("---")

# 2. 에셋 로드 (모델, 스케일러, 압축된 데이터)
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('earthquake_kmeans_model.pkl')
        scaler = joblib.load('scaler.pkl')
        data = pd.read_csv('processed_earthquake_data.csv')
        return model, scaler, data
    except FileNotFoundError as e:
        st.error(f"⚠️ 파일 누락: {e.filename} 파일을 확인해 주세요.")
        return None, None, None

model, scaler, df = load_assets()

if df is not None:
    # 3. 세션 상태(Session State)를 활용해 클릭 좌표 기억하기
    if 'clicked_lat' not in st.session_state:
        st.session_state['clicked_lat'] = 37.0
    if 'clicked_lon' not in st.session_state:
        st.session_state['clicked_lon'] = 127.0

    # 4. 레이아웃 분할 (왼쪽: 분석 보고서 및 차트, 오른쪽: 인터랙티브 지도)
    left_col, right_col = st.columns([2, 3])

    with left_col:
        st.subheader("🎯 실시간 위치 진단 결과")
        
        # 현재 선택된 좌표 표시
        st.markdown(f"**📍 현재 선택된 좌표:** 위도 `{st.session_state['clicked_lat']:.4f}` | 경도 `{st.session_state['clicked_lon']:.4f}`")
        st.caption("👉 오른쪽 지도 위를 클릭하면 이 좌표가 자동으로 업데이트됩니다.")
        
        search_range = st.slider("🔍 AI 분석 탐색 반경 설정 (도)", min_value=1, max_value=10, value=5)
        
        lat_input = st.session_state['clicked_lat']
        lon_input = st.session_state['clicked_lon']
        
        near_df = df[
            (df['위도'] >= lat_input - search_range) & (df['위도'] <= lat_input + search_range) &
            (df['경도'] >= lon_input - search_range) & (df['경도'] <= lon_input + search_range)
        ]
        
        st.markdown("#### [ AI 분석 리포트 ]")
        if not near_df.empty:
            cluster_ratio = near_df['cluster'].value_counts(normalize=True)
            main_cluster = cluster_ratio.idxmax()
            
            # 위험 등급 분류 (0: 중간, 1: 위험높음, 2: 안전)
            if main_cluster == 1:
                st.error("### 🔴 위험 등급: 높음 (High Risk)\n\n이 주변 지역은 과거 에너지가 강력한 지진 활동 패턴을 보였습니다.")
            elif main_cluster == 0:
                st.warning("### 🟡 위험 등급: 중간 (Moderate Risk)\n\n중간 규모의 지진 활동 패턴이 감지되는 지역입니다.")
            else:
                st.success("### 🟢 위험 등급: 안전 (Low Risk)\n\n지진 활동 강도가 상대적으로 낮고 안정적인 패턴을 유지 중입니다.")
            
            st.info(f"ℹ️ 반경 내 인접 지진 기록: **{len(near_df)}건**")
        else:
            st.success("### 🟢 위험 등급: 안전 (Low Risk)\n\n선택하신 반경 내에 최근 주요 지진 기록이 존재하지 않습니다.")

        st.divider()
        
        st.subheader("📊 AI 군집별 데이터 비율")
        fig = px.pie(df, names='cluster', title="글로벌 지진 패턴 비율", hole=0.4,
                     template="plotly_dark", color_discrete_sequence=['orange', 'red', 'green'])
        st.plotly_chart(fig, use_container_width=True)

    with right_col:
        st.subheader("🌐 글로벌 실시간 지진 활동 맵 (클릭 가능)")
        
        # 기본 지도 생성
        m = folium.Map(location=[st.session_state['clicked_lat'], st.session_state['clicked_lon']], zoom_start=4, tiles='CartoDB dark_matter')
        marker_cluster = MarkerCluster().add_to(m)
        
        # 지진 데이터 시각화 (최대 1000개 샘플)
        df_map_sample = df.sample(n=min(1000, len(df)), random_state=42)
        color_map = {0: 'orange', 1: 'red', 2: 'green'}
        
        for _, row in df_map_sample.iterrows():
            folium.CircleMarker(
                location=[row['위도'], row['경도']],
                radius=3,
                color=color_map.get(row['cluster'], 'gray'),
                fill=True,
                fill_color=color_map.get(row['cluster'], 'gray'),
                fill_opacity=0.7,
                popup=f"💥 규모: {row['규모']}<br>📉 깊이: {row['진원깊이']}km"
            ).add_to(marker_cluster)

        # 사용자가 선택한 위치를 별 모양 마커로 표시
        folium.Marker(
            location=[st.session_state['clicked_lat'], st.session_state['clicked_lon']], 
            popup="🎯 현재 분석 타겟", 
            icon=folium.Icon(color='red', icon='crosshairs', prefix='fa')
        ).add_to(m)
        
        # 지도의 클릭 이벤트를 감지
        map_data = st_folium(m, width="100%", height=650, key="earthquake_map")
        
        # 💡 [번쩍임 해결 핵심] st.rerun() 제거
        # 클릭을 감지하면 세션 상태 값만 바꾸고, Streamlit이 스스로 알아서 자연스럽게 변화를 반영합니다.
        if map_data and map_data.get("last_clicked"):
            clicked = map_data["last_clicked"]
            if st.session_state['clicked_lat'] != clicked["lat"] or st.session_state['clicked_lon'] != clicked["lng"]:
                st.session_state['clicked_lat'] = clicked["lat"]
                st.session_state['clicked_lon'] = clicked["lng"]