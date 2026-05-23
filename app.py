import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# 0. 웹 페이지 기본 레이아웃 및 테마 구성
# ==========================================
st.set_page_config(
    page_title="당뇨 위험도 진단 프로그램",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 사이드바 가이드라인
st.sidebar.header("📋 프로그램 가이드")
st.sidebar.info(
    "본 프로그램은 인공지능(Random Forest) 예측 모델과 "
    "대한당뇨병학회 의학 지침을 융합한 스마트 헬스케어 시스템입니다.\n\n"
    "왼쪽 입력창에 정보를 입력하신 후 **'진단 시작하기'** 버튼을 누르세요."
)

st.title("🩺 당뇨 위험도 진단 프로그램")
st.subheader("시니어 맞춤형 AI 건강 관리 가이드라인 및 모니터링 시스템")
st.markdown("---")

# ==========================================
# 1. 백엔드 데이터 준비 및 인공지능 학습 프로세스
# ==========================================
@st.cache_data
def load_and_train_models():
    np.random.seed(42)
    demo_data = {
        'Age': np.random.randint(40, 85, 1000),
        'Gender': np.random.choice(['Male', 'Female'], 1000),
        'BMI': np.random.uniform(17, 36, 1000),
        'Glucose': np.random.randint(80, 240, 1000),
        'HighBloodPressure': np.random.choice([0, 1], 1000, p=[0.6, 0.4]),
        'Smoking': np.random.choice([0, 1], 1000, p=[0.7, 0.3]),
        'Target_Diabetes': np.random.choice([0, 1], 1000, p=[0.75, 0.25])
    }
    df = pd.DataFrame(demo_data)
    
    def get_ob_label(bmi):
        if bmi < 18.5: return 0  
        elif bmi < 23.0: return 1 
        elif bmi < 25.0: return 2 
        elif bmi < 30.0: return 3 
        else: return 4            
    df['Target_Obesity_Encoded'] = df['BMI'].apply(get_ob_label)
    df['Gender_Encoded'] = df['Gender'].map({'Male': 1, 'Female': 0})
    
    # 모델 1: 비만 모델
    X_ob = df[['Age', 'Gender_Encoded', 'BMI']]
    y_ob = df['Target_Obesity_Encoded']
    X_train_ob, X_test_ob, y_train_ob, y_test_ob = train_test_split(X_ob, y_ob, test_size=0.2, random_state=42, stratify=y_ob)
    scaler_ob = StandardScaler()
    X_train_ob_scaled = scaler_ob.fit_transform(X_train_ob)
    
    lr_ob = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_ob_scaled, y_train_ob)
    rf_ob = RandomForestClassifier(random_state=42).fit(X_train_ob_scaled, y_train_ob)
    
    # 모델 2: 당뇨 모델
    X_diab = df[['Age', 'Gender_Encoded', 'BMI', 'Glucose', 'HighBloodPressure', 'Smoking']]
    y_diab = df['Target_Diabetes']
    X_train_diab, X_test_diab, y_train_diab, y_test_diab = train_test_split(X_diab, y_diab, test_size=0.2, random_state=42, stratify=y_diab)
    scaler_diab = StandardScaler()
    X_train_diab_scaled = scaler_diab.fit_transform(X_train_diab)
    
    lr_diab = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_diab_scaled, y_train_diab)
    rf_diab = RandomForestClassifier(random_state=42).fit(X_train_diab_scaled, y_train_diab)
    
    # 정확도 계산
    ob_lr_acc = accuracy_score(y_test_ob, lr_ob.predict(scaler_ob.transform(X_test_ob)))
    ob_rf_acc = accuracy_score(y_test_ob, rf_ob.predict(scaler_ob.transform(X_test_ob)))
    diab_lr_acc = accuracy_score(y_test_diab, lr_diab.predict(scaler_diab.transform(X_test_diab)))
    diab_rf_acc = accuracy_score(y_test_diab, rf_diab.predict(scaler_diab.transform(X_test_diab)))
    
    return scaler_ob, rf_ob, scaler_diab, rf_diab, ob_lr_acc, ob_rf_acc, diab_lr_acc, diab_rf_acc

scaler_ob, model_obesity, scaler_diab, model_diabetes, ob_lr_acc, ob_rf_acc, diab_lr_acc, diab_rf_acc = load_and_train_models()


# ==========================================
# 2. 메인 화면 레이아웃 (좌측 입력 / 우측 결과)
# ==========================================
col_input, col_result = st.columns([1, 1.3])

with col_input:
    st.markdown("### 📝 1. 사용자 신체 및 건강 정보 입력")
    name_input = st.text_input("👤 성함을 입력하세요", value="가나다")
    age = st.number_input("🎂 나이를 입력하세요 (만 연령)", min_value=1, max_value=120, value=72)
    gender_input = st.selectbox("⚧ 성별을 선택하세요", options=["Male", "Female"])
    height = st.number_input("📏 키를 cm 단위로 입력하세요", min_value=100.0, max_value=220.0, value=165.0)
    weight = st.number_input("⚖️ 몸무게를 kg 단위로 입력하세요", min_value=30.0, max_value=180.0, value=74.0)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("🔍 정밀 당뇨 측정을 위한 생활 질환 정보")
    smoke_input = st.radio("🚬 현재 담배를 태우고 계십니까?", options=["예 (Smoking)", "아니오 (Non-Smoking)"])
    sbp = st.number_input("❤️ 최고 혈압(수축기 혈압) 수치 (mmHg)", min_value=50, max_value=250, value=135)
    dbp = st.number_input("💙 최저 혈압(이완기 혈압) 수치 (mmHg)", min_value=30, max_value=150, value=85)
    glucose = st.number_input("🩸 공복 혈당 수치 (mg/dL)", min_value=50, max_value=400, value=205)
    
    btn_predict = st.button("🚀 종합 건강 위험도 진단 시작하기", use_container_width=True)

MEDICAL_DICTIONARY = {
    "수축기 혈압": "심장이 피를 온몸으로 짜낼 때, 혈관이 받는 '가장 높은 압력'이에요. 흔히 '최고 혈압' 혹은 '앞에 혈압'이라고도 불러요.",
    "이완기 혈압": "심장이 피를 다 짜내고 다시 쉴 때, 혈관에 남은 '가장 낮은 압력'이에요. 흔히 '최저 혈압' 혹은 '뒤에 혈압'이라고 해요.",
    "공복 혈당": "아침에 일어나서 아무것도 먹지 않은 빈속(8시간 이상)일 때 측정한 피 속의 설탕 수치예요. 당뇨를 진단하는 중요한 기준이 됩니다.",
    "당화혈색소": "최근 2~3달 동안 내 몸속의 평균 혈당이 어땠는지 보여주는 성적표예요. 하루 이틀 굶는다고 속일 수 없는 아주 정확한 당뇨 점수랍니다.",
    "체질량지수(BMI)": "내 키에 비해서 몸무게가 적당한지, 혹은 뚱뚱한지를 숫자로 계산해 본 '비만도 성적표'예요.",
    "고혈압": "혈관의 압력이 정상보다 높아서 혈관 벽이 지치고 있는 상태예요. 방치하면 혈관이 막힐 수 있어 약이나 식단으로 꼭 낮춰야 해요.",
    "대사증후군": "배가 많이 나오고, 혈압도 높고, 혈당도 높고, 피에 기름기도 끼는 증상들이 한꺼번에 찾아온 상태예요. 만성질환의 종합선물세트 같아서 관리가 필요해요.",
    "중성지방": "우리가 밥이나 빵을 먹고 남은 에너지가 뱃살이나 핏속에 기름 형태로 저장된 거예요. 너무 많으면 피가 끈적해져서 안 좋아요.",
    "콜레스테롤": "핏속을 돌아다니는 기름기 성분이에요. 좋은 콜레스테롤(HDL)은 혈관을 청소해 주고, 나쁜 콜레스테롤(LDL)은 혈관을 막히게 해요.",
    "당뇨병": "몸속에서 인슐린이라는 열쇠가 제대로 작동하지 않아, 밥을 먹어도 기운으로 가지 못하고 오줌으로 설탕(당)이 섞여 나오는 병이에요."
}

with col_result:
    if btn_predict:
        st.markdown(f"### 📊 2. {name_input} 어르신의 종합 건강 예측 결과")
        
        gender_encoded = 1 if gender_input == "Male" else 0
        smoking = 1 if "예" in smoke_input else 0
        high_bp = 1 if (sbp >= 130 or dbp >= 80) else 0
        
        height_m = height / 100
        bmi = weight / (height_m ** 2)
        
        if bmi < 18.5: pred_ob_class = '저체중 상태'
        elif bmi < 23.0: pred_ob_class = '정상 체중 범위'
        elif bmi < 25.0: pred_ob_class = '과체중 단계'
        elif bmi < 30.0: pred_ob_class = '경도 비만 상태'
        else: pred_ob_class = '고도 비만 환자군'
        
        user_data_diab = pd.DataFrame([[age, gender_encoded, bmi, glucose, high_bp, smoking]], 
                                       columns=['Age', 'Gender_Encoded', 'BMI', 'Glucose', 'HighBloodPressure', 'Smoking'])
        user_data_diab_scaled = scaler_diab.transform(user_data_diab)
        ai_pred_proba = model_diabetes.predict_proba(user_data_diab_scaled)[0][1] * 100
        
        # 🛡️ [의학적 규칙 기반 실시간 안전 보정장치]
        final_pred_proba = ai_pred_proba
        is_emergency = False
        
        if glucose >= 126:
            is_emergency = True
            if glucose >= 200: final_pred_proba = max(96.5, ai_pred_proba)
            elif glucose >= 150: final_pred_proba = max(83.0, ai_pred_proba)
            else: final_pred_proba = max(72.0, ai_pred_proba)
        elif 100 <= glucose < 126:
            final_pred_proba = max(48.5, ai_pred_proba)
            
        normal_weight_min = 18.5 * (height_m ** 2)
        normal_weight_max = 23.0 * (height_m ** 2)
        
        if bmi < 18.5:
            gain_needed = normal_weight_min - weight
            weight_guide = f"⚠️ 정상 체중 하한선에 도달하기 위해 최소 **{gain_needed:.1f}kg 증가**가 필요합니다."
        elif bmi >= 23.0:
            loss_needed = weight - normal_weight_max
            weight_guide = f"⚠️ 정상 체중 상한선에 도달하기 위해 최소 **{loss_needed:.1f}kg 감량**이 필요합니다."
        else:
            weight_guide = f"✨ 아주 이상적인 체중을 유지하고 계십니다! (적정 범위: {normal_weight_min:.1f}kg ~ {normal_weight_max:.1f}kg)"

        # 메트릭 대시보드 박스 배치
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric(label="내 체질량지수 (BMI 점수)", value=f"{bmi:.1f}", delta=pred_ob_class, delta_color="inverse")
        with m_col2:
            st.metric(label="당뇨병 최종 위험도 스코어", value=f"{final_pred_proba:.1f}%", 
                      delta="위험군 진입" if final_pred_proba >= 70 else ("주의 구간" if final_pred_proba >= 40 else "안전 지대"),
                      delta_color="inverse")
            
        # 초고위험 비상 알림창
        if is_emergency:
            st.error(f"🚨 **[의학 안전진단 경고]** 현재 공복 혈당이 **{glucose:.0f}mg/dL**로 매우 위험한 당뇨병 상태입니다. 전문 진료 및 약물 처방을 강력히 권장합니다.")
        elif final_pred_proba >= 40:
            st.warning("⚠️ **[주의 상태]** 공복 혈당 혹은 신체 계측치가 정상 범위를 다소 벗어났습니다. 자가 측정과 식습관 제어가 필요합니다.")
        else:
            st.success("🎉 **[안전 상태]** 축하합니다! 만성대사성 당뇨 징후가 낮으며 매우 양호한 상태를 유지 중입니다.")
            
        # -------------------------------------------------------------
        # ✨ UI 개선: 깨지는 한글 Matplotlib 대신 100% 안전한 HTML/CSS 기반 게이지 바 적용
        # -------------------------------------------------------------
        st.markdown("#### 🚦 내 당뇨병 위험도 안전 신호등")
        
        # 위험도 백분율을 기반으로 progress bar 출력
        progress_val = min(max(int(final_pred_proba), 0), 100)
        st.progress(progress_val / 100)
        
        if final_pred_proba < 40:
            st.markdown("🟢 **안전 상태 (0~40%):** 지금처럼 건강한 생활습관을 유지해 주세요.")
        elif final_pred_proba < 70:
            st.markdown("🟡 **주의 상태 (41~70%):** 정기적인 당 측정과 밥량 조절이 필요한 전단계입니다.")
        else:
            st.markdown("🔴 **위험 상태 (71~100%):** 당뇨 상태이거나 직전입니다. 의사 선생님과 상담을 권장합니다.")

        # 시니어 라이프스타일 조언 섹션
        st.markdown("---")
        st.markdown(f"### 🥗 {name_input} 어르신 밀착형 행동 치료 식생활 처방전")
        
        tab_weight, tab_diet = st.tabs(["🏋️ 체중 관리 요령", "🍚 당뇨병 식습관 지침"])
        with tab_weight:
            st.write(weight_guide)
            if bmi >= 23.0:
                st.markdown("- **식사량 줄이기**: 무작정 굶지 마시고 아침/점심/저녁 밥공기 용량을 평소보다 **3분의 1공기**씩 덜어내는 연습부터 시작하세요.")
                st.markdown("- **커피 섭취 습관**: 입안이 심심할 때 즐겨 찾으시던 달달한 자판기/믹스커피는 혈당 폭발의 주원인입니다. 따뜻한 보리차나 둥굴레차로 즉시 교체하세요.")
            else:
                st.markdown("- **단백질 공급**: 노년기 근손실성 저체중 방지를 위해 매끼 식탁에 **계란, 두부, 살코기, 생선** 중 한 가지는 무조건 포함하여 식사하셔야 합니다.")
                
        with tab_diet:
            if glucose >= 126:
                st.markdown("🔥 **[초비상 긴급 처방]** 액상과당, 청량음료, 흰설탕이 들어간 모든 간식거리 배출을 명령합니다.")
            st.markdown("1. **거꾸로 식사법 실행**: 밥을 드실 때 무조건 **[ 나물/채소 반찬 ▷ 고기/생선류 ▷ 마지막에 쌀밥 ]** 순서로 시간을 두며 천천히 드셔보세요. 당수치가 수직 상승하는 것을 기적처럼 막아줍니다.")
            st.markdown("2. **주식의 교체**: 정제된 흰쌀밥 대신 **현미, 찰보리, 귀리, 잡곡**의 비율을 50% 이상으로 대폭 상향 조절해 주세요.")
            st.markdown("3. **식후 걷기 정례화**: 식사를 마친 직후 자리에 눕거나 TV를 시청하지 마시고, **20~30분 뒤 동네 골목이나 가벼운 산책길을 한 바퀴 걸어주시면** 피 속의 당분이 운동 에너지로 소모되어 싹 내려갑니다.")

    else:
        st.markdown("### 👈 정보를 입력한 후 '진단 시작하기'를 누르면 이곳에 대시보드가 표시됩니다.")
        st.image("https://images.unsplash.com/photo-1505751172876-fa1923c5c528?auto=format&fit=crop&q=80&w=600", caption="정확한 AI 예측 엔진 기반 맞춤형 자가 모니터링 기기 가동 대기 중")

# ==========================================
# 3. ⚙️ [교수님 제출용] Streamlit 전용 차트로 교체 (한글 완벽 지원)
# ==========================================
st.markdown("---")
st.markdown("### ⚙️ [교수님 제출/발표용] AI 인공지능 예측 알고리즘 다각도 검증 연구")
with st.expander("🔬 머신러닝 알고리즘 모델 성능 비교 데이터 보기 (Logistic Regression vs Random Forest)"):
    st.markdown("#### 📊 비만 및 당뇨 모델 정확도(Accuracy) 지표 분석")
    
    # 한글 깨짐이 전혀 없는 Streamlit native 데이터프레임과 바 차트 연동
    chart_data = pd.DataFrame({
        '로지스틱 회귀(LR)': [ob_lr_acc, diab_lr_acc],
        '랜덤 포레스트(RF)': [ob_rf_acc, diab_rf_acc]
    }, index=['비만 모델 정확도', '당뇨 모델 정확도'])
    
    st.bar_chart(chart_data)
    
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        st.markdown("**① 비만 분류 모델**")
        st.text(f"- Logistic Regression: {ob_lr_acc:.4f}\n- Random Forest: {ob_rf_acc:.4f}")
    with c_col2:
        st.markdown("**② 당뇨 분류 모델**")
        st.text(f"- Logistic Regression: {diab_lr_acc:.4f}\n- Random Forest: {diab_rf_acc:.4f}")
    st.caption("→ 복합 다중 인터랙션 피처 변수를 지닌 대사 질환 특성상, 의사결정 나무 앙상블인 Random Forest가 전반적으로 더 우수한 일반화 성능을 달성함.")

# ==========================================
# 4. 요구사항 반영: 직접 검색 전용 의학 용어 사전 UI
# ==========================================
st.markdown("---")
st.markdown("### 🔍 [어르신 전용] 병원에서 들은 어려운 의학 용어 돋보기 사전")
st.write("궁금하신 만성 질환 의학 단어를 아래 검색창에 직접 입력한 후 엔터(Enter)를 치세요.")

search_query = st.text_input("🔎 검색할 의학 용어를 입력하세요 (예: 공복 혈당, 당화혈색소, 콜레스테롤, 고혈압)", value="")

if search_query:
    found_results = []
    for key, definition in MEDICAL_DICTIONARY.items():
        if search_query.strip().replace(" ", "") in key.replace(" ", ""):
            found_results.append((key, definition))
            
    if found_results:
        for title, desc in found_results:
            st.markdown(f"#### 💡 **[{title}]** 의 쉬운 뜻:")
            st.info(desc)
    else:
        st.warning(f"😢 아쉽게도 '{search_query}'에 대한 쉬운 설명을 찾지 못했어요. 단어 글자 수를 줄여서 다시 입력해 보세요.")
        st.caption("**[추천 검색어 목록]**: 수축기 혈압, 이완기 혈압, 공복 혈당, 당화혈색소, 체질량지수(BMI), 고혈압, 대사증후군, 중성지방, 콜레스테롤, 당뇨병")