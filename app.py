# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px  # مكتبة للرسم البياني الاحترافي

# إعدادات الصفحة والهوية البصرية المتطورة
st.set_page_config(page_title="Oman Smart Agriculture Recommendation System", page_icon="🇴🇲", layout="wide")

# هندسة الواجهة المحسنة بالخلفية النباتية والخط الأنيق والزيادات الجديدة
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Tajawal:wght@400;500;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"], .main {
        direction: rtl; 
        text-align: right; 
        font-family: 'Tajawal', sans-serif; 
        background-color: #f2f6f1;
        background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100' width='100' height='100'%3E%3Cpath d='M30 20c4-6 10-12 16-12s10 6 6 15-16 10-16 10-4-7-6-13zm45 40c2-4 6-8 10-8s6 4 4 10-10 7-10 7-3-4-4-9z' fill='%2315803d' fill-opacity='0.03'/%3E%3C/svg%3E");
    }
    
    label, p, span, div[data-testid="stWidgetLabel"] p {
        font-family: 'Tajawal', sans-serif !important;
        color: #1e3a2f !important;
        text-align: right !important;
        font-weight: 500;
    }
    
    .vision-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 40%, #15803d 100%);
        padding: 30px; 
        border-radius: 16px; 
        color: white; 
        margin-bottom: 30px;
        box-shadow: 0 10px 25px rgba(21, 128, 61, 0.1);
    }
    .vision-banner h1, .vision-banner p, .vision-banner span {
        color: white !important;
    }
    
    .result-card {
        background: rgba(255, 255, 255, 0.93); 
        padding: 24px; 
        border-radius: 16px; 
        border-right: 6px solid #16a34a; 
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.02); 
        margin-bottom: 20px;
        backdrop-filter: blur(8px);
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #1e3a5f 0%, #16a34a 100%) !important; 
        color: white !important; 
        font-family: 'Tajawal', sans-serif !important;
        font-weight: 700 !important; 
        font-size: 16px !important;
        width: 100%; 
        border: none !important; 
        padding: 14px !important; 
        border-radius: 12px !important;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(22, 163, 74, 0.2);
    }
    .stButton>button:hover { 
        transform: translateY(-2px); 
        box-shadow: 0 6px 22px rgba(30, 58, 95, 0.3) !important; 
    }
    
    h1, h2, h3, h4 { 
        font-weight: 700 !important;
        color: #1e3a2f !important;
    }
    </style>
""", unsafe_allow_html=True)

# 💾 تحميل النماذج المستقرة باستخدام joblib
@st.cache_resource
def load_ml_assets():
    model = joblib.load("crop_model.pkl")
    le = joblib.load("label_encoder.pkl")
    scaler = joblib.load("scaler.pkl")
    oman_df = joblib.load("oman_data.pkl")
    return model, le, scaler, oman_df

try:
    rf_model, le, scaler, oman_df = load_ml_assets()
    assets_loaded = True
except Exception as e:
    assets_loaded = False
    st.error(f"⚠️ خطأ في تحميل ملفات النظام: {e}")

# البانر الرئيسي المتناغم مع برزنتيشن المشروع
st.markdown("""
    <div class="vision-banner">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
            <div>
                <h1 style="margin: 0; font-size: 28px; font-weight: 700;">نظام عُمان الذكي للتوصية بالمحاصيل الزراعية</h1>
                <p style="margin: 8px 0 0 0; font-size: 15px; opacity: 0.85;">Oman Smart Agriculture Recommendation System (Machine Learning)</p>
            </div>
            <div style="text-align: left; min-width: 160px;">
                <span style="background: rgba(255,255,255,0.15); padding: 6px 16px; border-radius: 20px; font-size: 13px; font-weight: bold;">رؤية عُمان 2040</span>
                <p style="margin: 8px 0 0 0; font-size: 12px; opacity: 0.9; font-weight: bold;">إعداد: جوهرة الصواعي & وجد المقرشي</p>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)

if assets_loaded:
    col_inputs, col_outputs = st.columns([1, 1.2], gap="large")

    with col_inputs:
        st.markdown("### ⚙️ المؤشرات والمدخلات البيئية")
        wilayah = st.selectbox("🗺️ اختر الولاية العُمانية", options=sorted(oman_df["Wilayah"].unique()))
        
        season_display = st.radio("🌤️ اختر الفصل الزراعي", options=["فصل الشتاء", "فصل الصيف"], index=0, horizontal=True)
        season_eng = "Winter" if season_display == "فصل الشتاء" else "Summer"
        
        st.markdown("<br>**🧪 مستويات تراكيز مغذيات التربة الحالية (NPK):**", unsafe_allow_html=True)
        N = st.slider("النيتروجين (N)", min_value=0, max_value=150, value=90)
        P = st.slider("الفسفور (P)", min_value=0, max_value=150, value=40)
        K = st.slider("البوتاسيوم (K)", min_value=0, max_value=150, value=40)
        
        st.markdown("<br>", unsafe_allow_html=True)
        run_prediction = st.button("🔮 تشغيل خوارزمية التنبؤ الذكي")

    with col_outputs:
        st.markdown("### 📊 لوحة تحليل خوارزمية تعلم الآلة")
        
        if run_prediction:
            row = oman_df[(oman_df["Wilayah"] == wilayah) & (oman_df["Season"] == season_eng)]
            
            if len(row) == 0:
                st.warning("⚠️ لا توجد بيانات مناخية مسجلة لهذه الولاية.")
            else:
                temperature = row["Temperature_C"].values[0]
                humidity = row["Humidity_%"].values[0]
                rainfall = row["Rainfall_mm"].values[0]
                ph = row["pH"].values[0]
                
                features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
                features_scaled = scaler.transform(features)
                
                probabilities = rf_model.predict_proba(features_scaled)[0]
                crops_classes = rf_model.classes_
                
                crop_ar = {"rice": "الأرز", "maize": "الذرة", "chickpea": "الحمص", "kidneybeans": "الفاصوليا", "pigeonpeas": "البازلاء", "mothbeans": "العنبية", "mungbean": "الماش", "blackgram": "العدس الأسود", "lentil": "العدس", "pomegranate": "الرمان", "banana": "الموز", "mango": "المانجو", "grapes": "العنب", "watermelon": "البطيخ", "muskmelon": "الشمام", "apple": "التفاح", "orange": "البرتقال", "papaya": "البابايا", "coconut": "النارجيل", "cotton": "القطن", "jute": "الكتان", "coffee": "القهوة", "wheat": "القمح العُماني"}
                
                scored_results = []
                for i in range(len(crops_classes)):
                    crop = crops_classes[i]
                    suitability_score = probabilities[i] * 100
                    
                    if rainfall < 50 and crop in ["rice", "coconut"]: suitability_score -= 30
                    if temperature > 35 and crop in ["apple", "grapes"]: suitability_score -= 20
                    if humidity < 40 and crop in ["rice"]: suitability_score -= 15
                        
                    suitability_score = max(suitability_score, 0.0)
                    crop_name_raw = le.inverse_transform([crop])[0]
                    crop_translated = crop_ar.get(crop_name_raw, crop_name_raw)
                    scored_results.append((crop_translated, suitability_score))
                
                scored_results = sorted(scored_results, key=lambda x: x[1], reverse=True)
                top_crop_name, top_crop_score = scored_results[0]
                
                oman_score = 100
                soil_notes = []
                if N < 50: oman_score -= 15; soil_notes.append("• ⚠️ النيتروجين منخفض ➔ ينصح بإضافة سماد الـ Urea.")
                if P < 40: oman_score -= 15; soil_notes.append("• ⚠️ الفسفور منخفض ➔ ينصح بإضافة سماد الـ DAP.")
                if K < 40: oman_score -= 15; soil_notes.append("• ⚠️ البوتاسيوم منخفض ➔ ينصح بإضافة سماد الـ Potash.")
                if not soil_notes: soil_notes.append("• ✅ مستويات المغذيات الكبرى (NPK) ممتازة ومثالية للزراعة.")
                if rainfall < 50: oman_score -= 10
                oman_score = max(oman_score, 0)
                
                st.markdown(f"""
                    <div style="background: linear-gradient(135deg, #15803d 0%, #16a34a 100%); padding: 24px; border-radius: 16px; color: white; box-shadow: 0 6px 20px rgba(21, 128, 61, 0.15);">
                        <h3 style="margin: 0; color: white !important; font-size: 26px; font-family: 'Tajawal';">🌾 المحصول المقترح الأساسي: {top_crop_name}</h3>
                        <p style="margin: 8px 0 0 0; font-size: 16px; color: #f0fdf4 !important;">🎯 نسبة ملاءمة النظام والتربة: {top_crop_score:.2f}%</p>
                        <p style="margin: 4px 0 0 0; font-size: 16px; color: #f0fdf4 !important;">🇴🇲 تقييم كفاءة الإنتاج المحلي: {oman_score}/100</p>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                sub1, sub2 = st.columns(2)
                
                with sub1:
                    st.markdown("#### 📋 أعلى محاصيل بديلة متوافقة:")
                    top3_html = "".join([f"<li style='margin-bottom: 8px;'><b>{rank+1}. {c}</b> ➔ الملاءمة: <span style='color:#16a34a; font-weight:bold;'>{s:.2f}%</span></li>" for rank, (c, s) in enumerate(scored_results[:3])])
                    st.markdown(f"""<div class="result-card" style="border-right-color:#22c55e;">
                        <ul style="list-style-type: none; padding: 0; margin: 0; line-height: 1.8;">
                            {top3_html}
                        </ul>
                    </div>""", unsafe_allow_html=True)
                    
                with sub2:
                    st.markdown("#### 🌤️ مناخ وبيئة الولاية الحالية:")
                    st.markdown(f"""<div class="result-card" style="border-right-color:#1e3a5f; line-height: 1.8;">
                        • 🌡️ <b>درجة الحرارة:</b> {temperature} °م <br>
                        • 💧 <b>الرطوبة النسبية:</b> {humidity} % <br>
                        • 🌧️ <b>معدل الأمطار:</b> {rainfall} ملم <br>
                        • 🧪 <b>درجة حموضة التربة:</b> {ph} pH
                    </div>""", unsafe_allow_html=True)

                # --- 📈 ميزة التخطيط البياني التفاعلي المطور (Plotly) ---
                st.markdown("#### 📊 التحليل البياني التفاعلي لمعدلات الملاءمة:")
                
                top_5_crops = [scored_results[i][0] for i in range(5)]
                top_5_scores = [round(scored_results[i][1], 2) for i in range(5)]
                
                df_chart = pd.DataFrame({
                    'المحصول': top_5_crops,
                    'نسبة الملاءمة (%)': top_5_scores
                })
                
                # إنشاء رسم بياني زراعي فخم بـ Plotly
                fig = px.bar(
                    df_chart, 
                    x='المحصول', 
                    y='نسبة الملاءمة (%)', 
                    text='نسبة الملاءمة (%)',
                    color_discrete_sequence=['#15803d'] # اللون الأخضر الزراعي الداكن الأنيق
                )
                
                fig.update_traces(
                    textposition='outside', 
                    textfont_size=14, 
                    textfont_family='Tajawal',
                    cliponaxis=False
                )
                
                fig.update_layout(
                    font_family='Tajawal',
                    xaxis_title=dict(text='المحصول المقترح', font=dict(size=14, family='Tajawal')),
                    yaxis_title=dict(text='نسبة الملاءمة (%)', font=dict(size=14, family='Tajawal')),
                    margin=dict(l=20, r=20, t=30, b=20),
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    yaxis=dict(range=[0, max(top_5_scores) + 15]), # مساحة علوية لظهور الأرقام بوضوح
                    height=380
                )
                
                st.plotly_chart(fig, use_container_width=True)

                # --- 💡 ميزة النصائح الذكية الديناميكية المخصصة ---
                st.markdown("#### 💡 إرشادات الاستدامة الزراعية الذكية:")
                advices = {
                    "القمح العُماني": "• ينصح باتباع نظام الري بالتنقيط لترشيد المياه والحفاظ على جودة المحصول الاستراتيجي.",
                    "العدس": "• المحاصيل البقولية ممتازة لتحسين خصوبة التربة؛ يفضل إدراجها ضمن الدورة الزراعية لزيادة النيتروجين الطبيعي.",
                    "العنبية": "• يفضل مراقبة رطوبة التربة بشكل دوري لضمان استقرار الإنتاج ومقاومة فترات الجفاف الصيفية."
                }
                custom_advice = advices.get(top_crop_name, "• يوصى بمراقبة مؤشرات الطقس الدورية وتنظيم فترات التسميد لزيادة كفاءة وجودة المنتج النهائي العُماني.")
                st.markdown(f"""<div class="result-card" style="border-right-color:#d97706; background-color:#fffbeb;">
                    {custom_advice}
                </div>""", unsafe_allow_html=True)
                
                st.markdown("#### 🧪 توصيات وإرشادات جودة التربة:")
                st.markdown(f"""<div class="result-card" style="border-right-color:#0f172a; background-color: rgba(240, 253, 244, 0.7); line-height: 1.8;">
                    {"<br>".join(soil_notes)}
                </div>""", unsafe_allow_html=True)
                
                # --- 📥 بناء التقرير النصي الشامل لكل ما يظهر على الشاشة ---
                alternatives_txt = "\n".join([f"  {idx+1}. {c} -> نسبة الملاءمة: {s:.2f}%" for idx, (c, s) in enumerate(scored_results[:3])])
                soil_notes_txt = "\n".join([note.replace("• ", "  ") for note in soil_notes])
                
                report_txt = f"""==================================================
🇴🇲 تقرير الاستدامة الزراعية الذكية - رؤية عُمان 2040 🇴🇲
==================================================
إعداد الطالبات: جوهرة الصواعي & وجد المقرشي
تاريخ التوليد: 2026

[1] مدخلات المستخدم والمؤشرات الحالية:
-------------------------------------
🗺️ الولاية المختارة: {wilayah}
🌤️ الفصل الزراعي: {season_display}
🧪 مستويات تراكيز مغذيات التربة الحالية (NPK):
  - النيتروجين (N): {N}
  - الفسفور (P): {P}
  - البوتاسيوم (K): {K}

[2] القراءات المناخية والبيئية الحالية للولاية:
--------------------------------------------
🌡️ درجة الحرارة: {temperature} °م
💧 الرطوبة النسبية: {humidity} %
🌧️ معدل الأمطار السنوي: {rainfall} ملم
🧪 درجة حموضة التربة: {ph} pH

[3] مخرجات خوارزمية التنبؤ الذكي والتحليلات:
------------------------------------------
🌾 المحصول الأساسي المقترح: {top_crop_name}
🎯 نسبة ملاءمة النظام والتربة البيئية: {top_crop_score:.2f}%
🇴🇲 تقييم كفاءة وملاءمة الإنتاج المحلي: {oman_score}/100

📋 أعلى 3 محاصيل بديلة متوافقة:
{alternatives_txt}

[4] التوصيات الإرشادية الفنية والزراعية:
---------------------------------------
💡 إرشادات الاستدامة الزراعية:
  {custom_advice.replace('• ', '')}

🧪 توصيات جودة التربة والمخصبات الزراعية:
{soil_notes_txt}

--------------------------------------------------
🎯 تم إصدار هذا التقرير توافقاً مع مستهدفات الأمن الغذائي الوطني في رؤية عُمان 2040.
=================================================="""

                st.download_button(
                    label="📥 تحميل التقرير الشامل النهائي كملف نصي (.txt)", 
                    data=report_txt, 
                    file_name=f"Oman_Agriculture_Full_Report_{wilayah}.txt", 
                    mime="text/plain"
                )

                st.success("🎯 التطبيق متوافق بالكامل ومحاذي لمستهدفات الأمن الغذائي في رؤية عُمان 2040 🇴🇲")
        else:
            st.info("💡 حدد المؤشرات الكيميائية للتربة من القائمة اليمينية، ثم اضغط على 'تشغيل خوارزمية التنبؤ الذكي' لعرض التحليلات المباشرة الموازية للبرزنتيشن.")


